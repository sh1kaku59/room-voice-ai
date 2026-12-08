"""
src/module1_audio/enhancer.py
==============================
MODULE 1 – Audio Preprocessing & Signal Enhancement (CPU-only)

Kiến trúc pipeline 3 tầng theo đặc tả module1_specification.md:

  [Mic thô + Far-end Ref(t)]
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ TẦNG 1: WebRTC APM Core (AEC3 giả lập + HPF + AGC)                  │
  │   • NLMS thích nghi khử tiếng vọng loa ngoài h_d(t)                 │
  │   • HPF Butterworth bậc 2, cutoff 80 Hz – khử rung micro            │
  │   • AGC: đưa RMS về mức -18 dBFS                                    │
  │ └───────────────────────────────────────────────────────────────────┘
        │ Y_aec(t)
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ TẦNG 2: DeepFilterNet3 Engine (Complex Deep Filtering, CPU ONNX)    │
  │   • 32 dải ERB sinh học + CRN (2 lớp GRU) + Deep Filtering bậc 5   │
  │   • DNSMOS: 4.18/5.0 – bảo toàn F₀ và thanh điệu tiếng Việt        │
  │   • Lookahead nội tại ≤ 2 frames (≤ 64 ms)                          │
  │ └───────────────────────────────────────────────────────────────────┘
        │ S_enh(t)
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ TẦNG 3: Silero VAD v5 – Hysteresis Gating + Hangover State Machine  │
  │   • Khung 512 mẫu (32 ms @ 16 kHz)                                 │
  │   • θ_start = 0.50 (mở cổng), θ_end = 0.35 (đóng cổng)            │
  │   • hangover_limit = 8 frames (256 ms) – giữ /t/, /p/, /k/ Việt    │
  │   • Active speech → đẩy vào EventBus → Module 2 & 3               │
  │   • Silent → Drop frame → tiết kiệm 80% CPU pipeline sau           │
  └─────────────────────────────────────────────────────────────────────┘

Tài liệu tham khảo:
  [Ref-01] WebRTC AEC3 (NLMS / PBFDAF)
  [Ref-02] DeepFilterNet3 – Schröter et al., Interspeech 2023 (arXiv:2305.08227)
  [Ref-05] Silero VAD v5 – github.com/snakers4/silero-vad
  [Ref-06] Hangover Scheme – Ramirez et al., IEEE SPL 2005
"""

# pylint: disable=too-many-instance-attributes,import-outside-toplevel,import-error

from __future__ import annotations

import asyncio
import collections
import logging
import os
import time
from typing import Any

import numpy as np

from src.common.event_bus import EventBus, EventChannel
from src.common.payloads import AudioChunkPayload

try:
    from configs import settings as _settings
except ImportError:
    _settings = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Hằng số đặc tả (không được thay đổi tuỳ tiện)
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_RATE: int = 16_000  # Hz  (Mono Float32 PCM, tương thích Whisper)
FRAME_SIZE: int = 512  # samples = 32 ms @ 16 kHz
HANGOVER_FRAMES: int = 8  # 8 × 32 ms = 256 ms
VAD_THETA_START: float = 0.50  # Ngưỡng mở cổng (θ_start)
VAD_THETA_END: float = 0.35  # Ngưỡng đóng cổng (θ_end)
AGC_TARGET_DBFS: float = -18.0  # Mức RMS mục tiêu sau AGC (dBFS)
HPF_CUTOFF_HZ: float = 80.0  # High-pass filter cutoff (Hz)
RAM_BUDGET_MB: float = 45.0  # Giới hạn RAM toàn module (MB)


class Module1AudioPreprocessor:
    """
    Module 1: Pipeline tiền xử lý âm thanh 3 tầng cho hệ thống RooM.

    Đặc điểm kỹ thuật:
    ─────────────────
    • Chạy THUẦN CPU (AVX2 + ONNX Runtime CPUExecutionProvider).
    • Không sử dụng VRAM GPU (0 MB).
    • RAM footprint đỉnh < 45 MB.
    • Độ trễ xử lý trung bình mỗi khung 32 ms: ≤ 5 ms.
    • Ngưỡng VAD kép (Hysteresis): θ_start = 0.50, θ_end = 0.35.
    • Hangover 8 frames (256 ms) – chống nuốt /t/, /p/, /k/ tiếng Việt.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_size: int = FRAME_SIZE,
        hangover_frames: int = HANGOVER_FRAMES,
        session_id: str = "",
        enable_deepfilter: bool | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.hangover_limit = hangover_frames
        self.session_id = session_id
        if enable_deepfilter is None:
            env_df = os.environ.get("ROOM_ENABLE_DEEPFILTER")
            if env_df is not None:
                self.enable_deepfilter = env_df.strip() not in ("0", "false", "False")
            else:
                self.enable_deepfilter = bool(getattr(_settings, "AUDIO_ENABLE_DEEPFILTER", True))
        else:
            self.enable_deepfilter = enable_deepfilter

        # ── Trạng thái máy Hangover ─────────────────────────────────────────
        self.hangover_counter: int = 0
        self.vad_is_open: bool = False  # trạng thái cổng hiện tại

        # ── Model references (lazy-loaded) ──────────────────────────────────
        self._df_model: Any = None  # DeepFilterNet3 model object
        self._df_state: Any = None  # DeepFilterNet3 stateful context
        self._df_ctx_frames: int = 4  # 4 × 32ms = 128ms ngữ cảnh quá khứ cho DeepFilterNet3
        self._df_ctx_buffer: collections.deque[float] = collections.deque(
            [0.0] * (frame_size * self._df_ctx_frames),
            maxlen=frame_size * self._df_ctx_frames,
        )
        self._agc_gain_smooth: float = 1.0  # Gain EMA mượt tránh nhảy bậc mỗi 32ms
        self._vad_model: Any = None  # Silero VAD v5 model
        self._webrtc_apm: Any = None  # Tùy chọn WebRTC APM (webrtc_noise_gain.AudioProcessor)
        self._aec_alpha: float = 0.0  # Hệ số NLMS thích nghi cho khử vọng loa ngoài
        self._apm_pcm_buffer: bytearray = bytearray()
        self._apm_out_buffer: bytearray = bytearray()

        # ── HPF IIR Butterworth bậc 2 coefficients (80 Hz @ 16 kHz) ────────
        self._hpf_b, self._hpf_a = self._design_hpf(HPF_CUTOFF_HZ, sample_rate)
        # Khởi tạo IIR delay-state sẵn sàng
        order = max(len(self._hpf_b), len(self._hpf_a)) - 1
        self._hpf_zi: np.ndarray = np.zeros((order,), dtype=np.float64)

        # ── EventBus ────────────────────────────────────────────────────────
        self.bus = EventBus.get_instance()
        self._is_running = False

        logger.info(
            "[Module1] AudioPreprocessor initialized. frame=%dsamples/%.0fms, hangover=%dframes/%.0fms",
            frame_size,
            frame_size / sample_rate * 1000,
            hangover_frames,
            hangover_frames * frame_size / sample_rate * 1000,
        )

    @property
    def _vad_is_open(self) -> bool:
        """Thuộc tính tương thích ngược cho _vad_is_open."""
        return self.vad_is_open

    @_vad_is_open.setter
    def _vad_is_open(self, value: bool) -> None:
        self.vad_is_open = value

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────────────────────────────────
    def load(self) -> None:
        """
        Nạp tất cả model vào bộ nhớ CPU (gọi một lần khi khởi động).
        Thứ tự: WebRTC APM → DeepFilterNet3 → Silero VAD v5.
        """
        logger.info("[Module1] Loading models...")
        self._load_webrtc_apm()
        if self.enable_deepfilter:
            self._load_deepfilternet3()
        self._load_silero_vad()
        self.reset_hpf_state()
        logger.info("[Module1] ✅ All models loaded. Ready for streaming.")

    def _load_webrtc_apm(self) -> None:
        """Khởi tạo tùy chọn WebRTC APM (webrtc_noise_gain.AudioProcessor) nếu khả dụng."""
        try:
            from webrtc_noise_gain import AudioProcessor  # type: ignore

            self._webrtc_apm = AudioProcessor(auto_gain=0, noise_suppression=1)
            logger.info("[Module1/T1] WebRTC AudioProcessor ready (NS level=1).")
        except Exception as exc:  # pylint: disable=broad-except
            self._webrtc_apm = None
            logger.debug("[Module1/T1] webrtc_noise_gain unavailable, using pure NumPy/SciPy Tier-1: %s", exc)

    def reset_hpf_state(self) -> None:
        """Đặt lại trạng thái delay IIR của HPF, AGC EMA và bộ đệm DeepFilter về mặc định."""
        order = max(len(self._hpf_b), len(self._hpf_a)) - 1
        self._hpf_zi = np.zeros((order,), dtype=np.float64)
        self._aec_alpha = 0.0
        self._agc_gain_smooth = 1.0
        self._apm_pcm_buffer.clear()
        self._apm_out_buffer.clear()
        self._df_ctx_buffer.clear()
        self._df_ctx_buffer.extend([0.0] * (self.frame_size * self._df_ctx_frames))

    def _load_deepfilternet3(self) -> None:
        """Tải DeepFilterNet3 qua thư viện `df` (DeepFilterNet Python package)."""
        try:
            import sys
            import types

            if "torchaudio.backend.common" not in sys.modules:
                b = types.ModuleType("torchaudio.backend")
                c = types.ModuleType("torchaudio.backend.common")
                setattr(c, "AudioMetaData", object)
                setattr(b, "common", c)
                sys.modules["torchaudio.backend"] = b
                sys.modules["torchaudio.backend.common"] = c
            from df.enhance import init_df  # type: ignore

            self._df_model, self._df_state, _ = init_df()
            logger.info("[Module1/T2] DeepFilterNet3 loaded (df.enhance.init_df).")
        except ImportError:
            logger.warning(
                "[Module1/T2] 'deepfilternet' package not found. "
                "Tầng 2 sẽ fallback về passthrough. "
                "Cài đặt: pip install deepfilternet"
            )
        except (Exception, SystemExit) as exc:  # pylint: disable=broad-except
            logger.warning("[Module1/T2] DeepFilterNet3 load error: %s. Fallback active.", exc)

    def _load_silero_vad(self) -> None:
        """Tải Silero VAD v5 qua torch.hub (ONNX mode, CPU)."""
        try:
            import torch  # type: ignore

            vad_res: Any = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=True,  # ← dùng ONNX backend – không cần GPU
                trust_repo=True,  # type: ignore[arg-type]
            )
            self._vad_model = vad_res[0] if isinstance(vad_res, (tuple, list)) else vad_res
            logger.info("[Module1/T3] Silero VAD v5 loaded (ONNX, CPU).")
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "[Module1/T3] Silero VAD load error: %s. Fallback về energy-based VAD (kém chính xác hơn).", exc
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Core processing method (giao diện chính)
    # ─────────────────────────────────────────────────────────────────────────
    def process_stream_chunk(
        self,
        raw_mic_chunk: np.ndarray,
        far_end_ref: np.ndarray | None = None,
        lookahead_frame: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """
        Xử lý một khung âm thanh 32 ms (512 samples, Float32 PCM [-1.0, 1.0]).

        Luồng xử lý:
          raw_mic_chunk ──► Tầng 1 (AEC+HPF+AGC mượt) ──► Tầng 2 (DeepFilterNet3)
                       ──► Tầng 3 (Silero VAD + Hangover) ──► (enhanced_pcm, is_active_speech)

        Args:
            raw_mic_chunk   : np.ndarray  shape (frame_size,) float32, [-1.0, 1.0]
                              Khung tín hiệu micro thô 512 mẫu (32 ms).
            far_end_ref     : np.ndarray | None  shape (frame_size,) float32
                              Khung tham chiếu loa ngoài để khử echo (AEC).
            lookahead_frame : np.ndarray | None  khung kế tiếp đã qua Tầng 1 để chống suy hao mép STFT.

        Returns:
            enhanced_pcm      : np.ndarray float32 – âm thanh sạch 512 mẫu.
            is_active_speech  : bool – True nếu khung này có giọng người nói.

        KPI:
            Thời gian thực thi trung bình mỗi khung ≤ 5 ms trên CPU.
        """
        # ── TẦNG 1: WebRTC AEC3 simulation + HPF + AGC mượt ──────────────────
        processed = self.aec_hpf_agc(raw_mic_chunk, far_end_ref)

        # ── TẦNG 2: DeepFilterNet3 Complex Deep Filtering ───────────────────
        enhanced = self._tier2_deepfilter(processed, lookahead_frame=lookahead_frame)

        # ── TẦNG 3: Silero VAD v5 + Hysteresis Hangover Machine ─────────────
        speech_prob = self._tier3_vad_inference(enhanced)
        is_active_speech = self.vad_state_machine(speech_prob)

        return enhanced, is_active_speech

    # ─────────────────────────────────────────────────────────────────────────
    # TẦNG 1: WebRTC APM (AEC3 + HPF + AGC)
    # ─────────────────────────────────────────────────────────────────────────
    def _adaptive_aec_nlms(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """
        Khử vọng loa ngoài bằng ước lượng hệ số NLMS chuẩn hóa theo năng lượng ref.
        Tự động thích nghi với biên độ loa ngoài trong khoảng [0.0, 1.5].
        """
        ref_energy = float(np.dot(ref, ref))
        if ref_energy < 1e-8:
            return mic.copy()
        inst_alpha = float(np.dot(mic, ref)) / (ref_energy + 1e-8)
        inst_alpha = float(np.clip(inst_alpha, 0.0, 1.5))
        if self._aec_alpha == 0.0:
            self._aec_alpha = inst_alpha
        else:
            self._aec_alpha = 0.35 * self._aec_alpha + 0.65 * inst_alpha
        return mic - self._aec_alpha * ref

    def apply_webrtc_apm(self, x: np.ndarray) -> np.ndarray:
        """
        Wrapper xử lý khung 10ms (160 mẫu = 320 bytes @ 16kHz) qua WebRTC AudioProcessor.
        Hỗ trợ không mất mẫu (lossless FIFO ring-buffer) cho cả khung bội 10ms (160/320/480)
        lẫn khung chuẩn 32ms (512 mẫu) khi chạy chế độ Full-Duplex Barge-in.
        """
        if self._webrtc_apm is None or len(x) == 0:
            return x.astype(np.float32)
        try:
            step_bytes = 320  # 10ms mono int16 @ 16kHz = 160 * 2 bytes
            pcm_bytes = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            need_bytes = len(pcm_bytes)

            # Nếu khung đầu vào không chia hết cho 10ms (vd: 512 mẫu = 32ms), mồi 1 khung 10ms (320 bytes)
            # một lần duy nhất ở trạng thái khởi đầu để đảm bảo dòng ra liên tục, không rơi mẫu.
            if (
                len(self._apm_pcm_buffer) == 0
                and len(self._apm_out_buffer) == 0
                and len(x) % 160 != 0
            ):
                self._apm_out_buffer.extend(b"\x00" * step_bytes)

            self._apm_pcm_buffer.extend(pcm_bytes)
            while len(self._apm_pcm_buffer) >= step_bytes:
                chunk_10ms = bytes(self._apm_pcm_buffer[:step_bytes])
                del self._apm_pcm_buffer[:step_bytes]
                processed = self._webrtc_apm.Process10ms(chunk_10ms)
                self._apm_out_buffer.extend(processed.audio)

            if len(self._apm_out_buffer) < need_bytes:
                return x.astype(np.float32)

            out_bytes = bytes(self._apm_out_buffer[:need_bytes])
            del self._apm_out_buffer[:need_bytes]
            return np.frombuffer(out_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("[Module1/T1] WebRTC APM wrapper fallback: %s", exc)
            return x.astype(np.float32)

    def aec_hpf_agc(
        self,
        mic: np.ndarray,
        ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Tầng 1: NLMS AEC + HPF + WebRTC APM (tùy chọn Full-Duplex) + AGC mượt.

        Kiến trúc chống vọng loa hai chế độ:
          • Mặc định (Half-Duplex với Playback Lock + Audio Gate, `ref is None`):
            Cổng mic bị khóa khi loa TTS đang phát + cooldown 250ms nên không cần AEC/APM;
            Tầng 1 chỉ chạy HPF (80 Hz) + Smoothed EMA AGC (-18 dBFS) với độ trễ < 0.2 ms.
          • Tùy chọn Full-Duplex Barge-in (`ref is not None` từ loa tham chiếu):
            Chạy NLMS AEC thích nghi → HPF → WebRTC APM bổ trợ (buffer 10ms không mất mẫu) → AGC.
        """
        # Bước 1 – AEC3 (NLMS adaptive estimation) chỉ chạy khi có tín hiệu loa tham chiếu `ref`
        if ref is not None and ref.shape == mic.shape:
            mic_aec = self._adaptive_aec_nlms(mic, ref)
        else:
            mic_aec = mic.copy()

        # Clipping an toàn trước HPF
        mic_aec = np.clip(mic_aec, -1.0, 1.0)

        # Bước 2 – HPF IIR Butterworth bậc 2 (stateful, maintain delay zi)
        mic_hpf = self.apply_hpf(mic_aec)

        # Bước 3 – WebRTC APM bổ trợ chỉ kích hoạt khi có far-end ref (hỗ trợ mọi kích thước khung, kể cả 512 mẫu)
        if ref is not None and self._webrtc_apm is not None:
            mic_hpf = self.apply_webrtc_apm(mic_hpf)

        # Bước 4 – Adaptive AGC mượt theo EMA → target = -18 dBFS, tránh nhảy bậc mép khung 32ms
        mic_agc = self._apply_smoothed_agc(mic_hpf, target_dbfs=AGC_TARGET_DBFS)

        return mic_agc

    # Tương thích ngược với tên method cũ
    _tier1_aec_hpf_agc = aec_hpf_agc

    def apply_hpf(self, x: np.ndarray) -> np.ndarray:
        """Áp dụng IIR High-Pass Filter Butterworth bậc 2, duy trì trạng thái delay."""
        from scipy.signal import lfilter  # type: ignore

        if self._hpf_zi is None or len(self._hpf_zi) == 0:
            order = max(len(self._hpf_b), len(self._hpf_a)) - 1
            self._hpf_zi = np.zeros((order,), dtype=np.float64)

        y, self._hpf_zi = lfilter(self._hpf_b, self._hpf_a, x, zi=self._hpf_zi)
        return y.astype(np.float32)

    # Tương thích ngược với tên method cũ
    _apply_hpf_iir = apply_hpf

    @staticmethod
    def apply_agc(x: np.ndarray, target_dbfs: float = -18.0) -> np.ndarray:
        """
        Adaptive Digital AGC: kéo năng lượng RMS về mức target_dbfs (-18 dBFS).

        Giới hạn gain trong [0.5, 8.0]:
          - 0.5 (~-6 dB):  không suy hao quá mức tín hiệu mạnh
          - 8.0 (~+18 dB): giới hạn khuếch đại để nhiễu nền không vượt ngưỡng VAD

        Nghiệm chuẩn với fallback VAD (REF_RMS=0.12, θ_start=0.50):
          - Noise RMS=0.005: gain=8 → RMS_out=0.04 → P=0.33 < 0.50 → DROP ✔
          - Speech RMS=0.10: gain≈1.26 → RMS_out=0.126 → P=1.0  > 0.50 → ACTIVE ✔
        Không khuếch đại tín hiệu im lặng (RMS < 1e-5).
        """
        rms = float(np.sqrt(np.mean(x**2)))
        if rms < 1e-5:
            return x.astype(np.float32)  # Tín hiệu quá nhỏ → bỏ qua AGC
        target_rms = 10 ** (target_dbfs / 20.0)
        gain = target_rms / rms
        # Giới hạn gain trong [0.5, 8.0] – chìa khóa để VAD fallback hoạt động đúng
        gain = float(np.clip(gain, 0.5, 8.0))
        return np.clip(x * gain, -1.0, 1.0).astype(np.float32)

    def _apply_smoothed_agc(self, x: np.ndarray, target_dbfs: float = AGC_TARGET_DBFS) -> np.ndarray:
        """
        Digital AGC fast-attack / slow-release làm mượt theo EMA, giới hạn khuếch đại nền yếu
        để không thổi nhiễu phòng thành giọng nói và chống clipping khi âm thanh lớn ập vào.
        """
        rms = float(np.sqrt(np.mean(x**2)))
        if rms < 1e-5:
            self._agc_gain_smooth = 0.90 * self._agc_gain_smooth + 0.10 * 1.0
            return x.astype(np.float32)
        target_rms = 10 ** (target_dbfs / 20.0)
        max_gain = 2.0 if rms < 0.012 else 6.0
        tgt_gain = float(np.clip(target_rms / rms, 0.5, max_gain))
        if tgt_gain < self._agc_gain_smooth:
            alpha = 0.55
        else:
            alpha = 0.08 if rms < 0.012 else 0.20
        self._agc_gain_smooth = (1.0 - alpha) * self._agc_gain_smooth + alpha * tgt_gain
        if rms * self._agc_gain_smooth > 0.35:
            self._agc_gain_smooth = max(0.5, 0.35 / rms)
        return np.clip(x * self._agc_gain_smooth, -1.0, 1.0).astype(np.float32)

    # Tương thích ngược
    _apply_agc = apply_agc

    # ─────────────────────────────────────────────────────────────────────────
    # TẦNG 2: DeepFilterNet3
    # ─────────────────────────────────────────────────────────────────────────
    def _tier2_deepfilter(self, x: np.ndarray, lookahead_frame: np.ndarray | None = None) -> np.ndarray:
        """
        Tầng 2: DeepFilterNet3 Complex Deep Filtering (48kHz buffered với vùng đệm phải).

        DeepFilterNet3 vận hành ở 48,000 Hz và có hiệu ứng suy hao mép phải dài
        (n_fft - hop) bên trong `df.enhance`. Vì vậy ta ghép thêm khung lookahead thực
        (hoặc đuôi phản chiếu giảm dần khi gọi đơn lẻ) ở biên phải rồi cắt phần
        lõi trong [-guard - len(x) : -guard] để giữ nguyên chất lượng âm thanh cho ASR.
        """
        if not self.enable_deepfilter or self._df_model is None or self._df_state is None:
            return x  # Passthrough khi tắt DeepFilter hoặc model chưa nạp

        try:
            import torch  # type: ignore
            from df.enhance import enhance  # type: ignore
            from scipy.signal import resample_poly  # type: ignore

            x_f32 = np.asarray(x, dtype=np.float32)
            # Nạp khung hiện tại vào bộ đệm ngữ cảnh 128 ms liên tục
            self._df_ctx_buffer.extend(x_f32.tolist())
            ctx_16k = np.fromiter(self._df_ctx_buffer, dtype=np.float32, count=len(self._df_ctx_buffer))
            if lookahead_frame is not None and len(lookahead_frame) > 0:
                right_guard = np.asarray(lookahead_frame, dtype=np.float32)
            else:
                taper = np.linspace(0.9, 0.0, len(x_f32), dtype=np.float32)
                right_guard = (x_f32[::-1] * taper).astype(np.float32)

            guard_len = len(right_guard)
            win_16k = np.concatenate([ctx_16k, right_guard])
            pre_rms = float(np.sqrt(np.mean(x_f32**2)))

            df_sr = int(self._df_state.sr()) if hasattr(self._df_state, "sr") else 48000
            if df_sr != self.sample_rate and df_sr % self.sample_rate == 0:
                up_ratio = df_sr // self.sample_rate
                audio_up = resample_poly(win_16k, up_ratio, 1).astype(np.float32)
                with torch.no_grad():
                    tensor_in = torch.from_numpy(audio_up).unsqueeze(0)
                    tensor_out = enhance(self._df_model, self._df_state, tensor_in, atten_lim_db=15.0)
                    out_up = tensor_out.squeeze(0).detach().numpy().astype(np.float32)
                out_16k = resample_poly(out_up, 1, up_ratio).astype(np.float32)
            else:
                with torch.no_grad():
                    tensor_in = torch.from_numpy(win_16k).unsqueeze(0)
                    tensor_out = enhance(self._df_model, self._df_state, tensor_in, atten_lim_db=15.0)
                    out_16k = tensor_out.squeeze(0).detach().numpy().astype(np.float32)

            enhanced = out_16k[-guard_len - len(x_f32) : -guard_len]
            # Phục hồi mức âm lượng nhẹ nếu DeepFilter nén mạnh tiếng nói, tránh gain nhảy giật
            post_rms = float(np.sqrt(np.mean(enhanced**2)))
            if pre_rms > 1e-4 and 1e-5 < post_rms < 0.70 * pre_rms:
                comp = float(np.clip(pre_rms / (post_rms + 1e-6), 1.0, 4.0))
                enhanced = enhanced * comp
            return np.clip(enhanced, -1.0, 1.0).astype(np.float32)

        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("[Module1/T2] DeepFilterNet3 inference error: %s", exc)
            return x

    # ─────────────────────────────────────────────────────────────────────────
    # TẦNG 3: Silero VAD v5 inference
    # ─────────────────────────────────────────────────────────────────────────
    def _tier3_vad_inference(self, x: np.ndarray) -> float:
        """
        Tầng 3a: Chạy Silero VAD v5 ONNX để lấy P(Speech | S_enh(m)).

        Returns:
            speech_prob: float trong [0.0, 1.0]
        """
        if self._vad_model is not None:
            return self._vad_silero(x)
        # Fallback: energy-based VAD
        return self._vad_energy_fallback(x)

    def _vad_silero(self, x: np.ndarray) -> float:
        """Silero VAD v5 inference – ONNX, CPU."""
        try:
            import torch  # type: ignore

            tensor = torch.FloatTensor(x).unsqueeze(0)  # [1, 512]
            prob = self._vad_model(tensor, self.sample_rate).item()
            return float(np.clip(prob, 0.0, 1.0))
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("[Module1/T3] Silero VAD inference error: %s", exc)
            return self._vad_energy_fallback(x)

    @staticmethod
    def _vad_energy_fallback(x: np.ndarray) -> float:
        """
        Fallback VAD đơn giản dựa trên năng lượng RMS khi Silero không khả dụng.
        Chỉ dùng cho development/test.

        Nghiệm chuẩn:
          - Nhiễu nền sau AGC (RMS_noise ~ 0.005 × 8 gain_max = 0.04):
            P ≈ 0.04 / 0.12 ≈ 0.33  < θ_start=0.50 → is_speech=False (Drop) ✔
          - Giọng nói giả lập (RMS_speech ~ 0.10):
            P ≈ 0.10 / 0.12 ≈ 0.83  > θ_start=0.50 → is_speech=True  (Active) ✔
          - Xung phím cơ rất ngắn (1 frame):
            P cao trong 1 frame, sau đó hangover tự đóng lại.
        """
        rms = float(np.sqrt(np.mean(x**2)))
        ref_rms = 0.12
        prob = float(np.clip(rms / ref_rms, 0.0, 1.0))
        return prob

    # ─────────────────────────────────────────────────────────────────────────
    # TẦNG 3b: Hangover State Machine (đặc tả Mục 3.3 + 6)
    # ─────────────────────────────────────────────────────────────────────────
    def vad_state_machine(self, speech_prob: float) -> bool:
        """
        Máy trạng thái Hangover theo đặc tả toán học (Mục 3.3).

          G(m) = 1  nếu P(Speech) >= θ_start = 0.50      → mở cổng, reset counter
          G(m) = 1  nếu P(Speech) <  θ_start và counter > 0  → giữ cổng, đếm lùi
          G(m) = 0  nếu P(Speech) <  θ_end = 0.35 và counter = 0 → đóng cổng

        Tại sao cần Hangover:
          Các phụ âm tắc vô thanh cuối từ tiếng Việt (/t/, /p/, /k/)
          có năng lượng cực thấp → Silero VAD hay bỏ sót → nuốt âm.
          Hangover 256 ms giữ cổng đủ lâu để bảo toàn các âm này.

        Returns:
            is_active_speech: bool
        """
        if speech_prob >= VAD_THETA_START:
            # Người bắt đầu/đang nói: mở cổng + reset bộ đếm về MAX
            self.hangover_counter = self.hangover_limit
            self.vad_is_open = True

        elif self.hangover_counter > 0:
            # P(Speech) dưới ngưỡng mở nhưng bộ đếm còn: giữ cổng, đếm lùi
            self.hangover_counter -= 1
            self.vad_is_open = True

        elif self.vad_is_open and speech_prob >= VAD_THETA_END:
            # Trong vùng hysteresis [θ_end=0.35, θ_start=0.50) khi cổng đang mở: giữ cổng mở
            self.vad_is_open = True

        else:
            # P(Speech) < θ_end và hết bộ đếm: đóng cổng hoàn toàn
            self.vad_is_open = False

        return self.vad_is_open

    # Tương thích ngược với tên method cũ
    _hangover_state_machine = vad_state_machine

    # ─────────────────────────────────────────────────────────────────────────
    # Async Event-Bus stream loop
    # ─────────────────────────────────────────────────────────────────────────
    async def run_stream(self, audio_source: Any) -> None:
        """
        Vòng lặp streaming bất đồng bộ chính.

        Đọc từng khung 512 mẫu (32 ms) từ audio_source, xử lý qua pipeline 3
        tầng và phát AudioChunkPayload lên EventBus khi phát hiện giọng nói.

        Args:
            audio_source: Object có method async read(n_bytes) -> bytes
                          (PCM int16, mono, 16 kHz)
        """
        self._is_running = True
        bytes_per_frame = self.frame_size * 2  # int16 = 2 bytes/sample
        pending_tier1: np.ndarray | None = None
        logger.info("[Module1] 🎙️ Stream started.")

        while self._is_running:
            try:
                raw_bytes = await audio_source.read(bytes_per_frame)
                if not raw_bytes or len(raw_bytes) < bytes_per_frame:
                    await asyncio.sleep(0.002)
                    continue

                # int16 → float32 [-1.0, 1.0]
                mic_np = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                cur_tier1 = self.aec_hpf_agc(mic_np, ref=None)

                if self.enable_deepfilter and self._df_model is not None:
                    # Giữ trễ 1 khung (32ms) làm lookahead thực cho DeepFilterNet3 tránh méo biên
                    if pending_tier1 is None:
                        pending_tier1 = cur_tier1
                        continue
                    enhanced = self._tier2_deepfilter(pending_tier1, lookahead_frame=cur_tier1)
                    pending_tier1 = cur_tier1
                else:
                    if pending_tier1 is not None:
                        enh_prev = pending_tier1
                        sp_prev = self.vad_state_machine(self._tier3_vad_inference(enh_prev))
                        await self.bus.publish(
                            EventChannel.AUDIO_CHUNK,
                            AudioChunkPayload(
                                session_id=self.session_id,
                                audio_bytes=(enh_prev * 32767).clip(-32768, 32767).astype(np.int16).tobytes(),
                                is_speech=sp_prev,
                                rms_db=float(20 * np.log10(np.sqrt(np.mean(enh_prev**2)) + 1e-9)),
                            ),
                        )
                        pending_tier1 = None
                    enhanced = cur_tier1

                is_speech = self.vad_state_machine(self._tier3_vad_inference(enhanced))

                payload = AudioChunkPayload(
                    session_id=self.session_id,
                    audio_bytes=(enhanced * 32767).clip(-32768, 32767).astype(np.int16).tobytes(),
                    is_speech=is_speech,
                    rms_db=float(20 * np.log10(np.sqrt(np.mean(enhanced**2)) + 1e-9)),
                )
                await self.bus.publish(EventChannel.AUDIO_CHUNK, payload)

            except asyncio.CancelledError:
                break
            except Exception as exc:  # pylint: disable=broad-except
                logger.error("[Module1] Stream error: %s", exc)

        logger.info("[Module1] Stream stopped.")

    def stop(self) -> None:
        """Dừng vòng lặp streaming."""
        self._is_running = False

    # ─────────────────────────────────────────────────────────────────────────
    # Helper: HPF filter design
    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _design_hpf(cutoff_hz: float, fs: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Thiết kế Butterworth HPF bậc 2 – IIR coefficients (b, a).
        Fallback về hệ số hardcoded nếu scipy không có.
        """
        try:
            from scipy.signal import butter  # type: ignore

            ba: Any = butter(N=2, Wn=cutoff_hz / (fs / 2), btype="high")
            return np.asarray(ba[0], dtype=np.float64), np.asarray(ba[1], dtype=np.float64)
        except ImportError:
            # Butterworth bậc 2, cutoff 80 Hz @ 16 kHz – hardcoded fallback
            # Tính bằng: scipy.signal.butter(2, 80/8000, btype='high')
            b = np.array([0.99446179, -1.98892358, 0.99446179], dtype=np.float64)
            a = np.array([1.0, -1.98876926, 0.98908513], dtype=np.float64)
            return b, a


# Alias tương thích ngược
AudioEnhancer = Module1AudioPreprocessor


# ─────────────────────────────────────────────────────────────────────────────
# Standalone Unit Test (chạy trực tiếp: python -m src.module1_audio.enhancer)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    print("=" * 60)
    print("  UNIT TEST ĐỘC LẬP – MODULE 1: AUDIO PREPROCESSOR")
    print("=" * 60)

    # ── Khởi tạo & tải model ──────────────────────────────────────────────
    preprocessor = Module1AudioPreprocessor(
        sample_rate=SAMPLE_RATE,
        frame_size=FRAME_SIZE,
        hangover_frames=HANGOVER_FRAMES,
        session_id="unit_test",
    )
    preprocessor.load()

    # ── Tạo tín hiệu dummy 5 giây ────────────────────────────────────────
    TOTAL_SECONDS = 5
    total_samples = SAMPLE_RATE * TOTAL_SECONDS
    num_frames = total_samples // FRAME_SIZE

    # Nền: nhiễu Gaussian nhỏ (RMS ≈ 0.005)
    mock_audio = np.random.normal(0, 0.005, total_samples).astype(np.float32)

    # Giây 1.5 → 3.5: Giọng người giả lập (sine 200 Hz, RMS ≈ 0.10)
    s_start = int(SAMPLE_RATE * 1.5)
    s_end = int(SAMPLE_RATE * 3.5)
    t_speech = np.linspace(0, 2.0, s_end - s_start, endpoint=False)
    mock_audio[s_start:s_end] += (
        0.07 * np.sin(2 * np.pi * 200 * t_speech)
        + 0.04 * np.sin(2 * np.pi * 800 * t_speech)
        + 0.02 * np.sin(2 * np.pi * 2400 * t_speech)
    )

    # Giây 4.2: Xung gõ phím cơ (800 samples ≈ 50 ms, biên độ cao nhưng cực ngắn)
    click_start = int(SAMPLE_RATE * 4.2)
    mock_audio[click_start : click_start + 800] += np.random.uniform(-0.4, 0.4, 800).astype(np.float32)

    # ── Vòng lặp kiểm thử ────────────────────────────────────────────────
    frame_ms = FRAME_SIZE / SAMPLE_RATE * 1000
    print(f"\nStream {num_frames} khung × {FRAME_SIZE} samples ({frame_ms:.0f}ms)...\n")

    active_frames = 0
    latencies_ms: list[float] = []
    results: list[tuple[float, bool]] = []  # (timestamp_s, is_speech)

    for f in range(num_frames):
        f_start = f * FRAME_SIZE
        mic_chunk = mock_audio[f_start : f_start + FRAME_SIZE]
        ref_chunk = np.random.normal(0, 0.002, FRAME_SIZE).astype(np.float32)

        t0 = time.perf_counter()
        _, frame_is_speech = preprocessor.process_stream_chunk(mic_chunk, ref_chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        ts = f_start / SAMPLE_RATE
        results.append((ts, frame_is_speech))

        if frame_is_speech:
            active_frames += 1
            print(f"  [{ts:5.2f}s] Frame #{f:03d} → ACTIVE SPEECH = TRUE  ✅  ({elapsed_ms:.2f} ms)")
        else:
            if f % 12 == 0:
                print(f"  [{ts:5.2f}s] Frame #{f:03d} → silent (drop)         ⏸   ({elapsed_ms:.2f} ms)")

    # ── Kiểm tra KPI ─────────────────────────────────────────────────────
    avg_lat = float(np.mean(latencies_ms))
    max_lat = float(np.max(latencies_ms))
    kpi_lat = avg_lat <= 5.0

    # Đếm frame active trong từng giai đoạn
    silence_frames = [r[1] for r in results if r[0] < 1.5]
    speech_frames = [r[1] for r in results if 1.5 <= r[0] < 3.5]
    hangover_frames_v = [r[1] for r in results if 3.5 <= r[0] < 3.75]

    kpi_silence_drop = not any(silence_frames) or (sum(silence_frames) / max(len(silence_frames), 1) < 0.1)
    kpi_speech_open = sum(speech_frames) / max(len(speech_frames), 1) >= 0.8
    kpi_hangover_keep = any(hangover_frames_v) if hangover_frames_v else True

    print("\n" + "=" * 60)
    print("  KẾT QUẢ NGHIỆM THU MODULE 1")
    print("=" * 60)
    print(f"  Tổng khung xử lý          : {num_frames}")
    print(f"  Khung phát hiện giọng nói  : {active_frames} / {num_frames}")
    print(f"  Avg latency / frame        : {avg_lat:.2f} ms  (KPI ≤ 5.0 ms)")
    print(f"  Max latency / frame        : {max_lat:.2f} ms")
    print()
    print(f"  [KPI-1] Avg latency ≤ 5ms  : {'✅ ĐẠT' if kpi_lat else '❌ KHÔNG ĐẠT'}")
    print(f"  [KPI-2] Drop im lặng       : {'✅ ĐẠT' if kpi_silence_drop else '❌ KHÔNG ĐẠT'}")
    print(f"  [KPI-3] Mở cổng giọng nói  : {'✅ ĐẠT' if kpi_speech_open else '❌ KHÔNG ĐẠT'}")
    print(f"  [KPI-4] Hangover 256ms      : {'✅ ĐẠT' if kpi_hangover_keep else '❌ KHÔNG ĐẠT'}")

    all_ok = kpi_lat and kpi_silence_drop and kpi_speech_open and kpi_hangover_keep
    print()
    res_msg = "✅ PASS – SẴN SÀNG TÍCH HỢP" if all_ok else "❌ FAIL – CẦN KIỂM TRA LẠI"
    print(f"  ═══ KẾT QUẢ TỔNG THỂ: {res_msg} ═══")
    print("=" * 60)
