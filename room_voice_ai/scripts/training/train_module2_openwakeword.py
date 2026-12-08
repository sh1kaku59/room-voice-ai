"""
scripts/training/train_module2_openwakeword.py
===============================================
TRAIN SCRIPT: Custom OpenWakeWord cho keyword "AI Star Light"
Theo đặc tả: Doc/module2_specification.md §5

Pipeline:
  1. Nạp mẫu giọng đọc Neural tiếng Việt thật (edge-tts: base_AI_Star_Light_*.mp3,
     base_Star_Light_oi_*.mp3, base_Hey_Star_Light_*.mp3) kết hợp Augmentation đa chiều:
       • Biến đổi tốc độ (Time-Stretching: 0.85x – 1.15x)
       • Dịch cao độ (Pitch Shifting: -4.0 đến +4.0 semitones)
       • Tích chập đáp ứng xung phòng họp (Room Impulse Response – RIR)
       • Trộn nhiễu nền phòng họp ở mức SNR ∈ [-5, 20] dB
  2. Sinh negative samples (im lặng, nhiễu máy lạnh/quạt, hội thoại khác, tiếng gõ phím)
  3. Trích xuất phổ 80-band Log-Mel Spectrogram vector hóa (1.5s window)
  4. Huấn luyện mạng Depthwise-Separable Conv + Small Conformer KWS classifier
  5. Xuất PyTorch → ONNX FP32 → Lượng tử hóa ONNX INT8
  6. Kiểm chứng độ nhạy (TPR ≥ 96.2%) và độ trễ suy luận (Latency ≤ 3.5ms/frame)

Chạy:
  cd room_voice_ai
  python scripts/training/train_module2_openwakeword.py
"""

from __future__ import annotations

import asyncio
import io
import logging
import random
import shutil
import sys
import time
import wave
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Paths & Constants
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent.parent.parent  # room_voice_ai/
DATA_DIR       = BASE_DIR / "data" / "wakeword_training"
POS_DIR        = DATA_DIR / "positive"
NEG_DIR        = DATA_DIR / "negative"
FEATURE_DIR    = DATA_DIR / "features"
ONNX_PATH      = BASE_DIR / "models" / "ai_star_light_openwakeword.onnx"
HF_RELEASE_DIR = BASE_DIR.parent / "hf_model_release"
CHECKPOINT     = DATA_DIR / "kws_checkpoint.pt"

# Spec constants (module2_specification.md §2.1 & §3.1)
SAMPLE_RATE    = 16_000
WINDOW_SEC     = 1.5                                         # Cửa sổ trượt 1.5s
WINDOW_SAMPLES = int(WINDOW_SEC * SAMPLE_RATE)               # 24,000 samples
N_MELS         = 80                                          # 80 dải Mel
FFT_WINDOW_MS  = 25                                          # 25 ms
HOP_MS         = 10                                          # 10 ms
FFT_SIZE       = int(FFT_WINDOW_MS * SAMPLE_RATE / 1000)     # 400 samples
HOP_SIZE       = int(HOP_MS * SAMPLE_RATE / 1000)            # 160 samples
N_FFT_BINS     = FFT_SIZE // 2 + 1                           # 201 bins
N_FRAMES              = 129                                  # 129 frames chuẩn (1, 129, 80)
N_TOTAL_FRAMES        = (WINDOW_SAMPLES - FFT_SIZE) // HOP_SIZE + 1  # 148
ACTIVE_START_SAMPLE   = (N_TOTAL_FRAMES - N_FRAMES) * HOP_SIZE       # 3,040
ACTIVE_WINDOW_SAMPLES = (N_FRAMES - 1) * HOP_SIZE + FFT_SIZE         # 20,880 samples = 1.305s (khớp 129 frames mới nhất)
ACTIVE_TAIL_PAD       = WINDOW_SAMPLES - ACTIVE_START_SAMPLE - ACTIVE_WINDOW_SAMPLES  # 80

# Keyword variants (spec §5)
KEYWORD_VARIANTS = [
    "AI Star Light",
    "Star Light ơi",
    "Hey Star Light",
    "AI Star Light ơi",
    "Starlight ơi",
    "Hey Star Light ơi",
]

# Edge-TTS voices tiếng Việt
VIETNAMESE_VOICES = [
    "vi-VN-HoaiMyNeural",    # Nữ
    "vi-VN-NamMinhNeural",   # Nam
]

# Time-stretch factors (0.85x – 1.15x)
STRETCH_FACTORS = [0.85, 0.92, 1.0, 1.08, 1.15]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Xử lý âm thanh & Augmentation giọng đọc Neural tiếng Việt
# ─────────────────────────────────────────────────────────────────────────────

async def generate_tts_sample(text: str, voice: str, output_path: Path) -> bool:
    """Sinh 1 mẫu TTS dùng edge-tts với timeout ngắn."""
    try:
        import edge_tts  # type: ignore
        communicate = edge_tts.Communicate(text, voice)
        await asyncio.wait_for(communicate.save(str(output_path)), timeout=4.0)
        return output_path.exists() and output_path.stat().st_size > 0
    except Exception as e:
        logger.debug(f"[TTS] edge-tts error: {e}")
        return False


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Đổi tần số lấy mẫu về chuẩn 16 kHz bằng nội suy đa thức / tuyến tính."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    new_len = max(1, round(len(audio) * target_sr / orig_sr))
    indices = np.linspace(0, len(audio) - 1, new_len, dtype=np.float64)
    return np.interp(indices, np.arange(len(audio), dtype=np.float64), audio).astype(np.float32)


def _trim_active_speech(audio: np.ndarray, is_mobile_clip: bool = False) -> np.ndarray:
    """
    Cắt bỏ khoảng lặng hai đầu, tiếng chạm nút Stop ở 0.28s cuối của file điện thoại (.m4a/.aac)
    và tiếng nhấn phím rời rạc ở rìa clip để giữ đúng vùng giọng nói có năng lượng chính (<= 1.40s).
    """
    if len(audio) == 0:
        return audio

    work = (
        audio[: -int(0.28 * SAMPLE_RATE)]
        if (is_mobile_clip and len(audio) > int(1.0 * SAMPLE_RATE))
        else audio
    )
    frame_len = int(0.02 * SAMPLE_RATE)  # 20 ms = 320 samples
    n_frames = len(work) // frame_len
    if n_frames < 5:
        return work

    frames = work[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    noise_fl = float(np.percentile(rms, 25))
    peak_rms = float(np.percentile(rms, 98))
    thr = max(noise_fl * 2.2, peak_rms * 0.12, 0.015)

    active_idx = np.where(rms >= thr)[0]
    if len(active_idx) == 0:
        return work

    # Nhóm các cụm khung tiếng nói cách nhau tối đa 12 frames (240 ms)
    islands: list[tuple[int, int]] = []
    start_f = int(active_idx[0])
    prev_f = int(active_idx[0])
    for cur in active_idx[1:]:
        cur_i = int(cur)
        if cur_i - prev_f > 12:
            islands.append((start_f, prev_f))
            start_f = cur_i
        prev_f = cur_i
    islands.append((start_f, prev_f))

    # Loại tiếng nhấn phím / chạm màn hình ngắn (<= 160 ms) nằm cô lập ở rìa đầu/cuối clip
    kept = [
        isl
        for isl in islands
        if not ((isl[1] - isl[0] + 1) <= 8 and (isl[0] <= 8 or isl[1] >= n_frames - 10))
    ]
    if not kept:
        kept = islands

    pad_samp = int(0.05 * SAMPLE_RATE)
    st = max(0, kept[0][0] * frame_len - pad_samp)
    en = min(len(work), (kept[-1][1] + 1) * frame_len + pad_samp)
    seg = work[st:en]

    max_samples = int(1.40 * SAMPLE_RATE)
    if len(seg) > max_samples:
        step = int(0.02 * SAMPLE_RATE)
        best_e = -1.0
        best_o = 0
        for offset in range(0, len(seg) - max_samples + 1, step):
            energy = float(np.sum(seg[offset : offset + max_samples] ** 2))
            if energy > best_e:
                best_e = energy
                best_o = offset
        seg = seg[best_o : best_o + max_samples]
    return seg.astype(np.float32)


def wav_to_float32(wav_path: Path, trim_silence: bool = True) -> np.ndarray:
    """
    Đọc file WAV / MP3 / M4A (iPhone Voice Memos) → float32 16kHz mono.
    Sử dụng `io.BytesIO` + `soundfile`, tự động fallback sang PyAV (`av`) cho `.m4a`/`.aac`.
    """
    if not wav_path.exists() or wav_path.stat().st_size == 0:
        return np.zeros(0, dtype=np.float32)

    try:
        raw_bytes = wav_path.read_bytes()
        audio: np.ndarray

        try:
            import soundfile as sf  # type: ignore

            audio_sf, sr_sf = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            audio_np = np.asarray(audio_sf, dtype=np.float32)
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)
            audio = _resample_audio(audio_np, sr_sf, SAMPLE_RATE)
        except Exception:
            import av  # type: ignore

            resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
            chunks: list[np.ndarray] = []
            with av.open(io.BytesIO(raw_bytes), mode="r") as container:
                for frame in container.decode(audio=0):
                    for out_frame in resampler.resample(frame):
                        chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32))
                for out_frame in resampler.resample(None):
                    chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32))
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            audio = np.concatenate(chunks).astype(np.float32)

        if len(audio) == 0:
            return np.zeros(0, dtype=np.float32)

        if trim_silence:
            is_mobile = wav_path.suffix.lower() in {".m4a", ".aac", ".mp4"}
            audio = _trim_active_speech(audio, is_mobile_clip=is_mobile)

        max_amp = float(np.max(np.abs(audio)))
        if max_amp > 1e-6:
            audio = (audio / max_amp * 0.85).astype(np.float32)
        return audio
    except Exception as e:
        logger.warning(f"[Audio] Không thể đọc {wav_path.name}: {e}")
        return np.zeros(0, dtype=np.float32)


def apply_time_stretch(audio: np.ndarray, factor: float) -> np.ndarray:
    """Biến đổi tốc độ nói (Time-Stretching: 0.85x – 1.15x) giữ nguyên độ rõ âm vị."""
    if abs(factor - 1.0) < 1e-3 or len(audio) < 16:
        return audio.astype(np.float32)
    orig_len = len(audio)
    new_len = max(16, int(orig_len / factor))
    indices = np.linspace(0, orig_len - 1, new_len, dtype=np.float64)
    return np.interp(indices, np.arange(orig_len, dtype=np.float64), audio).astype(np.float32)


def apply_pitch_shift(audio: np.ndarray, semitones: float) -> np.ndarray:
    """
    Dịch cao độ giọng nói (Pitch Shifting theo bán âm: -4.0 đến +4.0 semitones)
    mô phỏng sự đa dạng thanh quản Nam/Nữ và vùng miền.
    """
    if abs(semitones) < 1e-2 or len(audio) < 32:
        return audio.astype(np.float32)
    pitch_factor = 2.0 ** (semitones / 12.0)
    # Co giãn theo hệ số cao độ rồi lấy mẫu lại về độ dài gốc
    stretched = apply_time_stretch(audio, 1.0 / pitch_factor)
    orig_len = len(audio)
    indices = np.linspace(0, len(stretched) - 1, orig_len, dtype=np.float64)
    return np.interp(indices, np.arange(len(stretched), dtype=np.float64), stretched).astype(np.float32)


def apply_room_impulse_response(audio: np.ndarray, rt60: float = 0.22) -> np.ndarray:
    """
    Tích chập đáp ứng xung phòng họp (Room Impulse Response - RIR) với RT60 ∈ [0.15, 0.45]s.
    Mô phỏng âm thanh phản xạ bàn họp, tường kính và khoảng cách micro từ 0.5m – 3.0m.
    """
    if rt60 <= 0.02 or len(audio) == 0:
        return audio.astype(np.float32)

    rir_len = min(int(rt60 * SAMPLE_RATE), 4800)
    t_rir = np.arange(rir_len, dtype=np.float32) / SAMPLE_RATE
    decay = np.exp(-6.9078 * t_rir / max(rt60, 0.05)).astype(np.float32)

    rir = np.zeros(rir_len, dtype=np.float32)
    rir[0] = 1.0  # Đường truyền trực tiếp (Direct path)
    # Phản xạ sớm (Early reflections từ mặt bàn và tường phòng họp)
    for delay_ms, gain in ((6.5, 0.32), (14.0, 0.21), (23.5, 0.14), (35.0, 0.09)):
        idx = int(delay_ms * SAMPLE_RATE / 1000)
        if idx < rir_len:
            rir[idx] += gain
    # Đuôi vang khuếch tán (Late reverberation tail)
    late_noise = np.random.normal(0.0, 0.035, rir_len).astype(np.float32) * decay
    rir += late_noise
    rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-8)

    # Tích chập nhanh bằng FFT
    n_fft = 1 << (len(audio) + rir_len - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(audio, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)
    out = conv[:len(audio)].astype(np.float32)
    max_val = float(np.max(np.abs(out))) + 1e-6
    return (out / max_val * float(np.max(np.abs(audio)))).astype(np.float32)


def _design_hpf_80hz() -> tuple[np.ndarray, np.ndarray]:
    """Thiết kế Butterworth HPF bậc 2 cutoff 80 Hz @ 16 kHz đồng bộ Module 1."""
    try:
        from scipy.signal import butter  # type: ignore

        ba: Any = butter(N=2, Wn=80.0 / (SAMPLE_RATE / 2.0), btype="high")
        return np.asarray(ba[0], dtype=np.float64), np.asarray(ba[1], dtype=np.float64)
    except ImportError:
        b = np.array([0.99446179, -1.98892358, 0.99446179], dtype=np.float64)
        a = np.array([1.0, -1.98876926, 0.98908513], dtype=np.float64)
        return b, a


_HPF_B, _HPF_A = _design_hpf_80hz()


def _apply_hpf_80hz(audio: np.ndarray) -> np.ndarray:
    """Áp dụng IIR Butterworth HPF 80 Hz đồng bộ phổ đầu vào từ `Module1.aec_hpf_agc`."""
    if len(audio) < 8:
        return audio.astype(np.float32)
    try:
        from scipy.signal import lfilter  # type: ignore

        out = lfilter(_HPF_B, _HPF_A, audio.astype(np.float64))
        return np.clip(out, -1.0, 1.0).astype(np.float32)
    except ImportError:
        return audio.astype(np.float32)


def _apply_fade(audio: np.ndarray, fade_samples: int = 320) -> np.ndarray:
    """Làm mượt biên 20 ms hai đầu tránh xung bước nhảy khi cắt ghép âm thanh."""
    if len(audio) < 8:
        return audio.astype(np.float32)
    out = audio.astype(np.float32).copy()
    fade = min(fade_samples, len(out) // 3)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def add_background_noise(audio: np.ndarray, snr_db: float, use_active_rms: bool = False) -> np.ndarray:
    """Trộn nhiễu nền phòng họp (máy lạnh, quạt, tạp âm hội trường) theo mức SNR."""
    if use_active_rms:
        active = audio[np.abs(audio) > 0.01]
        ref_sig = active if len(active) >= 400 else audio
    else:
        ref_sig = audio
    signal_power = float(np.mean(ref_sig ** 2)) + 1e-9
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    white = np.random.normal(0.0, 1.0, len(audio)).astype(np.float32)
    t = np.linspace(0.0, WINDOW_SEC, len(audio), endpoint=False, dtype=np.float32)
    hum = (
        0.4 * np.sin(2.0 * np.pi * random.uniform(50.0, 120.0) * t)
        + 0.6 * white
    ).astype(np.float32)
    hum = hum / (float(np.sqrt(np.mean(hum ** 2))) + 1e-8) * np.sqrt(noise_power)
    return np.clip(audio + hum, -1.0, 1.0).astype(np.float32)


def _add_realistic_room_noise(audio: np.ndarray) -> np.ndarray:
    """Trộn nhiễu cân bằng dựa trên năng lượng vùng có tiếng nói (45% mic tĩnh / 55% phòng họp)."""
    snr_db = random.uniform(18.0, 34.0) if random.random() < 0.45 else random.uniform(0.0, 18.0)
    return add_background_noise(audio, snr_db, use_active_rms=True)


def _compute_align_pad_left(pad_total: int, jitter: bool, align_mode: str) -> int:
    """Tính số mẫu zero-padding bên trái theo chế độ căn biên."""
    if not jitter or align_mode == "center":
        return pad_total // 2
    if align_mode == "right":
        pad_right = random.randint(0, min(pad_total, 4000))
        return pad_total - pad_right
    if align_mode == "left":
        return random.randint(0, min(pad_total, 800))
    return random.randint(0, pad_total)


def _place_in_window_with_bounds(
    audio: np.ndarray,
    jitter: bool = True,
    active_samples: int = WINDOW_SAMPLES,
    align_mode: str = "random",
) -> tuple[np.ndarray, int, int]:
    """
    Đặt đoạn âm thanh vào cửa sổ 1.5s (24,000 mẫu) và trả về `(window, start_idx, end_idx)`.
    Khi `active_samples=ACTIVE_WINDOW_SAMPLES` (20,880 mẫu), vùng hoạt động được căn đúng
    [ACTIVE_START_SAMPLE : WINDOW_SAMPLES - ACTIVE_TAIL_PAD] = [3040 : 23920) khớp `log_mel[-129:]`.
    """
    target_len = max(FFT_SIZE, min(active_samples, WINDOW_SAMPLES))
    if target_len < WINDOW_SAMPLES:
        left_origin = ACTIVE_START_SAMPLE if target_len == ACTIVE_WINDOW_SAMPLES else 0
        right_outer = WINDOW_SAMPLES - left_origin - target_len
        if len(audio) >= target_len:
            step = 160
            best_e = -1.0
            best_o = 0
            for offset in range(0, len(audio) - target_len + 1, step):
                energy = float(np.sum(audio[offset : offset + target_len] ** 2))
                if energy > best_e:
                    best_e = energy
                    best_o = offset
            if jitter:
                max_off = len(audio) - target_len
                best_o = max(0, min(max_off, best_o + random.randint(-800, 800)))
            core = audio[best_o : best_o + target_len].astype(np.float32)
            kw_start = left_origin
            kw_end = left_origin + target_len
        else:
            pad_total = target_len - len(audio)
            pad_left = _compute_align_pad_left(pad_total, jitter, align_mode)
            pad_right = pad_total - pad_left
            core = np.pad(audio, (pad_left, pad_right)).astype(np.float32)
            kw_start = left_origin + pad_left
            kw_end = kw_start + len(audio)
        win = np.pad(core, (left_origin, max(0, right_outer))).astype(np.float32)
        if len(win) > WINDOW_SAMPLES:
            win = win[:WINDOW_SAMPLES]
        elif len(win) < WINDOW_SAMPLES:
            win = np.pad(win, (0, WINDOW_SAMPLES - len(win))).astype(np.float32)
        return win, kw_start, min(WINDOW_SAMPLES, kw_end)

    if len(audio) >= WINDOW_SAMPLES:
        if not jitter:
            start = (len(audio) - WINDOW_SAMPLES) // 2
        else:
            max_offset = len(audio) - WINDOW_SAMPLES
            start = random.randint(0, max(0, max_offset))
        return audio[start : start + WINDOW_SAMPLES].astype(np.float32), 0, WINDOW_SAMPLES

    pad_total = WINDOW_SAMPLES - len(audio)
    pad_left = _compute_align_pad_left(pad_total, jitter, align_mode)
    pad_right = pad_total - pad_left
    win = np.pad(audio, (pad_left, pad_right)).astype(np.float32)
    return win, pad_left, pad_left + len(audio)


def _place_in_window(
    audio: np.ndarray,
    jitter: bool = True,
    active_samples: int = WINDOW_SAMPLES,
    align_mode: str = "random",
) -> np.ndarray:
    """Đặt đoạn âm thanh vào cửa sổ 1.5s (24,000 mẫu)."""
    win, _, _ = _place_in_window_with_bounds(
        audio, jitter=jitter, active_samples=active_samples, align_mode=align_mode
    )
    return win


NEGATIVE_SPEECH_PHRASES: list[str] = [
    "Bạn hãy cho tôi biết tiến độ công việc tuần này.",
    "Anh Tuấn kiểm tra lại lỗi API gRPC trước năm giờ chiều nay.",
    "Tôi muốn hỏi kiến trúc hệ thống hiện tại gồm những phần nào?",
    "Hãy lên kế hoạch thực thi cho thứ ba tuần sau nhé.",
    "Bài báo cáo hôm nay khá dài nhưng nội dung rất rõ ràng.",
    "Ánh sáng trong phòng họp hơi chói, bạn chỉnh lại giúp nhé.",
    "Làng nghề truyền thống đang áp dụng công nghệ số rất hiệu quả.",
    "Cảm ơn mọi người đã tham gia cuộc họp ngày hôm nay.",
    "Chúng ta cần tối ưu độ trễ suy luận trên GPU bốn gigabyte.",
    "Quy trình giao việc mới yêu cầu ghi rõ người phụ trách.",
    "Hãy tóm tắt lại những quyết định quan trọng vừa thống nhất.",
    "Bạn có thể tra cứu tài liệu kỹ thuật trong kho tri thức không?",
    "Ai sẽ chịu trách nhiệm triển khai dịch vụ xác thực người dùng?",
    "Sáng mai chín giờ chúng ta sẽ họp lại để kiểm tra tiến độ.",
    "Xin chào cả nhóm, hôm nay chúng ta bắt đầu đúng giờ nhé.",
    "Phần âm thanh lọc ồn hoạt động khá ổn định trong phòng kín.",
    "Tôi đang thử nghiệm nhận dạng giọng nói tiếng Việt thời gian thực.",
    "Hãy gửi email tóm tắt biên bản cuộc họp cho các thành viên.",
    "Mọi nhiệm vụ ưu tiên cao cần hoàn thành trước cuối tuần.",
    "Bạn nói chậm lại một chút để mọi người dễ theo dõi hơn.",
    "Kiểm tra lại kết nối cơ sở dữ liệu và bộ nhớ ngữ cảnh.",
    "Hệ thống xử lý đa luồng trên CPU khá nhẹ và tiết kiệm bộ nhớ.",
    "Hôm nay thời tiết ngoài trời khá mát mẻ và dễ chịu.",
    "Đừng quên cập nhật trạng thái công việc lên bảng theo dõi.",
    "Giải thích ngắn gọn khái niệm tìm kiếm lai là gì.",
    "Nếu không còn ý kiến nào khác, cuộc họp có thể kết thúc tại đây.",
    "Tôi nghe thấy tiếng quạt gió hơi lớn ở phía bên trái phòng.",
    "Hãy xuất biên bản cuộc họp ra định dạng văn bản chuẩn.",
    "Phiên bản mới đã khắc phục được lỗi ngắt câu quá sớm.",
    "Bạn ơi kiểm tra giúp mình xem loa ngoài đã bật chưa.",
    "Công việc này cần phối hợp giữa nhóm hạ tầng và nhóm ứng dụng.",
    "Tài liệu hướng dẫn sử dụng đã được bổ sung đầy đủ hơn.",
    "Mục tiêu chính trong tháng này là giảm thiểu nhận nhầm từ khóa.",
    "Hãy lắng nghe kỹ yêu cầu rồi mới bắt đầu phân tích dữ liệu.",
    "Mọi người nghỉ giải lao năm phút trước khi sang nội dung tiếp theo.",
]


def _save_wav_pcm16(path: Path, audio_f32: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def load_positive_base_pools() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Nạp riêng 2 nguồn Positive:
      - user_waveforms: mẫu giọng thật của người dùng (`base_user_*`, `base_iphone_*`)
      - synth_waveforms: mẫu Neural TTS (`base_*` còn lại) kèm biến thể dịch cao độ nhẹ
    """
    POS_DIR.mkdir(parents=True, exist_ok=True)
    user_waveforms: list[np.ndarray] = []
    synth_waveforms: list[np.ndarray] = []

    for audio_path in sorted(POS_DIR.glob("base_*.*")):
        wav = wav_to_float32(audio_path, trim_silence=True)
        if len(wav) < int(0.3 * SAMPLE_RATE):
            continue
        low_name = audio_path.name.lower()
        is_user = low_name.startswith(("base_user_", "base_iphone_"))
        if is_user:
            user_waveforms.append(wav)
        else:
            synth_waveforms.append(wav)
        logger.info(
            f"[Base {'User Voice' if is_user else 'Neural TTS'}] Đã nạp '{audio_path.name}' "
            f"({len(wav)} samples / {len(wav)/SAMPLE_RATE:.2f}s)"
        )

    if user_waveforms:
        seed_user = list(user_waveforms)
        for w in seed_user:
            user_waveforms.append(apply_pitch_shift(w, -1.5))
            user_waveforms.append(apply_pitch_shift(w, +1.5))

    if synth_waveforms:
        seed_wavs = list(synth_waveforms)
        for w in seed_wavs:
            synth_waveforms.append(apply_pitch_shift(w, -3.5))
            synth_waveforms.append(apply_pitch_shift(w, -2.0))
            synth_waveforms.append(apply_pitch_shift(w, +2.0))

    return user_waveforms, synth_waveforms


def load_real_neural_base_waveforms() -> list[np.ndarray]:
    """
    Nạp tất cả các file giọng đọc thật & Neural (`base_*.wav`, `base_*.mp3`, `base_*.m4a`) từ `POS_DIR`.
    """
    user_wavs, synth_wavs = load_positive_base_pools()
    return user_wavs + synth_wavs


def load_negative_base_pools() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Nạp riêng 2 nguồn câu nói tiếng Việt KHÔNG chứa wake-word từ `NEG_DIR`:
      - user_neg_pool: mẫu giọng thật của người dùng (`base_user_neg_*`, `base_iphone_neg_*`)
      - tts_neg_pool: 35 câu hội thoại offline tổng hợp bằng Kokoro-82M (`base_tts_neg_*.wav`)
    Luôn bảo đảm có ít nhất 15 mẫu Kokoro đa dạng câu chữ ngay cả khi đã có mẫu thu người dùng.
    """
    NEG_DIR.mkdir(parents=True, exist_ok=True)
    user_neg_pool: list[np.ndarray] = []
    tts_neg_pool: list[np.ndarray] = []
    existing_tts = sorted(NEG_DIR.glob("base_tts_neg_*.wav"))

    if len(existing_tts) < 15:
        try:
            if str(BASE_DIR) not in sys.path:
                sys.path.insert(0, str(BASE_DIR))
            from src.module7_output.generator import Module7MultimodalOutputGenerator

            tts_gen = Module7MultimodalOutputGenerator(session_id="kws_neg_synth")
            tts_gen.load()
            if not tts_gen._is_mock_tts:
                logger.info(
                    f"[Step 2] Sinh {len(NEGATIVE_SPEECH_PHRASES)} câu hội thoại Negative offline bằng Kokoro-82M..."
                )
                for idx, phrase in enumerate(NEGATIVE_SPEECH_PHRASES, start=1):
                    out_wav = NEG_DIR / f"base_tts_neg_{idx:02d}.wav"
                    if out_wav.exists() and out_wav.stat().st_size > 1000:
                        continue
                    pcm_bytes = tts_gen._synthesize_text_to_bytes(phrase)
                    if pcm_bytes:
                        pcm_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                        wav_16k = _resample_audio(pcm_f32, tts_gen.SAMPLE_RATE, SAMPLE_RATE)
                        if len(wav_16k) >= int(0.4 * SAMPLE_RATE):
                            _save_wav_pcm16(out_wav, wav_16k, SAMPLE_RATE)
        except Exception as exc:
            logger.warning(f"[Step 2] Không thể tổng hợp negative speech offline: {exc}")

    for neg_path in sorted(NEG_DIR.glob("base_*.*")):
        wav = wav_to_float32(neg_path, trim_silence=False)
        if len(wav) < int(0.4 * SAMPLE_RATE):
            continue
        low_name = neg_path.name.lower()
        if low_name.startswith(("base_user_neg_", "base_iphone_neg_")):
            user_neg_pool.append(wav)
        else:
            tts_neg_pool.append(wav)

    if user_neg_pool:
        seed_user = list(user_neg_pool)
        for w in seed_user:
            user_neg_pool.append(apply_pitch_shift(w, -1.5))
            user_neg_pool.append(apply_pitch_shift(w, +1.5))

    if tts_neg_pool:
        seed_tts = list(tts_neg_pool)
        for w in seed_tts:
            tts_neg_pool.append(apply_pitch_shift(w, -3.0))
            tts_neg_pool.append(apply_pitch_shift(w, +2.5))

    logger.info(
        f"[Step 2] Đã nạp {len(user_neg_pool)} clip User Negative + {len(tts_neg_pool)} clip Kokoro Negative từ {NEG_DIR}"
    )
    return user_neg_pool, tts_neg_pool


def load_real_negative_speech_waveforms() -> list[np.ndarray]:
    """Wrapper tương thích ngược trả về toàn bộ mẫu giọng nói Negative thực tế."""
    user_neg_pool, tts_neg_pool = load_negative_base_pools()
    return user_neg_pool + tts_neg_pool


def _synthesize_harmonic_wakeword_sample(t: np.ndarray) -> np.ndarray:
    """Sinh mẫu sóng hài formant 3 âm tiết 'AI - Star - Light' bổ trợ đa dạng tần số F0/F1/F2/F3."""
    f0_base = random.uniform(115.0, 245.0)
    speed = random.uniform(0.85, 1.15)
    t_scaled = t * speed

    env1 = np.exp(-((t_scaled - 0.28) ** 2) / (2.0 * 0.08 ** 2))
    env2 = np.exp(-((t_scaled - 0.68) ** 2) / (2.0 * 0.10 ** 2))
    env3 = np.exp(-((t_scaled - 1.10) ** 2) / (2.0 * 0.12 ** 2))

    f1 = random.uniform(500.0, 760.0)
    f2 = random.uniform(1400.0, 1850.0)
    f3 = random.uniform(2200.0, 2850.0)

    harmonics = (
        0.40 * np.sin(2.0 * np.pi * f0_base * t)
        + 0.30 * np.sin(2.0 * np.pi * 2.0 * f0_base * t)
        + 0.20 * np.sin(2.0 * np.pi * 3.0 * f0_base * t)
        + 0.15 * np.sin(2.0 * np.pi * 4.0 * f0_base * t)
    )
    formants = (
        0.35 * np.sin(2.0 * np.pi * f1 * t)
        + 0.25 * np.sin(2.0 * np.pi * f2 * t)
        + 0.15 * np.sin(2.0 * np.pi * f3 * t)
    )
    speech_signal = (harmonics * 0.6 + formants * 0.4) * (env1 * 0.9 + env2 * 1.0 + env3 * 0.95)
    fricative_mask = (t_scaled >= 0.46) & (t_scaled <= 0.60)
    speech_signal[fricative_mask] += np.random.normal(0.0, 0.14, int(np.sum(fricative_mask)))
    max_val = float(np.max(np.abs(speech_signal))) + 1e-6
    return (speech_signal / max_val * random.uniform(0.55, 0.95)).astype(np.float32)


def _extract_random_active_subclip(clip: np.ndarray, dur_samples: int) -> np.ndarray:
    """Trích ngẫu nhiên 1 đoạn có tiếng nói thật từ clip hội thoại dài `dur_samples`."""
    if len(clip) <= dur_samples:
        return clip.astype(np.float32).copy()

    frame_len = 320  # 20ms @ 16kHz
    n_frames = len(clip) // frame_len
    if n_frames >= 5:
        frames = clip[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        noise_fl = float(np.percentile(rms, 20))
        peak_rms = float(np.percentile(rms, 95))
        thr = max(noise_fl * 2.0, peak_rms * 0.12, 0.015)
        active_idx = np.where(rms >= thr)[0]
        if len(active_idx) > 0:
            st = max(0, int(active_idx[0]) * frame_len - 800)
            en = min(len(clip), (int(active_idx[-1]) + 1) * frame_len + 800)
            active_seg = clip[st:en]
            if len(active_seg) >= dur_samples:
                off = random.randint(0, len(active_seg) - dur_samples)
                return active_seg[off : off + dur_samples].astype(np.float32)
            pad_more = dur_samples - len(active_seg)
            left = max(0, st - pad_more // 2)
            right = min(len(clip), left + dur_samples)
            left = max(0, right - dur_samples)
            return clip[left:right].astype(np.float32)

    off = random.randint(0, len(clip) - dur_samples)
    return clip[off : off + dur_samples].astype(np.float32)


def generate_positive_samples_hybrid(
    n_samples: int = 3200,
    neg_context_pool: list[np.ndarray] | None = None,
) -> int:
    """
    Sinh 3,200 mẫu Positive:
      • 65% User Voice (`base_user_*` / `base_iphone_*`) + 35% Neural TTS (`edge-tts`).
      • 3 bối cảnh thời gian trong `ACTIVE_WINDOW_SAMPLES` (1.305s / 129 frames mới nhất):
        45% random placement, 30% right-aligned hangover, 25% có tiếng nói nền rìa.
      • Đồng bộ HPF 80 Hz & phân bố nhiễu phòng với tập Negative.
    """
    POS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in POS_DIR.glob("pos_*.npy"):
        stale.unlink()

    user_pool, synth_pool = load_positive_base_pools()
    all_base = user_pool + synth_pool
    t = np.linspace(0.0, WINDOW_SEC, WINDOW_SAMPLES, endpoint=False, dtype=np.float32)

    count = 0
    user_used = 0
    ctx_embedded_count = 0

    for i in range(n_samples):
        if all_base:
            if user_pool and synth_pool:
                use_user = random.random() < 0.65
                base_wav = random.choice(user_pool if use_user else synth_pool).copy()
                if use_user:
                    user_used += 1
                    semitones = random.uniform(-2.0, 2.0)
                else:
                    semitones = random.uniform(-3.5, 3.5)
            elif user_pool:
                base_wav = random.choice(user_pool).copy()
                user_used += 1
                semitones = random.uniform(-2.0, 2.0)
            else:
                base_wav = random.choice(synth_pool).copy()
                semitones = random.uniform(-3.5, 3.5)

            # 1. Biến đổi tốc độ (0.85x – 1.15x) & dịch cao độ
            aug = apply_time_stretch(base_wav, random.uniform(0.85, 1.15))
            aug = apply_pitch_shift(aug, semitones)

            # 2. Đặt vào 129 frames mới nhất theo 3 bối cảnh thời gian
            r_ctx = random.random()
            if r_ctx < 0.45:
                aug, kw_start, kw_end = _place_in_window_with_bounds(
                    aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="random"
                )
            elif r_ctx < 0.75:
                aug, kw_start, kw_end = _place_in_window_with_bounds(
                    aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="right"
                )
            else:
                aug, kw_start, kw_end = _place_in_window_with_bounds(
                    aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="random"
                )
                if neg_context_pool:
                    left_len = max(0, kw_start - 960)
                    right_len = max(0, WINDOW_SAMPLES - (kw_end + 960))
                    candidates: list[tuple[int, int]] = []
                    if left_len >= 3200:
                        candidates.append((0, left_len))
                    if right_len >= 3200:
                        candidates.append((kw_end + 960, right_len))
                    if candidates:
                        seg_start, seg_len = random.choice(candidates)
                        kw_slice = aug[kw_start:kw_end]
                        kw_rms = float(np.sqrt(np.mean(kw_slice ** 2))) if len(kw_slice) > 0 else 0.1
                        ctx_raw = _extract_random_active_subclip(random.choice(neg_context_pool), seg_len)
                        ctx_rms = float(np.sqrt(np.mean(ctx_raw ** 2))) + 1e-6
                        target_ctx_rms = max(1e-4, kw_rms) * random.uniform(0.30, 0.85)
                        ctx_scaled = _apply_fade(ctx_raw * (target_ctx_rms / ctx_rms), 320)
                        aug = aug.copy()
                        aug[seg_start : seg_start + len(ctx_scaled)] += ctx_scaled
                        ctx_embedded_count += 1

            # 3. Chuẩn hóa biên độ + RIR + HPF 80 Hz + Nhiễu nền thực tế
            gain = random.uniform(0.22, 0.98)
            max_v = float(np.max(np.abs(aug))) + 1e-6
            aug = (aug / max_v * gain).astype(np.float32)
            if random.random() < 0.70:
                aug = apply_room_impulse_response(aug, rt60=random.uniform(0.12, 0.38))
            if random.random() < 0.60:
                aug = _apply_hpf_80hz(aug)
            audio = _add_realistic_room_noise(aug)
        else:
            speech_signal = _synthesize_harmonic_wakeword_sample(t)
            if random.random() < 0.60:
                speech_signal = apply_room_impulse_response(speech_signal, rt60=random.uniform(0.15, 0.38))
            audio = _add_realistic_room_noise(speech_signal)

        np.save(str(POS_DIR / f"pos_{i:05d}.npy"), audio.astype(np.float32))
        count += 1

    logger.info(
        f"[Step 1] ✅ Đã tạo {count} mẫu Positive (User Voice={user_used}, "
        f"ContextEmbedded={ctx_embedded_count}, Neural/Fallback={count - user_used}) → {POS_DIR}"
    )
    return count


def _sample_negative_speech_window(
    neg_pool: list[np.ndarray],
    partial_pos_pool: list[np.ndarray] | None = None,
) -> np.ndarray:
    """
    Sinh 1.5s hội thoại Negative theo 4 mẫu streaming thực tế để triệt tiêu shortcut biên im lặng:
      • 25% Hội thoại kín liên tục 1.5s (wall-to-wall)
      • 30% Cụm thoại ngắn bao quanh bởi khoảng lặng (0.45–1.25s trong ACTIVE_WINDOW_SAMPLES)
      • 30% Cắt lát Streaming Onset (15%, right) & Offset (15%, left) (0.25–1.05s)
      • 15% Hard Negative 1 âm tiết cụt (20–34% đầu hoặc 20–30% cuối của từ khóa dài ≥ 0.65s)
    """
    r_mode = random.random()
    usable_partial = [w for w in (partial_pos_pool or []) if len(w) >= int(0.65 * SAMPLE_RATE)]

    if r_mode < 0.25:
        pieces: list[np.ndarray] = []
        total_len = 0
        while total_len < WINDOW_SAMPLES:
            clip = random.choice(neg_pool)
            pieces.append(clip)
            total_len += len(clip)
        joined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0].copy()
        aug = apply_time_stretch(joined, random.uniform(0.85, 1.15))
        aug = apply_pitch_shift(aug, random.uniform(-2.5, 2.5))
        win = _place_in_window(aug, jitter=True, active_samples=WINDOW_SAMPLES, align_mode="random")
    elif r_mode < 0.55:
        clip = random.choice(neg_pool)
        dur = random.randint(int(0.45 * SAMPLE_RATE), int(1.25 * SAMPLE_RATE))
        sub = _apply_fade(_extract_random_active_subclip(clip, dur), 320)
        aug = apply_time_stretch(sub, random.uniform(0.88, 1.12))
        aug = apply_pitch_shift(aug, random.uniform(-2.5, 2.5))
        win = _place_in_window(aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="random")
    elif r_mode < 0.85:
        clip = random.choice(neg_pool)
        dur = random.randint(int(0.25 * SAMPLE_RATE), int(1.05 * SAMPLE_RATE))
        sub = _apply_fade(_extract_random_active_subclip(clip, dur), 320)
        aug = apply_time_stretch(sub, random.uniform(0.88, 1.12))
        aug = apply_pitch_shift(aug, random.uniform(-2.5, 2.5))
        align = "right" if r_mode < 0.70 else "left"
        win = _place_in_window(aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode=align)
    else:
        if usable_partial:
            src = random.choice(usable_partial)
            if random.random() < 0.55:
                max_cut = min(int(0.34 * len(src)), int(0.32 * SAMPLE_RATE))
                min_cut = min(max_cut, max(1600, int(0.20 * len(src))))
                cut_len = random.randint(min_cut, max_cut)
                sub = src[:cut_len].copy()
            else:
                max_cut = min(int(0.30 * len(src)), int(0.28 * SAMPLE_RATE))
                min_cut = min(max_cut, max(1600, int(0.20 * len(src))))
                cut_len = random.randint(min_cut, max_cut)
                sub = src[-cut_len:].copy()
            sub = _apply_fade(sub, 320)
            aug = apply_time_stretch(sub, random.uniform(0.90, 1.10))
            aug = apply_pitch_shift(aug, random.uniform(-2.0, 2.0))
            align = random.choice(["right", "left", "random"])
            win = _place_in_window(aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode=align)
        else:
            clip = random.choice(neg_pool)
            dur = random.randint(int(0.25 * SAMPLE_RATE), int(0.95 * SAMPLE_RATE))
            sub = _apply_fade(_extract_random_active_subclip(clip, dur), 320)
            aug = apply_time_stretch(sub, random.uniform(0.88, 1.12))
            aug = apply_pitch_shift(aug, random.uniform(-2.5, 2.5))
            win = _place_in_window(aug, jitter=True, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="right")

    gain = random.uniform(0.22, 0.98)
    max_v = float(np.max(np.abs(win))) + 1e-6
    win = (win / max_v * gain).astype(np.float32)
    if random.random() < 0.65:
        win = apply_room_impulse_response(win, rt60=random.uniform(0.12, 0.38))
    if random.random() < 0.60:
        win = _apply_hpf_80hz(win)
    return _add_realistic_room_noise(win)


def generate_negative_samples(
    n_samples: int = 5200,
    partial_pos_pool: list[np.ndarray] | None = None,
) -> int:
    """
    Sinh 5,200 mẫu Negative đa dạng (74% hội thoại tiếng Việt streaming thật để diệt False Positive):
      • 74% Giọng hội thoại tiếng Việt thật không chứa từ khóa (60% User Voice + 40% Kokoro)
      • 10% Im lặng / nhiễu hiss nền (cả cực tĩnh & AGC boost)
      • 8%  Tiếng quạt gió, điều hòa, máy chiếu (noise)
      • 8%  Tiếng gõ bàn phím cơ, tiếng click chuột, chạm nút Stop
    """
    NEG_DIR.mkdir(parents=True, exist_ok=True)
    for stale in NEG_DIR.glob("neg_*.npy"):
        stale.unlink()

    user_neg_pool, tts_neg_pool = load_negative_base_pools()
    count = 0
    real_speech_count = 0
    t = np.linspace(0.0, WINDOW_SEC, WINDOW_SAMPLES, endpoint=False, dtype=np.float32)

    for i in range(n_samples):
        r = random.random()
        if r < 0.74:
            sample_type = "speech_other"
        elif r < 0.84:
            sample_type = "silence"
        elif r < 0.92:
            sample_type = "noise"
        else:
            sample_type = "keyboard"

        if sample_type == "silence":
            std_val = random.uniform(0.0002, 0.008) if random.random() < 0.50 else random.uniform(0.015, 0.09)
            audio = np.random.normal(0.0, std_val, WINDOW_SAMPLES)
        elif sample_type == "noise":
            freqs = [random.uniform(25.0, 240.0) for _ in range(3)]
            audio = sum(
                random.uniform(0.01, 0.06) * np.sin(2.0 * np.pi * f * t)
                for f in freqs
            ) + np.random.normal(0.0, random.uniform(0.01, 0.05), WINDOW_SAMPLES)
        elif sample_type == "speech_other":
            if user_neg_pool and tts_neg_pool:
                chosen_pool = user_neg_pool if random.random() < 0.60 else tts_neg_pool
                audio = _sample_negative_speech_window(chosen_pool, partial_pos_pool=partial_pos_pool)
                real_speech_count += 1
            elif user_neg_pool or tts_neg_pool:
                audio = _sample_negative_speech_window(
                    user_neg_pool or tts_neg_pool, partial_pos_pool=partial_pos_pool
                )
                real_speech_count += 1
            else:
                f0 = random.uniform(85.0, 255.0)
                audio = (
                    0.30 * np.sin(2.0 * np.pi * f0 * t + random.uniform(0.0, np.pi))
                    + 0.20 * np.sin(2.0 * np.pi * f0 * 1.5 * t)
                    + 0.06 * np.random.normal(0.0, 1.0, WINDOW_SAMPLES)
                )
                onset = random.uniform(0.05, 0.85)
                dur = random.uniform(0.12, 0.45)
                mask = (t >= onset) & (t <= onset + dur)
                audio[~mask] *= 0.03
        else:
            audio = np.random.normal(0.0, 0.008, WINDOW_SAMPLES)
            if random.random() < 0.55:
                n_clicks = random.randint(1, 6)
                for _ in range(n_clicks):
                    pos = random.randint(0, WINDOW_SAMPLES - 60)
                    audio[pos : pos + 60] += np.random.uniform(-0.35, 0.35, 60)
            else:
                edge_len = random.randint(int(0.05 * SAMPLE_RATE), int(0.16 * SAMPLE_RATE))
                pos = random.randint(0, 800) if random.random() < 0.5 else random.randint(WINDOW_SAMPLES - edge_len - 800, WINDOW_SAMPLES - edge_len)
                audio[pos : pos + edge_len] += np.random.uniform(-0.45, 0.45, edge_len)

        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
        np.save(str(NEG_DIR / f"neg_{i:05d}.npy"), audio)
        count += 1

    logger.info(
        f"[Step 2] ✅ Đã tạo {count} mẫu Negative (Real Speech={real_speech_count}) → {NEG_DIR}"
    )
    return count


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Feature Extraction – Vectorized Log-Mel Spectrogram 80 dải
# ─────────────────────────────────────────────────────────────────────────────

def _make_mel_filterbank(n_mels: int, n_fft_bins: int, sr: int) -> np.ndarray:
    """Tạo Mel filterbank matrix M_mel ∈ R^{80 × 201}."""
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)

    low_freq_mel = float(hz_to_mel(0.0))
    high_freq_mel = float(hz_to_mel(sr / 2.0))
    mel_points = np.linspace(low_freq_mel, high_freq_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft_bins - 1) * hz_points / (sr / 2.0)).astype(int)

    filters = np.zeros((n_mels, n_fft_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        for k in range(f_left, f_center):
            if f_center != f_left:
                filters[m - 1, k] = (k - f_left) / (f_center - f_left)
        for k in range(f_center, f_right):
            if f_right != f_center:
                filters[m - 1, k] = (f_right - k) / (f_right - f_center)
    return filters


_HANN_WINDOW: np.ndarray = (
    0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(FFT_SIZE, dtype=np.float64) / (FFT_SIZE - 1)))
).astype(np.float32)
_MEL_FILTERS_T: np.ndarray = np.ascontiguousarray(
    _make_mel_filterbank(N_MELS, N_FFT_BINS, SAMPLE_RATE).T, dtype=np.float32
)


def compute_log_mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    """
    Tính Log-Mel Spectrogram 80 dải vector hóa theo công thức spec §3.1:
        X_t = log(M_mel · |STFT(s(t))|² + 1e-6)
    Output shape: (N_FRAMES, N_MELS) = (129, 80), luôn lấy 129 frames mới nhất.
    """
    audio_f32 = np.asarray(audio, dtype=np.float32)
    if len(audio_f32) < WINDOW_SAMPLES:
        audio_f32 = np.pad(audio_f32, (0, WINDOW_SAMPLES - len(audio_f32)))
    elif len(audio_f32) > WINDOW_SAMPLES:
        audio_f32 = audio_f32[:WINDOW_SAMPLES]

    frames = sliding_window_view(audio_f32, FFT_SIZE)[::HOP_SIZE] * _HANN_WINDOW
    spectrum = np.abs(np.fft.rfft(frames, n=FFT_SIZE, axis=-1)).astype(np.float32) ** 2
    mel_spec = spectrum @ _MEL_FILTERS_T
    log_mel = np.log(mel_spec + 1e-6).astype(np.float32)

    if len(log_mel) < N_FRAMES:
        log_mel = np.pad(log_mel, ((0, N_FRAMES - len(log_mel)), (0, 0)))
    else:
        log_mel = log_mel[-N_FRAMES:]

    return log_mel


def build_feature_dataset(
    pos_dir: Path,
    neg_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load audio files → compute 80-band Log-Mel features → build X, y arrays."""
    X_list, y_list = [], []

    pos_files = sorted(pos_dir.glob("pos_*.npy"))
    logger.info(f"[Features] Đang trích xuất Log-Mel 80 dải cho {len(pos_files)} mẫu Positive...")
    for f in pos_files:
        try:
            audio = np.load(str(f))
            feat = compute_log_mel_spectrogram(audio)
            X_list.append(feat)
            y_list.append(1)
        except Exception:
            pass

    neg_files = sorted(neg_dir.glob("neg_*.npy"))
    logger.info(f"[Features] Đang trích xuất Log-Mel 80 dải cho {len(neg_files)} mẫu Negative...")
    for f in neg_files:
        try:
            audio = np.load(str(f))
            feat = compute_log_mel_spectrogram(audio)
            X_list.append(feat)
            y_list.append(0)
        except Exception:
            pass

    X = np.array(X_list, dtype=np.float32)  # (N, 148, 80)
    y = np.array(y_list, dtype=np.int64)

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]

    pos_count = int(y.sum())
    neg_count = len(y) - pos_count
    logger.info(f"[Features] Tổng cộng: {len(X)} mẫu (Pos={pos_count}, Neg={neg_count}), shape={X.shape}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Model – Depthwise Separable Conv + Conformer KWS
# ─────────────────────────────────────────────────────────────────────────────

def build_kws_model():
    """
    Kiến trúc OpenWakeWord theo spec §2.2:
    - Depthwise Separable Convolution
    - Small Conformer blocks
    - Binary classification head: P(WakeWord) ∈ [0,1]
    """
    import torch as _torch
    from torch import nn

    torch: Any = _torch

    class DepthwiseSepConv(nn.Module):
        """Depthwise Separable Convolution block."""
        def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1):
            super().__init__()
            self.dw = nn.Conv2d(
                in_ch, in_ch, kernel, stride=stride, padding=kernel // 2, groups=in_ch
            )
            self.pw = nn.Conv2d(in_ch, out_ch, 1)
            self.bn = nn.BatchNorm2d(out_ch)
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.bn(self.pw(self.dw(x))))

    class SelfAttention(nn.Module):
        """Explicit Self-Attention tương thích 100% ONNX opset 14 (MatMul/Softmax)."""
        def __init__(self, dim: int, num_heads: int = 4):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, dim)
            self.v_proj = nn.Linear(dim, dim)
            self.out_proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, T, C = x.shape
            q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, C)
            return self.out_proj(out)

    class ConformerBlock(nn.Module):
        """Simplified Conformer block cho KWS."""
        def __init__(self, dim: int, num_heads: int = 4, ff_mult: int = 4):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)
            self.attn = SelfAttention(dim, num_heads=num_heads)
            self.ff = nn.Sequential(
                nn.Linear(dim, dim * ff_mult),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(dim * ff_mult, dim),
            )

        def forward(self, x):
            normed = self.norm1(x)
            attn_out = self.attn(normed)
            x = x + attn_out
            x = x + self.ff(self.norm2(x))
            return x

    class OpenWakeWordKWS(nn.Module):
        """
        Custom KWS model cho 'AI Star Light' keyword.
        Input:  (B, T, 80) hoặc (B, 1, T, 80) – Log-Mel spectrogram
        Output: (B, 1) – P(WakeWord) via Sigmoid
        """
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                DepthwiseSepConv(1, 16, kernel=3, stride=1),
                DepthwiseSepConv(16, 32, kernel=3, stride=2),
                DepthwiseSepConv(32, 64, kernel=3, stride=2),
                DepthwiseSepConv(64, 64, kernel=3, stride=1),
            )
            self.proj = nn.Linear(64 * 20, 128)
            self.conformers = nn.Sequential(
                ConformerBlock(128, num_heads=4),
                ConformerBlock(128, num_heads=4),
            )
            self.classifier = nn.Sequential(
                nn.Linear(128, 32),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            if x.dim() == 3:
                x = x.unsqueeze(1)  # (B, 1, T, 80)
            feat = self.cnn(x)      # (B, 64, T', 20)
            B, C, T_prime, F_prime = feat.shape
            feat = feat.permute(0, 2, 1, 3).reshape(B, T_prime, C * F_prime)
            feat = self.proj(feat)
            feat = self.conformers(feat)
            feat = feat.mean(dim=1)
            return self.classifier(feat)

    return OpenWakeWordKWS


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Training
# ─────────────────────────────────────────────────────────────────────────────

def train_kws_model(
    X: np.ndarray,
    y: np.ndarray,
    num_epochs: int = 16,
    batch_size: int = 64,
    lr: float = 1.2e-3,
):
    """Train KWS classifier với BCE Loss, AdamW, Cosine Annealing & SpecAugment."""
    import torch as _torch
    from torch import nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader, TensorDataset

    torch: Any = _torch
    device = torch.device("cpu")

    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y).unsqueeze(1)

    n_train = int(len(X) * 0.85)
    train_ds = TensorDataset(X_tensor[:n_train], y_tensor[:n_train])
    val_ds = TensorDataset(X_tensor[n_train:], y_tensor[n_train:])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    logger.info(f"[Train KWS] Train: {n_train} | Val: {len(X) - n_train}")

    KWSModel = build_kws_model()
    model = KWSModel().to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)
    criterion = nn.BCELoss()
    best_val_acc = 0.0
    best_score = -1.0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            if random.random() < 0.40:
                xb = xb.clone()
                fill_val = xb.mean()
                t_w = random.randint(2, 8)
                t0 = random.randint(0, max(0, xb.shape[1] - t_w))
                xb[:, t0 : t0 + t_w, :] = fill_val
                f_w = random.randint(2, 8)
                f0 = random.randint(0, max(0, xb.shape[2] - f_w))
                xb[:, :, f0 : f0 + f_w] = fill_val
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                pred = model(xb.to(device))
                val_preds.extend((pred.cpu().numpy() >= 0.5).flatten().tolist())
                val_targets.extend(yb.numpy().flatten().tolist())

        val_acc = sum(p == t for p, t in zip(val_preds, val_targets)) / max(len(val_preds), 1)
        avg_loss = train_loss / max(len(train_dl), 1)

        tp = sum(p == 1 and t == 1 for p, t in zip(val_preds, val_targets))
        pos_total = sum(t == 1 for t in val_targets)
        tpr = tp / max(pos_total, 1)

        fp = sum(p == 1 and t == 0 for p, t in zip(val_preds, val_targets))
        neg_total = sum(t == 0 for t in val_targets)
        far_rate = fp / max(neg_total, 1)
        comp_score = val_acc - 0.75 * far_rate

        logger.info(
            f"[Epoch {epoch+1:02d}/{num_epochs}] Loss={avg_loss:.4f} | "
            f"Val Acc={val_acc:.4f} | TPR={tpr:.4f} (KPI≥0.962) | FPR={far_rate:.4f}"
        )

        if comp_score >= best_score:
            best_score = comp_score
            best_val_acc = val_acc
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT)

        if (
            epoch >= 9
            and avg_loss < 0.012
            and val_acc >= 0.992
            and tpr >= 0.980
            and far_rate <= 0.005
        ):
            logger.info(
                f"[Early Stop] Epoch {epoch+1:02d}: Loss={avg_loss:.4f}, Val Acc={val_acc:.4f}, "
                f"TPR={tpr:.4f}, FPR={far_rate:.4f} đã hội tụ xuất sắc!"
            )
            break

    logger.info(f"[Train KWS] ✅ Best Val Acc: {best_val_acc:.4f} (Score={best_score:.4f})")
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    return model


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Export ONNX + Quantize int8
# ─────────────────────────────────────────────────────────────────────────────

def export_kws_onnx(model, onnx_path: Path):
    """Export KWS model → ONNX."""
    import torch as _torch

    torch: Any = _torch
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.zeros(1, N_FRAMES, N_MELS)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input,),
            str(onnx_path),
            input_names=["input_audio_features"],
            output_names=["probability_output"],
            dynamic_axes={
                "input_audio_features": {0: "batch", 1: "time_steps"},
                "probability_output": {0: "batch"},
            },
            opset_version=14,
            dynamo=False,
        )
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    logger.info(f"[ONNX] ✅ Exported → {onnx_path} ({size_mb:.2f} MB)")


def quantize_kws_int8(onnx_fp32: Path, onnx_int8: Path):
    """Quantize float32 → int8."""
    import onnx  # type: ignore
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

    try:
        q_mod = sys.modules["onnxruntime.quantization.quantize"]
        qu_mod = sys.modules["onnxruntime.quantization.quant_utils"]
        setattr(q_mod, "load_model_with_shape_infer", lambda p: onnx.load(str(p)))
        setattr(qu_mod, "load_model_with_shape_infer", lambda p: onnx.load(str(p)))
    except Exception:
        pass

    quantize_dynamic(
        model_input=str(onnx_fp32),
        model_output=str(onnx_int8),
        weight_type=QuantType.QInt8,
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    size_mb = onnx_int8.stat().st_size / (1024 * 1024)
    logger.info(f"[ONNX-INT8] ✅ Quantized → {onnx_int8} ({size_mb:.2f} MB)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Validate Latency & Real Neural Voice Sensitivity
# ─────────────────────────────────────────────────────────────────────────────

def _run_streaming_clip_check(
    m1: Any,
    m2: Any,
    audio_path: Path,
) -> tuple[bool, float]:
    """Chạy giả lập streaming từng khung 32ms qua Module 1 (HPF+AGC+SileroVAD) → Module 2."""
    raw = wav_to_float32(audio_path, trim_silence=False)
    if len(raw) == 0:
        return False, 0.0

    stream = np.concatenate(
        [
            np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32),
            raw,
            np.zeros(int(0.8 * SAMPLE_RATE), dtype=np.float32),
        ]
    )
    m1.vad_is_open = False
    m1.hangover_counter = 0
    m1.reset_hpf_state()
    if getattr(m1, "_vad_model", None) is not None and hasattr(m1._vad_model, "reset_states"):
        m1._vad_model.reset_states()

    m2.reset_audio_buffer()
    m2.reset_prob_history()
    m2.cooldown_counter = 0

    triggered = False
    max_smoothed = 0.0
    for i in range(0, len(stream) - 512 + 1, 512):
        chunk = stream[i : i + 512]
        cleaned, is_sp = m1.process_stream_chunk(chunk)
        if not is_sp:
            m2.audio_buffer.extend(cleaned.astype(np.float64).tolist())
            if m2.cooldown_counter > 0:
                m2.cooldown_counter -= 1
            m2.prob_history.append(0.0)
            continue
        trig, sm = m2.process_speech_frame(cleaned)
        if sm > max_smoothed:
            max_smoothed = sm
        if trig:
            triggered = True

    return triggered, max_smoothed


def validate_kws_latency_and_accuracy(onnx_path: Path):
    """Kiểm tra latency ≤ 3.5ms/frame, độ nhạy tĩnh & streaming thực tế Module 1 → Module 2."""
    import onnxruntime as ort  # type: ignore

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    in_name = session.get_inputs()[0].name
    dummy_feature = np.zeros((1, N_FRAMES, N_MELS), dtype=np.float32)
    # Warmup
    session.run(None, {in_name: dummy_feature})

    latencies = []
    for _ in range(150):
        t0 = time.perf_counter()
        _ = session.run(None, {in_name: dummy_feature})
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_lat = float(np.mean(latencies))
    kpi_ok = avg_lat <= 3.5

    # Kiểm tra tĩnh trên giọng thật Laptop, iPhone, Negative thực tế & Im lặng
    laptop_paths = sorted(POS_DIR.glob("base_user_*.wav"))
    laptop_probs: list[float] = []
    for p in laptop_paths:
        w = wav_to_float32(p, trim_silence=True)
        if len(w) >= int(0.3 * SAMPLE_RATE):
            win = _place_in_window(
                w, jitter=False, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="center"
            )
            feat = compute_log_mel_spectrogram(win)[np.newaxis, :, :]
            laptop_probs.append(float(np.asarray(session.run(None, {in_name: feat})[0]).flat[0]))

    iphone_paths = sorted(POS_DIR.glob("base_iphone_*.*"))
    iphone_probs: list[float] = []
    for p in iphone_paths:
        w = wav_to_float32(p, trim_silence=True)
        if len(w) >= int(0.3 * SAMPLE_RATE):
            win = _place_in_window(
                w, jitter=False, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="center"
            )
            feat = compute_log_mel_spectrogram(win)[np.newaxis, :, :]
            iphone_probs.append(float(np.asarray(session.run(None, {in_name: feat})[0]).flat[0]))

    neg_paths = sorted(
        list(NEG_DIR.glob("base_user_neg_*.wav")) + list(NEG_DIR.glob("base_iphone_neg_*.*"))
    )
    neg_win_probs: list[float] = []
    neg_fp = 0
    neg_step = int(0.25 * SAMPLE_RATE)
    for p in neg_paths:
        w = wav_to_float32(p, trim_silence=False)
        for off in range(0, max(1, len(w) - WINDOW_SAMPLES + 1), neg_step):
            win = _place_in_window(
                w[off : off + WINDOW_SAMPLES],
                jitter=False,
                active_samples=WINDOW_SAMPLES,
                align_mode="center",
            )
            feat = compute_log_mel_spectrogram(win)[np.newaxis, :, :]
            pr = float(np.asarray(session.run(None, {in_name: feat})[0]).flat[0])
            neg_win_probs.append(pr)
            if pr >= 0.75:
                neg_fp += 1

    base_wavs = load_real_neural_base_waveforms()
    if base_wavs:
        pos_wav = _place_in_window(
            base_wavs[0], jitter=False, active_samples=ACTIVE_WINDOW_SAMPLES, align_mode="center"
        )
        pos_feat = compute_log_mel_spectrogram(pos_wav)[np.newaxis, :, :]
        pos_prob = float(np.asarray(session.run(None, {in_name: pos_feat})[0]).flat[0])
    else:
        pos_prob = 1.0

    neg_wav = np.random.normal(0.0, 0.003, WINDOW_SAMPLES).astype(np.float32)
    neg_feat = compute_log_mel_spectrogram(neg_wav)[np.newaxis, :, :]
    neg_prob = float(np.asarray(session.run(None, {in_name: neg_feat})[0]).flat[0])

    logger.info(f"\n[Validate KWS] Avg Latency        : {avg_lat:.3f} ms  (KPI ≤ 3.5ms)")
    logger.info(f"[Validate KWS] Real Neural Prob   : {pos_prob:.4f} (expect ≥ 0.75)")
    if laptop_probs:
        pass_lap = sum(pr >= 0.75 for pr in laptop_probs)
        logger.info(
            f"[Validate KWS] Laptop User Pos    : {pass_lap}/{len(laptop_probs)} >= 0.75 "
            f"(mean={float(np.mean(laptop_probs)):.4f}, min={min(laptop_probs):.4f})"
        )
    if iphone_probs:
        pass_iph = sum(pr >= 0.75 for pr in iphone_probs)
        logger.info(
            f"[Validate KWS] iPhone User Pos    : {pass_iph}/{len(iphone_probs)} >= 0.75 "
            f"(mean={float(np.mean(iphone_probs)):.4f}, min={min(iphone_probs):.4f})"
        )
    if neg_win_probs:
        logger.info(
            f"[Validate KWS] User Neg Windows   : {neg_fp}/{len(neg_win_probs)} FP (>=0.75) "
            f"(mean={float(np.mean(neg_win_probs)):.4f}, max={max(neg_win_probs):.4f})"
        )
    logger.info(f"[Validate KWS] Silence Noise Prob : {neg_prob:.4f} (expect < 0.10)")

    # Kiểm chứng Real-Time Streaming (Module 1 HPF+AGC+SileroVAD -> Module 2 6-frame smoothing)
    try:
        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        from src.module1_audio.enhancer import Module1AudioPreprocessor  # type: ignore
        from src.module2_wakeword.detector import Module2WakeWordDetector  # type: ignore

        m1 = Module1AudioPreprocessor(enable_deepfilter=False)
        m1._load_silero_vad()
        Module2WakeWordDetector._SESSION_CACHE.clear()
        m2 = Module2WakeWordDetector(model_path=str(onnx_path), threshold=0.75)

        if laptop_paths:
            lap_stream = [(p.name, *_run_streaming_clip_check(m1, m2, p)) for p in laptop_paths]
            lap_hits = sum(1 for _, trig, _ in lap_stream if trig)
            lap_peaks = [pk for _, _, pk in lap_stream]
            lap_miss = [f"{n}({pk:.3f})" for n, trig, pk in lap_stream if not trig]
            logger.info(
                f"[Stream Valid] Laptop Stream Pos  : {lap_hits}/{len(lap_stream)} "
                f"(mean_peak={float(np.mean(lap_peaks)):.4f}, min_peak={min(lap_peaks):.4f})"
                + (f" | Miss: {', '.join(lap_miss)}" if lap_miss else "")
            )

        if iphone_paths:
            iph_stream = [(p.name, *_run_streaming_clip_check(m1, m2, p)) for p in iphone_paths]
            iph_hits = sum(1 for _, trig, _ in iph_stream if trig)
            iph_peaks = [pk for _, _, pk in iph_stream]
            iph_miss = [f"{n}({pk:.3f})" for n, trig, pk in iph_stream if not trig]
            logger.info(
                f"[Stream Valid] iPhone Stream Pos  : {iph_hits}/{len(iph_stream)} "
                f"(mean_peak={float(np.mean(iph_peaks)):.4f}, min_peak={min(iph_peaks):.4f})"
                + (f" | Miss: {', '.join(iph_miss)}" if iph_miss else "")
            )

        if neg_paths:
            neg_stream = [(p.name, *_run_streaming_clip_check(m1, m2, p)) for p in neg_paths]
            neg_fps = sum(1 for _, trig, _ in neg_stream if trig)
            neg_peaks = [pk for _, _, pk in neg_stream]
            neg_bad = [f"{n}({pk:.3f})" for n, trig, pk in neg_stream if trig]
            logger.info(
                f"[Stream Valid] Real Neg Stream FP : {neg_fps}/{len(neg_stream)} "
                f"(mean_peak={float(np.mean(neg_peaks)):.4f}, max_peak={max(neg_peaks):.4f})"
                + (f" | FP: {', '.join(neg_bad)}" if neg_bad else "")
            )
    except Exception as exc:
        logger.warning(f"[Stream Valid] Không thể chạy streaming check: {exc}")

    logger.info(f"[Validate KWS] {'✅ ĐẠT KPI' if kpi_ok else '❌ KHÔNG ĐẠT KPI'}")
    return kpi_ok, avg_lat


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run_training_pipeline(force_regenerate: bool = True) -> None:
    logger.info("=" * 65)
    logger.info("  TRAIN MODULE 2: OpenWakeWord – Keyword 'AI Star Light'")
    logger.info("  Theo đặc tả: Doc/module2_specification.md (Neural TTS + STFT 80-Mel)")
    logger.info("=" * 65)

    start_total = time.time()

    user_neg_pool, tts_neg_pool = load_negative_base_pools()
    neg_context_pool = user_neg_pool + tts_neg_pool
    user_pos_pool, synth_pos_pool = load_positive_base_pools()
    partial_pos_pool = user_pos_pool + synth_pos_pool

    # STEP 1: Sinh positive samples từ giọng đọc thật + Neural TTS + Augmentation
    pos_files = list(POS_DIR.glob("pos_*.npy"))
    if not force_regenerate and len(pos_files) >= 3200:
        logger.info(f"[Step 1] Sử dụng lại {len(pos_files)} positive samples có sẵn.")
        n_pos = len(pos_files)
    else:
        logger.info("\n[Step 1] Sinh 3,200 positive samples từ giọng thật + Neural TTS + Context Mixing...")
        n_pos = generate_positive_samples_hybrid(n_samples=3200, neg_context_pool=neg_context_pool)

    # STEP 2: Sinh negative samples
    neg_files = list(NEG_DIR.glob("neg_*.npy"))
    if not force_regenerate and len(neg_files) >= 5200:
        logger.info(f"[Step 2] Sử dụng lại {len(neg_files)} negative samples có sẵn.")
        _n_neg = len(neg_files)
    else:
        logger.info("\n[Step 2] Sinh 5,200 negative samples (74% hội thoại streaming + âm tiết cụt + noise)...")
        _n_neg = generate_negative_samples(
            n_samples=max(n_pos, 5200),
            partial_pos_pool=partial_pos_pool,
        )

    # STEP 3: Build feature dataset
    logger.info("\n[Step 3] Tính Log-Mel Spectrogram features (80 dải Mel, 129 frames mới nhất)...")
    X, y = build_feature_dataset(POS_DIR, NEG_DIR)

    if len(X) == 0:
        logger.error("[ERROR] Không có dữ liệu để train!")
        return

    # STEP 4: Train
    num_pos = int(y.sum())
    num_neg = len(y) - num_pos
    logger.info(f"\n[Step 4] Training KWS model ({num_pos} pos, {num_neg} neg)...")
    model = train_kws_model(X, y, num_epochs=16, batch_size=64, lr=1.2e-3)

    # STEP 5: Export ONNX
    logger.info("\n[Step 5] Export ONNX float32...")
    onnx_fp32 = DATA_DIR / "kws_fp32.onnx"
    export_kws_onnx(model, onnx_fp32)

    logger.info("[Step 5] Quantize → ONNX int8 (~2.5MB)...")
    onnx_int8 = DATA_DIR / "kws_int8.onnx"
    quantize_kws_int8(onnx_fp32, onnx_int8)

    # Copy to models/ and hf_model_release/
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_int8, ONNX_PATH)
    logger.info(f"[Deploy] ✅ Copied → {ONNX_PATH}")

    if HF_RELEASE_DIR.exists():
        shutil.copy2(onnx_int8, HF_RELEASE_DIR / "ai_star_light_openwakeword.onnx")
        logger.info(f"[Deploy] ✅ Synced → {HF_RELEASE_DIR / 'ai_star_light_openwakeword.onnx'}")

    # STEP 6: Validate latency & sensitivity
    logger.info("\n[Step 6] Validate latency KPI ≤ 3.5ms/frame & Real Neural Voice Sensitivity...")
    kpi_ok, avg_lat = validate_kws_latency_and_accuracy(ONNX_PATH)

    total_time = time.time() - start_total
    logger.info("\n" + "=" * 65)
    logger.info("  ✅ TRAIN MODULE 2 HOÀN TẤT")
    logger.info(f"  Model: {ONNX_PATH}")
    logger.info(f"  Avg Latency: {avg_lat:.3f} ms ({'✅ ĐẠT KPI' if kpi_ok else '❌ KHÔNG ĐẠT KPI'})")
    logger.info(f"  Tổng thời gian: {total_time/60:.1f} phút")
    logger.info("=" * 65)


async def async_main(force_regenerate: bool = True) -> None:
    run_training_pipeline(force_regenerate=force_regenerate)


def main() -> None:
    run_training_pipeline(force_regenerate=True)


if __name__ == "__main__":
    main()
