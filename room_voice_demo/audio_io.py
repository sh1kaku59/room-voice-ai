"""
room_voice_demo/audio_io.py
===========================
Giao tiếp Micro (16kHz / 512 mẫu) và Loa (24kHz PCM) cục bộ trên Windows qua `sounddevice`.
Cung cấp:
  - list_audio_devices(): Liệt kê Micro và Loa khả dụng.
  - LocalMicAudioSource: Khớp giao diện `async read(n_bytes) -> bytes` cho Module 1.
  - LocalSpeakerPlayer: Phát PCM 24kHz từng mệnh đề không nghẽn event loop + Stop khẩn cấp.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import queue
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger("room_voice_demo.audio_io")

MIC_SAMPLE_RATE = 16_000
MIC_FRAME_SAMPLES = 512
SPEAKER_SAMPLE_RATE = 24_000


def list_audio_devices() -> dict[str, Any]:
    """
    Liệt kê thiết bị Micro và Loa vật lý khả dụng qua `sounddevice`.
    Khử trùng lặp đa Driver Host API (MME / DirectSound / WASAPI) và ẩn mapper ảo
    để khớp gọn với danh sách Windows Sound Settings, ưu tiên MME (tương thích 16k/24k tốt nhất).
    """
    try:
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in, default_out = sd.default.device
    except Exception as exc:
        logger.warning("Không thể truy vấn thiết bị sounddevice: %s", exc)
        return {"inputs": [], "outputs": [], "default_input": None, "default_output": None}

    api_priority = {
        "MME": 0,
        "Windows DirectSound": 1,
        "Windows WASAPI": 2,
        "Windows WDM-KS": 3,
    }
    virtual_mappers = (
        "microsoft sound mapper",
        "primary sound capture driver",
        "primary sound driver",
    )

    def _is_virtual(name: str) -> bool:
        low = name.strip().lower()
        return any(low.startswith(v) for v in virtual_mappers)

    def _device_key(name: str) -> str:
        # MME cắt tên ở 31 ký tự, dùng prefix 22 ký tự thường để gom cùng 1 thiết bị vật lý
        clean = " ".join(name.strip().lower().split())
        return clean[:22]

    # Vòng 1: Thu thập tên đầy đủ nhất (không bị cắt 31 ký tự bởi MME) cho từng thiết bị vật lý
    full_names: dict[tuple[str, str], str] = {}
    for dev in devices:
        raw_name = str(dev.get("name", "")).strip()
        if not raw_name or _is_virtual(raw_name):
            continue
        for kind, ch_key in (("in", "max_input_channels"), ("out", "max_output_channels")):
            if int(dev.get(ch_key, 0)) > 0:
                key = (kind, _device_key(raw_name))
                prev = full_names.get(key, "")
                if len(raw_name) > len(prev):
                    full_names[key] = raw_name

    # Vòng 2: Chọn 1 đại diện Host API tốt nhất cho mỗi thiết bị vật lý
    best_inputs: dict[str, tuple[int, dict[str, Any]]] = {}
    best_outputs: dict[str, tuple[int, dict[str, Any]]] = {}

    def _collect(
        bucket: dict[str, tuple[int, dict[str, Any]]],
        kind: str,
        idx: int,
        dev: dict[str, Any],
        api_name: str,
        default_idx: Any,
        ch_count: int,
    ) -> None:
        raw_name = str(dev.get("name", "")).strip()
        if not raw_name or _is_virtual(raw_name):
            return
        dkey = _device_key(raw_name)
        is_def = idx == default_idx
        rank = api_priority.get(api_name, 5)
        pretty = full_names.get((kind, dkey), raw_name)
        label = f"{pretty} [Mặc định]" if is_def else pretty
        entry = {
            "id": idx,
            "name": label,
            "raw_name": pretty,
            "hostapi": api_name,
            "default_samplerate": int(dev.get("default_samplerate", 16000)),
            "channels": ch_count,
            "is_default": is_def,
        }
        existing = bucket.get(dkey)
        # Giữ thiết bị có priority API cao hơn; giữ trạng thái default nếu bản trùng là default
        if existing is None or rank < existing[0]:
            was_default = existing[1]["is_default"] if existing else False
            if was_default and not is_def:
                entry["is_default"] = True
                entry["name"] = f"{pretty} [Mặc định]"
            bucket[dkey] = (rank, entry)
        elif is_def and not existing[1]["is_default"]:
            existing[1]["is_default"] = True
            existing[1]["name"] = f"{existing[1]['raw_name']} [Mặc định]"

    for idx, dev in enumerate(devices):
        api_idx = int(dev.get("hostapi", 0))
        api_name = hostapis[api_idx]["name"] if 0 <= api_idx < len(hostapis) else "Default"
        in_ch = int(dev.get("max_input_channels", 0))
        out_ch = int(dev.get("max_output_channels", 0))
        if in_ch > 0:
            _collect(best_inputs, "in", idx, dev, api_name, default_in, in_ch)
        if out_ch > 0:
            _collect(best_outputs, "out", idx, dev, api_name, default_out, out_ch)

    inputs = [item for _, item in best_inputs.values()]
    outputs = [item for _, item in best_outputs.values()]
    inputs.sort(key=lambda d: (not d["is_default"], d["id"]))
    outputs.sort(key=lambda d: (not d["is_default"], d["id"]))

    return {
        "inputs": inputs,
        "outputs": outputs,
        "default_input": int(default_in) if isinstance(default_in, (int, np.integer)) and default_in >= 0 else None,
        "default_output": int(default_out) if isinstance(default_out, (int, np.integer)) and default_out >= 0 else None,
    }


def _linear_resample_int16(audio_i16: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Nội suy tuyến tính int16 mono khi phần cứng mic không hỗ trợ trực tiếp 16kHz."""
    if orig_sr == target_sr or len(audio_i16) == 0:
        return audio_i16
    new_len = max(1, round(len(audio_i16) * target_sr / orig_sr))
    x_old = np.arange(len(audio_i16), dtype=np.float64)
    x_new = np.linspace(0, len(audio_i16) - 1, new_len, dtype=np.float64)
    resampled = np.interp(x_new, x_old, audio_i16.astype(np.float64))
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16)


class LocalMicAudioSource:
    """
    Nguồn âm thanh micro cục bộ khớp hợp đồng `async read(n_bytes) -> bytes` cho Module 1.
    Luôn xuất PCM int16 mono 16kHz (mỗi frame chuẩn 512 samples = 1024 bytes).
    """

    def __init__(
        self,
        device_id: int | None = None,
        sample_rate: int = MIC_SAMPLE_RATE,
        frame_samples: int = MIC_FRAME_SAMPLES,
    ) -> None:
        self.device_id = device_id
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.muted = False
        self._running = False
        self._stream: Any = None
        self._capture_sr = sample_rate
        self._pcm_ring = bytearray()
        self._cond = threading.Condition()
        self._chunks: collections.deque[bytes] = collections.deque(maxlen=64)

    def start(self) -> None:
        if self._running:
            return
        import sounddevice as sd  # type: ignore

        dev = self.device_id
        target_sr = self.sample_rate
        try:
            sd.check_input_settings(device=dev, samplerate=target_sr, channels=1, dtype="int16")
            self._capture_sr = target_sr
        except Exception:
            info = sd.query_devices(dev, "input")
            self._capture_sr = int(info.get("default_samplerate", 48000))

        blocksize = max(256, round(self.frame_samples * self._capture_sr / self.sample_rate))
        self._running = True
        self._pcm_ring.clear()
        self._chunks.clear()

        def _callback(indata: np.ndarray, _frames: int, _time_info: Any, status: Any) -> None:
            if status:
                logger.debug("[Mic] sounddevice status: %s", status)
            if not self._running:
                return
            mono = indata[:, 0] if indata.ndim > 1 else indata
            if self._capture_sr != self.sample_rate:
                mono = _linear_resample_int16(mono, self._capture_sr, self.sample_rate)
            raw = np.zeros_like(mono, dtype=np.int16).tobytes() if self.muted else mono.astype(np.int16).tobytes()
            with self._cond:
                self._chunks.append(raw)
                self._cond.notify()

        self._stream = sd.InputStream(
            samplerate=self._capture_sr,
            channels=1,
            dtype="int16",
            blocksize=blocksize,
            device=dev,
            callback=_callback,
        )
        self._stream.start()
        logger.info("[Mic] Started InputStream (device=%s, hw_sr=%d -> %dHz).", dev, self._capture_sr, self.sample_rate)

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        logger.info("[Mic] InputStream stopped.")

    def _pop_bytes_blocking(self, n_bytes: int) -> bytes:
        deadline_loops = 0
        while self._running and len(self._pcm_ring) < n_bytes:
            with self._cond:
                while self._chunks:
                    self._pcm_ring.extend(self._chunks.popleft())
                if len(self._pcm_ring) >= n_bytes or not self._running:
                    break
                self._cond.wait(timeout=0.05)
                deadline_loops += 1
                if deadline_loops > 2:
                    break
        if len(self._pcm_ring) >= n_bytes:
            out = bytes(self._pcm_ring[:n_bytes])
            del self._pcm_ring[:n_bytes]
            return out
        return b""

    async def read(self, n_bytes: int) -> bytes:
        if not self._running:
            await asyncio.sleep(0.02)
            return b""
        return await asyncio.to_thread(self._pop_bytes_blocking, n_bytes)


class LocalSpeakerPlayer:
    """
    Trình phát PCM 24kHz mono int16 bất đồng bộ qua loa máy local (`sounddevice`).
    Hỗ trợ phát nối tiếp theo từng mệnh đề và cắt tiếng khẩn cấp (`stop_now()`).
    """

    def __init__(self, device_id: int | None = None, sample_rate: int = SPEAKER_SAMPLE_RATE) -> None:
        self.device_id = device_id
        self.sample_rate = sample_rate
        self.enabled = True
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._running = False
        self._abort_flag = threading.Event()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._abort_flag.clear()
        self._worker = threading.Thread(target=self._playback_loop, name="DemoSpeakerPlayer", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        self.stop_now()
        self._queue.put(None)
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        self._worker = None

    def set_device(self, device_id: int | None) -> None:
        was_running = self._running
        if was_running:
            self.stop()
        self.device_id = device_id
        if was_running:
            self.start()

    def stop_now(self) -> None:
        """Xóa ngay toàn bộ audio chờ phát và ngắt câu đang đọc."""
        self._abort_flag.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def enqueue_bytes(self, pcm_bytes: bytes) -> None:
        """Đưa một đoạn audio int16 24kHz vào hàng đợi phát loa."""
        if not self.enabled or not pcm_bytes:
            return
        if not self._running:
            self.start()
        self._abort_flag.clear()
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).copy()
        if len(arr) > 0:
            self._queue.put(arr)

    def _resolve_output_sr(self, sd_mod: Any, device_id: int | None) -> int:
        try:
            sd_mod.check_output_settings(
                device=device_id, samplerate=self.sample_rate, channels=1, dtype="int16"
            )
            return self.sample_rate
        except Exception:
            info = sd_mod.query_devices(device_id, "output")
            return int(info.get("default_samplerate", 48000))

    def _playback_loop(self) -> None:
        try:
            import sounddevice as sd  # type: ignore
        except Exception as exc:
            logger.warning("[Speaker] sounddevice unavailable: %s", exc)
            return

        while self._running:
            first_item = self._queue.get()
            if first_item is None:
                break
            if self._abort_flag.is_set() or not self.enabled:
                continue

            target_dev = self.device_id
            try:
                out_sr = self._resolve_output_sr(sd, target_dev)
                with sd.OutputStream(
                    samplerate=out_sr,
                    channels=1,
                    dtype="int16",
                    device=target_dev,
                    blocksize=1024,
                ) as stream:
                    cur_item: np.ndarray | None = first_item
                    while cur_item is not None:
                        if (
                            self._abort_flag.is_set()
                            or not self._running
                            or not self.enabled
                            or self.device_id != target_dev
                        ):
                            break

                        play_arr = (
                            cur_item
                            if out_sr == self.sample_rate
                            else _linear_resample_int16(cur_item, self.sample_rate, out_sr)
                        )
                        for i in range(0, len(play_arr), 1024):
                            if self._abort_flag.is_set() or not self._running or not self.enabled:
                                break
                            block = play_arr[i : i + 1024]
                            stream.write(block.reshape(-1, 1))

                        if self._abort_flag.is_set() or not self._running or not self.enabled:
                            break
                        try:
                            next_item = self._queue.get(timeout=0.45)
                            if next_item is None:
                                self._running = False
                                break
                            cur_item = next_item
                        except queue.Empty:
                            # Chờ nhẹ cuối câu để PortAudio xả nốt buffer ra loa rồi mới đóng stream
                            time.sleep(0.12)
                            break
            except Exception as exc:
                logger.warning("[Speaker] Playback error: %s", exc)


def build_test_chime_bytes(sample_rate: int = SPEAKER_SAMPLE_RATE) -> bytes:
    """Tạo âm thanh chuông thử loa 0.35s (PCM int16 24kHz) giúp kiểm tra nhanh đầu ra."""
    dur_sec = 0.35
    n_samples = int(sample_rate * dur_sec)
    t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
    half = n_samples // 2
    tone = np.empty(n_samples, dtype=np.float32)
    tone[:half] = 0.25 * np.sin(2.0 * np.pi * 523.25 * t[:half])  # C5
    tone[half:] = 0.25 * np.sin(2.0 * np.pi * 659.25 * t[half:])  # E5
    fade = min(400, n_samples // 6)
    tone[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    tone[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (np.clip(tone, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
