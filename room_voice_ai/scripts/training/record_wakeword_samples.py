"""
scripts/training/record_wakeword_samples.py
=============================================
Tiện ích thu âm giọng nói thật (16 kHz, Mono, 16-bit PCM WAV) lưu trực tiếp vào:
  `room_voice_ai/data/wakeword_training/positive/base_user_*.wav`
giúp `train_module2_openwakeword.py` tự động nhận diện và huấn luyện bổ sung ở Giai đoạn 4.

Chạy từ thư mục gốc workspace:
  python room_voice_ai/scripts/training/record_wakeword_samples.py
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import wave
from pathlib import Path

import numpy as np

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
POS_DIR = REPO_ROOT / "room_voice_ai" / "data" / "wakeword_training" / "positive"
NEG_DIR = REPO_ROOT / "room_voice_ai" / "data" / "wakeword_training" / "negative"
SAMPLE_RATE = 16_000

DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("AI Star Light", "Nói bình thường, rõ chữ, khoảng cách mic ~25–30cm"),
    ("AI Star Light", "Nói tốc độ hơi nhanh tự nhiên"),
    ("AI Star Light", "Nói tốc độ hơi chậm, nhấn rõ 'Star Light'"),
    ("AI Star Light", "Nói âm lượng nhỏ hơn bình thường (ngồi xa mic ~50cm)"),
    ("AI Star Light", "Nói âm lượng lớn, dứt khoát như đang điều khiển cuộc họp"),
    ("Hey Star Light", "Nói bình thường, nối chữ tự nhiên"),
    ("Hey Star Light", "Nói nhanh, thoải mái"),
    ("Hey Star Light", "Nói giọng trầm / thấp hơn một chút"),
    ("Hey Star Light", "Ngồi hơi xa mic, nói rõ ràng"),
    ("Star Light ơi", "Gọi tự nhiên như gọi trợ lý người Việt"),
    ("Star Light ơi", "Nói nhanh 'Star Light ơi'"),
    ("Star Light ơi", "Nhấn nhẹ chữ 'ơi' ở cuối"),
    ("AI Star Light ơi", "Nói liền mạch bình thường"),
    ("AI Star Light ơi", "Nói hơi chậm, rõ từng âm tiết"),
    ("AI Star Light", "Lặp lại lần cuối ở tư thế ngồi họp thoải mái nhất"),
]

NEGATIVE_PROMPTS: list[tuple[str, str]] = [
    ("Bạn hãy cho tôi biết tiến độ công việc tuần này.", "Câu hội thoại họp tự nhiên (Negative #1)"),
    ("Anh Tuấn kiểm tra lại API gRPC trước năm giờ chiều nay nhé.", "Câu giao việc bình thường (Negative #2)"),
    ("Tôi muốn hỏi kiến trúc hệ thống hiện tại gồm những thành phần nào?", "Câu hỏi kỹ thuật không chứa từ khóa (Negative #3)"),
    ("Hãy lên kế hoạch triển khai cho thứ ba tuần sau đi.", "Câu đặt lịch bình thường (Negative #4)"),
    ("Bài báo cáo hôm nay khá dài nhưng nội dung rất rõ ràng.", "Có từ gần âm 'Bài' để chống nhận nhầm (Negative #5)"),
    ("Ánh sáng trong phòng hơi chói, bạn chỉnh lại một chút giúp mình.", "Từ vần 'ái/sáng' để rèn Hard Negative (Negative #6)"),
    ("Làng nghề truyền thống đang áp dụng công nghệ số rất hiệu quả.", "Từ 'Làng' dễ dính False Positive (Negative #7)"),
    ("Cảm ơn mọi người đã tham gia cuộc họp ngày hôm nay.", "Câu kết thúc tự nhiên (Negative #8)"),
]


def _save_wav_int16(path: Path, samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(samples_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _record_prompt_set(
    sd_mod: object,
    prompts: list[tuple[str, str]],
    out_dir: Path,
    file_prefix: str,
    duration_sec: float,
    dev_id: int | None,
) -> None:
    import sounddevice as sd  # type: ignore

    _ = sd_mod
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob(f"{file_prefix}_*.wav")))
    print(f"\nSẽ lưu {len(prompts)} mẫu vào: {out_dir} ({duration_sec:.1f}s/mẫu, {SAMPLE_RATE}Hz Mono WAV)\n")

    for i, (phrase, hint) in enumerate(prompts, start=1):
        out_path = out_dir / f"{file_prefix}_{existing + i:02d}.wav"
        input(f"[{i}/{len(prompts)}] Sẵn sàng nói: \"{phrase}\" ({hint}) -> Nhấn Enter để bắt đầu thu...")
        print("  ● ĐANG THU ÂM... hãy nói ngay!", flush=True)
        audio = sd.rec(
            int(duration_sec * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=dev_id,
        )
        sd.wait()
        mono = audio[:, 0] if audio.ndim > 1 else audio
        rms = float(np.sqrt(np.mean(mono ** 2)))
        peak = float(np.max(np.abs(mono)))
        if peak < 0.015:
            retry = input(f"  ⚠️ Tín hiệu hơi nhỏ (peak={peak:.4f}, rms={rms:.4f}). Thu lại lượt này? [y/N]: ").strip().lower()
            if retry == "y":
                print("  ● THU LẠI...", flush=True)
                audio = sd.rec(
                    int(duration_sec * SAMPLE_RATE),
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    device=dev_id,
                )
                sd.wait()
                mono = audio[:, 0] if audio.ndim > 1 else audio
                rms = float(np.sqrt(np.mean(mono ** 2)))
                peak = float(np.max(np.abs(mono)))
        _save_wav_int16(out_path, mono, SAMPLE_RATE)
        print(f"  ✅ Đã lưu {out_path.name} (peak={peak:.3f}, rms={rms:.4f})")
        time.sleep(0.15)


def main() -> None:
    parser = argparse.ArgumentParser(description="Thu âm mẫu giọng thật cho OpenWakeWord Module 2.")
    parser.add_argument("--device", type=int, default=None, help="Device ID Micro (mặc định PortAudio)")
    parser.add_argument("--duration", type=float, default=2.8, help="Thời lượng mỗi lượt thu Positive (giây)")
    parser.add_argument("--neg-duration", type=float, default=4.0, help="Thời lượng mỗi lượt thu Negative (giây)")
    parser.add_argument("--prefix", type=str, default="base_user", help="Tiền tố tên file (cần bắt đầu bằng base_)")
    parser.add_argument(
        "--mode",
        choices=["positive", "negative", "both"],
        default="positive",
        help="Thu mẫu Positive ('AI Star Light'), Negative (câu thường), hoặc cả hai",
    )
    args = parser.parse_args()

    try:
        import sounddevice as sd  # type: ignore
    except ImportError:
        print("Thiếu thư viện `sounddevice`. Hãy cài `pip install sounddevice` trước.")
        sys.exit(1)

    if not args.prefix.startswith("base_"):
        args.prefix = f"base_{args.prefix}"

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    print("\n=== DANH SÁCH MICRO KHẢ DỤNG ===")
    try:
        from room_voice_demo.audio_io import list_audio_devices

        clean_inputs = list_audio_devices().get("inputs", [])
        if clean_inputs:
            for d in clean_inputs:
                print(f"  [{d['id']}] {d['name']} ({d['hostapi']}, sr={d['default_samplerate']}Hz)")
        else:
            raise RuntimeError("Empty deduplicated list")
    except Exception:
        for idx, dev in enumerate(sd.query_devices()):
            if int(dev.get("max_input_channels", 0)) > 0:
                print(f"  [{idx}] {dev['name']} (sr={int(dev.get('default_samplerate', 16000))}Hz)")

    dev_id = args.device
    if dev_id is None:
        raw_in = input("\nNhập ID Micro muốn dùng (nhấn Enter để dùng mặc định hệ thống): ").strip()
        if raw_in.isdigit():
            dev_id = int(raw_in)

    if args.mode in ("positive", "both"):
        _record_prompt_set(sd, DEFAULT_PROMPTS, POS_DIR, args.prefix, args.duration, dev_id)
        if args.mode == "positive":
            ans = input(
                "\nBạn có muốn thu thêm 8 câu hội thoại thường (Negative) để chống nhận nhầm không? [Y/n]: "
            ).strip().lower()
            if ans in ("", "y", "yes"):
                _record_prompt_set(sd, NEGATIVE_PROMPTS, NEG_DIR, f"{args.prefix}_neg", args.neg_duration, dev_id)
    elif args.mode == "negative":
        _record_prompt_set(sd, NEGATIVE_PROMPTS, NEG_DIR, f"{args.prefix}_neg", args.neg_duration, dev_id)

    print("\n🎉 Hoàn tất! Toàn bộ mẫu đã nằm sẵn trong thư mục huấn luyện của Module 2.")


if __name__ == "__main__":
    main()
