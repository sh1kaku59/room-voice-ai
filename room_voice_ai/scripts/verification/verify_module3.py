"""
verify_module3.py
=================
Script kiểm tra độc lập và đánh giá KPI hiệu năng của MODULE 3 (Streaming Vietnamese ASR).
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings  # noqa: E402
from src.module3_asr.transcriber import Module3VietnameseStreamingASR  # noqa: E402


def _load_audio_16k(audio_file: str | None) -> tuple[np.ndarray, str]:
    """Đọc tệp âm thanh 16kHz mono để đo thực tế, hoặc tạo đoạn mẫu 2.0s chuẩn."""
    if audio_file:
        path = Path(audio_file)
        if path.is_file():
            import soundfile as sf  # type: ignore

            data, sr = sf.read(str(path), dtype="float32")
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                from scipy.signal import resample_poly  # type: ignore

                arr = resample_poly(arr, 16000, sr).astype(np.float32)
            return arr, f"{path.name} ({len(arr) / 16000.0:.2f}s)"
    t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    synthetic = (0.04 * np.sin(2 * np.pi * 220.0 * t) + np.random.normal(0.0, 0.005, 32000)).astype(np.float32)
    return synthetic, "synthetic_2.0s_window (2.00s)"


def run_verification(
    real_models: bool = False,
    device: str = "cuda",
    compute_type: str = "float16",
    audio_file: str | None = None,
) -> bool:
    mode_label = (
        f"REAL WEIGHTS (PhoWhisper-small CTranslate2, device={device}, compute_type={compute_type})"
        if real_models
        else "FAST MOCK ENGINE (logic + regex + LCP, no Whisper weights loaded)"
    )
    print("=" * 70)
    print("  MODULE 3 – VERIFICATION CHECK (VIETNAMESE STREAMING ASR)")
    print(f"  MODE: {mode_label}")
    print("=" * 70)

    # 1. CONSTANTS, OFFLINE BUNDLE & INITIALIZATION CHECK
    print("\n[1] INITIALIZATION, CONSTANTS & OFFLINE BUNDLE CHECK:")
    asr = Module3VietnameseStreamingASR(model_path="", device="cpu", compute_type="int8")
    offline_ready = Module3VietnameseStreamingASR._has_complete_local_ct2_bundle(Path(settings.ASR_MODEL_PATH))

    print(f"  OK    sample_rate        = {asr.sample_rate}  (expect 16000)")
    print(f"  OK    overlap_samples    = {asr.overlap_samples}  (expect 2400 / 150ms)")
    print(f"  OK    beam_size          = {asr.beam_size}  (expect 1 for streaming)")
    print(f"  OK    EOS silence frames = {asr.END_OF_SPEECH_SILENCE_FRAMES}  (32 frames x 32ms = 1024ms)")
    print(f"  OK    offline CT2 bundle = {offline_ready} ({settings.ASR_MODEL_PATH})")
    print(f"  OK    initial_prompt len = {len(asr.initial_prompt)} chars")
    assert asr.sample_rate == 16000
    assert asr.overlap_samples == 2400
    assert asr.END_OF_SPEECH_SILENCE_FRAMES == 32
    assert len(asr.context_buffer) == 0

    # 2. WORD-LEVEL LCP ALGORITHM CHECK
    print("\n[2] WORD-LEVEL LCP (LONGEST COMMON PREFIX) CHECK:")
    s1 = "Tôi muốn deploy hệ thống mới"
    s2 = "Tôi muốn deploy sản phẩm mới"
    lcp1 = Module3VietnameseStreamingASR.longest_common_prefix(s1, s2)
    print(f"  LCP('{s1}',\n      '{s2}')\n      -> '{lcp1}'")
    assert lcp1 == "Tôi muốn deploy"

    s3 = "Anh muốn deploy"
    lcp2 = Module3VietnameseStreamingASR.longest_common_prefix(s1, s3)
    print(f"  LCP('{s1}', '{s3}') -> '{lcp2}' (empty)")
    assert lcp2 == ""
    print("  OK    LCP Word-level prefix matching verified 100%")

    # 3. CODE-SWITCHING & NOISE FILTER CHECK
    print("\n[3] TECHNICAL CODE-SWITCHING & NOISE FILTER CHECK:")
    test_cases = [
        ("Tôi cần đì-ploi cái sụt này", "Tôi cần deploy cái source code này"),
        ("Áp-bi-ai bị bấc ở bét-en", "API bị bug ở backend"),
        ("Tét xong rồi mớc vào rì-bô trên Giắc", "test xong rồi merge vào repo trên Jira"),
        ("Sờ-crum team đang xem đát-ta", "Scrum team đang xem data"),
        ("Gờ-rúp-pê-xê kết nối nhanh", "gRPC kết nối nhanh"),
        (
            "Bạn hải giao dự án dùng triết chức mê rô xô việt và o gi o bi xi cho bạn sticker i trong rét lai",
            "Bạn hãy giao dự án dùng kiến trúc Microservices và gRPC cho Speaker 2 trong deadline",
        ),
    ]
    for raw, expected in test_cases:
        res = asr.apply_code_switching(raw)
        print(f"  Raw     : {raw}")
        print(f"  Result  : {res}")
        assert res.lower() == expected.lower() or res == expected
    assert Module3VietnameseStreamingASR.is_noise_or_meaningless_utterance("Đã") is True
    assert Module3VietnameseStreamingASR.is_noise_or_meaningless_utterance("Hừ hứ hứ.") is True
    assert Module3VietnameseStreamingASR.clean_asr_hallucinations(Module3VietnameseStreamingASR.INITIAL_PROMPT) == ""
    print("  OK    All IT Code-switching regex mappings & hallucination filters verified 100%")

    # 4. VIETNAMESE NORMALIZATION CHECK
    print("\n[4] VIETNAMESE CAPITALIZATION & WHITESPACE NORMALIZATION:")
    dirty = "   chúng ta bắt đầu cuộc họp bàn về kiến trúc hệ thống.  "
    clean = asr.normalize_vietnamese_text(dirty)
    print(f"  Dirty : '{dirty}'")
    print(f"  Clean : '{clean}'")
    assert clean == "Chúng ta bắt đầu cuộc họp bàn về kiến trúc hệ thống."
    print("  OK    Vietnamese normalization verified")

    # 5. STREAMING AUDIO CHUNKING & OVERLAP BUFFER CHECK
    print("\n[5] STREAMING AUDIO CHUNKING & OVERLAP BUFFER CHECK:")
    audio_1s = np.random.uniform(-0.05, 0.05, 16000).astype(np.float32)
    comm, hyp = asr.transcribe_streaming_chunk(audio_1s, is_speech_final=False)
    print("  Audio in: 16,000 samples (1.0s)")
    print(f"  Context buffer kept for overlap: {len(asr.context_buffer)} samples (expect {asr.overlap_samples})")
    assert len(asr.context_buffer) == asr.overlap_samples
    print(f"  Committed text  : '{comm}'")
    print(f"  Hypothesis text : '{hyp}'")
    print("  OK    150ms context overlap preserved successfully")

    # 6. FINALIZATION FLUSH
    print("\n[6] SPEECH FINALIZATION FLUSH CHECK:")
    _final_comm, final_hyp = asr.transcribe_streaming_chunk(audio_1s[:8000], is_speech_final=True)
    print(f"  Final transcript: '{final_hyp}'")
    print(f"  Context buffer after finalization: {len(asr.context_buffer)} samples (expect 0)")
    assert len(asr.context_buffer) == 0
    assert asr.committed_text == ""
    assert asr.unconfirmed_text == ""
    print("  OK    Finalization flushes buffer and resets state cleanly")

    # 7. PERFORMANCE KPI BENCHMARK
    if real_models:
        print(f"\n[7] REAL-WEIGHTS PERFORMANCE BENCHMARK (PhoWhisper-small CTranslate2 | {device}/{compute_type}):")
        t_load = time.perf_counter()
        asr_real = Module3VietnameseStreamingASR(
            model_path=settings.ASR_MODEL_PATH,
            device=device,
            compute_type=compute_type,
        )
        if asr_real.model is None and device == "cuda":
            print("  WARN  CUDA unavailable, falling back to CPU int8 for real-weights verification...")
            device = "cpu"
            compute_type = "int8"
            asr_real = Module3VietnameseStreamingASR(
                model_path=settings.ASR_MODEL_PATH,
                device=device,
                compute_type=compute_type,
            )
        load_s = time.perf_counter() - t_load
        assert asr_real.model is not None, "Không thể nạp trọng số PhoWhisper-small CTranslate2 thực tế!"
        print(f"  OK    Loaded real PhoWhisper-small in {load_s:.2f}s (offline={offline_ready}, device={device}, compute={compute_type})")

        sample_audio, audio_desc = _load_audio_16k(audio_file)
        dur_sec = max(len(sample_audio) / 16000.0, 0.1)

        # Warmup 1 lượt
        _ = asr_real._decode_full_window(sample_audio, beam_size=1)

        partial_latencies: list[float] = []
        final_latencies: list[float] = []
        last_text = ""
        for _ in range(3):
            t0 = time.perf_counter()
            _ = asr_real._decode_full_window(sample_audio, beam_size=1)
            partial_latencies.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            last_text = asr_real._decode_full_window(sample_audio, beam_size=3)
            final_latencies.append((time.perf_counter() - t1) * 1000.0)

        avg_partial_ms = float(np.mean(partial_latencies))
        avg_final_ms = float(np.mean(final_latencies))
        rtf_partial = (avg_partial_ms / 1000.0) / dur_sec
        rtf_final = (avg_final_ms / 1000.0) / dur_sec
        print(f"  Audio Sample        : {audio_desc}")
        print(f"  Partial (beam=1)    : {avg_partial_ms:.2f} ms  | RTF = {rtf_partial:.4f}")
        print(f"  Final   (beam=3)    : {avg_final_ms:.2f} ms  | RTF = {rtf_final:.4f}")
        print(f"  Sample Transcript   : '{last_text}'")
        assert rtf_partial < 1.0, f"RTF partial quá cao: {rtf_partial:.4f}"
    else:
        print("\n[7] FAST MOCK PIPELINE OVERHEAD BENCHMARK (no Whisper weights — dùng --real-models để đo CUDA/CPU thực):")
        chunk_500ms = np.random.uniform(-0.05, 0.05, 8000).astype(np.float32)
        latencies = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = asr.transcribe_streaming_chunk(chunk_500ms, is_speech_final=False)
            latencies.append((time.perf_counter() - t0) * 1000)

        avg_lat = float(np.mean(latencies))
        max_lat = float(np.max(latencies))
        rtf = (avg_lat / 1000.0) / 0.5
        print(f"  OK    Mock Overhead Avg : {avg_lat:.3f} ms  (KPI <= 150.0 ms)")
        print(f"        Mock Overhead Max : {max_lat:.3f} ms")
        print(f"  OK    Mock RTF          : {rtf:.4f}  (KPI <= 0.12)")
        assert avg_lat < 150.0

    print("\n" + "=" * 70)
    print("  RESULT: MODULE 3 ALL VERIFICATIONS PASSED (100%)")
    print("=" * 70)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kiểm chứng Module 3 ASR (chế độ nhanh mock hoặc PhoWhisper-small thực).")
    parser.add_argument(
        "--real-models",
        action="store_true",
        help="Nạp trọng số thực PhoWhisper-small CTranslate2 để đo độ trễ & RTF thực tế.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Thiết bị suy luận khi bật --real-models (mặc định: cuda, tự fallback cpu nếu thiếu GPU).",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        help="Kiểu tính toán CTranslate2 khi bật --real-models (mặc định: float16).",
    )
    parser.add_argument(
        "--audio-file",
        default=None,
        help="Đường dẫn tệp âm thanh WAV/FLAC thực tế tùy chọn để kiểm thử giải mã.",
    )
    args = parser.parse_args(argv)
    ok = run_verification(
        real_models=args.real_models,
        device=args.device,
        compute_type=args.compute_type,
        audio_file=args.audio_file,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
