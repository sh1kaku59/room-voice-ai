"""
tests/test_module3.py
======================
KỊCH BẢN KIỂM THỬ ĐƠN VỊ (UNIT TESTS) CHO MODULE 3 ASR
Được xây dựng chuẩn xác theo mục 7 của Doc/module3_specification.md.
Để chạy kiểm thử: pytest -v tests/test_module3.py
"""

import time

import numpy as np
import pytest

from src.common.event_bus import EventBus
from src.common.payloads import AudioChunkPayload, WakeWordPayload
from src.module3_asr.transcriber import (
    Module3VietnameseStreamingASR,
    StreamingTranscriber,
)


@pytest.fixture(autouse=True)
def reset_event_bus():
    """Reset EventBus trước và sau mỗi test case."""
    EventBus.reset()
    yield
    EventBus.reset()


@pytest.fixture
def asr_engine():
    """Fixture khởi tạo mô hình ASR ở chế độ kiểm thử (Mock mode / CPU)."""
    return Module3VietnameseStreamingASR(model_path="", device="cpu", compute_type="int8")


# =====================================================================
# 7 Bài kiểm thử chuyên sâu theo đặc tả Doc/module3_specification.md
# =====================================================================

def test_asr_initialization(asr_engine):
    """Test 1: Kiểm thử khởi tạo thành công class và các bộ đệm rỗng."""
    assert asr_engine.device == "cpu"
    assert asr_engine.compute_type == "int8"
    assert len(asr_engine.context_buffer) == 0
    assert asr_engine.committed_text == ""
    assert asr_engine.unconfirmed_text == ""


def test_context_overlap_buffer(asr_engine):
    """Test 2: Kiểm thử gối đầu bộ đệm 150ms (2400 samples) cho chunk sau."""
    dummy_audio_large = np.random.uniform(-0.1, 0.1, 16000).astype(np.float32)  # 1.0 giây
    asr_engine.transcribe_streaming_chunk(dummy_audio_large, is_speech_final=False)

    # Kích thước bộ đệm sau khi trượt phải bằng đúng overlap_samples (2400 samples)
    assert len(asr_engine.context_buffer) == asr_engine.overlap_samples


def test_longest_common_prefix():
    """Test 3: Kiểm thử thuật toán tìm Word-level LCP giữa các giả thuyết."""
    # Khớp hoàn toàn phần đầu
    s1 = "Tôi muốn deploy hệ thống"
    s2 = "Tôi muốn deploy sản phẩm mới"
    assert Module3VietnameseStreamingASR.longest_common_prefix(s1, s2) == "Tôi muốn deploy"

    # Không khớp từ đầu tiên
    s3 = "Anh muốn deploy"
    assert Module3VietnameseStreamingASR.longest_common_prefix(s1, s3) == ""

    # Khớp hoàn toàn cả hai chuỗi
    assert Module3VietnameseStreamingASR.longest_common_prefix(s1, s1) == s1.strip()


def test_local_agreement_committing(asr_engine):
    """Test 4: Kiểm thử cơ chế khóa tiền tố LCP qua các bước nhận dạng."""
    chunk1 = np.random.uniform(-0.01, 0.01, 8000).astype(np.float32)

    # Giả thuyết đầu tiên được đưa ra
    asr_engine.unconfirmed_text = "Tôi muốn deploy"

    # chunk tiếp theo giải mã khớp 2 từ đầu, thay thế từ sau
    stable, _hyp = asr_engine.transcribe_streaming_chunk(chunk1, is_speech_final=False)

    # Tiền tố chung "Tôi muốn" phải được commit
    assert "Tôi muốn" in stable


def test_code_switching_normalization(asr_engine):
    """Test 5: Kiểm thử bộ chuyển đổi phiên âm IT Việt-Anh cực đại."""
    input_text = "Hôm nay tôi sẽ đì ploi cái sụt áp bi ai lên bét en để sửa bấc"
    expected_output = "Hôm nay tôi sẽ deploy cái source code API lên backend để sửa bug"

    normalized = asr_engine.apply_code_switching(input_text)
    assert normalized == expected_output


def test_code_switching_nov26_real_log_regressions(asr_engine):
    """Kiểm thử các lỗi phiên âm thực tế từ log vận hành ngày 26/11 (RooM, VRAM, Microservices, gRPC, Speaker 2, deadline)."""
    s1 = asr_engine.apply_code_switching(
        "Bạn hãy cho tôi biết tại thống luồng mồm bảy mô hình thì bảy mô hình đó là những mô hình nào."
    )
    assert "hệ thống RooM" in s1
    assert "luồng mồm" not in s1.lower()

    s2 = asr_engine.apply_code_switching(
        "Bạn hãy nói cho tôi biết phần cứng thực nghiệm gồm những gì trong phân bổ ngành sách đàng nguyên phần cứng và vram."
    )
    assert "ngân sách tài nguyên" in s2
    assert "VRAM" in s2

    s3 = asr_engine.apply_code_switching(
        "Bạn hải giao dự án sử dụng triết chức mê rô xô việt kết nối các dịch vụ nội bộ và giao thức o gi o bi xi cho bạn sticker i hoàn thiện trong rét lai vào đầu tháng mười hai năm nay nhé."
    )
    assert "Bạn hãy giao dự án" in s3
    assert "kiến trúc Microservices" in s3
    assert "gRPC" in s3
    assert "cho Speaker 2" in s3
    assert "deadline" in s3

    # Đảm bảo tên riêng 'Hải' ở giữa câu không bị đổi nhầm thành 'hãy'
    assert "anh Hải" in asr_engine.apply_code_switching("Giao cho anh Hải kiểm tra lỗi API")
    assert "bạn Hải" in asr_engine.apply_code_switching("Nhờ bạn Hải giao dự án cho Tuấn")


def test_initial_prompt_passed_to_whisper_and_echo_filtered(asr_engine):
    """Kiểm thử initial_prompt chuyên ngành được truyền vào Whisper và chống lặp prompt khi gặp nhiễu."""
    from types import SimpleNamespace

    captured_kwargs: dict[str, object] = {}

    class _DummyWhisper:
        def transcribe(self, _audio, **kwargs):
            captured_kwargs.update(kwargs)
            return [SimpleNamespace(text="kiến trúc Microservices dùng gRPC")], None

    asr_engine.model = _DummyWhisper()
    decoded = asr_engine._run_whisper_decode(np.ones(1600, dtype=np.float32), beam_size=3, use_vad=True)
    assert decoded == "kiến trúc Microservices dùng gRPC"
    assert captured_kwargs.get("initial_prompt") == Module3VietnameseStreamingASR.INITIAL_PROMPT

    # Lặp toàn phần hoặc một phần prompt phải bị lọc rỗng
    assert Module3VietnameseStreamingASR.clean_asr_hallucinations(Module3VietnameseStreamingASR.INITIAL_PROMPT) == ""
    assert (
        Module3VietnameseStreamingASR.clean_asr_hallucinations(
            "Cuộc họp kỹ thuật hệ thống RooM V2.0: kiến trúc Microservices, gRPC."
        )
        == ""
    )
    # Nếu Whisper nối đầu prompt với câu nói thật thì chỉ giữ phần câu nói thật
    assert (
        Module3VietnameseStreamingASR.clean_asr_hallucinations(
            "Cuộc họp kỹ thuật hệ thống RooM V2.0: giao cho anh Tuấn kiểm tra API"
        )
        == "giao cho anh Tuấn kiểm tra API."
    )
    # Câu nói bình thường nhắc tới RooM V2.0 vẫn giữ nguyên
    assert (
        Module3VietnameseStreamingASR.clean_asr_hallucinations("Cho tôi biết kiến trúc hệ thống RooM V2.0")
        == "Cho tôi biết kiến trúc hệ thống RooM V2.0."
    )


def test_offline_ct2_bundle_detection_and_local_files_only(tmp_path, monkeypatch):
    """Kiểm thử thư mục phowhisper-small-ct2 đã đủ tokenizer.json và truyền local_files_only=True khi nạp."""
    import importlib
    from pathlib import Path
    from types import SimpleNamespace

    from configs import settings

    # Xác nhận thư mục thực tế trên đĩa đã đóng gói đủ 3 tệp offline bắt buộc
    prod_asr_dir = Path(settings.ASR_MODEL_PATH)
    assert Module3VietnameseStreamingASR._has_complete_local_ct2_bundle(prod_asr_dir) is True

    # Kiểm thử truyền local_files_only=True khi thư mục đủ bộ vs False khi thiếu tokenizer.json
    complete_dir = tmp_path / "ct2_complete"
    complete_dir.mkdir()
    for fname in ("model.bin", "config.json", "tokenizer.json"):
        (complete_dir / fname).write_bytes(b"ok")

    incomplete_dir = tmp_path / "ct2_incomplete"
    incomplete_dir.mkdir()
    for fname in ("model.bin", "config.json"):
        (incomplete_dir / fname).write_bytes(b"ok")

    captured_calls: list[dict[str, object]] = []
    real_import = importlib.import_module

    class _SpyWhisperModel:
        def __init__(self, model_path, **kwargs):
            captured_calls.append({"model_path": model_path, **kwargs})

    def _fake_import(name: str, package: str | None = None):
        if name == "faster_whisper":
            return SimpleNamespace(WhisperModel=_SpyWhisperModel)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    _asr_offline = Module3VietnameseStreamingASR(model_path=str(complete_dir), device="cpu", compute_type="int8")
    assert len(captured_calls) == 1
    assert captured_calls[0]["local_files_only"] is True
    assert captured_calls[0]["model_path"] == str(complete_dir)

    _asr_partial = Module3VietnameseStreamingASR(model_path=str(incomplete_dir), device="cpu", compute_type="int8")
    assert len(captured_calls) == 2
    assert captured_calls[1]["local_files_only"] is False


def test_vietnamese_punctuation_and_capitalization(asr_engine):
    """Test 6: Kiểm thử bộ chuẩn hóa chữ cái đầu câu và khoảng trắng."""
    dirty_text = "   hôm nay   phòng họp chúng ta bắt đầu bàn về gRPC.  "
    expected = "Hôm nay phòng họp chúng ta bắt đầu bàn về gRPC."

    output = asr_engine.normalize_vietnamese_text(dirty_text)
    assert output == expected


def test_end_to_end_streaming_kpi(asr_engine):
    """Test 7: Đánh giá KPI thời gian xử lý một khung (Latency < 150ms)."""
    dummy_chunk = np.random.uniform(-0.05, 0.05, 8000).astype(np.float32)  # 0.5s audio

    start_time = time.perf_counter()
    _committed, _hyp = asr_engine.transcribe_streaming_chunk(dummy_chunk, is_speech_final=False)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    print(f"\n[ASR KPI] Thời gian xử lý chunk 500ms: {elapsed_ms:.2f} ms")
    assert elapsed_ms < 150.0  # Thử nghiệm trên CPU phải đạt < 150ms


# =====================================================================
# Kiểm thử tích hợp EventBus & Async Pipeline
# =====================================================================

class TestStreamingTranscriberEventBus:
    def test_not_listening_by_default(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        assert t._listening is False

    @pytest.mark.asyncio
    async def test_starts_listening_on_wake_word(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        await t._on_wake_word(WakeWordPayload(session_id="test", keyword="hey_room"))
        assert t._listening is True

    @pytest.mark.asyncio
    async def test_ignores_chunks_when_not_listening(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        chunk = AudioChunkPayload(session_id="test", audio_bytes=b"\x00" * 960, is_speech=True)
        await t._on_audio_chunk(chunk)
        assert len(t._audio_buffer) == 0

    @pytest.mark.asyncio
    async def test_buffers_speech_chunks_when_listening(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        await t._on_wake_word(WakeWordPayload(session_id="test", keyword="hey_room"))

        pcm = (np.random.randn(480) * 5000).astype(np.int16).tobytes()
        chunk = AudioChunkPayload(session_id="test", audio_bytes=pcm, is_speech=True)
        await t._on_audio_chunk(chunk)
        assert len(t._audio_buffer) >= 1

    @pytest.mark.asyncio
    async def test_reset_clears_buffer(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        t._listening = True
        t._audio_buffer = [np.zeros(480, dtype=np.float32)]
        await t._on_reset(None)
        assert not t._listening
        assert len(t._audio_buffer) == 0

    def test_prefix_alignment_matching(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        t._confirmed_prefix = "xin chào"
        result = t._align_prefix("xin chào bạn")
        assert result == "xin chào bạn"

    def test_prefix_alignment_mismatch_resets(self):
        t = StreamingTranscriber(model_path="", device="cpu", session_id="test")
        t._confirmed_prefix = "xin chào"
        result = t._align_prefix("hôm nay trời đẹp")
        assert result == "hôm nay trời đẹp"
        assert t._confirmed_prefix == ""

    @pytest.mark.asyncio
    async def test_filters_short_meaningless_noise_utterances(self):
        from src.common.event_bus import EventChannel

        assert StreamingTranscriber.is_noise_or_meaningless_utterance("Đã") is True
        assert StreamingTranscriber.is_noise_or_meaningless_utterance("Ch.") is True
        assert StreamingTranscriber.is_noise_or_meaningless_utterance("Hừ hứ hứ.") is True
        assert StreamingTranscriber.is_noise_or_meaningless_utterance("Bạn hãy.") is True
        assert StreamingTranscriber.is_noise_or_meaningless_utterance("Dừng") is False
        assert StreamingTranscriber.is_noise_or_meaningless_utterance("Cảm ơn các em nhá.") is False

        t = StreamingTranscriber(model_path="", device="cpu", session_id="test_noise")
        published = []

        async def on_transcript(p):
            published.append(p)

        EventBus.get_instance().subscribe(EventChannel.TRANSCRIPT, on_transcript)
        t.start_listening()
        t._audio_buffer = [np.full(16000, 0.1, dtype=np.float32)]
        t._decode_full_window = lambda _a, _b: "Đã"  # type: ignore[method-assign]

        # Khi tự động EOS gặp từ nhiễu ngắn -> không publish và giữ _listening mở
        await t.finalize(forced=False)
        assert len(published) == 0
        assert t._listening is True

        # Khi hết timeout (forced=True) -> vẫn không publish và đóng _listening
        t_forced = StreamingTranscriber(model_path="", device="cpu", session_id="test_noise_forced")
        t_forced.start_listening()
        t_forced._audio_buffer = [np.full(16000, 0.1, dtype=np.float32)]
        t_forced._decode_full_window = lambda _a, _b: "Đã"  # type: ignore[method-assign]
        await t_forced.finalize(forced=True)
        assert len(published) == 0
        assert t_forced._listening is False
