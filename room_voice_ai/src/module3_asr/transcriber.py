"""
src/module3_asr/transcriber.py
================================
MODULE 3: REAL-TIME VIETNAMESE ASR (STREAMING SPEECH-TO-TEXT)
Tối ưu hóa Faster-Whisper và CTranslate2 float16 trên GPU NVIDIA (< 1.0GB VRAM)
Tích hợp thuật toán Local Agreement Prefix Alignment và bộ chuẩn hóa Code-switching.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import re
import site
from pathlib import Path
from typing import Any

import numpy as np

from configs import settings
from src.common.event_bus import EventBus, EventChannel
from src.common.payloads import AudioChunkPayload, TranscriptPayload, WakeWordPayload

logger = logging.getLogger(__name__)


class Module3VietnameseStreamingASR:
    """
    Class nhận dạng giọng nói tiếng Việt thời gian thực hỗ trợ Streaming,
    ổn định hiển thị phụ đề bằng LCP và Việt hóa thuật ngữ IT.
    """

    # Khoảng thời gian âm thanh mới trước khi cập nhật phụ đề tạm (giây)
    MIN_BUFFER_SEC: float = 0.8
    # Kích thước buffer tối đa (giây) – force transcribe
    MAX_BUFFER_SEC: float = 28.0
    # Thời lượng câu tối thiểu để giải mã chốt câu (giây)
    MIN_FINAL_UTTERANCE_SEC: float = 0.40
    # Số frame tiếng nói thực thiểu tối thiểu trước khi cho phép tự động chốt câu (12 x 32ms = 384ms)
    MIN_SPEECH_FRAMES_BEFORE_EOS: int = 12
    # Số frame im lặng liên tiếp để xả âm đuôi wake-word ngắn mà vẫn giữ _listening=True (10 x 32ms = 320ms)
    WAKEWORD_TAIL_RESET_SILENCE_FRAMES: int = 10
    # Số frame khoảng lặng liên tiếp sau khi đã có tiếng nói để tự động chốt câu
    # (32 frames x 32ms = 1024ms sau 256ms Hangover của Module 1 => ~1.28s im lặng tự nhiên)
    END_OF_SPEECH_SILENCE_FRAMES: int = 32
    # Ngữ cảnh gợi ý từ vựng chuyên ngành cho PhoWhisper (giảm lỗi phiên âm code-switching IT)
    INITIAL_PROMPT: str = (
        "Cuộc họp kỹ thuật hệ thống RooM V2.0: kiến trúc Microservices, gRPC, API, "
        "Hybrid Edge, RAG, VRAM, RTX 3050, Jira, deadline, Speaker 1, Speaker 2, "
        "Speaker 3, PhoWhisper, PhoBERT, Qwen2.5."
    )

    def __init__(
        self,
        model_path: str = settings.ASR_MODEL_PATH if hasattr(settings, "ASR_MODEL_PATH") else "vinai/PhoWhisper-small",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 1,
        context_overlap_ms: int = 150,
        session_id: str = "",
        initial_prompt: str | None = None,
    ) -> None:
        """Khởi tạo Session giải mã Faster-Whisper."""
        self.session_id = session_id
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.initial_prompt: str = self.INITIAL_PROMPT if initial_prompt is None else initial_prompt
        self.sample_rate = settings.AUDIO_SAMPLE_RATE if hasattr(settings, "AUDIO_SAMPLE_RATE") else 16000

        # Ngưỡng chồng lấn ngữ cảnh âm học (150ms = 2400 samples)
        self.overlap_samples = int(context_overlap_ms * self.sample_rate / 1000)

        # Khởi tạo các biến lưu trữ trạng thái bộ đệm
        self.context_buffer: np.ndarray = np.array([], dtype=np.float32)
        self.committed_text: str = ""
        self.unconfirmed_text: str = ""

        # Trạng thái lắng nghe và phát hiện kết thúc câu nói (End-of-Speech)
        self._listening: bool = False
        self._has_spoken_in_turn: bool = False
        self._speech_frames_in_turn: int = 0
        self._silence_frames_after_speech: int = 0
        self._preroll_buffer: collections.deque[np.ndarray] = collections.deque(maxlen=5)
        self._audio_buffer: list[np.ndarray] = []
        self._new_samples_since_partial: int = 0
        self._confirmed_prefix: str = ""

        # Mô phỏng nạp mô hình trong khối chạy thử, thực tế nạp model từ faster-whisper
        self.model: Any = None
        self.model_path = model_path
        if model_path:
            self._init_model_engine(model_path)

        # Từ điển ánh xạ chuẩn hóa Code-switching IT Việt - Anh
        self.code_switching_dict: dict[str, str] = {
            r"\báp[- ]bi[- ]ai\b|\ba[- ]pi\b": "API",
            r"\bbấc\b|\bbắc\b": "bug",
            r"\bđì[- ]ploi\b|\bđi[- ]ploi\b": "deploy",
            r"\bbét[- ]en\b|\bbách[- ]en\b": "backend",
            r"\bgờ[- ]rúp[- ]pê[- ]xê\b|\bgê[- ]pê[- ]xê\b|\bo\s+gi\s+o\s+bi\s+xi\b|\bgi\s+a\s+pi\s+xi\b|\bgi\s+a\s+bi\s+xi\b": "gRPC",
            r"\bsụt\b|\bxuốc\b|\bsoóc\b": "source code",
            r"\bmớc\b|\bmơ[- ]gơ\b": "merge",
            r"\brì[- ]bô\b|\bri[- ]po\b": "repo",
            r"\bgiắc\b|\bdi[- ]ra\b": "Jira",
            r"\bđát[- ]ta\b|\bđa[- ]ta\b": "data",
            r"\btét\b|\btét[- ]ting\b": "test",
            r"\bsờ[- ]crum\b|\bích[- ]crum\b": "Scrum",
            r"\brung\s+v(?:ê)?\s+hai\s+chấm\s+không\b|\brum\s+v(?:ê)?\s+hai\s+chấm\s+không\b|\brung\s+v\s*2\.?0\b": "RooM V2.0",
            r"\bhệ\s+thống\s+rung\b|\bhệ\s+thống\s+rum\b|\b(?:tại|hệ)\s+thống\s+luồng\s+mồm\b|\bthống\s+luồng\s+mồm\b": "hệ thống RooM",
            r"\bhai\s+bớt\s+ét\b|\bhai\s+bờ\s+rít\s+ét\b|\bhai\s+bờ\s+rít\b": "Hybrid Edge",
            r"\b(?:bản\s+|bạn\s+)?(?:xiếc\s+cơ|sticker|sờ\s*pích\s*cơ|xích\s*cơ)\s+(?:một|1)\b": "Speaker 1",
            r"\b(?:bản\s+|bạn\s+)?(?:xiếc\s+cơ|sticker|sờ\s*pích\s*cơ|xích\s*cơ)\s+(?:hai|2|i|y)\b": "Speaker 2",
            r"\b(?:bản\s+|bạn\s+)?(?:xiếc\s+cơ|sticker|sờ\s*pích\s*cơ|xích\s*cơ)\s+(?:ba|3)\b": "Speaker 3",
            r"\b(dữ\s+liệu|tri\s+thức|kho\s+lưu\s+trữ\s+dữ\s+liệu)\s+(?:radar|ra[- ]?đa)\b": r"\1 RAG",
            r"\bbẫy\s+(mô\s+hình|model|mô[- ]?đun|module)\b": r"bảy \1",
            r"\bmô[- ]?đun\b|\bmo[- ]?đun\b": "module",
            r"\bfô\s*bớt\b|\bphô\s*bớt\b": "PhoBERT",
            r"\bfô\s*uýt\s*pơ\b|\bphô\s*uýt\s*pơ\b": "PhoWhisper",
            r"\bquên\s*hai\s*chấm\s*năm\b|\bkhuên\s*hai\s*chấm\s*năm\b": "Qwen2.5",
            r"\bguép\s*a\s*ti\s*xi\b|\bweb\s*r\s*t\s*c\b": "WebRTC",
            r"\bvram\b|\bvê\s*ram\b": "VRAM",
            r"\bngành\s+sách\s+đàng\s+nguyên\b|\bngân\s+sách\s+đàng\s+nguyên\b|\bngành\s+sách\s+tài\s+nguyên\b": "ngân sách tài nguyên",
            r"\btriết\s+chức\b": "kiến trúc",
            r"\bmê\s+rô\s+xô\s+việt\b|\bmai[- ]?(?:cờ[- ]?)?rô[- ]?sơ[- ]?vít\b|\bmi[- ]?crô[- ]?sơ[- ]?vít\b": "Microservices",
            r"\brét\s+lai\b|\bđét\s+lai\b|\bđét[- ]?line\b": "deadline",
            r"\b(?:lây\s+lan|lên\s+lan)\s+kế\s+hoạch\b": "lên kế hoạch",
            r"\bbà\s+hái\s+cho\s+tôi\s+biết\b": "bạn hãy cho tôi biết",
            r"(?:^|(?<=[.!?]\s))bạn\s+hải\s+(giao|cho|nói|giúp|lên|tóm|tìm|giải|kiểm)\b": r"Bạn hãy \1",
        }

        # Đăng ký lắng nghe EventBus
        self._gate_locked = False
        self.bus = EventBus.get_instance()
        self.bus.subscribe(EventChannel.AUDIO_CHUNK, self._on_audio_chunk)
        self.bus.subscribe(EventChannel.WAKE_WORD, self._on_wake_word)
        self.bus.subscribe(EventChannel.PIPELINE_RESET, self._on_reset)
        self.bus.subscribe(EventChannel.AUDIO_GATE_CONTROL, self._on_audio_gate_control)
        logger.info(f"[Module 3] Initialized (device={device}, compute_type={compute_type}).")

    @staticmethod
    def _has_complete_local_ct2_bundle(model_dir: Path) -> bool:
        """Kiểm tra thư mục CTranslate2 cục bộ đã đủ trọng số và tokenizer.json để chạy 100% Offline."""
        return model_dir.is_dir() and all(
            (model_dir / fname).is_file() for fname in ("model.bin", "config.json", "tokenizer.json")
        )

    def _init_model_engine(self, model_path: str) -> None:
        """Nạp engine Faster-Whisper thực tế nếu thư viện có sẵn, nếu không giả lập mock."""
        try:
            # Tự động nạp CUDA DLLs từ nvidia/* hoặc torch/lib khi chạy trên Windows + CUDA
            if self.device == "cuda" and hasattr(os, "add_dll_directory"):
                for sp in site.getsitepackages():
                    for sub in ("nvidia/cublas/bin", "nvidia/cuda_runtime/bin", "nvidia/cudnn/bin"):
                        dll_dir = Path(sp) / sub
                        if dll_dir.exists():
                            try:
                                os.add_dll_directory(str(dll_dir))
                                os.environ["PATH"] = str(dll_dir) + ";" + os.environ.get("PATH", "")
                            except Exception:
                                pass
                try:
                    import importlib

                    torch_mod: Any = importlib.import_module("torch")
                    torch_file = getattr(torch_mod, "__file__", None)
                    if torch_file:
                        torch_lib = os.path.join(os.path.dirname(torch_file), "lib")
                        if os.path.exists(torch_lib):
                            os.add_dll_directory(torch_lib)
                            os.environ["PATH"] = torch_lib + ";" + os.environ.get("PATH", "")
                except Exception:
                    pass

            # Ưu tiên thư mục cục bộ models/phowhisper-small-ct2 và bật local_files_only=True khi đủ bộ offline
            candidate_path = Path(model_path)
            local_model_path = Path(__file__).resolve().parent.parent.parent / "models" / "phowhisper-small-ct2"
            if candidate_path.is_dir() and (candidate_path / "model.bin").is_file():
                resolved_dir = candidate_path
                model_path = str(candidate_path)
            elif local_model_path.exists() and (local_model_path / "model.bin").exists():
                resolved_dir = local_model_path
                model_path = str(local_model_path)
            else:
                resolved_dir = candidate_path

            use_local_only = self._has_complete_local_ct2_bundle(resolved_dir)
            if resolved_dir.is_dir() and not use_local_only:
                logger.warning(
                    f"[Module 3] Thư mục {resolved_dir} thiếu tokenizer.json hoặc config.json; "
                    "tạm dùng local_files_only=False để fallback."
                )

            import importlib

            fw_mod: Any = importlib.import_module("faster_whisper")
            WhisperModel: Any = fw_mod.WhisperModel

            logger.info(
                f"[Module 3] Đang nạp PhoWhisper từ {model_path} trên {self.device} "
                f"({self.compute_type}, local_files_only={use_local_only})..."
            )
            self.model = WhisperModel(
                model_path,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=4,
                local_files_only=use_local_only,
            )
            logger.info("[Module 3] Nạp mô hình Faster-Whisper thành công!")
        except Exception as e:
            logger.warning(f"[Module 3] [Cảnh báo] Không thể nạp faster_whisper ({e}). Sử dụng Mock Engine để kiểm thử.")
            self.model = None

    def load(self) -> None:
        """Tải mô hình Faster-Whisper lên thiết bị thực thi (GPU/CPU)."""
        if self.model is None and self.model_path:
            self._init_model_engine(self.model_path)

    @staticmethod
    def longest_common_prefix(str1: str, str2: str) -> str:
        """Thuật toán tìm Tiền tố chung dài nhất (LCP) theo cấp độ Từ (Word-level LCP)."""
        words1 = str1.strip().split()
        words2 = str2.strip().split()

        lcp_words = []
        for w1, w2 in zip(words1, words2):
            if w1.lower() == w2.lower():
                lcp_words.append(w1)
            else:
                break

        return " ".join(lcp_words)

    def normalize_vietnamese_text(self, text: str) -> str:
        """Bộ chuẩn hóa chính tả, phục hồi viết hoa chữ cái đầu và xóa khoảng trắng thừa."""
        text = text.strip()
        if not text:
            return ""

        # Loại bỏ các khoảng trắng trùng lặp
        text = re.sub(r"\s+", " ", text)

        # Viết hoa chữ cái đầu tiên của câu
        text = text[0].upper() + text[1:] if len(text) > 1 else text.upper()

        return text

    def apply_code_switching(self, text: str) -> str:
        """Thay thế các thuật ngữ IT phiên âm tiếng Việt thành từ gốc tiếng Anh chuẩn xác."""
        normalized_text = text
        for pattern, replacement in self.code_switching_dict.items():
            normalized_text = re.sub(pattern, replacement, normalized_text, flags=re.IGNORECASE)
        return normalized_text

    # Tập lệnh đơn từ hợp lệ và từ đệm/nhiễu ngắn dùng để chặn utterance vô nghĩa trước NLU/LLM
    _VALID_SINGLE_COMMANDS: frozenset[str] = frozenset(
        {"dừng", "stop", "hủy", "cancel", "thoát", "chào", "hello", "recap", "summary"}
    )
    _NOISE_FILLER_TOKENS: frozenset[str] = frozenset(
        {
            "đã", "ch", "ừ", "ờ", "à", "ơ", "ồ", "ừm", "ờm", "ừa", "hả", "hử",
            "ha", "hì", "hừ", "hứ", "ạ", "dạ", "vâng", "bạn", "hãy", "này",
            "ơi", "nhé", "nha", "nhá", "ok", "oke", "thì", "mà", "là", "và",
            "của", "cho", "với", "ở", "tôi", "mình", "em", "anh", "chị",
        }
    )

    @classmethod
    def is_noise_or_meaningless_utterance(cls, text: str) -> bool:
        """Nhận diện câu nhiễu cực ngắn / từ đệm vô nghĩa (vd: 'Đã', 'Ch.', 'Hừ hứ hứ.', 'Bạn hãy.')."""
        words = re.findall(r"\w+", text.lower())
        if not words:
            return True
        if len(words) == 1:
            w = words[0]
            if w in cls._VALID_SINGLE_COMMANDS:
                return False
            return w in cls._NOISE_FILLER_TOKENS or len(w) < 4
        if all(w in cls._NOISE_FILLER_TOKENS for w in words):
            return True
        return len(set(words)) == 1 and len(words[0]) <= 3

    @staticmethod
    def clean_asr_hallucinations(text: str) -> str:
        """Loại bỏ các chuỗi bịa chữ / lặp từ đặc trưng của Whisper khi gặp nhiễu hoặc lát ngắn."""
        if not text or not text.strip():
            return ""
        cleaned = text.strip()
        # Gỡ cụm lặp kiểu "of. of. of.", "ofc", "Unk", hoặc chuỗi dấu chấm dài "...."
        cleaned = re.sub(r"(?:^|\s)(?:of[.,]?|ofc|unk)\b(?=[.,!\s]|$)", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\.{2,}", ".", cleaned)
        cleaned = re.sub(r"(?:[.,!?;:]\s*){2,}", ". ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")
        if not cleaned:
            return ""
        # Chặn trường hợp Whisper lặp lại nguyên văn hoặc đầu chuỗi initial_prompt khi gặp nhiễu/im lặng
        low = cleaned.lower()
        prompt_prefix_match = re.match(
            r"^cuộc họp kỹ thuật hệ thống room(?:\s*v2\.0)?(?:[:,\s-]*)(.*)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if prompt_prefix_match:
            remainder = prompt_prefix_match.group(1).strip(" .,:;-")
            prompt_vocab_tail = (
                "kiến trúc microservices, grpc, api, hybrid edge, rag, vram, rtx 3050, "
                "jira, deadline, speaker 1, speaker 2, speaker 3, phowhisper, phobert, qwen2.5"
            )
            if not remainder or prompt_vocab_tail.startswith(remainder.lower()):
                return ""
            cleaned = remainder
            low = cleaned.lower()

        # Gỡ một số mẫu boilerplate Whisper hay bịa khi gặp khoảng lặng
        hallucinated_tails = (
            "thì thị trường sẽ tạm dừng thành công",
            "hãy đăng ký kênh để không bỏ lỡ",
            "cảm ơn các bạn đã theo dõi",
        )
        for tail in hallucinated_tails:
            if low == tail:
                return ""
        return f"{cleaned}." if not cleaned.endswith((".", "?", "!")) and len(cleaned.split()) >= 2 else cleaned

    def _run_whisper_decode(
        self,
        audio_np: np.ndarray,
        beam_size: int = 3,
        use_vad: bool = True,
    ) -> str:
        """Giải mã PhoWhisper với cấu hình chống hallucination (có fallback nếu thiếu VAD asset)."""
        if self.model is None or len(audio_np) == 0:
            return ""
        base_kwargs: dict[str, Any] = {
            "language": "vi",
            "beam_size": beam_size,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
            "compression_ratio_threshold": 2.2,
            "repetition_penalty": 1.15,
        }
        if self.initial_prompt:
            base_kwargs["initial_prompt"] = self.initial_prompt
        if use_vad:
            try:
                segments, _ = self.model.transcribe(
                    audio_np,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 220},
                    **base_kwargs,
                )
                return " ".join(seg.text.strip() for seg in segments if seg.text.strip())
            except Exception as vad_exc:
                logger.debug(f"[Module 3] Fallback vad_filter=False ({vad_exc})")

        segments, _ = self.model.transcribe(audio_np, vad_filter=False, **base_kwargs)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip())

    def transcribe_streaming_chunk(
        self,
        audio_chunk_16k: np.ndarray,
        is_speech_final: bool = False,
    ) -> tuple[str, str]:
        """
        Xử lý từng audio chunk streaming từ Module 1 (tương thích API chunk/overlap chuẩn).
        Returns:
            committed_text (str): Đoạn văn bản đã được khóa cố định (Committed)
            hypothesis_text (str): Toàn bộ câu đang nhận diện (Hypothesis)
        """
        # 1. Ghép nối audio chunk mới vào bộ đệm ngữ cảnh
        self.context_buffer = np.append(self.context_buffer, audio_chunk_16k)

        # Nếu chưa đủ độ dài tối thiểu 0.5s và chưa kết thúc câu thì chưa giải mã
        if len(self.context_buffer) < 8000 and not is_speech_final:
            return self.committed_text, (
                self.committed_text + (" " if self.committed_text else "") + self.unconfirmed_text
            ).strip()

        # 2. Suy luận qua mô hình (Giả lập nếu mô hình rỗng, chạy thật nếu có)
        if self.model is not None:
            raw_hypothesis = self._run_whisper_decode(
                self.context_buffer,
                beam_size=self.beam_size if not is_speech_final else 3,
                use_vad=True,
            )
            raw_hypothesis = self.clean_asr_hallucinations(raw_hypothesis)
        else:
            raw_hypothesis = (
                "Tôi muốn đì ploi cái sụt áp bi ai này lên bét en để sửa bấc"
                if not is_speech_final
                else "Tôi muốn deploy cái source code API này lên backend để sửa bug."
            )

        # 3. Chuẩn hóa văn bản và xử lý Code-switching
        raw_hypothesis = self.normalize_vietnamese_text(raw_hypothesis)
        raw_hypothesis = self.apply_code_switching(raw_hypothesis)

        # 4. Khi người nói kết thúc câu -> Flush toàn bộ bộ đệm
        if is_speech_final:
            final_text = (self.committed_text + " " if self.committed_text else "") + raw_hypothesis
            final_text = self.normalize_vietnamese_text(final_text)

            self.committed_text = ""
            self.unconfirmed_text = ""
            self.context_buffer = np.array([], dtype=np.float32)

            return final_text, final_text

        # 5. Áp dụng Local Agreement Prefix Alignment (CHỈ đối chiếu khi đã có giả thuyết bước trước)
        prev_unconfirmed = self.unconfirmed_text
        if not prev_unconfirmed:
            self.unconfirmed_text = raw_hypothesis
        else:
            lcp = self.longest_common_prefix(prev_unconfirmed, raw_hypothesis)
            if lcp:
                self.committed_text = (self.committed_text + " " if self.committed_text else "") + lcp
                self.committed_text = self.normalize_vietnamese_text(self.committed_text)
                self.unconfirmed_text = raw_hypothesis[len(lcp) :].strip()
            else:
                self.unconfirmed_text = raw_hypothesis

        # Duy trì Overlap Buffer
        if len(self.context_buffer) > self.overlap_samples:
            self.context_buffer = self.context_buffer[-self.overlap_samples :]

        full_hypothesis = (self.committed_text + " " if self.committed_text else "") + self.unconfirmed_text
        return self.committed_text, full_hypothesis.strip()

    # ------------------------------------------------------------------
    # EventBus integration (Growing-Buffer Partial + Full-Utterance Final)
    # ------------------------------------------------------------------
    def start_listening(self) -> None:
        """Kích hoạt trạng thái lắng nghe cho lượt hội thoại mới và đặt lại bộ đệm."""
        self._listening = True
        self._has_spoken_in_turn = False
        self._speech_frames_in_turn = 0
        self._silence_frames_after_speech = 0
        self._preroll_buffer.clear()
        self._audio_buffer.clear()
        self._new_samples_since_partial = 0
        self._confirmed_prefix = ""
        self.context_buffer = np.array([], dtype=np.float32)
        self.committed_text = ""
        self.unconfirmed_text = ""

    async def _on_wake_word(self, _payload: WakeWordPayload | None = None) -> None:
        """Bật chế độ lắng nghe khi phát hiện wake-word (chống reset trùng lặp)."""
        if self._listening or self._gate_locked:
            logger.debug("[Module 3] Đang lắng nghe hoặc cổng đang khóa, bỏ qua wake-word trùng.")
            return
        self.start_listening()
        logger.info("[Module 3] 👂 Listening started.")

    async def _on_audio_gate_control(self, payload: Any) -> None:
        """Đồng bộ khóa/mở ASR theo trạng thái Pipeline để không thu lại âm thanh loa."""
        if not isinstance(payload, dict):
            return
        asr_enabled = payload.get("asr_enabled")
        if asr_enabled is False:
            self._gate_locked = True
            self._listening = False
            self._has_spoken_in_turn = False
            self._speech_frames_in_turn = 0
            self._silence_frames_after_speech = 0
        elif asr_enabled is True:
            self._gate_locked = False

    async def _on_reset(self, _payload: object | None = None) -> None:
        """Reset trạng thái về idle."""
        self._gate_locked = False
        self._listening = False
        self._has_spoken_in_turn = False
        self._speech_frames_in_turn = 0
        self._silence_frames_after_speech = 0
        self._preroll_buffer.clear()
        self._audio_buffer.clear()
        self._new_samples_since_partial = 0
        self._confirmed_prefix = ""
        self.context_buffer = np.array([], dtype=np.float32)
        self.committed_text = ""
        self.unconfirmed_text = ""
        logger.info("[Module 3] Reset to idle.")

    async def _on_audio_chunk(self, payload: AudioChunkPayload) -> None:
        """Tích lũy toàn bộ âm thanh câu nói (growing buffer) và tự động chốt câu khi im lặng."""
        if not self._listening:
            return

        chunk_np = np.frombuffer(payload.audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if len(chunk_np) == 0:
            return

        if not self._has_spoken_in_turn:
            if not payload.is_speech:
                self._preroll_buffer.append(chunk_np)
                return
            self._has_spoken_in_turn = True
            self._speech_frames_in_turn = 0
            self._silence_frames_after_speech = 0
            # Đẩy pre-roll ngay trước âm tiết đầu tiên để không bị cụt phụ âm mở đầu
            while self._preroll_buffer:
                self._audio_buffer.append(self._preroll_buffer.popleft())

        # Tích lũy liên tục cả khoảng ngắt hơi ngắn trong câu giúp PhoWhisper giữ ngữ cảnh tự nhiên
        self._audio_buffer.append(chunk_np)

        if payload.is_speech:
            self._speech_frames_in_turn += 1
            self._silence_frames_after_speech = 0
            self._new_samples_since_partial += len(chunk_np)
        else:
            self._silence_frames_after_speech += 1
            if self._speech_frames_in_turn < self.MIN_SPEECH_FRAMES_BEFORE_EOS:
                if self._silence_frames_after_speech >= self.WAKEWORD_TAIL_RESET_SILENCE_FRAMES:
                    # Xả âm đuôi wake-word / hít hơi đầu lượt để tránh ngắt câu giả, vẫn giữ _listening mở
                    self._audio_buffer.clear()
                    self._new_samples_since_partial = 0
                    self._has_spoken_in_turn = False
                    self._speech_frames_in_turn = 0
                    self._silence_frames_after_speech = 0
                return
            if self._silence_frames_after_speech >= self.END_OF_SPEECH_SILENCE_FRAMES:
                logger.info(
                    f"[Module 3] Phát hiện kết thúc câu nói sau {self._silence_frames_after_speech} "
                    "frame khoảng lặng -> Tự động finalize() toàn câu."
                )
                await self.finalize(forced=False)
                return

        total_sec = sum(len(c) for c in self._audio_buffer) / self.sample_rate
        if total_sec >= self.MAX_BUFFER_SEC:
            await self.finalize(forced=True)
            return

        if payload.is_speech and (self._new_samples_since_partial / self.sample_rate) >= self.MIN_BUFFER_SEC:
            self._new_samples_since_partial = 0
            await self._transcribe_growing_partial()

    def _decode_full_window(self, audio_np: np.ndarray, beam_size: int) -> str:
        """Chạy giải mã trọn cửa sổ ngữ cảnh, chuẩn hóa chính tả IT và lọc nhiễu Whisper."""
        if self.model is not None:
            raw = self._run_whisper_decode(audio_np, beam_size=beam_size, use_vad=True)
            raw = self.clean_asr_hallucinations(raw)
        else:
            raw = (
                "Tôi muốn đì ploi cái sụt áp bi ai này lên bét en để sửa bấc"
                if beam_size <= 1
                else "Tôi muốn deploy cái source code API này lên backend để sửa bug."
            )
        normalized = self.apply_code_switching(self.normalize_vietnamese_text(raw))
        return self.normalize_vietnamese_text(normalized)

    async def _transcribe_growing_partial(self) -> None:
        """Cập nhật phụ đề live (partial) trên toàn bộ câu đã nói tới hiện tại."""
        if not self._listening or not self._audio_buffer:
            return
        max_partial_samples = int(16.0 * self.sample_rate)
        full_np = np.concatenate(self._audio_buffer)
        if len(full_np) < int(0.5 * self.sample_rate):
            return
        if len(full_np) > max_partial_samples:
            full_np = full_np[-max_partial_samples:]

        loop = asyncio.get_running_loop()
        display_text = await loop.run_in_executor(None, self._decode_full_window, full_np, 1)
        if not display_text.strip() or not self._listening:
            return

        payload = TranscriptPayload(
            session_id=self.session_id,
            text=display_text,
            is_final=False,
            language="vi",
        )
        await self.bus.publish(EventChannel.TRANSCRIPT, payload)
        logger.debug(f"[Module 3] Transcript(partial): {display_text}")

    async def _transcribe(self, is_final: bool = False) -> None:
        """Giải mã trọn vẹn utterance trên EventBus (tương thích cả mock & real Whisper)."""
        if is_final:
            await self.finalize(forced=True)
        else:
            await self._transcribe_growing_partial()

    def _align_prefix(self, new_text: str) -> str:
        if not self._confirmed_prefix:
            return new_text
        if new_text.startswith(self._confirmed_prefix):
            return new_text
        self._confirmed_prefix = ""
        return new_text

    async def finalize(self, forced: bool = True) -> None:
        """Giải mã toàn bộ câu nói hoàn chỉnh với beam=3 và phát TranscriptPayload(is_final=True)."""
        if not self._listening:
            return

        display_text = ""
        if self._audio_buffer:
            full_np = np.concatenate(self._audio_buffer)
            dur_sec = len(full_np) / float(self.sample_rate)
            rms = float(np.sqrt(np.mean(full_np ** 2))) if len(full_np) > 0 else 0.0
            if dur_sec >= self.MIN_FINAL_UTTERANCE_SEC and rms >= 0.005:
                loop = asyncio.get_running_loop()
                display_text = await loop.run_in_executor(None, self._decode_full_window, full_np, 3)

        self._audio_buffer.clear()
        self._preroll_buffer.clear()
        self._new_samples_since_partial = 0
        self.committed_text = ""
        self.unconfirmed_text = ""
        self.context_buffer = np.array([], dtype=np.float32)

        if display_text.strip() and self.is_noise_or_meaningless_utterance(display_text):
            logger.info(
                f"[Module 3] Bỏ qua câu nhiễu ngắn vô nghĩa: '{display_text.strip()}' (forced={forced})"
            )
            display_text = ""

        if display_text.strip():
            self._listening = False
            self._has_spoken_in_turn = False
            self._speech_frames_in_turn = 0
            self._silence_frames_after_speech = 0
            payload = TranscriptPayload(
                session_id=self.session_id,
                text=display_text.strip(),
                is_final=True,
                language="vi",
            )
            await self.bus.publish(EventChannel.TRANSCRIPT, payload)
            logger.info(f"[Module 3] Transcript(FINAL): {display_text.strip()}")
        else:
            # Nếu chỉ là nhiễu ngắn giữa lúc chờ nghe thì giữ _listening mở để người dùng nói tiếp
            self._has_spoken_in_turn = False
            self._speech_frames_in_turn = 0
            self._silence_frames_after_speech = 0
            if forced:
                self._listening = False


# Alias tương thích ngược với hệ thống
StreamingTranscriber = Module3VietnameseStreamingASR
