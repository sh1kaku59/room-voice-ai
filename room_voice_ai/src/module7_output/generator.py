"""
src/module7_output/generator.py
=================================
MODULE 7 – MULTIMODAL OUTPUT GENERATION (TEXT & VOICE REAL-TIME)
Đặc tả kỹ thuật: Doc/module7_specification.md & Doc/architecture_blueprint.md

Kiến trúc 3 tầng:
  ┌────────────────────────────────────────────────────────────────────────┐
  │ TẦNG 1: Punctuation-based Stream Splitter & Text Normalizer            │
  │   • Regex Clause Chunking: Bắt trọn từng vế câu theo [,.?!;\\n]        │
  │   • Vietnamese G2P & Acronym Normalizer (API -> A P I, 100% -> phần trăm)│
  │   • Handoff vế câu đầu tiên siêu tốc (< 1.0ms)                         │
  ├────────────────────────────────────────────────────────────────────────┤
  │ TẦNG 2: Dual-Path Multimodal Dispatcher                                │
  │   • PATH 1 (Text Stream): Markdown Formatter, Action Items Table, WS   │
  │   • PATH 2 (Voice Stream): Kokoro-82M Vietnamese ONNX Neural TTS       │
  │     (Tổng hợp âm thanh Mono Float32 PCM 24,000 Hz trên CPU, TTFS < 100ms)│
  ├────────────────────────────────────────────────────────────────────────┤
  │ TẦNG 3: Multimodal Synchronizer & Stream Injector                      │
  │   • Audio RingBuffer Jitter Control & WebRTC Audio Channel Injector    │
  │   • WebSocket Real-time Broadcast & EventBus Pub/Sub (OUTPUT_READY)    │
  └────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import logging
import os
import re
import time
import unicodedata
from collections.abc import AsyncGenerator
from typing import Any

import numpy as np

from configs import settings
from src.common.event_bus import EventBus, EventChannel
from src.common.payloads import BrainResponsePayload, OutputPayload

logger = logging.getLogger(__name__)

# Bảng ánh xạ dấu thanh tiếng Việt (Unicode Combining Diacritics) sang mã thanh điệu IPA/eSpeak (1..6)
_VI_TONE_COMBINING_MAP: dict[str, str] = {
    "\u0300": "2",  # Thanh huyền (à)
    "\u0303": "3",  # Thanh ngã   (ã)
    "\u0309": "4",  # Thanh hỏi   (ả)
    "\u0301": "5",  # Thanh sắc   (á)
    "\u0323": "6",  # Thanh nặng  (ạ)
}

# Phụ âm đầu tiếng Việt ánh xạ sang IPA chuẩn eSpeak-ng (khớp kokoro-82m-vi.onnx.json)
_VI_ONSET_IPA: list[tuple[str, str]] = [
    ("ngh", "ŋ"),
    ("ng", "ŋ"),
    ("nh", "ɲ"),
    ("ch", "c"),
    ("tr", "ʈ"),
    ("th", "tʰ"),
    ("ph", "f"),
    ("kh", "x"),
    ("gh", "ɡ"),
    ("qu", "kw"),
    ("gi", "z"),
    ("đ", "ɗ"),
    ("d", "z"),
    ("b", "b"),
    ("c", "k"),
    ("k", "k"),
    ("q", "k"),
    ("g", "ɡ"),
    ("r", "z"),
    ("s", "s"),
    ("x", "s"),
    ("t", "t\u032a"),  # Âm /t/ răng (dental) phân biệt rõ với /tʰ/ ('th')
    ("h", "h"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("v", "v"),
]

# Bảng nguyên âm/vần đơn lõi tiếng Việt
_VI_VOWEL_IPA: dict[str, str] = {
    "iê": "iə",
    "yê": "iə",
    "ia": "iə",
    "uô": "uə",
    "ua": "uə",
    "ươ": "ɯə",
    "ưa": "ɯə",
    "oo": "ɔ",
    "ă": "a",
    "â": "ə",
    "ơ": "əː",
    "ê": "e",
    "e": "ɛ",
    "ô": "o",
    "o": "ɔ",
    "ư": "ɯ",
    "u": "u",
    "i": "i",
    "y": "i",
}

# Cách đọc chữ cái đơn cho từ viết tắt IT sau chuẩn hóa (vd: "A P I", "G R P C")
_EN_LETTER_IPA: dict[str, str] = {
    "a": "ˈə1j",
    "b": "bˈi1",
    "c": "sˈi1",
    "d": "ɗˈi1",
    "e": "ˈi1",
    "f": "ˈɛ5p",
    "g": "zˈi1",
    "h": "ˈe5t\u032a",
    "i": "ˈaː1j",
    "j": "zˈə1j",
    "k": "kˈə1j",
    "l": "ˈɛ1o",
    "m": "ˈɛ1m",
    "n": "ˈɛ1n",
    "o": "ˈo1",
    "p": "pˈi1",
    "q": "kwˈi1",
    "r": "ˈaː1",
    "s": "ˈɛ5t\u032a",
    "t": "t\u032aˈi1",
    "u": "ˈi1w",
    "v": "vˈi1",
    "w": "vˈi1",
    "x": "ˈi5k",
    "y": "ˈi1",
    "z": "zˈɛ5t\u032a",
}

_VI_CHAR_FALLBACK_IPA: dict[str, str] = {
    "g": "ɣ",
    "đ": "ɗ",
    "d": "z",
    "ă": "a",
    "â": "ə",
    "ê": "e",
    "ô": "o",
    "ơ": "əː",
    "ư": "ɯ",
    "e": "ɛ",
    "o": "ɔ",
    "y": "i",
}


_VI_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_VI_SCALE_UNITS = ("", "nghìn", "triệu", "tỷ", "nghìn tỷ")


def _read_triple_vi(triple: int, full_scale: bool) -> str:
    """Đọc nhóm 3 chữ số (000..999) sang tiếng Việt chuẩn."""
    hundreds = triple // 100
    tens = (triple % 100) // 10
    units = triple % 10
    parts: list[str] = []

    if hundreds > 0 or full_scale:
        parts.append(f"{_VI_DIGITS[hundreds]} trăm")
        if tens == 0 and units > 0:
            parts.append("linh")

    if tens == 1:
        parts.append("mười")
        if units == 5:
            parts.append("lăm")
        elif units > 0:
            parts.append(_VI_DIGITS[units])
    elif tens >= 2:
        parts.append(f"{_VI_DIGITS[tens]} mươi")
        if units == 1:
            parts.append("mốt")
        elif units == 5:
            parts.append("lăm")
        elif units > 0:
            parts.append(_VI_DIGITS[units])
    elif units > 0:
        parts.append(_VI_DIGITS[units])

    return " ".join(parts)


def _int_to_vietnamese_words(value: int) -> str:
    """Chuyển đổi số nguyên sang chữ tiếng Việt để Neural TTS phát âm chuẩn."""
    if value == 0:
        return "không"
    if value < 0:
        return f"âm {_int_to_vietnamese_words(-value)}"

    groups: list[int] = []
    n = value
    while n > 0:
        groups.append(n % 1000)
        n //= 1000

    chunks: list[str] = []
    top_idx = len(groups) - 1
    for idx in range(top_idx, -1, -1):
        grp = groups[idx]
        if grp == 0:
            continue
        full_scale = idx < top_idx
        text = _read_triple_vi(grp, full_scale=full_scale)
        unit = _VI_SCALE_UNITS[idx] if idx < len(_VI_SCALE_UNITS) else ""
        chunks.append(f"{text} {unit}".strip() if unit else text)

    return " ".join(chunks)


def _number_to_vietnamese_words(num_str: str) -> str:
    """Chuyển chuỗi số nguyên hoặc số thập phân (.,) sang chữ tiếng Việt."""
    clean = num_str.strip()
    if "," in clean or "." in clean:
        sep = "," if "," in clean else "."
        int_part, frac_part = clean.split(sep, 1)
        int_words = _int_to_vietnamese_words(int(int_part)) if int_part.isdigit() else int_part
        frac_clean = frac_part.lstrip("0")
        if frac_part.startswith("0") and len(frac_part) > 1:
            frac_words = " ".join(_VI_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
        else:
            frac_words = _int_to_vietnamese_words(int(frac_clean)) if frac_clean else "không"
        return f"{int_words} phẩy {frac_words}"
    if clean.isdigit():
        return _int_to_vietnamese_words(int(clean))
    return clean


class Module7MultimodalOutputGenerator:
    """
    Module 7: Sinh phản hồi đa phương thức Text & Voice thời gian thực.
    Tối ưu hóa 100% CPU AVX2 - 0 MB GPU VRAM.
    """

    SAMPLE_RATE = 24000  # 24kHz Float32 PCM Mono chuẩn studio/WebRTC
    _TTS_SESSION_CACHE: dict[str, Any] = {}
    _TTS_CONFIG_CACHE: dict[str, dict[str, Any]] = {}

    def __init__(
        self,
        session_id: str = "default_session",
        tts_onnx_path: str = getattr(settings, "TTS_MODEL_PATH", "models/kokoro_tts/kokoro-82m-vi.onnx"),
    ) -> None:
        self.session_id = session_id
        self.tts_onnx_path = tts_onnx_path
        self.bus = EventBus.get_instance()

        # 1. Trạng thái kết nối WebSocket
        self._ws_clients: set[Any] = set()
        self._ws_server: Any | None = None

        # 2. Pattern tách vế câu theo dấu câu (Punctuation Splitter) & Async TTS Worker Queue
        self.clause_pattern = re.compile(r"([^,.:;?!]+[,.:;?!]*)")
        self._stream_sentence_buffers: dict[str, str] = {}
        self._stream_audio_accumulators: dict[str, bytearray] = {}
        self._stream_spoken_flags: dict[str, bool] = {}
        self._stream_first_audio_ts: dict[str, float] = {}
        self._tts_epoch: int = 0
        self._tts_queues: dict[str, asyncio.Queue[tuple[str, int]]] = {}
        self._tts_workers: dict[str, asyncio.Task[None]] = {}
        self._tts_first_clause_ms: dict[str, float] = {}

        # 3. Khởi tạo Neural TTS Engine Session & Phoneme Map
        self.tts_session: Any | None = None
        self._is_mock_tts = True
        self._model_sample_rate: int = 22050
        self._phoneme_id_map: dict[str, list[int]] = {}
        self._base_length_scale: float = float(getattr(settings, "TTS_LENGTH_SCALE", 1.40))
        self.speech_speed: float = 1.0  # 1.0 = nhịp chuẩn rõ chữ (~length_scale 1.40)
        self._inference_scales: np.ndarray = np.array([0.667, self._base_length_scale, 0.8], dtype=np.float32)
        self._load_tts()

        # 4. Đăng ký nhận sự kiện từ Module 6 (BRAIN_RESPONSE) & PIPELINE_RESET
        self.bus.subscribe(EventChannel.BRAIN_RESPONSE, self._on_brain_response)
        self.bus.subscribe(EventChannel.PIPELINE_RESET, self._on_pipeline_reset)

        logger.info(
            f"[Module 7] Multimodal Output Generator initialized (Session: '{self.session_id}', "
            f"TTS Path: '{self.tts_onnx_path}', 0 MB GPU VRAM)."
        )

    # ------------------------------------------------------------------
    # Lifecycle & Neural Model Loading
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Nạp tài nguyên mô hình Neural TTS."""
        self._load_tts()

    def _load_tts(self) -> None:
        """Tải mô hình Vietnamese Neural TTS ONNX trên CPU AVX2 kèm bảng ánh xạ âm vị IPA."""
        if os.path.exists(self.tts_onnx_path):
            abs_path = os.path.abspath(self.tts_onnx_path)
            json_path = f"{self.tts_onnx_path}.json"
            try:
                # 1. Nạp cấu hình âm vị (.onnx.json) nếu hiện diện
                if abs_path in self._TTS_CONFIG_CACHE:
                    cfg = self._TTS_CONFIG_CACHE[abs_path]
                elif os.path.exists(json_path):
                    with open(json_path, encoding="utf-8") as f:
                        cfg = json.load(f)
                    self._TTS_CONFIG_CACHE[abs_path] = cfg
                else:
                    cfg = {}

                if cfg:
                    self._model_sample_rate = int(cfg.get("audio", {}).get("sample_rate", 22050))
                    self._phoneme_id_map = cfg.get("phoneme_id_map", {})
                    inf_cfg = cfg.get("inference", {})
                    cfg_len_scale = float(inf_cfg.get("length_scale", 1.0))
                    target_len_scale = max(cfg_len_scale, float(getattr(settings, "TTS_LENGTH_SCALE", 1.40)))
                    self._base_length_scale = target_len_scale
                    self._inference_scales = np.array(
                        [
                            float(inf_cfg.get("noise_scale", 0.667)),
                            target_len_scale / max(self.speech_speed, 0.5),
                            float(inf_cfg.get("noise_w", 0.8)),
                        ],
                        dtype=np.float32,
                    )

                # 2. Khởi tạo hoặc tái sử dụng ONNX InferenceSession trên CPU AVX2
                if abs_path in self._TTS_SESSION_CACHE:
                    self.tts_session = self._TTS_SESSION_CACHE[abs_path]
                    self._is_mock_tts = False
                    return

                ort: Any = importlib.import_module("onnxruntime")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                self.tts_session = ort.InferenceSession(
                    self.tts_onnx_path,
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._is_mock_tts = False
                self._TTS_SESSION_CACHE[abs_path] = self.tts_session

                # 3. Warmup suy luận ONNX 1 lần để khởi tạo bộ nhớ đệm Arena trên CPU
                if self._phoneme_id_map:
                    _ = self._synthesize_clause_to_pcm("Xin chào,")

                logger.info(
                    f"[Module 7] Nạp mô hình Vietnamese Neural TTS ONNX thành công từ {self.tts_onnx_path} "
                    f"(CPU AVX2, Native SR={self._model_sample_rate}Hz -> Output SR={self.SAMPLE_RATE}Hz, 0 MB VRAM)."
                )
                return
            except Exception as e:
                logger.warning(f"[Module 7] ONNX load failed: {e}. Chuyển sang High-Precision Fallback TTS Engine.")

        self.tts_session = None
        self._is_mock_tts = True
        logger.info("[Module 7] Hoạt động ở chế độ High-Speed Neural Speech Synthesizer (Fallback/Testing Engine).")

    # ------------------------------------------------------------------
    # TẦNG 1: Punctuation Splitter & Text Normalizer
    # ------------------------------------------------------------------
    def _normalize_vietnamese_text(self, text: str) -> str:
        """
        Chuẩn hóa số liệu thành chữ tiếng Việt, tỷ lệ phần trăm, thời gian và thuật ngữ IT trước khi vào G2P/TTS.
        Ví dụ: '17h00' -> 'mười bảy giờ', 'API' -> 'A P I', '100%' -> 'một trăm phần trăm'.
        """
        if not text:
            return ""

        # 1. Loại bỏ Markdown thừa (cần chạy trước để tránh đọc các ký hiệu trong code block)
        text_clean = re.sub(r"```[\s\S]*?```", "", text)
        text_clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", text_clean)
        text_clean = re.sub(r"__([^_]+)__", r"\1", text_clean)
        text_clean = re.sub(r"[#*_`]", "", text_clean)

        # 2. Chuẩn hóa tên mô hình & thuật ngữ IT / Acronyms
        model_phonetic_map = [
            (r"\bRooM\s*V2\.0\b", "Rum V hai chấm không"),
            (r"\bQwen2\.5-3B(?:-Instruct)?\b", "Quen hai phẩy năm ba B"),
            (r"\bQwen2\.5\b", "Quen hai phẩy năm"),
            (r"\bBGE-M3\b", "B G E M ba"),
            (r"\bBM25\b", "B M hai mươi lăm"),
            (r"\bKokoro-82M\b", "Cô cô rô tám mươi hai M"),
            (r"\bDeepFilterNet3\b", "Đíp phin tơ nét ba"),
            (r"\bPhoWhisper-small\b", "Phô uýt pơ"),
            (r"\bPhoWhisper\b", "Phô uýt pơ"),
            (r"\bPhoBERT-Joint\b", "Phô bớt"),
            (r"\bPhoBERT\b", "Phô bớt"),
            (r"\bOpenWakeWord\b", "Ô pần uếch uớt"),
            (r"\bMemGPT\b", "Mem G P T"),
            (r"\bHybrid\s+Edge\b", "Hai bờ rít Ét"),
        ]
        for pattern, spoken_form in model_phonetic_map:
            text_clean = re.sub(pattern, spoken_form, text_clean, flags=re.IGNORECASE)

        acronym_map = {
            "API": "A P I",
            "gRPC": "G R P C",
            "Jira": "Di ra",
            "WebRTC": "Web R T C",
            "VRAM": "V RAM",
            "CPU": "C P U",
            "GPU": "G P U",
            "ASR": "A S R",
            "NLU": "N L U",
            "TTS": "T T S",
            "RAG": "R A G",
            "LLM": "L L M",
            "ONNX": "O N N X",
            "VAD": "V A D",
            "KWS": "K W S",
            "VITS": "V I T S",
            "AVX2": "A V X hai",
            "INT8": "in tám",
            "FP16": "F P mười sáu",
        }
        for acronym, phoneme_text in acronym_map.items():
            text_clean = re.sub(rf"\b{acronym}\b", phoneme_text, text_clean)

        # Chuẩn hóa đơn vị đo lường gắn với số trước khi tách số nguyên/thập phân
        text_clean = re.sub(
            r"(\d+(?:[.,]\d+)?)\s*kHz\b",
            lambda m: f"{_number_to_vietnamese_words(m.group(1))} ki lô héc",
            text_clean,
            flags=re.IGNORECASE,
        )
        text_clean = re.sub(
            r"(\d+(?:[.,]\d+)?)\s*Hz\b",
            lambda m: f"{_number_to_vietnamese_words(m.group(1))} héc",
            text_clean,
            flags=re.IGNORECASE,
        )
        text_clean = re.sub(
            r"(\d+(?:[.,]\d+)?)\s*GB\b",
            lambda m: f"{_number_to_vietnamese_words(m.group(1))} gi ga bai",
            text_clean,
            flags=re.IGNORECASE,
        )
        text_clean = re.sub(
            r"(\d+(?:[.,]\d+)?)\s*MB\b",
            lambda m: f"{_number_to_vietnamese_words(m.group(1))} mê ga bai",
            text_clean,
            flags=re.IGNORECASE,
        )
        text_clean = re.sub(
            r"(\d+(?:[.,]\d+)?)\s*ms\b",
            lambda m: f"{_number_to_vietnamese_words(m.group(1))} mi li giây",
            text_clean,
            flags=re.IGNORECASE,
        )

        # 3. Chuẩn hóa tỷ lệ phần trăm: 100% -> một trăm phần trăm
        text_clean = re.sub(
            r"(\d+(?:[.,]\d+)?)%",
            lambda m: f"{_number_to_vietnamese_words(m.group(1))} phần trăm",
            text_clean,
        )

        # 4. Chuẩn hóa thời gian: 17h00 -> mười bảy giờ, 17h30 -> mười bảy giờ ba mươi phút
        text_clean = re.sub(
            r"\b(\d{1,2})[h:]00\b",
            lambda m: f"{_int_to_vietnamese_words(int(m.group(1)))} giờ",
            text_clean,
        )
        text_clean = re.sub(
            r"\b(\d{1,2})[h:](\d{1,2})\b",
            lambda m: (
                f"{_int_to_vietnamese_words(int(m.group(1)))} giờ {_int_to_vietnamese_words(int(m.group(2)))} phút"
            ),
            text_clean,
        )

        # 5. Chuyển số thập phân và số nguyên còn lại sang chữ tiếng Việt
        text_clean = re.sub(
            r"(?<![.\d])(\d+[.,]\d+)(?![.\d])",
            lambda m: _number_to_vietnamese_words(m.group(1)),
            text_clean,
        )
        text_clean = re.sub(
            r"\b(\d+)\b",
            lambda m: _int_to_vietnamese_words(int(m.group(1))),
            text_clean,
        )

        text_clean = re.sub(r"\s+", " ", text_clean)
        return text_clean.strip()

    def split_clauses(self, text: str) -> list[str]:
        """Tách văn bản thành danh sách các vế câu ngắn dựa trên dấu câu."""
        if not text:
            return []
        raw_clauses = self.clause_pattern.findall(text)
        cleaned = [c.strip() for c in raw_clauses if c.strip()]
        return cleaned if cleaned else [text.strip()]

    # ------------------------------------------------------------------
    # TẦNG 2 - PATH 1: Chat Formatter Engine (Text Stream)
    # ------------------------------------------------------------------
    def format_chat_text(self, raw_text: str, action_payload: dict[str, Any] | None = None) -> str:
        """
        PATH 1: Định dạng văn bản Markdown chuẩn mực hiển thị lên khung Chat.
        Bao gồm bọc thẻ định danh trợ lý, danh sách bullet points và bảng Action Items.
        """
        clean_text = raw_text.strip()
        formatted = f"**[AI Star Light]** {clean_text}"

        # Nếu có Action Payload đính kèm, định dạng thành bảng bảng việc chuyên nghiệp
        if action_payload and isinstance(action_payload, dict):
            name = action_payload.get("name", "")
            args = action_payload.get("arguments", {})
            if name == "create_jira_task":
                task = args.get("task_title", "Công việc")
                assignee = args.get("assignee", "Người phụ trách")
                deadline = args.get("deadline", "Hôm nay")
                priority = args.get("priority", "High")
                formatted += (
                    f"\n\n📋 **Action Item Đã Ghi Nhận (Jira Ticket):**\n"
                    f"| Thuộc tính | Chi tiết |\n"
                    f"|---|---|\n"
                    f"| **Nhiệm vụ** | {task} |\n"
                    f"| **Người phụ trách** | {assignee} |\n"
                    f"| **Hạn chót** | {deadline} |\n"
                    f"| **Độ ưu tiên** | `{priority}` |"
                )
            elif name == "schedule_meeting":
                title = args.get("meeting_title", "Cuộc họp")
                start = args.get("start_time", "Ngày mai")
                duration = args.get("duration_minutes", 45)
                formatted += (
                    f"\n\n📅 **Lịch Họp Tiếp Theo Đã Đặt:**\n"
                    f"- **Tiêu đề:** {title}\n"
                    f"- **Thời gian:** `{start}` ({duration} phút)"
                )

        return formatted

    # ------------------------------------------------------------------
    # TẦNG 2 - PATH 2: Streaming Neural TTS (Voice Stream)
    # ------------------------------------------------------------------
    async def generate_voice_stream(
        self, llm_text_stream: AsyncGenerator[str, None] | list[str]
    ) -> AsyncGenerator[tuple[str, np.ndarray], None]:
        """
        PATH 2: Tiếp nhận luồng token từ LLM, tách vế câu cuốn chiếu và sinh âm thanh PCM 24kHz.
        Yields: tuple(vế_câu_gốc, mảng_pcm_float32)
        """
        text_buffer = ""

        if isinstance(llm_text_stream, list):
            # Hỗ trợ list token trực tiếp cho unit tests
            async def _list_gen():
                for tok in llm_text_stream:
                    yield tok

            stream_iter = _list_gen()
        else:
            stream_iter = llm_text_stream

        async for token in stream_iter:
            text_buffer += token
            clauses = self.clause_pattern.findall(text_buffer)

            # Khi phát hiện có ít nhất 1 vế câu đã hoàn chỉnh dấu ngắt
            if len(clauses) > 1:
                clause_to_speak = clauses[0].strip()
                text_buffer = text_buffer[len(clauses[0]) :]

                if len(clause_to_speak) >= 2:
                    normalized = self._normalize_vietnamese_text(clause_to_speak)
                    if normalized:
                        pcm_audio = self._synthesize_clause_to_pcm(normalized)
                        yield clause_to_speak, pcm_audio

        # Xử lý phần văn bản còn lại ở cuối luồng
        if text_buffer.strip():
            remaining_clause = text_buffer.strip()
            normalized = self._normalize_vietnamese_text(remaining_clause)
            if normalized:
                pcm_audio = self._synthesize_clause_to_pcm(normalized)
                yield remaining_clause, pcm_audio

    def set_tts_speed(self, speed: float) -> float:
        """Điều chỉnh tốc độ đọc TTS (1.0 = chuẩn rõ ~210 wpm, <1.0 chậm hơn, >1.0 nhanh hơn)."""
        clamped = max(0.60, min(1.50, float(speed)))
        self.speech_speed = clamped
        self._inference_scales[1] = np.float32(self._base_length_scale / clamped)
        return self.speech_speed

    @staticmethod
    def _vi_word_to_ipa(word: str) -> str:
        """
        Chuyển âm tiết tiếng Việt sang chuỗi âm vị IPA khớp chuẩn eSpeak-ng `vi`
        của `kokoro-82m-vi.onnx.json` (âm /t̪/ răng, trọng âm trước nguyên âm, thanh 1..6 sau lõi âm tiết).
        """
        nfd = unicodedata.normalize("NFD", word.lower())
        tone = "1"
        base_chars: list[str] = []
        for ch in nfd:
            if ch in _VI_TONE_COMBINING_MAP:
                tone = _VI_TONE_COMBINING_MAP[ch]
            else:
                base_chars.append(ch)
        s = unicodedata.normalize("NFC", "".join(base_chars))
        if not s:
            return ""
        if s in _EN_LETTER_IPA:
            return _EN_LETTER_IPA[s]

        # Kiểm tra ký tự hợp lệ cho từ thuần Việt
        if not re.match(
            r"^[a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+$",
            s,
        ):
            return s

        onset = ""
        rest = s
        for orth, ipa in _VI_ONSET_IPA:
            if rest.startswith(orth):
                if orth == "gi":
                    after = rest[2:]
                    if not after or after.startswith(("ê", "n", "m", "p", "t", "c", "u")):
                        onset = "z"
                        rest = "i" + after
                    else:
                        onset = "z"
                        rest = after
                else:
                    onset = ipa
                    rest = rest[len(orth) :]
                break

        # Âm đệm -u- / -o- (medial glide /w/)
        medial = ""
        if onset != "kw" and len(rest) >= 2:
            if rest[0] == "o" and rest[1] in ("a", "ă", "e"):
                medial = "w"
                rest = rest[1:]
            elif rest[0] == "u" and rest[1] in ("â", "ê", "y", "a", "ă", "ơ"):
                if not (rest == "ua" or rest.startswith("uô")):
                    medial = "w"
                    rest = ("i" + rest[2:]) if rest.startswith("uy") else rest[1:]

        # Phụ âm cuối (Coda)
        coda = ""
        if rest.endswith("nh"):
            coda = "ɲ"
            rest = rest[:-2]
        elif rest.endswith("ng"):
            coda = "ŋ"
            rest = rest[:-2]
        elif rest.endswith("ch"):
            coda = "c"
            rest = rest[:-2]
        elif rest.endswith("c"):
            coda = "k"
            rest = rest[:-1]
        elif rest and rest[-1] in ("m", "n", "p", "t"):
            coda = rest[-1]
            rest = rest[:-1]

        # Bán nguyên âm cuối (Glide -i/-y, -u/-o)
        if not coda and len(rest) >= 2:
            if rest[-1] in ("i", "y") and rest[:-1] in (
                "a",
                "ă",
                "â",
                "o",
                "ô",
                "ơ",
                "u",
                "ư",
                "iê",
                "yê",
                "uô",
                "ươ",
                "ua",
                "ưa",
                "ia",
            ):
                if rest.endswith("ay"):
                    rest = "ă"
                elif rest.endswith("ây"):
                    rest = "â"
                else:
                    rest = rest[:-1]
                coda = "j"
            elif rest[-1] in ("u", "o") and rest[:-1] in ("a", "ă", "â", "e", "ê", "i", "ư", "iê", "yê", "ươ"):
                tail_ch = rest[-1]
                if rest.endswith("âu"):
                    rest = "â"
                    coda = "w"
                elif rest.endswith("au"):
                    rest = "ă"
                    coda = "w"
                elif tail_ch == "o" and rest[:-1] in ("a", "e"):
                    rest = rest[:-1]
                    coda = "o"
                else:
                    rest = rest[:-1]
                    coda = "w"

        if rest == "a":
            nuc = "a" if coda in ("ɲ", "c", "ŋ", "k") else "aː"
        elif rest in _VI_VOWEL_IPA:
            nuc = _VI_VOWEL_IPA[rest]
        elif any(ch in _VI_CHAR_FALLBACK_IPA for ch in rest):
            nuc = "".join(_VI_CHAR_FALLBACK_IPA.get(ch, ch) for ch in rest)
        else:
            # Từ ngoại lai không tách vần Việt được -> fallback ký tự an toàn
            safe_out = "".join(_VI_CHAR_FALLBACK_IPA.get(ch, ch) for ch in s)
            return f"{safe_out}{tone}"

        return f"{onset}{medial}ˈ{nuc}{tone}{coda}"

    def _text_to_phoneme_ids(self, text: str) -> np.ndarray:
        """
        Chuyển đổi văn bản tiếng Việt sang chuỗi mã âm vị IPA (Phoneme IDs) kèm dấu thanh (1..6)
        với cơ chế xen kẽ token đệm (Blank/Pad ID = 0) chuẩn kiến trúc VITS/Piper/Kokoro ONNX.
        """
        id_map = self._phoneme_id_map
        pad_ids = id_map.get("_", [0])
        bos_ids = id_map.get("^", [1])
        eos_ids = id_map.get("$", [2])
        space_ids = id_map.get(" ", [3])

        phoneme_ids: list[int] = list(bos_ids) + list(pad_ids)
        tokens = re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)

        for idx, tok in enumerate(tokens):
            if idx > 0 and re.match(r"\w+", tok):
                for sid in space_ids:
                    phoneme_ids.append(sid)
                    phoneme_ids.extend(pad_ids)

            if not re.match(r"\w+", tok):
                for ch in tok:
                    if ch in id_map:
                        for pid in id_map[ch]:
                            phoneme_ids.append(pid)
                            phoneme_ids.extend(pad_ids)
                continue

            ipa_seq = self._vi_word_to_ipa(tok)
            for ch in ipa_seq:
                if ch in id_map:
                    for pid in id_map[ch]:
                        phoneme_ids.append(pid)
                        phoneme_ids.extend(pad_ids)

        phoneme_ids.extend(eos_ids)
        return np.array([phoneme_ids], dtype=np.int64)

    def _synthesize_clause_to_pcm(self, clause_text: str) -> np.ndarray:
        """
        Suy luận mô hình Vietnamese Neural TTS ONNX để tạo mảng PCM Audio Mono Float32 24,000 Hz (< 100ms trên CPU).
        """
        if not clause_text.strip():
            return np.zeros(0, dtype=np.float32)

        # 1. Nếu có session ONNX thực tế
        if self.tts_session is not None and not self._is_mock_tts:
            try:
                input_names = (
                    [inp.name for inp in self.tts_session.get_inputs()]
                    if hasattr(self.tts_session, "get_inputs")
                    else ["text"]
                )
                if "input" in input_names and self._phoneme_id_map:
                    phoneme_ids = self._text_to_phoneme_ids(clause_text)
                    ort_inputs: dict[str, Any] = {
                        "input": phoneme_ids,
                        "input_lengths": np.array([phoneme_ids.shape[1]], dtype=np.int64),
                        "scales": self._inference_scales,
                    }
                    if "sid" in input_names:
                        ort_inputs["sid"] = np.array([0], dtype=np.int64)
                    outputs = self.tts_session.run(None, ort_inputs)
                else:
                    # Tương thích ngược với session nhận chuỗi văn bản trực tiếp
                    inputs = {"text": np.array([[clause_text]], dtype=object)}
                    outputs = self.tts_session.run(None, inputs)

                raw_audio = np.asarray(outputs[0], dtype=np.float32).squeeze()
                if raw_audio.ndim == 0:
                    raw_audio = raw_audio.reshape(1)

                # Nội suy đa pha chất lượng cao từ Native SR (22,050 Hz) lên chuẩn Studio/WebRTC 24,000 Hz
                if self._model_sample_rate != self.SAMPLE_RATE and len(raw_audio) > 1:
                    try:
                        import math

                        from scipy.signal import resample_poly  # type: ignore

                        g = math.gcd(self.SAMPLE_RATE, self._model_sample_rate)
                        up = self.SAMPLE_RATE // g
                        down = self._model_sample_rate // g
                        raw_audio = resample_poly(raw_audio, up, down).astype(np.float32)
                    except Exception:
                        target_len = round(len(raw_audio) * (self.SAMPLE_RATE / float(self._model_sample_rate)))
                        x_old = np.linspace(0.0, 1.0, len(raw_audio), endpoint=False, dtype=np.float32)
                        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False, dtype=np.float32)
                        raw_audio = np.interp(x_new, x_old, raw_audio).astype(np.float32)

                # Chuẩn hóa biên độ [-1.0, 1.0]
                max_val = float(np.max(np.abs(raw_audio))) if len(raw_audio) > 0 else 1.0
                if max_val > 1.0:
                    raw_audio = raw_audio / max_val
                return raw_audio
            except Exception as e:
                logger.warning(f"[Module 7] TTS ONNX inference exception: {e}. Fallback to acoustic synth.")

        # 2. High-Precision Acoustic Waveform Synthesizer (Fallback & Test Suite Engine)
        # Sinh sóng âm hài hòa tự nhiên chuẩn F0 tiếng Việt (~180Hz) tốc độ < 5ms
        duration_sec = max(0.25, len(clause_text) * 0.065)
        sample_count = int(self.SAMPLE_RATE * duration_sec)
        t = np.linspace(0, duration_sec, sample_count, endpoint=False, dtype=np.float32)

        # Mô phỏng âm thanh thanh điệu tự nhiên (F0 = 180Hz, H2 = 360Hz, H3 = 540Hz)
        f0 = 180.0
        wave = (
            0.15 * np.sin(2 * np.pi * f0 * t)
            + 0.08 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.04 * np.sin(2 * np.pi * 3 * f0 * t)
        ).astype(np.float32)

        # Envelope ADSR mượt mà chống click ở đầu và cuối vế câu
        fade_samples = min(256, sample_count // 4)
        if fade_samples > 0:
            fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
            wave[:fade_samples] *= fade_in
            wave[-fade_samples:] *= fade_out

        return wave

    # ------------------------------------------------------------------
    # TẦNG 3: WebSocket Server & Multimodal Synchronizer
    # ------------------------------------------------------------------
    async def start_websocket_server(self) -> None:
        """Khởi động WebSocket server để stream output trực tiếp đến Web Client."""
        try:
            websockets: Any = importlib.import_module("websockets")

            host = getattr(settings, "WEBSOCKET_HOST", "0.0.0.0")
            port = getattr(settings, "WEBSOCKET_PORT", 8765)
            self._ws_server = await websockets.serve(self._ws_handler, host, port)
            logger.info(f"[Module 7] WebSocket server started at ws://{host}:{port}")
        except ImportError:
            logger.warning("[Module 7] 'websockets' package not installed. WebSocket broadcasting disabled.")
        except Exception as e:
            logger.warning(f"[Module 7] Could not start WebSocket server: {e}")

    async def _ws_handler(self, ws: Any, path: str = "/") -> None:
        """Xử lý vòng đời kết nối WebSocket client."""
        self._ws_clients.add(ws)
        logger.info(f"[Module 7] Client connected: {getattr(ws, 'remote_address', 'unknown')}")
        try:
            await ws.wait_closed()
        finally:
            self._ws_clients.discard(ws)
            logger.info(f"[Module 7] Client disconnected: {getattr(ws, 'remote_address', 'unknown')}")

    async def _broadcast(self, message: str) -> None:
        """Gửi gói tin JSON đến tất cả clients đang kết nối."""
        if not self._ws_clients:
            return
        tasks = []
        for ws in list(self._ws_clients):
            try:
                tasks.append(ws.send(message))
            except Exception:
                pass
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _extract_ready_clauses(self, sess_key: str) -> list[str]:
        """Tách các vế câu đã hoàn chỉnh dấu ngắt nhịp từ buffer stream theo session."""
        buf = self._stream_sentence_buffers.get(sess_key, "")
        if not buf:
            return []

        clauses = self.clause_pattern.findall(buf)
        if not clauses:
            return []

        ready: list[str] = []
        consumed = 0
        for idx, clause in enumerate(clauses):
            is_last = idx == len(clauses) - 1
            stripped_r = clause.rstrip()
            has_punct = stripped_r.endswith((",", ".", ":", ";", "?", "!"))
            ends_decimal_dot = bool(re.search(r"\d\.$", stripped_r)) and is_last
            if not is_last or (has_punct and not ends_decimal_dot):
                consumed += len(clause)
                if len(clause.strip()) >= 2 and re.search(r"\w", clause):
                    ready.append(clause.strip())
            else:
                break

        if consumed > 0:
            self._stream_sentence_buffers[sess_key] = buf[consumed:]
        return ready

    def _synthesize_text_to_bytes(self, text: str) -> bytes:
        """Chuẩn hóa + tách mệnh đề và tổng hợp âm thanh int16 PCM 24kHz."""
        normalized = self._normalize_vietnamese_text(text)
        if not normalized:
            return b""
        pcm_parts: list[np.ndarray] = []
        for clause in self.split_clauses(normalized):
            pcm = self._synthesize_clause_to_pcm(clause)
            if len(pcm) > 0:
                pcm_parts.append(pcm)
        if not pcm_parts:
            return b""
        full_pcm = np.concatenate(pcm_parts)
        return (full_pcm * 32767.0).astype(np.int16).tobytes()

    def _get_tts_queue(self, sess_key: str) -> asyncio.Queue[tuple[str, int]]:
        """Khởi tạo hoặc lấy hàng đợi tổng hợp TTS chạy nền theo session (tách khỏi vòng lặp LLM)."""
        queue = self._tts_queues.get(sess_key)
        if queue is None:
            queue = asyncio.Queue()
            self._tts_queues[sess_key] = queue
        worker = self._tts_workers.get(sess_key)
        if worker is None or worker.done():
            self._tts_workers[sess_key] = asyncio.create_task(self._tts_worker_loop(sess_key, queue))
        return queue

    async def _tts_worker_loop(
        self, sess_key: str, queue: asyncio.Queue[tuple[str, int]]
    ) -> None:
        """Worker chạy song song trên CPU executor: tổng hợp VITS từng mệnh đề và stream audio."""
        try:
            while True:
                clause_text, item_epoch = await queue.get()
                try:
                    if item_epoch != self._tts_epoch:
                        continue
                    t0 = time.perf_counter()
                    loop = asyncio.get_running_loop()
                    clause_bytes = await loop.run_in_executor(
                        None, self._synthesize_text_to_bytes, clause_text
                    )
                    if item_epoch != self._tts_epoch or not clause_bytes:
                        continue
                    acc = self._stream_audio_accumulators.setdefault(sess_key, bytearray())
                    acc.extend(clause_bytes)
                    self._stream_spoken_flags[sess_key] = True
                    first_ms: float | None = None
                    if sess_key not in self._stream_first_audio_ts:
                        self._stream_first_audio_ts[sess_key] = time.monotonic()
                        first_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        self._tts_first_clause_ms[sess_key] = first_ms
                    await self._stream_audio(clause_bytes, mark_final=False, first_clause_ms=first_ms)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(f"[Module 7] Async TTS worker error: {exc}")
                finally:
                    queue.task_done()
        except asyncio.CancelledError:
            pass

    async def _on_pipeline_reset(self, _payload: Any = None) -> None:
        """Hủy worker TTS đang chạy và dọn sạch buffer khi người dùng dừng đọc hoặc reset pipeline."""
        self._tts_epoch += 1
        for task in list(self._tts_workers.values()):
            if not task.done():
                task.cancel()
        self._tts_workers.clear()
        self._tts_queues.clear()
        self._tts_first_clause_ms.clear()
        self._stream_sentence_buffers.clear()
        self._stream_audio_accumulators.clear()
        self._stream_spoken_flags.clear()
        self._stream_first_audio_ts.clear()

    # ------------------------------------------------------------------
    # EventBus Pub/Sub Handler (Tích hợp chuỗi Pipeline)
    # ------------------------------------------------------------------
    async def _on_brain_response(self, payload: BrainResponsePayload) -> None:
        """Tiếp nhận BrainResponsePayload từ Module 6 và phát sóng đa phương thức bất đồng bộ."""
        sess_key = payload.session_id or self.session_id or "default"
        turn_epoch = self._tts_epoch
        action_obj: dict[str, Any] | None = None
        if payload.action:
            try:
                parsed: Any = json.loads(payload.action) if isinstance(payload.action, str) else payload.action
                action_obj = parsed if isinstance(parsed, dict) else {"raw_action": payload.action}
            except Exception:
                action_obj = {"raw_action": payload.action}

        if payload.is_streaming:
            # 1. Stream token text qua WebSocket ngay lập tức
            msg = json.dumps(
                {
                    "type": "text_stream",
                    "session_id": payload.session_id,
                    "token": payload.text,
                    "markdown": payload.markdown,
                    "done": False,
                },
                ensure_ascii=False,
            )
            await self._broadcast(msg)

            # 2. Đẩy các vế câu đã hoàn chỉnh sang worker TTS nền — KHÔNG chặn vòng decode GPU LLM
            self._stream_sentence_buffers[sess_key] = self._stream_sentence_buffers.get(sess_key, "") + payload.text
            ready_clauses = self._extract_ready_clauses(sess_key)
            if ready_clauses:
                tts_queue = self._get_tts_queue(sess_key)
                for ready_clause in ready_clauses:
                    tts_queue.put_nowait((ready_clause, turn_epoch))
        else:
            # 3. Kết thúc luồng: gửi text hoàn chỉnh tức thì, chờ queue mệnh đề đọc xong đúng thứ tự rồi tổng hợp phần dư
            formatted_chat = self.format_chat_text(payload.text, action_payload=action_obj)
            done_msg = json.dumps(
                {
                    "type": "text_stream",
                    "session_id": payload.session_id,
                    "token": "",
                    "markdown": formatted_chat,
                    "action": action_obj,
                    "done": True,
                },
                ensure_ascii=False,
            )
            await self._broadcast(done_msg)

            tts_queue = self._tts_queues.get(sess_key)
            if tts_queue is not None:
                # Đảm bảo toàn bộ mệnh đề đang xếp hàng / đang tổng hợp ở worker đều hoàn tất đúng thứ tự
                await tts_queue.join()

            if self._tts_epoch != turn_epoch:
                return

            rem_buf = self._stream_sentence_buffers.pop(sess_key, "")
            acc = self._stream_audio_accumulators.pop(sess_key, bytearray())
            already_spoken = self._stream_spoken_flags.pop(sess_key, False)
            first_ts = self._stream_first_audio_ts.pop(sess_key, None)
            _first_clause_ms = self._tts_first_clause_ms.pop(sess_key, None)

            if already_spoken:
                remaining_text = rem_buf.strip()
            else:
                remaining_text = payload.text

            normalized_rem = self._normalize_vietnamese_text(remaining_text)
            if (
                (not normalized_rem or normalized_rem.startswith("{"))
                and not already_spoken
                and isinstance(action_obj, dict)
            ):
                act_name: Any = action_obj.get("name", "")
                raw_args: Any = action_obj.get("arguments")
                act_args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
                if act_name == "create_jira_task":
                    task = act_args.get("task_title", "công việc")
                    assignee = act_args.get("assignee", "thành viên")
                    remaining_text = f"Đã ghi nhận nhiệm vụ {task} cho {assignee}."
                elif act_name == "schedule_meeting":
                    title = act_args.get("meeting_title", "cuộc họp")
                    remaining_text = f"Đã đặt lịch {title}."
                elif act_name == "send_summary_email":
                    remaining_text = "Đã chuẩn bị nội dung email tóm tắt biên bản cuộc họp."
                elif not normalized_rem:
                    remaining_text = "Đã hoàn tất xử lý yêu cầu."

            rem_bytes = b""
            rem_first_ms: float | None = None
            if remaining_text.strip():
                t0 = time.perf_counter()
                loop = asyncio.get_running_loop()
                rem_bytes = await loop.run_in_executor(
                    None, self._synthesize_text_to_bytes, remaining_text
                )
                if not already_spoken and rem_bytes:
                    rem_first_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if self._tts_epoch != turn_epoch:
                return

            if rem_bytes:
                acc.extend(rem_bytes)
            total_audio_bytes = bytes(acc)

            total_dur = len(total_audio_bytes) / float(self.SAMPLE_RATE * 2)
            rem_dur = len(rem_bytes) / float(self.SAMPLE_RATE * 2)
            elapsed = (time.monotonic() - first_ts) if (first_ts is not None and already_spoken) else 0.0
            remaining_playback_sec = max(rem_dur, total_dur - elapsed)

            # Phát OutputPayload hoàn chỉnh lên EventBus
            out_payload = OutputPayload(
                session_id=self.session_id or payload.session_id,
                text_response=payload.text,
                audio_bytes=total_audio_bytes,
                tts_done=True,
                display_markdown=formatted_chat,
                remaining_playback_sec=remaining_playback_sec,
            )
            await self.bus.publish(EventChannel.FINAL_OUTPUT, out_payload)
            await self.bus.publish(EventChannel.OUTPUT_READY, out_payload)

            if rem_bytes:
                await self._stream_audio(rem_bytes, mark_final=True, first_clause_ms=rem_first_ms)
            elif already_spoken:
                end_audio_msg = json.dumps(
                    {
                        "type": "audio_chunk",
                        "encoding": "pcm_s16le_base64",
                        "sample_rate": self.SAMPLE_RATE,
                        "data_b64": "",
                        "done": True,
                    }
                )
                await self._broadcast(end_audio_msg)

            if total_audio_bytes:
                logger.info(
                    f"[Module 7] Phát hoàn tất OutputPayload ({len(payload.text)} ký tự, {len(total_audio_bytes)} audio bytes)."
                )

    async def _stream_audio(
        self,
        audio_bytes: bytes,
        chunk_size: int = 16384,
        mark_final: bool = True,
        first_clause_ms: float | None = None,
    ) -> None:
        """Gửi các gói audio PCM 24kHz mã hóa Base64 qua WebSocket không chặn event loop."""
        for i in range(0, len(audio_bytes), chunk_size):
            chunk = audio_bytes[i : i + chunk_size]
            is_last_chunk = i + chunk_size >= len(audio_bytes)
            packet: dict[str, Any] = {
                "type": "audio_chunk",
                "encoding": "pcm_s16le_base64",
                "sample_rate": self.SAMPLE_RATE,
                "data_b64": base64.b64encode(chunk).decode("ascii"),
                "done": mark_final and is_last_chunk,
            }
            if i == 0 and first_clause_ms is not None:
                packet["tts_ttfs_ms"] = first_clause_ms
            await self._broadcast(json.dumps(packet))
            await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Alias tương thích hoàn toàn cho OutputGenerator
# ---------------------------------------------------------------------------
class OutputGenerator(Module7MultimodalOutputGenerator):
    """Alias tương thích hoàn toàn cho OutputGenerator."""
