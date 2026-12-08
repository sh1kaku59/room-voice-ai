"""
room_voice_demo/bridge.py
=========================
Cầu nối giữa `RooMPipeline` (`room_voice_ai/`) và Local Web App (`room_voice_demo/`).
- Đọc các kênh sự kiện trên `EventBus` và đồng bộ xuống SQLite (`DemoDatabase`).
- Gắn `_DemoVirtualWSClient` vào `pipeline.module7._ws_clients` để hứng text/audio streaming.
- Điều khiển Micro/Loa cục bộ, giả lập Wake-Word, nhập câu lệnh Text trực tiếp, nạp RAG và đo Telemetry/VRAM.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Bảo đảm import được package `room_voice_ai` (`configs`, `src`)
DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
ROOM_AI_DIR = REPO_ROOT / "room_voice_ai"
if str(ROOM_AI_DIR) not in sys.path:
    sys.path.insert(0, str(ROOM_AI_DIR))

from main_pipeline import PipelineState, RooMPipeline  # noqa: E402

from configs import settings  # noqa: E402
from room_voice_demo.audio_io import (  # noqa: E402
    LocalMicAudioSource,
    LocalSpeakerPlayer,
    build_test_chime_bytes,
    list_audio_devices,
)
from room_voice_demo.database import DEFAULT_DB_PATH, DemoDatabase  # noqa: E402
from src.common.event_bus import EventBus, EventChannel  # noqa: E402
from src.common.payloads import (  # noqa: E402
    AudioChunkPayload,
    BrainResponsePayload,
    ContextPayload,
    NLUOutputPayload,
    TranscriptPayload,
    WakeWordPayload,
)
from src.module5_context.manager import ConversationTurn  # noqa: E402
from src.module6_brain.rag_engine import DEFAULT_PROJECT_KNOWLEDGE_DOCS  # noqa: E402

logger = logging.getLogger("room_voice_demo.bridge")


class _DemoVirtualWSClient:
    """Client WebSocket ảo gắn vào `module7._ws_clients` để không cần mở cổng 8765 thứ hai."""

    def __init__(self, bridge: DemoBridge) -> None:
        self._bridge = bridge

    async def send(self, message: str) -> None:
        await self._bridge._handle_module7_ws_message(message)


class DemoBridge:
    """Bộ điều phối trung tâm kết nối Web UI với RooMPipeline 7 modules."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        auto_load_models: bool = True,
        asr_compute_type: str = "float16",
    ) -> None:
        self.db = DemoDatabase(db_path=db_path)
        self.auto_load_models = auto_load_models
        self.asr_compute_type = asr_compute_type

        self.bus = EventBus.get_instance()
        self.pipeline: RooMPipeline | None = None
        self._virtual_ws = _DemoVirtualWSClient(self)
        self._ws_clients: set[Any] = set()

        self.mic_source: LocalMicAudioSource | None = None
        self.mic_device_id: int | None = None
        self.mic_active = False
        self.mic_muted = False
        self._mic_task: asyncio.Task[None] | None = None

        self.speaker = LocalSpeakerPlayer()
        self.audio_output_mode = "local"  # "local" | "browser" | "mute"
        self.enable_deepfilter: bool = bool(getattr(settings, "AUDIO_ENABLE_DEEPFILTER", True))
        self.wakeword_threshold: float = float(getattr(settings, "WAKEWORD_THRESHOLD", 0.75))
        self.tts_speed: float = 1.0
        self._audio_settings_path = Path(db_path).resolve().parent / "audio_settings.json"

        self.models_loaded = False
        self.models_loading = False
        self.load_error = ""
        self.active_meeting_id: str | None = None
        self.active_speaker_id = "Speaker_1"

        self._last_vad_emit_ts = 0.0
        self._last_vad_speech = False
        self._last_context_payload: ContextPayload | None = None

        # Bộ đếm latency từng lượt
        self._turn_t_transcript = 0.0
        self._turn_t_nlu = 0.0
        self._turn_t_context = 0.0
        self._turn_t_first_token = 0.0
        self._turn_t_first_audio = 0.0
        self._turn_tokens_count = 0
        self.last_metrics: dict[str, Any] = {
            "nlu_ms": 0.0,
            "context_ms": 0.0,
            "rag_ms": 0.0,
            "llm_ttft_ms": 0.0,
            "llm_tok_per_sec": 0.0,
            "tts_ttfs_ms": 0.0,
            "total_turn_ms": 0.0,
            "last_wake_confidence": 0.0,
        }

        self._load_saved_audio_settings()
        self._ensure_default_meeting()

    def _load_saved_audio_settings(self) -> None:
        """Khôi phục cấu hình Mic/Loa/Độ nhạy đã lưu từ lần chạy trước."""
        if not self._audio_settings_path.exists():
            return
        try:
            data = json.loads(self._audio_settings_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
        except Exception as exc:
            logger.debug("[DemoBridge] Không đọc được audio_settings.json: %s", exc)
            return

        mode = data.get("output_mode")
        if mode in ("local", "browser", "mute"):
            self.audio_output_mode = mode
            self.speaker.enabled = mode == "local"

        enable_df = data.get("enable_deepfilter")
        if isinstance(enable_df, bool):
            self.enable_deepfilter = enable_df
        if isinstance(data.get("wakeword_threshold"), (int, float)):
            self.wakeword_threshold = max(0.30, min(0.95, float(data["wakeword_threshold"])))
        if isinstance(data.get("tts_speed"), (int, float)):
            self.tts_speed = max(0.60, min(1.50, float(data["tts_speed"])))

        in_id = data.get("input_device_id")
        out_id = data.get("output_device_id")
        if self.auto_load_models and (in_id is not None or out_id is not None):
            try:
                devs = list_audio_devices()
                valid_in = {d["id"] for d in devs.get("inputs", [])}
                valid_out = {d["id"] for d in devs.get("outputs", [])}
                if in_id is not None and in_id not in valid_in:
                    in_id = None
                if out_id is not None and out_id not in valid_out:
                    out_id = None
            except Exception:
                pass

        self.mic_device_id = in_id if isinstance(in_id, int) and not isinstance(in_id, bool) else None
        if isinstance(out_id, int) and not isinstance(out_id, bool):
            self.speaker.set_device(out_id)

    def _save_audio_settings(self) -> None:
        """Lưu bền vững cấu hình âm thanh xuống ổ cứng."""
        try:
            self._audio_settings_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "input_device_id": self.mic_device_id,
                "output_device_id": self.speaker.device_id,
                "output_mode": self.audio_output_mode,
                "enable_deepfilter": self.enable_deepfilter,
                "wakeword_threshold": self.wakeword_threshold,
                "tts_speed": self.tts_speed,
            }
            self._audio_settings_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.debug("[DemoBridge] Không thể lưu audio_settings.json: %s", exc)

    def _ensure_default_meeting(self) -> str:
        existing = self.db.list_meetings(limit=1)
        if existing and existing[0].get("status") == "ACTIVE":
            active_id: str = existing[0]["id"]
            self.active_meeting_id = active_id
            return active_id
        created = self.db.create_meeting(
            title="Phiên họp Thử nghiệm RooM AI",
            participants=["Speaker_1", "Speaker_2"],
        )
        new_id: str = created["id"]
        self.active_meeting_id = new_id
        return new_id

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def initialize_pipeline(self) -> None:
        """Khởi tạo RooMPipeline (nạp 7 module AI nếu auto_load_models=True)."""
        if self.pipeline is not None:
            return
        self.models_loading = True
        try:
            session_id = self.active_meeting_id or "demo_session"
            pipe = RooMPipeline(session_id=session_id)
            pipe.module1.enable_deepfilter = self.enable_deepfilter
            pipe.module2.threshold = self.wakeword_threshold
            pipe.module7.set_tts_speed(self.tts_speed)
            if self.asr_compute_type != getattr(pipe.module3, "compute_type", "float16"):
                pipe.module3.compute_type = self.asr_compute_type
                if self.auto_load_models and pipe.module3.model_path:
                    pipe.module3.model = None
            pipe.module5.active_speaker_id = self.active_speaker_id
            pipe.module7._ws_clients.add(self._virtual_ws)

            if self.auto_load_models:
                pipe.load_all()
                self.models_loaded = True
            else:
                # Chế độ nhẹ cho kiểm thử API: chỉ nạp Module 5 SQLite & RAG BM25 mặc định
                pipe.module5.load()
                pipe.module6.rag.index_documents(
                    pipe.module6.rag._documents or DEFAULT_PROJECT_KNOWLEDGE_DOCS
                )
                self.models_loaded = True

            self.pipeline = pipe
            self._subscribe_events()
            logger.info("[DemoBridge] RooMPipeline ready (auto_load_models=%s).", self.auto_load_models)
        except Exception as exc:
            self.load_error = str(exc)
            logger.exception("[DemoBridge] Failed to initialize RooMPipeline: %s", exc)
            raise
        finally:
            self.models_loading = False

    def _subscribe_events(self) -> None:
        self.bus.subscribe(EventChannel.AUDIO_CHUNK, self._on_audio_chunk)
        self.bus.subscribe(EventChannel.WAKE_WORD, self._on_wake_word)
        self.bus.subscribe(EventChannel.AUDIO_GATE_CONTROL, self._on_audio_gate)
        self.bus.subscribe(EventChannel.TRANSCRIPT, self._on_transcript)
        self.bus.subscribe(EventChannel.NLU_OUTPUT, self._on_nlu_output)
        self.bus.subscribe(EventChannel.CONTEXT_READY, self._on_context_ready)
        self.bus.subscribe(EventChannel.BRAIN_RESPONSE, self._on_brain_response)
        self.bus.subscribe(EventChannel.SYSTEM_ERROR, self._on_system_error)

    async def shutdown(self) -> None:
        await self.stop_mic()
        self.speaker.stop()
        if self.pipeline is not None:
            self.pipeline.module7._ws_clients.discard(self._virtual_ws)
            await self.pipeline.shutdown()

    # ------------------------------------------------------------------
    # WebSocket Clients Management (/ws)
    # ------------------------------------------------------------------
    def register_ws(self, ws: Any) -> None:
        self._ws_clients.add(ws)

    def unregister_ws(self, ws: Any) -> None:
        self._ws_clients.discard(ws)

    async def broadcast_ui(self, payload: dict[str, Any]) -> None:
        if not self._ws_clients:
            return
        raw = json.dumps(payload, ensure_ascii=False)
        stale: list[Any] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_text(raw)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self._ws_clients.discard(ws)

    # ------------------------------------------------------------------
    # Meeting & Speaker Actions
    # ------------------------------------------------------------------
    def create_new_meeting(self, title: str, participants: list[str] | None = None) -> dict[str, Any]:
        meeting = self.db.create_meeting(title=title, participants=participants)
        self.active_meeting_id = meeting["id"]
        self._last_context_payload = None
        if self.pipeline is not None:
            self.pipeline.session_id = meeting["id"]
            self.pipeline.module5.session_id = meeting["id"]
            self.pipeline.module5.working_context.clear()
            self.pipeline.module5.rolling_summaries.clear()
            self.pipeline.module5.archival_decisions.clear()
            self.pipeline.module5.speaker_profiles.clear()
            self.pipeline.module5.current_topic = "General Technical Discussion"
        return meeting

    def switch_meeting(self, meeting_id: str) -> dict[str, Any] | None:
        detail = self.db.get_meeting_detail(meeting_id)
        if not detail:
            return None
        self.active_meeting_id = meeting_id
        self._last_context_payload = None
        if self.pipeline is not None:
            mgr = self.pipeline.module5
            self.pipeline.session_id = meeting_id
            mgr.session_id = meeting_id
            mgr.working_context.clear()
            mgr.rolling_summaries.clear()
            mgr.archival_decisions.clear()
            mgr.speaker_profiles.clear()
            mgr._summarized_turn_keys.clear()
            mgr._last_turn_embedding = None
            mgr.current_topic = detail.get("current_topic") or "General Technical Discussion"
            rolling_raw = detail.get("rolling_summary") or ""
            if rolling_raw.strip():
                mgr.rolling_summaries.extend([line for line in rolling_raw.splitlines() if line.strip()])
            for utt in (detail.get("utterances") or [])[-mgr.max_working_turns :]:
                ts_val = float(utt.get("created_at") or time.time())
                ts_iso = datetime.fromtimestamp(ts_val, UTC).isoformat()
                spk = str(utt.get("speaker_id") or "Speaker_1")
                intent_str = str(utt.get("intent") or "Chitchat_Clarification")
                slots_dict = utt.get("slots") if isinstance(utt.get("slots"), dict) else {}
                raw_txt = str(utt.get("raw_text") or "")
                emb = mgr.vectorizer.encode(raw_txt)
                mgr.working_context.append(
                    ConversationTurn(
                        role="user",
                        content=raw_txt,
                        speaker_id=spk,
                        intent=intent_str,
                        slots=slots_dict,
                        timestamp_iso=ts_iso,
                        timestamp=ts_val,
                        embedding=emb,
                    )
                )
                mgr._last_turn_embedding = emb
                prof = mgr.speaker_profiles.setdefault(
                    spk,
                    {"turn_count": 0, "last_active": ts_iso, "intents_triggered": []},
                )
                prof["turn_count"] += 1
                prof["last_active"] = ts_iso
                if intent_str not in prof["intents_triggered"]:
                    prof["intents_triggered"].append(intent_str)
        return detail

    def set_active_speaker(self, speaker_id: str) -> str:
        clean = speaker_id.strip() or "Speaker_1"
        self.active_speaker_id = clean
        if self.pipeline is not None:
            self.pipeline.module5.active_speaker_id = clean
        return clean

    # ------------------------------------------------------------------
    # Audio Controls (Mic & Speaker)
    # ------------------------------------------------------------------
    async def start_mic(self, device_id: int | None = None) -> dict[str, Any]:
        if self.pipeline is None:
            self.initialize_pipeline()
        assert self.pipeline is not None

        if self.mic_active:
            if device_id == self.mic_device_id:
                return {"status": "ALREADY_RUNNING", "device_id": self.mic_device_id}
            await self.stop_mic()

        self.mic_device_id = device_id
        self.mic_source = LocalMicAudioSource(device_id=device_id)
        self.mic_source.muted = self.mic_muted
        self.mic_source.start()
        self.mic_active = True

        self._mic_task = asyncio.create_task(self.pipeline.module1.run_stream(self.mic_source))
        await self.broadcast_ui({"type": "mic_status", "mic_active": True, "mic_muted": self.mic_muted, "device_id": device_id})
        return {"status": "STARTED", "device_id": device_id}

    async def stop_mic(self) -> dict[str, Any]:
        self.mic_active = False
        if self.pipeline is not None:
            self.pipeline.module1.stop()
        if self.mic_source is not None:
            self.mic_source.stop()
            self.mic_source = None
        if self._mic_task is not None and not self._mic_task.done():
            self._mic_task.cancel()
            try:
                await self._mic_task
            except asyncio.CancelledError:
                pass
            self._mic_task = None
        await self.broadcast_ui({"type": "mic_status", "mic_active": False, "mic_muted": self.mic_muted})
        return {"status": "STOPPED"}

    def set_mic_muted(self, muted: bool) -> bool:
        self.mic_muted = muted
        if self.mic_source is not None:
            self.mic_source.muted = self.mic_muted
        return self.mic_muted

    async def set_audio_settings(
        self,
        input_device_id: int | None = None,
        output_device_id: int | None = None,
        output_mode: str = "local",
        enable_deepfilter: bool | None = None,
        wakeword_threshold: float | None = None,
        tts_speed: float | None = None,
    ) -> dict[str, Any]:
        if output_mode in ("local", "browser", "mute"):
            self.audio_output_mode = output_mode
            self.speaker.enabled = output_mode == "local"
        if output_device_id != self.speaker.device_id:
            self.speaker.set_device(output_device_id)

        prev_mic_id = self.mic_device_id
        self.mic_device_id = input_device_id
        if self.mic_active and input_device_id != prev_mic_id:
            await self.stop_mic()
            await self.start_mic(device_id=input_device_id)

        if enable_deepfilter is not None:
            self.enable_deepfilter = enable_deepfilter
            if self.pipeline is not None:
                self.pipeline.module1.enable_deepfilter = enable_deepfilter

        if wakeword_threshold is not None:
            clamped = max(0.30, min(0.95, float(wakeword_threshold)))
            self.wakeword_threshold = clamped
            if self.pipeline is not None:
                self.pipeline.module2.threshold = clamped

        if tts_speed is not None:
            clamped_speed = max(0.60, min(1.50, float(tts_speed)))
            if self.pipeline is not None:
                clamped_speed = self.pipeline.module7.set_tts_speed(clamped_speed)
            self.tts_speed = clamped_speed

        self._save_audio_settings()

        return {
            "input_device_id": self.mic_device_id,
            "output_device_id": self.speaker.device_id,
            "output_mode": self.audio_output_mode,
            "enable_deepfilter": self.enable_deepfilter,
            "wakeword_threshold": self.wakeword_threshold,
            "tts_speed": self.tts_speed,
        }

    async def stop_tts_playback(self) -> None:
        if self.pipeline is not None:
            self.pipeline.module6.cancel_active_generation()
        self.speaker.stop_now()
        if self.pipeline is not None:
            await self.pipeline.stop_playback_lock()
        await self.broadcast_ui({"type": "tts_stopped"})

    async def test_speaker_sound(self) -> dict[str, Any]:
        chime_bytes = build_test_chime_bytes()
        if self.audio_output_mode == "browser":
            await self.broadcast_ui({
                "type": "audio_chunk",
                "data_b64": base64.b64encode(chime_bytes).decode("ascii"),
                "sample_rate": 24000,
                "done": True,
            })
            return {"status": "PLAYED_BROWSER", "mode": "browser"}
        if self.audio_output_mode == "mute":
            return {"status": "MUTED", "mode": "mute"}
        self.speaker.enabled = True
        self.speaker.enqueue_bytes(chime_bytes)
        return {"status": "PLAYED_LOCAL", "device_id": self.speaker.device_id}

    # ------------------------------------------------------------------
    # Quick Test Triggers (F4) & RAG Upload (F11)
    # ------------------------------------------------------------------
    async def trigger_manual_wakeword(self) -> dict[str, Any]:
        if self.pipeline is None:
            self.initialize_pipeline()
        assert self.pipeline is not None
        if self.pipeline.state != PipelineState.IDLE:
            return {"status": "IGNORED", "reason": f"Pipeline đang ở trạng thái {self.pipeline.state.name}"}
        payload = WakeWordPayload(
            session_id=self.active_meeting_id or self.pipeline.session_id,
            keyword="AI Star Light (Manual)",
            confidence=1.0,
        )
        await self.bus.publish(EventChannel.WAKE_WORD, payload)
        return {"status": "TRIGGERED", "state": self.pipeline.state.name}

    async def submit_text_command(self, text: str, speaker_id: str | None = None) -> dict[str, Any]:
        clean_text = text.strip()
        if not clean_text:
            return {"status": "EMPTY"}
        if self.pipeline is None:
            self.initialize_pipeline()
        assert self.pipeline is not None

        if speaker_id:
            self.set_active_speaker(speaker_id)

        self.pipeline.module6.cancel_active_generation()
        self.speaker.stop_now()
        self.pipeline._cancel_listen_timer()
        self.pipeline._cancel_playback_unlock()
        await self.pipeline.module7._on_pipeline_reset(None)
        await self.broadcast_ui({"type": "tts_stopped"})
        await self.pipeline._transition_and_gate(PipelineState.PROCESSING, reason="TEXT_INPUT")
        self.pipeline._start_processing_timer()

        t_payload = TranscriptPayload(
            session_id=self.active_meeting_id or self.pipeline.session_id,
            text=clean_text,
            is_final=True,
            language="vi",
        )
        await self.bus.publish(EventChannel.TRANSCRIPT, t_payload)
        return {"status": "SUBMITTED", "text": clean_text, "speaker_id": self.active_speaker_id}

    def list_rag_documents(self) -> list[dict[str, Any]]:
        if self.pipeline is None:
            self.initialize_pipeline()
        assert self.pipeline is not None
        docs = self.pipeline.module6.rag._documents or []
        return [
            {
                "id": d.get("id", ""),
                "title": d.get("title", ""),
                "content": d.get("content", ""),
                "metadata": d.get("metadata", {}),
            }
            for d in docs
        ]

    def add_rag_document(self, title: str, content: str, source_name: str = "ui_upload") -> dict[str, Any]:
        if self.pipeline is None:
            self.initialize_pipeline()
        assert self.pipeline is not None

        clean_title = title.strip() or "Tài liệu cuộc họp bổ sung"
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Nội dung tài liệu không được để trống.")

        rag = self.pipeline.module6.rag
        docs = list(rag._documents or [])
        new_doc = {
            "id": f"KB-{len(docs) + 1:02d}",
            "title": clean_title,
            "content": clean_content,
            "metadata": {"source": source_name, "added_at": time.time()},
        }
        docs.append(new_doc)
        rag.index_documents(docs)
        return new_doc

    # ------------------------------------------------------------------
    # EventBus & Module 7 Subscribers
    # ------------------------------------------------------------------
    async def _handle_module7_ws_message(self, raw_msg: str) -> None:
        try:
            data = json.loads(raw_msg)
        except Exception:
            return

        msg_type = data.get("type")
        if msg_type == "text_stream":
            if not data.get("done", False):
                if self._turn_t_first_token == 0.0:
                    self._turn_t_first_token = time.perf_counter()
                    if self.last_metrics["llm_ttft_ms"] == 0.0 and self._turn_t_context > 0.0:
                        self.last_metrics["llm_ttft_ms"] = round(
                            (self._turn_t_first_token - self._turn_t_context) * 1000.0, 2
                        )
                self._turn_tokens_count += 1
            await self.broadcast_ui({
                "type": "brain_stream",
                "token": data.get("token", ""),
                "markdown": data.get("markdown", ""),
                "done": bool(data.get("done", False)),
                "action": data.get("action"),
            })
        elif msg_type == "audio_chunk":
            if self._turn_t_first_audio == 0.0:
                if data.get("tts_ttfs_ms") is not None:
                    self._turn_t_first_audio = time.perf_counter()
                    self.last_metrics["tts_ttfs_ms"] = round(float(data["tts_ttfs_ms"]), 2)
                elif self._turn_t_first_token > 0.0 or self._turn_t_context > 0.0:
                    self._turn_t_first_audio = time.perf_counter()
                    ref = self._turn_t_first_token or self._turn_t_context
                    self.last_metrics["tts_ttfs_ms"] = round((self._turn_t_first_audio - ref) * 1000.0, 2)

            b64_data = data.get("data_b64", "")
            if b64_data and self.audio_output_mode == "local":
                self.speaker.enqueue_bytes(base64.b64decode(b64_data))
            if self.audio_output_mode == "browser":
                await self.broadcast_ui({
                    "type": "audio_chunk",
                    "data_b64": b64_data,
                    "sample_rate": data.get("sample_rate", 24000),
                    "done": bool(data.get("done", False)),
                })

    async def _on_audio_chunk(self, payload: AudioChunkPayload) -> None:
        now = time.perf_counter()
        if (now - self._last_vad_emit_ts) < 0.08 and payload.is_speech == self._last_vad_speech:
            return
        self._last_vad_emit_ts = now
        self._last_vad_speech = payload.is_speech
        await self.broadcast_ui({
            "type": "vad_level",
            "is_speech": payload.is_speech,
            "rms_db": round(float(payload.rms_db), 1),
        })

    async def _on_wake_word(self, payload: WakeWordPayload) -> None:
        self.last_metrics["last_wake_confidence"] = round(float(payload.confidence), 4)
        await self.broadcast_ui({
            "type": "wake_word",
            "keyword": payload.keyword,
            "confidence": round(float(payload.confidence), 4),
        })

    async def _on_audio_gate(self, payload: Any) -> None:
        if isinstance(payload, dict):
            await self.broadcast_ui({
                "type": "pipeline_state",
                "state": payload.get("state", "IDLE"),
                "reason": payload.get("reason", ""),
            })

    async def _on_transcript(self, payload: TranscriptPayload) -> None:
        if not payload.is_final:
            await self.broadcast_ui({
                "type": "transcript_partial",
                "text": payload.text,
                "speaker_id": self.active_speaker_id,
            })
            return

        # Reset đồng hồ đo lượt mới
        self._turn_t_transcript = time.perf_counter()
        self._turn_t_nlu = 0.0
        self._turn_t_context = 0.0
        self._turn_t_first_token = 0.0
        self._turn_t_first_audio = 0.0
        self._turn_tokens_count = 0
        self.last_metrics["rag_ms"] = 0.0
        self.last_metrics["llm_ttft_ms"] = 0.0
        self.last_metrics["tts_ttfs_ms"] = 0.0
        await self.broadcast_ui({
            "type": "transcript_final",
            "text": payload.text,
            "speaker_id": self.active_speaker_id,
        })

    async def _on_nlu_output(self, payload: NLUOutputPayload) -> None:
        self._turn_t_nlu = time.perf_counter()
        if self._turn_t_transcript > 0.0:
            self.last_metrics["nlu_ms"] = round((self._turn_t_nlu - self._turn_t_transcript) * 1000.0, 2)

        meeting_id = self.active_meeting_id or self._ensure_default_meeting()
        saved = self.db.add_utterance(
            meeting_id=meeting_id,
            speaker_id=self.active_speaker_id,
            raw_text=payload.raw_text,
            intent=payload.intent,
            intent_confidence=payload.intent_confidence,
            slots=payload.slots,
        )
        await self.broadcast_ui({"type": "utterance_saved", "utterance": saved})

    async def _on_context_ready(self, payload: ContextPayload) -> None:
        self._turn_t_context = time.perf_counter()
        self._last_context_payload = payload
        # Dùng trực tiếp thời gian biên dịch đo trong Module 5 (không bị cộng nhầm RAG/LLM prefill)
        self.last_metrics["context_ms"] = round(payload.retrieval_latency_ms, 2)

        assert self.pipeline is not None
        mgr = self.pipeline.module5
        rolling_list = list(mgr.rolling_summaries[-5:])
        meeting_id = self.active_meeting_id or self._ensure_default_meeting()
        self.db.update_meeting_memory(
            meeting_id=meeting_id,
            current_topic=mgr.current_topic,
            rolling_summary="\n".join(rolling_list),
            estimated_tokens=payload.estimated_tokens,
        )
        await self.broadcast_ui({
            "type": "memory_update",
            "current_topic": mgr.current_topic,
            "rolling_summaries": rolling_list,
            "estimated_tokens": payload.estimated_tokens,
            "max_token_budget": mgr.max_token_budget,
            "speaker_profiles": payload.speaker_profiles,
        })

    async def _on_brain_response(self, payload: BrainResponsePayload) -> None:
        meta = payload.metadata or {}
        if payload.is_streaming:
            if self._turn_t_first_token == 0.0:
                self._turn_t_first_token = time.perf_counter()
            if "rag_ms" in meta:
                self.last_metrics["rag_ms"] = round(float(meta["rag_ms"]), 2)
            if "ttft_ms" in meta:
                self.last_metrics["llm_ttft_ms"] = round(float(meta["ttft_ms"]), 2)
            return

        now = time.perf_counter()
        if "rag_ms" in meta:
            self.last_metrics["rag_ms"] = round(float(meta["rag_ms"]), 2)
        if "ttft_ms" in meta:
            self.last_metrics["llm_ttft_ms"] = round(float(meta["ttft_ms"]), 2)
        if "speed_tokens_per_sec" in meta and float(meta["speed_tokens_per_sec"]) > 0.0:
            self.last_metrics["llm_tok_per_sec"] = round(float(meta["speed_tokens_per_sec"]), 1)
        elif self._turn_t_first_token > 0.0 and self._turn_tokens_count > 1:
            gen_window = max(now - self._turn_t_first_token, 1e-3)
            self.last_metrics["llm_tok_per_sec"] = round(self._turn_tokens_count / gen_window, 1)
        if self._turn_t_transcript > 0.0:
            self.last_metrics["total_turn_ms"] = round((now - self._turn_t_transcript) * 1000.0, 1)

        rag_sources = []
        if self._last_context_payload and self._last_context_payload.retrieved_docs:
            rag_sources = [
                {
                    "id": d.get("id", ""),
                    "title": d.get("title", ""),
                    "rrf_rank": d.get("rrf_rank", idx + 1),
                }
                for idx, d in enumerate(self._last_context_payload.retrieved_docs)
            ]

        action_obj: dict[str, Any] | None = None
        if payload.action:
            try:
                parsed = json.loads(payload.action)
                if isinstance(parsed, dict):
                    action_obj = parsed
            except Exception:
                pass

        meeting_id = self.active_meeting_id or self._ensure_default_meeting()
        if action_obj and self.pipeline is not None:
            formatted_md = self.pipeline.module7.format_chat_text(payload.text, action_payload=action_obj)
        elif self.pipeline is not None:
            formatted_md = self.pipeline.module7.format_chat_text(payload.text)
        else:
            formatted_md = payload.markdown or payload.text

        msg_row = self.db.add_assistant_message(
            meeting_id=meeting_id,
            markdown_text=formatted_md,
            rag_sources=rag_sources,
            latency_ms=self.last_metrics["total_turn_ms"],
            telemetry=dict(self.last_metrics),
        )

        # Tự động lưu Action Items / Schedules vào SQLite và thông báo UI
        if action_obj:
            act_name = action_obj.get("name", "")
            args = action_obj.get("arguments") or {}
            if act_name == "create_jira_task":
                item = self.db.add_action_item(
                    meeting_id=meeting_id,
                    task_title=str(args.get("task_title", "Nhiệm vụ cuộc họp")),
                    assignee=str(args.get("assignee", "Người phụ trách")),
                    deadline=str(args.get("deadline", "")),
                    priority=str(args.get("priority", "High")),
                )
                await self.broadcast_ui({"type": "action_item_added", "action_item": item})
            elif act_name == "schedule_meeting":
                sched = self.db.add_schedule(
                    meeting_id=meeting_id,
                    meeting_title=str(args.get("meeting_title", "Cuộc họp tiếp theo")),
                    start_time=str(args.get("start_time", "")),
                    duration_minutes=int(args.get("duration_minutes", 45)),
                    participants=list(args.get("participants", [])),
                )
                await self.broadcast_ui({"type": "schedule_added", "schedule": sched})

        telemetry = self.get_system_telemetry()
        await self.broadcast_ui({
            "type": "assistant_message",
            "message": msg_row,
            "telemetry": telemetry,
        })

    async def _on_system_error(self, error_payload: Any) -> None:
        await self.broadcast_ui({"type": "system_error", "error": str(error_payload)})

    # ------------------------------------------------------------------
    # Hardware & Runtime Telemetry (F13)
    # ------------------------------------------------------------------
    def get_system_telemetry(self) -> dict[str, Any]:
        vram_used_mb = 0.0
        vram_total_mb = float(settings.VRAM_BUDGET_GB * 1024)
        gpu_name = "RTX 3050 Laptop (4GB Budget)"
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 3:
                    gpu_name = parts[0]
                    vram_used_mb = float(parts[1])
                    vram_total_mb = float(parts[2])
        except Exception:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    vram_used_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
                    vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
                    gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                pass

        return {
            "gpu_name": gpu_name,
            "vram_used_mb": round(vram_used_mb, 1),
            "vram_total_mb": round(vram_total_mb, 1),
            "asr_compute_type": self.asr_compute_type,
            **self.last_metrics,
        }

    def get_status_snapshot(self) -> dict[str, Any]:
        pipe_state = self.pipeline.state.name if self.pipeline else "UNINITIALIZED"
        meeting = self.db.get_meeting_detail(self.active_meeting_id) if self.active_meeting_id else None
        return {
            "models_loaded": self.models_loaded,
            "models_loading": self.models_loading,
            "load_error": self.load_error,
            "pipeline_state": pipe_state,
            "mic_active": self.mic_active,
            "mic_muted": self.mic_muted,
            "mic_device_id": self.mic_device_id,
            "output_device_id": self.speaker.device_id,
            "audio_output_mode": self.audio_output_mode,
            "enable_deepfilter": self.enable_deepfilter,
            "wakeword_threshold": self.wakeword_threshold,
            "tts_speed": self.tts_speed,
            "active_speaker_id": self.active_speaker_id,
            "active_meeting_id": self.active_meeting_id,
            "active_meeting": meeting,
            "telemetry": self.get_system_telemetry(),
        }
