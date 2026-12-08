"""
room_voice_demo/app.py
======================
FastAPI Web Server phục vụ Local AI Meeting Web App (`room_voice_demo`).
Chạy chung 1 tiến trình & asyncio event loop với `RooMPipeline` (7 mô hình AI).

Chạy trực tiếp:
    uvicorn room_voice_demo.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from room_voice_demo.audio_io import list_audio_devices
from room_voice_demo.bridge import DemoBridge

logger = logging.getLogger("room_voice_demo.app")

STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------
class CreateMeetingRequest(BaseModel):
    title: str = "Cuộc họp mới"
    participants: list[str] = Field(default_factory=lambda: ["Speaker_1", "Speaker_2"])


class StartMicRequest(BaseModel):
    device_id: int | None = None


class MuteRequest(BaseModel):
    muted: bool


class AudioSettingsRequest(BaseModel):
    input_device_id: int | None = None
    output_device_id: int | None = None
    output_mode: str = "local"
    enable_deepfilter: bool | None = None
    wakeword_threshold: float | None = None
    tts_speed: float | None = None


class SpeakerSwitchRequest(BaseModel):
    speaker_id: str


class TextCommandRequest(BaseModel):
    text: str
    speaker_id: str | None = None


class ActionStatusRequest(BaseModel):
    status: str


class AddRagDocRequest(BaseModel):
    title: str = "Tài liệu cuộc họp"
    content: str
    source_name: str = "ui_upload"


# ---------------------------------------------------------------------------
# App Factory & Lifespan
# ---------------------------------------------------------------------------
def create_app(
    bridge: DemoBridge | None = None,
    auto_load_models: bool | None = None,
) -> FastAPI:
    if auto_load_models is None:
        auto_load_models = os.environ.get("ROOM_DEMO_LIGHTWEIGHT", "0") != "1"
    asr_compute = os.environ.get("ROOM_ASR_COMPUTE_TYPE", "float16")
    app_bridge = bridge or DemoBridge(auto_load_models=auto_load_models, asr_compute_type=asr_compute)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(app_bridge.initialize_pipeline)
        try:
            yield
        finally:
            await app_bridge.shutdown()

    fastapi_app = FastAPI(
        title="RooM Voice AI – Local Meeting Demo",
        version="1.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.bridge = app_bridge

    if STATIC_DIR.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ── UI Entrypoint ────────────────────────────────────────────────────
    @fastapi_app.get("/")
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy giao diện static/index.html")
        return FileResponse(str(index_path))

    # ── System Status & Audio Devices (F2, F3, F13) ──────────────────────
    @fastapi_app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return app_bridge.get_status_snapshot()

    @fastapi_app.get("/api/audio/devices")
    async def get_audio_devices() -> dict[str, Any]:
        return list_audio_devices()

    @fastapi_app.post("/api/audio/settings")
    async def update_audio_settings(req: AudioSettingsRequest) -> dict[str, Any]:
        try:
            return await app_bridge.set_audio_settings(
                input_device_id=req.input_device_id,
                output_device_id=req.output_device_id,
                output_mode=req.output_mode,
                enable_deepfilter=req.enable_deepfilter,
                wakeword_threshold=req.wakeword_threshold,
                tts_speed=req.tts_speed,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi cấu hình âm thanh: {exc}")

    @fastapi_app.post("/api/audio/test-speaker")
    async def test_speaker() -> dict[str, Any]:
        return await app_bridge.test_speaker_sound()

    @fastapi_app.post("/api/speaker")
    async def switch_speaker(req: SpeakerSwitchRequest) -> dict[str, Any]:
        active = app_bridge.set_active_speaker(req.speaker_id)
        return {"active_speaker_id": active}

    # ── Meeting Session Management & History (F1, F12) ───────────────────
    @fastapi_app.get("/api/meetings")
    async def list_meetings() -> dict[str, Any]:
        return {
            "active_meeting_id": app_bridge.active_meeting_id,
            "meetings": app_bridge.db.list_meetings(),
        }

    @fastapi_app.post("/api/meetings")
    async def create_meeting(req: CreateMeetingRequest) -> dict[str, Any]:
        meeting = app_bridge.create_new_meeting(title=req.title, participants=req.participants)
        detail = app_bridge.db.get_meeting_detail(meeting["id"])
        return {"meeting": detail}

    @fastapi_app.get("/api/meetings/{meeting_id}")
    async def get_meeting(meeting_id: str, activate: bool = False) -> dict[str, Any]:
        detail = app_bridge.switch_meeting(meeting_id) if activate else app_bridge.db.get_meeting_detail(meeting_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên họp.")
        return {"meeting": detail, "active_meeting_id": app_bridge.active_meeting_id}

    @fastapi_app.post("/api/meetings/{meeting_id}/end")
    async def end_meeting(meeting_id: str) -> dict[str, Any]:
        if app_bridge.active_meeting_id == meeting_id and app_bridge.mic_active:
            await app_bridge.stop_mic()
        ended = app_bridge.db.end_meeting(meeting_id)
        if not ended:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên họp.")
        return {"meeting": ended}

    @fastapi_app.get("/api/meetings/{meeting_id}/export")
    async def export_meeting(meeting_id: str) -> PlainTextResponse:
        md = app_bridge.db.export_meeting_markdown(meeting_id)
        if md is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên họp để xuất.")
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="meeting_{meeting_id}.md"'},
        )

    # ── Live Mic & TTS Controls (F2, F8) ─────────────────────────────────
    @fastapi_app.post("/api/meeting/start")
    async def start_mic(req: StartMicRequest | None = None) -> dict[str, Any]:
        device_id = (
            req.device_id
            if (req is not None and "device_id" in req.model_fields_set)
            else app_bridge.mic_device_id
        )
        try:
            return await app_bridge.start_mic(device_id=device_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể mở Micro (device={device_id}): {exc}")

    @fastapi_app.post("/api/meeting/stop")
    async def stop_mic() -> dict[str, Any]:
        return await app_bridge.stop_mic()

    @fastapi_app.post("/api/meeting/mute")
    async def toggle_mute(req: MuteRequest) -> dict[str, Any]:
        muted = app_bridge.set_mic_muted(req.muted)
        return {"mic_muted": muted}

    @fastapi_app.post("/api/tts/stop")
    async def stop_tts() -> dict[str, Any]:
        await app_bridge.stop_tts_playback()
        return {"status": "TTS_STOPPED"}

    # ── Quick Test Controls (F4) ─────────────────────────────────────────
    @fastapi_app.post("/api/test/wakeword")
    async def manual_wakeword() -> dict[str, Any]:
        return await app_bridge.trigger_manual_wakeword()

    @fastapi_app.post("/api/test/text")
    async def submit_text(req: TextCommandRequest) -> dict[str, Any]:
        return await app_bridge.submit_text_command(req.text, speaker_id=req.speaker_id)

    # ── Action Items (F10) & Hybrid RAG KB (F11) ─────────────────────────
    @fastapi_app.patch("/api/actions/{action_id}")
    async def update_action(action_id: int, req: ActionStatusRequest) -> dict[str, Any]:
        updated = app_bridge.db.update_action_status(action_id, req.status)
        if not updated:
            raise HTTPException(status_code=404, detail="Không tìm thấy Action Item.")
        return {"action_item": updated}

    @fastapi_app.get("/api/rag/docs")
    async def list_rag_docs() -> dict[str, Any]:
        return {"documents": app_bridge.list_rag_documents()}

    @fastapi_app.post("/api/rag/docs")
    async def add_rag_doc(req: AddRagDocRequest) -> dict[str, Any]:
        try:
            doc = await asyncio.to_thread(
                app_bridge.add_rag_document,
                req.title,
                req.content,
                req.source_name,
            )
            return {"document": doc, "total_docs": len(app_bridge.list_rag_documents())}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── Real-time EventBus & Audio Stream WebSocket (/ws) ────────────────
    @fastapi_app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        app_bridge.register_ws(websocket)
        try:
            await websocket.send_json({"type": "snapshot", "data": app_bridge.get_status_snapshot()})
            while True:
                # Giữ kết nối mở và nhận ping nếu client gửi
                _ = await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            app_bridge.unregister_ws(websocket)

    return fastapi_app


app = create_app()
