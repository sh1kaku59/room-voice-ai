"""
room_voice_demo/tests/test_demo_app.py
======================================
Kiểm thử tích hợp toàn diện cho `room_voice_demo` (SQLite 5 bảng, FastAPI REST, WebSocket /ws,
giả lập Wake-Word, nhập lệnh Text -> Action Item, nạp tài liệu RAG, và xuất biên bản .md).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ROOM_AI_DIR = REPO_ROOT / "room_voice_ai"
for p in (str(REPO_ROOT), str(ROOM_AI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from configs import settings  # noqa: E402
from room_voice_demo.app import create_app  # noqa: E402
from room_voice_demo.bridge import DemoBridge  # noqa: E402
from src.common.event_bus import EventBus  # noqa: E402


@pytest.fixture
def demo_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    EventBus.reset()
    # Cô lập toàn bộ DB & vector store của test vào tmp_path
    vs_dir = tmp_path / "vector_store"
    vs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RAG_VECTOR_DB_PATH", str(vs_dir))
    monkeypatch.setattr(settings, "CONTEXT_ARCHIVAL_PATH", str(tmp_path / "archival.db"))

    bridge = DemoBridge(
        db_path=tmp_path / "demo_meetings.db",
        auto_load_models=False,
    )
    app = create_app(bridge=bridge, auto_load_models=False)
    with TestClient(app) as client:
        yield client, bridge
    EventBus.reset()


def test_serves_static_index_and_status(demo_client):
    client, _bridge = demo_client
    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "RooM Voice AI" in res_html.text

    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    data = res_status.json()
    assert data["models_loaded"] is True
    assert data["pipeline_state"] == "IDLE"
    assert "telemetry" in data

    res_devs = client.get("/api/audio/devices")
    assert res_devs.status_code == 200
    assert "inputs" in res_devs.json() and "outputs" in res_devs.json()


def test_meeting_lifecycle_text_command_action_rag_and_export(demo_client):
    client, _bridge = demo_client

    # 1. Tạo phiên họp mới (F1)
    create_res = client.post(
        "/api/meetings",
        json={"title": "Họp Sprint 47", "participants": ["Anh Minh", "Bạn Nam"]},
    )
    assert create_res.status_code == 200
    meeting = create_res.json()["meeting"]
    mtg_id = meeting["id"]
    assert meeting["title"] == "Họp Sprint 47"

    # 2. Đổi người nói giả lập -> Speaker_2 (F2 + Module 5 active_speaker_id)
    spk_res = client.post("/api/speaker", json={"speaker_id": "Speaker_2"})
    assert spk_res.status_code == 200
    assert spk_res.json()["active_speaker_id"] == "Speaker_2"

    # 3. Gửi lệnh text giao việc Jira (F4 -> Module 4 -> Module 5 -> Module 6 -> Module 7 -> SQLite)
    txt_res = client.post(
        "/api/test/text",
        json={"text": "Giao cho anh Tuấn kiểm tra lỗi API trước 5h chiều nay", "speaker_id": "Speaker_2"},
    )
    assert txt_res.status_code == 200
    assert txt_res.json()["status"] == "SUBMITTED"

    # Chờ pipeline async hoàn thành lưu SQLite
    detail = None
    for _ in range(30):
        detail = client.get(f"/api/meetings/{mtg_id}").json()["meeting"]
        if detail["assistant_messages"] and detail["action_items"]:
            break
        time.sleep(0.05)

    assert detail is not None
    assert len(detail["utterances"]) >= 1
    assert detail["utterances"][-1]["speaker_id"] == "Speaker_2"
    assert len(detail["assistant_messages"]) >= 1
    assert len(detail["action_items"]) >= 1

    # Kiểm chứng telemetry tách bạch chuẩn (context_ms, rag_ms, llm_ttft_ms, llm_tok_per_sec)
    tel_saved = detail["assistant_messages"][-1]["telemetry"]
    assert "rag_ms" in tel_saved
    assert "context_ms" in tel_saved and tel_saved["context_ms"] < 100.0
    assert "llm_ttft_ms" in tel_saved
    assert tel_saved.get("llm_tok_per_sec", 0.0) > 0.0

    # Kiểm chứng câu nhiễu 1 từ vô nghĩa ('Đã') không kích hoạt LLM và đưa Pipeline về IDLE ngay
    msg_count_before = len(detail["assistant_messages"])
    noise_res = client.post("/api/test/text", json={"text": "Đã", "speaker_id": "Speaker_2"})
    assert noise_res.status_code == 200
    for _ in range(20):
        st = client.get("/api/status").json()
        if st["pipeline_state"] == "IDLE":
            break
        time.sleep(0.05)
    assert client.get("/api/status").json()["pipeline_state"] == "IDLE"
    detail_after_noise = client.get(f"/api/meetings/{mtg_id}").json()["meeting"]
    assert len(detail_after_noise["assistant_messages"]) == msg_count_before

    action_id = detail["action_items"][0]["id"]
    patch_res = client.patch(f"/api/actions/{action_id}", json={"status": "DONE"})
    assert patch_res.status_code == 200
    assert patch_res.json()["action_item"]["status"] == "DONE"

    # 4. Nạp thêm tài liệu RAG (F11)
    rag_res = client.post(
        "/api/rag/docs",
        json={"title": "Quy định Triển khai Demo", "content": "Hệ thống demo sử dụng cổng 8000 với FastAPI."},
    )
    assert rag_res.status_code == 200
    assert "document" in rag_res.json()

    docs_list = client.get("/api/rag/docs").json()["documents"]
    assert any(d["title"] == "Quy định Triển khai Demo" for d in docs_list)

    # 5. Xuất biên bản Markdown (F12) & kết thúc phiên
    exp_res = client.get(f"/api/meetings/{mtg_id}/export")
    assert exp_res.status_code == 200
    assert "Họp Sprint 47" in exp_res.text
    assert "Speaker_2" in exp_res.text
    assert "`DONE`" in exp_res.text

    end_res = client.post(f"/api/meetings/{mtg_id}/end")
    assert end_res.status_code == 200
    assert end_res.json()["meeting"]["status"] == "ENDED"


def test_manual_wakeword_and_websocket_snapshot(demo_client):
    client, bridge = demo_client

    with client.websocket_connect("/ws") as ws:
        snap = json.loads(ws.receive_text())
        assert snap["type"] == "snapshot"
        assert snap["data"]["pipeline_state"] == "IDLE"

        wake_res = client.post("/api/test/wakeword")
        assert wake_res.status_code == 200
        assert wake_res.json()["status"] == "TRIGGERED"

        # Nhận event wake_word / pipeline_state LISTENING qua WS
        seen_listening = False
        for _ in range(5):
            msg = json.loads(ws.receive_text())
            if msg.get("type") == "pipeline_state" and msg.get("state") == "LISTENING":
                seen_listening = True
                break
        assert seen_listening is True
        assert bridge.pipeline is not None
        bridge.pipeline._cancel_listen_timer()


def test_audio_settings_test_speaker_and_tts_stop(demo_client):
    client, bridge = demo_client

    cfg_res = client.post(
        "/api/audio/settings",
        json={
            "input_device_id": 2,
            "output_device_id": None,
            "output_mode": "browser",
            "enable_deepfilter": False,
            "wakeword_threshold": 0.55,
            "tts_speed": 0.85,
        },
    )
    assert cfg_res.status_code == 200
    cfg = cfg_res.json()
    assert cfg["input_device_id"] == 2
    assert cfg["output_mode"] == "browser"
    assert cfg["enable_deepfilter"] is False
    assert cfg["wakeword_threshold"] == pytest.approx(0.55)
    assert cfg["tts_speed"] == pytest.approx(0.85)
    assert bridge.mic_device_id == 2
    assert bridge.pipeline is not None
    assert bridge.pipeline.module1.enable_deepfilter is False
    assert bridge.pipeline.module2.threshold == pytest.approx(0.55)
    assert bridge.pipeline.module7.speech_speed == pytest.approx(0.85)

    # Giả lập client bấm "Bật Micro" với payload {} không ghi đè mất device_id đã lưu
    captured_start: list[int | None] = []
    orig_start_mic = bridge.start_mic

    async def _fake_start_mic(device_id: int | None = None):
        captured_start.append(device_id)
        return {"status": "STARTED", "device_id": device_id}

    bridge.start_mic = _fake_start_mic  # type: ignore[method-assign]
    start_res = client.post("/api/meeting/start", json={})
    assert start_res.status_code == 200
    assert captured_start == [2]
    bridge.start_mic = orig_start_mic  # type: ignore[method-assign]

    res_reset_check = client.post(
        "/api/audio/settings",
        json={"input_device_id": None, "output_device_id": None, "output_mode": "browser"},
    )
    assert res_reset_check.status_code == 200
    assert res_reset_check.json()["input_device_id"] is None
    assert client.get("/api/status").json()["mic_device_id"] is None

    tone_res = client.post("/api/audio/test-speaker")
    assert tone_res.status_code == 200
    assert tone_res.json()["status"] == "PLAYED_BROWSER"

    stop_res = client.post("/api/tts/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["status"] == "TTS_STOPPED"
    assert client.get("/api/status").json()["pipeline_state"] == "IDLE"

    # Kiểm chứng /api/tts/stop KHÔNG xóa working_context của Module 5
    bridge.pipeline.module5.update_context_state(
        {
            "raw_text": "Thảo luận kiến trúc 7 mô hình hệ thống RooM",
            "intent": "Query_Project_Knowledge",
            "slots": {"TOPIC": "7 mô hình"},
        },
        speaker_id="Speaker_1",
    )
    turns_before = len(bridge.pipeline.module5.working_context)
    assert turns_before >= 1
    assert client.post("/api/tts/stop").status_code == 200
    assert len(bridge.pipeline.module5.working_context) == turns_before

    # Kiểm chứng lưu bền vững audio_settings.json khi tạo DemoBridge mới trên cùng thư mục
    client.post(
        "/api/audio/settings",
        json={"input_device_id": 2, "output_mode": "browser", "wakeword_threshold": 0.75, "tts_speed": 0.90},
    )
    reloaded = DemoBridge(db_path=bridge.db.db_path, auto_load_models=False)
    assert reloaded.mic_device_id == 2
    assert reloaded.audio_output_mode == "browser"
    assert reloaded.wakeword_threshold == pytest.approx(0.75)
    assert reloaded.tts_speed == pytest.approx(0.90)
