"""
room_voice_demo/database.py
===========================
Quản lý cơ sở dữ liệu SQLite cục bộ cho Local AI Meeting Web App (`room_voice_demo`).
Bao gồm 5 bảng chuẩn hóa:
  - meetings
  - utterances
  - assistant_messages
  - action_items
  - schedules
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "demo_meetings.db"


class DemoDatabase:
    """Lớp lưu trữ SQLite an toàn đa luồng cho các phiên họp thử nghiệm."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    id                TEXT PRIMARY KEY,
                    title             TEXT NOT NULL,
                    status            TEXT NOT NULL DEFAULT 'ACTIVE',
                    participants_json TEXT NOT NULL DEFAULT '[]',
                    rolling_summary   TEXT NOT NULL DEFAULT '',
                    current_topic     TEXT NOT NULL DEFAULT 'General Technical Discussion',
                    estimated_tokens  INTEGER NOT NULL DEFAULT 0,
                    created_at        REAL NOT NULL,
                    ended_at          REAL
                );

                CREATE TABLE IF NOT EXISTS utterances (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id        TEXT NOT NULL,
                    speaker_id        TEXT NOT NULL,
                    raw_text          TEXT NOT NULL,
                    intent            TEXT NOT NULL DEFAULT '',
                    intent_confidence REAL NOT NULL DEFAULT 0.0,
                    slots_json        TEXT NOT NULL DEFAULT '{}',
                    created_at        REAL NOT NULL,
                    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS assistant_messages (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id       TEXT NOT NULL,
                    markdown_text    TEXT NOT NULL,
                    rag_sources_json TEXT NOT NULL DEFAULT '[]',
                    latency_ms       REAL NOT NULL DEFAULT 0.0,
                    telemetry_json   TEXT NOT NULL DEFAULT '{}',
                    created_at       REAL NOT NULL,
                    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS action_items (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id TEXT NOT NULL,
                    task_title TEXT NOT NULL,
                    assignee   TEXT NOT NULL DEFAULT 'Chưa phân công',
                    deadline   TEXT NOT NULL DEFAULT '',
                    priority   TEXT NOT NULL DEFAULT 'High',
                    status     TEXT NOT NULL DEFAULT 'OPEN',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS schedules (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id        TEXT NOT NULL,
                    meeting_title     TEXT NOT NULL,
                    start_time        TEXT NOT NULL,
                    duration_minutes  INTEGER NOT NULL DEFAULT 45,
                    participants_json TEXT NOT NULL DEFAULT '[]',
                    created_at        REAL NOT NULL,
                    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Meetings CRUD
    # ------------------------------------------------------------------
    def create_meeting(
        self,
        title: str = "Cuộc họp mới",
        participants: list[str] | None = None,
    ) -> dict[str, Any]:
        meeting_id = f"mtg_{uuid.uuid4().hex[:10]}"
        now = time.time()
        clean_title = title.strip() or f"Cuộc họp {datetime.fromtimestamp(now).strftime('%H:%M %d/%m')}"
        clean_participants = participants if participants else ["Speaker_1", "Speaker_2"]

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO meetings (id, title, status, participants_json, created_at)
                VALUES (?, ?, 'ACTIVE', ?, ?)
                """,
                (meeting_id, clean_title, json.dumps(clean_participants, ensure_ascii=False), now),
            )
            self._conn.commit()
        return self.get_meeting(meeting_id) or {}

    def get_meeting(self, meeting_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
        return self._row_to_meeting(row) if row else None

    def list_meetings(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.*,
                       (SELECT COUNT(*) FROM utterances u WHERE u.meeting_id = m.id) AS utterance_count,
                       (SELECT COUNT(*) FROM action_items a WHERE a.meeting_id = m.id) AS action_count
                FROM meetings m
                ORDER BY m.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = self._row_to_meeting(r)
            item["utterance_count"] = int(r["utterance_count"])
            item["action_count"] = int(r["action_count"])
            result.append(item)
        return result

    def end_meeting(self, meeting_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE meetings SET status = 'ENDED', ended_at = ? WHERE id = ?",
                (now, meeting_id),
            )
            self._conn.commit()
        return self.get_meeting(meeting_id)

    def update_meeting_memory(
        self,
        meeting_id: str,
        current_topic: str,
        rolling_summary: str,
        estimated_tokens: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE meetings
                SET current_topic = ?, rolling_summary = ?, estimated_tokens = ?
                WHERE id = ?
                """,
                (current_topic, rolling_summary, estimated_tokens, meeting_id),
            )
            self._conn.commit()

    def get_meeting_detail(self, meeting_id: str) -> dict[str, Any] | None:
        meeting = self.get_meeting(meeting_id)
        if not meeting:
            return None

        with self._lock:
            utt_rows = self._conn.execute(
                "SELECT * FROM utterances WHERE meeting_id = ? ORDER BY created_at ASC, id ASC",
                (meeting_id,),
            ).fetchall()
            msg_rows = self._conn.execute(
                "SELECT * FROM assistant_messages WHERE meeting_id = ? ORDER BY created_at ASC, id ASC",
                (meeting_id,),
            ).fetchall()
            act_rows = self._conn.execute(
                "SELECT * FROM action_items WHERE meeting_id = ? ORDER BY created_at DESC, id DESC",
                (meeting_id,),
            ).fetchall()
            sch_rows = self._conn.execute(
                "SELECT * FROM schedules WHERE meeting_id = ? ORDER BY created_at DESC, id DESC",
                (meeting_id,),
            ).fetchall()

        meeting["utterances"] = [
            {
                "id": r["id"],
                "speaker_id": r["speaker_id"],
                "raw_text": r["raw_text"],
                "intent": r["intent"],
                "intent_confidence": float(r["intent_confidence"]),
                "slots": json.loads(r["slots_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in utt_rows
        ]
        meeting["assistant_messages"] = [
            {
                "id": r["id"],
                "markdown_text": r["markdown_text"],
                "rag_sources": json.loads(r["rag_sources_json"] or "[]"),
                "latency_ms": float(r["latency_ms"]),
                "telemetry": json.loads(r["telemetry_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in msg_rows
        ]
        meeting["action_items"] = [dict(r) for r in act_rows]
        meeting["schedules"] = [
            {
                "id": r["id"],
                "meeting_id": r["meeting_id"],
                "meeting_title": r["meeting_title"],
                "start_time": r["start_time"],
                "duration_minutes": int(r["duration_minutes"]),
                "participants": json.loads(r["participants_json"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in sch_rows
        ]
        return meeting

    # ------------------------------------------------------------------
    # Utterances, Assistant Messages, Action Items & Schedules
    # ------------------------------------------------------------------
    def add_utterance(
        self,
        meeting_id: str,
        speaker_id: str,
        raw_text: str,
        intent: str = "",
        intent_confidence: float = 0.0,
        slots: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        slots_json = json.dumps(slots or {}, ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO utterances (meeting_id, speaker_id, raw_text, intent, intent_confidence, slots_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (meeting_id, speaker_id, raw_text, intent, float(intent_confidence), slots_json, now),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        return {
            "id": row_id,
            "meeting_id": meeting_id,
            "speaker_id": speaker_id,
            "raw_text": raw_text,
            "intent": intent,
            "intent_confidence": float(intent_confidence),
            "slots": slots or {},
            "created_at": now,
        }

    def add_assistant_message(
        self,
        meeting_id: str,
        markdown_text: str,
        rag_sources: list[dict[str, Any]] | None = None,
        latency_ms: float = 0.0,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO assistant_messages (meeting_id, markdown_text, rag_sources_json, latency_ms, telemetry_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    meeting_id,
                    markdown_text,
                    json.dumps(rag_sources or [], ensure_ascii=False),
                    float(latency_ms),
                    json.dumps(telemetry or {}, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        return {
            "id": row_id,
            "meeting_id": meeting_id,
            "markdown_text": markdown_text,
            "rag_sources": rag_sources or [],
            "latency_ms": float(latency_ms),
            "telemetry": telemetry or {},
            "created_at": now,
        }

    def add_action_item(
        self,
        meeting_id: str,
        task_title: str,
        assignee: str = "Chưa phân công",
        deadline: str = "",
        priority: str = "High",
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO action_items (meeting_id, task_title, assignee, deadline, priority, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (meeting_id, task_title, assignee, deadline, priority, now),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        return {
            "id": row_id,
            "meeting_id": meeting_id,
            "task_title": task_title,
            "assignee": assignee,
            "deadline": deadline,
            "priority": priority,
            "status": "OPEN",
            "created_at": now,
        }

    def update_action_status(self, action_id: int, status: str) -> dict[str, Any] | None:
        normalized = "DONE" if status.upper() == "DONE" else "OPEN"
        with self._lock:
            self._conn.execute(
                "UPDATE action_items SET status = ? WHERE id = ?",
                (normalized, action_id),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM action_items WHERE id = ?", (action_id,)).fetchone()
        return dict(row) if row else None

    def add_schedule(
        self,
        meeting_id: str,
        meeting_title: str,
        start_time: str,
        duration_minutes: int = 45,
        participants: list[str] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        clean_parts = participants or []
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO schedules (meeting_id, meeting_title, start_time, duration_minutes, participants_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    meeting_id,
                    meeting_title,
                    start_time,
                    duration_minutes,
                    json.dumps(clean_parts, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        return {
            "id": row_id,
            "meeting_id": meeting_id,
            "meeting_title": meeting_title,
            "start_time": start_time,
            "duration_minutes": duration_minutes,
            "participants": clean_parts,
            "created_at": now,
        }

    # ------------------------------------------------------------------
    # Export Markdown
    # ------------------------------------------------------------------
    def export_meeting_markdown(self, meeting_id: str) -> str | None:
        detail = self.get_meeting_detail(meeting_id)
        if not detail:
            return None

        created_dt = datetime.fromtimestamp(detail["created_at"]).strftime("%Y-%m-%d %H:%M:%S")
        ended_dt = (
            datetime.fromtimestamp(detail["ended_at"]).strftime("%Y-%m-%d %H:%M:%S")
            if detail.get("ended_at")
            else "Đang diễn ra"
        )
        participants = ", ".join(detail.get("participants", []))

        lines = [
            f"# Biên bản Cuộc họp: {detail['title']}",
            "",
            f"- **Mã phiên:** `{detail['id']}`",
            f"- **Trạng thái:** {detail['status']}",
            f"- **Bắt đầu:** {created_dt} | **Kết thúc:** {ended_dt}",
            f"- **Thành viên tham gia:** {participants}",
            f"- **Chủ đề trọng tâm (Topic):** {detail.get('current_topic', '')}",
            "",
            "---",
            "",
            "## 1. Tóm tắt Cuộc họp (Rolling Summary)",
            detail.get("rolling_summary") or "_Chưa có tóm tắt tự động._",
            "",
            "## 2. Action Items (Jira Tickets)",
        ]

        actions = detail.get("action_items", [])
        if actions:
            lines.extend([
                "| ID | Trạng thái | Nhiệm vụ | Người phụ trách | Hạn chót | Độ ưu tiên |",
                "| :---: | :---: | :--- | :--- | :--- | :---: |",
            ])
            for a in actions:
                lines.append(
                    f"| #{a['id']} | `{a['status']}` | {a['task_title']} | {a['assignee']} | {a['deadline']} | `{a['priority']}` |"
                )
        else:
            lines.append("_Chưa ghi nhận Action Item nào._")

        lines.extend(["", "## 3. Lịch họp Tiếp theo (Follow-up)"])
        schedules = detail.get("schedules", [])
        if schedules:
            for s in schedules:
                parts = ", ".join(s.get("participants", [])) or "Nhóm dự án"
                lines.append(
                    f"- **{s['meeting_title']}** — Thời gian: `{s['start_time']}` ({s['duration_minutes']} phút) | Thành phần: {parts}"
                )
        else:
            lines.append("_Chưa có lịch họp follow-up nào._")

        lines.extend(["", "## 4. Nhật ký Transcript & Phân tích NLU"])
        for u in detail.get("utterances", []):
            ts = datetime.fromtimestamp(u["created_at"]).strftime("%H:%M:%S")
            slots_str = json.dumps(u["slots"], ensure_ascii=False) if u["slots"] else "{}"
            lines.append(
                f"- `[{ts}]` **{u['speaker_id']}**: {u['raw_text']}  \n  *Intent:* `{u['intent']}` ({u['intent_confidence']:.2f}) | *Slots:* `{slots_str}`"
            )

        lines.extend(["", "## 5. Phản hồi Trợ lý AI Star Light"])
        for m in detail.get("assistant_messages", []):
            ts = datetime.fromtimestamp(m["created_at"]).strftime("%H:%M:%S")
            lines.append(f"### `[{ts}]` Phản hồi AI (Latency: {m['latency_ms']:.1f} ms)")
            lines.append(m["markdown_text"])
            if m.get("rag_sources"):
                src_titles = ", ".join(f"[{s.get('id', '')}] {s.get('title', '')}" for s in m["rag_sources"])
                lines.append(f"> Nguồn RAG: {src_titles}")
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def _row_to_meeting(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "status": row["status"],
            "participants": json.loads(row["participants_json"] or "[]"),
            "rolling_summary": row["rolling_summary"],
            "current_topic": row["current_topic"],
            "estimated_tokens": int(row["estimated_tokens"]),
            "created_at": float(row["created_at"]),
            "ended_at": float(row["ended_at"]) if row["ended_at"] is not None else None,
        }
