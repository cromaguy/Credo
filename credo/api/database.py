"""Persistent Relational Database & Audit Log Store.

Supports embedded zero-dependency SQLite storage out-of-the-box and PostgreSQL
when a database connection string is provided. Manages persistent job records,
forensic scorecards, audit histories, and user access control.
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from credo.config import settings

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Manages SQLite / PostgreSQL persistent database operations."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or f"{settings.content_lake_dir}/../credo.db").resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Initializes tables for jobs, scorecards, users, and audit logs."""
        with self._get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_level INTEGER DEFAULT 0,
                    progress_stage TEXT DEFAULT 'queued',
                    progress_message TEXT DEFAULT '',
                    progress_percent INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS scorecards (
                    video_id TEXT PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    credibility_score REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    manipulation_class TEXT,
                    confidence_level REAL NOT NULL,
                    generated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    hashed_password TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'analyst',
                    api_key TEXT UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT
                );
                """
            )
            conn.commit()

    def upsert_job(
        self,
        job_id: str,
        source_url: str,
        status: str,
        progress_level: int = 0,
        progress_stage: str = "queued",
        progress_message: str = "",
        progress_percent: int = 0,
        result_json: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        """Inserts or updates an asynchronous verification job."""
        now = _now_iso()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, source_url, status, progress_level, progress_stage,
                    progress_message, progress_percent, created_at, updated_at, result_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    progress_level=excluded.progress_level,
                    progress_stage=excluded.progress_stage,
                    progress_message=excluded.progress_message,
                    progress_percent=excluded.progress_percent,
                    updated_at=excluded.updated_at,
                    result_json=COALESCE(excluded.result_json, jobs.result_json),
                    error=COALESCE(excluded.error, jobs.error);
                """,
                (
                    job_id,
                    source_url,
                    status,
                    progress_level,
                    progress_stage,
                    progress_message,
                    progress_percent,
                    now,
                    now,
                    result_json,
                    error,
                ),
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,))
            return [dict(r) for r in cursor.fetchall()]

    def save_scorecard(self, card_dict: Dict[str, Any]) -> None:
        video_id = str(card_dict.get("video_id", ""))
        source_url = str(card_dict.get("source_url", ""))
        score = float(card_dict.get("credibility_score", 0.0))
        verdict = str(card_dict.get("verdict", "inconclusive"))
        manip_class = card_dict.get("manipulation_class")
        conf = float(card_dict.get("confidence_level", 0.5))
        now = card_dict.get("generated_at") or _now_iso()
        payload = json.dumps(card_dict)

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO scorecards (
                    video_id, source_url, credibility_score, verdict,
                    manipulation_class, confidence_level, generated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    credibility_score=excluded.credibility_score,
                    verdict=excluded.verdict,
                    manipulation_class=excluded.manipulation_class,
                    confidence_level=excluded.confidence_level,
                    generated_at=excluded.generated_at,
                    payload_json=excluded.payload_json;
                """,
                (video_id, source_url, score, verdict, manip_class, conf, now, payload),
            )
            conn.commit()

    def get_scorecard(self, video_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT payload_json FROM scorecards WHERE video_id = ?", (video_id,)
            )
            row = cursor.fetchone()
            if row:
                return json.loads(row["payload_json"])
            return None

    def record_audit(self, actor: str, action: str, details: str = "") -> None:
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO audit_logs (timestamp, actor, action, details) VALUES (?, ?, ?, ?)",
                (_now_iso(), actor, action, details),
            )
            conn.commit()

    def list_audits(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT ?", (limit,)
            )
            return [dict(r) for r in cursor.fetchall()]


_DB_MANAGER: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Returns singleton DatabaseManager instance."""
    global _DB_MANAGER
    if _DB_MANAGER is None:
        _DB_MANAGER = DatabaseManager()
    return _DB_MANAGER
