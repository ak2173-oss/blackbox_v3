import os
import sqlite3
from typing import Any, Dict, Optional

from .utils import ensure_dir, utc_now


SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    message TEXT,
    duration_seconds REAL,
    details TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(recording_id) REFERENCES recordings(id)
);

CREATE INDEX IF NOT EXISTS idx_stage_runs_lookup
ON stage_runs(recording_id, stage, fingerprint);
"""


class Storage:
    def __init__(self, root_dir: str) -> None:
        self.root_dir = root_dir
        self.artifacts_dir = os.path.join(root_dir, "artifacts")
        self.data_dir = os.path.join(root_dir, "data")
        self.state_dir = os.path.join(self.artifacts_dir, "state")
        ensure_dir(self.state_dir)
        self.db_path = os.path.join(self.state_dir, "blackbox.sqlite")
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            self._ensure_columns(conn)

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        existing = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(stage_runs)").fetchall()
        }
        if "duration_seconds" not in existing:
            conn.execute("ALTER TABLE stage_runs ADD COLUMN duration_seconds REAL")
        if "details" not in existing:
            conn.execute("ALTER TABLE stage_runs ADD COLUMN details TEXT")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def add_recording(self, recording: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO recordings (id, source_path, stored_path, sha256, added_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    recording["id"],
                    recording["source_path"],
                    recording["stored_path"],
                    recording["sha256"],
                    recording["added_at"],
                ),
            )

    def get_recording(self, recording_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
        if not row:
            return None
        return dict(row)

    def list_recordings(self) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM recordings").fetchall()
        return {row["id"]: dict(row) for row in rows}

    def record_stage(
        self,
        recording_id: str,
        stage: str,
        status: str,
        artifact_path: str,
        fingerprint: str,
        message: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        details: Optional[str] = None,
    ) -> None:
        now = utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM stage_runs
                WHERE recording_id = ? AND stage = ? AND fingerprint = ?
                """,
                (recording_id, stage, fingerprint),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE stage_runs
                    SET status = ?, artifact_path = ?, message = ?, duration_seconds = ?, details = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status, artifact_path, message, duration_seconds, details, now, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO stage_runs
                    (recording_id, stage, status, artifact_path, fingerprint, message, duration_seconds, details, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recording_id,
                        stage,
                        status,
                        artifact_path,
                        fingerprint,
                        message,
                        duration_seconds,
                        details,
                        now,
                        now,
                    ),
                )

    def get_stage(self, recording_id: str, stage: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM stage_runs
                WHERE recording_id = ? AND stage = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (recording_id, stage),
            ).fetchone()
        if not row:
            return None
        return dict(row)

    def stage_is_done(
        self,
        recording_id: str,
        stage: str,
        fingerprint: str,
        artifact_path: str,
    ) -> bool:
        if not os.path.exists(artifact_path):
            return False
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT status FROM stage_runs
                WHERE recording_id = ? AND stage = ? AND fingerprint = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (recording_id, stage, fingerprint),
            ).fetchone()
        if not row:
            return False
        return row["status"] == "done"

    def list_stage_runs(self, recording_id: str) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM stage_runs
                WHERE recording_id = ?
                ORDER BY updated_at DESC
                """,
                (recording_id,),
            ).fetchall()
        results: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            stage = row["stage"]
            if stage not in results:
                results[stage] = dict(row)
        return results
