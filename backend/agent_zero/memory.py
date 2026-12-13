import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, Dict,Any

DB_PATH = "agent_zero_memory.db"

class PatternMemory:
    def __init__(self, db_path:str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS verified_patches (
                    signature TEXT PRIMARY KEY,
                    agent_name TEXT NOT NULL,
                    failure_type TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    patched_system_prompt TEXT NOT NULL,
                    diff_summary TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.commit()

    def lookup(self, signature: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM verified_patches WHERE signature = ?",
                (signature,),
            ).fetchone()
            return dict(row) if row else None

    def save_patch(
            self,
            signature: str,
            agent_name: str,
            failure_type: str,
            root_cause: str,
            patched_system_prompt: str,
            diff_summary: str
    ) -> None:
        now = datetime.now(timezone.utc).isocalendar()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO verified_patches (
                    signature, agent_name, failure_type, root_cause,
                    patched_system_prompt, diff_summary, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(signature) DO UPDATE SET
                    root_cause = excluded.root_cause,
                    patched_system_prompt = excluded.patched_system_prompt,
                    diff_summary = excluded.diff_summary,
                    updated_at = excluded.updated_at
            """, (
                signature,
                agent_name,
                failure_type,
                root_cause,
                patched_system_prompt,
                diff_summary,
                now,
            ))
            conn.commit()