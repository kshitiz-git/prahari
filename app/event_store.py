from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List


class EventStore:
    """Tiny SQLite store for detection/alert/stat events."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_table()

    def _ensure_table(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            # detection rows land at frame rate; WAL keeps per-event commits cheap
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT,
                    payload TEXT,
                    ts TEXT
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts DESC)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_events_type_ts ON events(type, ts)")
            self._conn.commit()

    def log(self, event: Dict) -> None:
        event_type = event.get("type", "unknown")
        ts = event.get("timestamp")
        # store ISO string when available
        if ts is not None:
            ts_str = ts if isinstance(ts, str) else str(ts)
        else:
            ts_str = None
        payload = json.dumps(event, default=str)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("INSERT INTO events(type, payload, ts) VALUES (?, ?, ?)", (event_type, payload, ts_str))
            self._conn.commit()

    def fetch_recent(self, limit: int = 50, event_type: str | None = None) -> List[Dict]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            cur = self._conn.cursor()
            if event_type:
                cur.execute(
                    "SELECT id, type, payload, ts FROM events WHERE type = ? ORDER BY id DESC LIMIT ?",
                    (event_type, limit),
                )
            else:
                cur.execute(
                    "SELECT id, type, payload, ts FROM events ORDER BY id DESC LIMIT ?", (limit,)
                )
            rows = cur.fetchall()
        results: List[Dict] = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except Exception:
                payload = {}
            results.append({"id": row["id"], "type": row["type"], "timestamp": row["ts"], "payload": payload})
        return results

    def count_since(self, event_type: str, since_iso: str) -> int:
        """Rows of one type at or after an ISO timestamp. Timestamps are stored as
        ISO-8601 UTC strings, which sort lexicographically the same way they sort
        chronologically, so a plain string compare is a correct time filter."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM events WHERE type = ? AND ts >= ?", (event_type, since_iso)
            )
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
