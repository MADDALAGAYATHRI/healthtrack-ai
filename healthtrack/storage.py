"""SQLite persistence for saved results. All queries are parameterised."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from healthtrack.ml.model import Prediction

SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    symptoms TEXT NOT NULL,      -- JSON list of strings
    predictions TEXT NOT NULL    -- JSON list of {condition, confidence}
)
"""


@dataclass(frozen=True)
class SavedResult:
    id: int
    created_at: str
    symptoms: list[str]
    predictions: list[Prediction]


class ResultStore:
    def __init__(self, db_path: str | Path):
        # A file path is required: ":memory:" would create a separate empty DB per connection.
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, symptoms: list[str], predictions: list[Prediction]) -> int:
        payload = json.dumps([{"condition": p.condition, "confidence": p.confidence} for p in predictions])
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO saved_results (created_at, symptoms, predictions) VALUES (?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(symptoms), payload),
            )
            return int(cursor.lastrowid)

    def list(self) -> list[SavedResult]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM saved_results ORDER BY id DESC").fetchall()
        return [self._to_result(row) for row in rows]

    def get(self, result_id: int) -> SavedResult | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM saved_results WHERE id = ?", (result_id,)).fetchone()
        return self._to_result(row) if row else None

    def delete(self, result_id: int) -> bool:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM saved_results WHERE id = ?", (result_id,)).rowcount > 0

    @staticmethod
    def _to_result(row: sqlite3.Row) -> SavedResult:
        return SavedResult(
            id=row["id"],
            created_at=row["created_at"],
            symptoms=json.loads(row["symptoms"]),
            predictions=[Prediction(p["condition"], p["confidence"]) for p in json.loads(row["predictions"])],
        )
