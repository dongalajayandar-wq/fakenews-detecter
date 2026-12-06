"""Small SQLite data layer with parameterized statements."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def connect(database_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(database_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path: str | Path) -> None:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT '',
                news_text TEXT NOT NULL,
                prediction TEXT NOT NULL CHECK (prediction IN ('REAL', 'FAKE')),
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 100),
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute("CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at DESC)")


def save_analysis(database_path: str | Path, *, title: str, news_text: str, prediction: str, confidence: float) -> dict:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    with closing(connect(database_path)) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO analyses (title, news_text, prediction, confidence, created_at) VALUES (?, ?, ?, ?, ?)",
            (title, news_text, prediction, confidence, created_at),
        )
        row = connection.execute("SELECT * FROM analyses WHERE id = ?", (cursor.lastrowid,)).fetchone()
    return dict(row)


def list_analyses(database_path: str | Path, limit: int = 50) -> list[dict]:
    with closing(connect(database_path)) as connection, connection:
        rows = connection.execute(
            "SELECT * FROM analyses ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def delete_analysis(database_path: str | Path, analysis_id: int) -> bool:
    with closing(connect(database_path)) as connection, connection:
        cursor = connection.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    return cursor.rowcount > 0


def clear_analyses(database_path: str | Path) -> int:
    with closing(connect(database_path)) as connection, connection:
        cursor = connection.execute("DELETE FROM analyses")
    return cursor.rowcount


def get_statistics(database_path: str | Path) -> dict:
    with closing(connect(database_path)) as connection, connection:
        row = connection.execute(
            """SELECT COUNT(*) AS total,
                SUM(CASE WHEN prediction = 'REAL' THEN 1 ELSE 0 END) AS real,
                SUM(CASE WHEN prediction = 'FAKE' THEN 1 ELSE 0 END) AS fake
                FROM analyses"""
        ).fetchone()
    return {"total": row["total"] or 0, "real": row["real"] or 0, "fake": row["fake"] or 0}

