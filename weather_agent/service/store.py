#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""异步任务存储：会商提交后落 SQLite，客户端按 job_id 轮询。"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "jobs.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    run_id TEXT,
    result TEXT,
    error TEXT
)
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def create(question: str, db_path: Path | None = None) -> str:
    job_id = uuid.uuid4().hex[:12]
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO jobs(id, question, status, created_at) VALUES(?, ?, 'queued', ?)",
            (job_id, question, _now()),
        )
    return job_id


def update(job_id: str, db_path: Path | None = None, **fields: Any) -> None:
    if not fields:
        return
    columns = ", ".join(f"{key} = ?" for key in fields)
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(f"UPDATE jobs SET {columns} WHERE id = ?",
                           (*fields.values(), job_id))


def get(job_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def counts(db_path: Path | None = None) -> dict[str, int]:
    with closing(_connect(db_path)) as connection:
        rows = connection.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
    return {row["status"]: row["n"] for row in rows}
