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
    error TEXT,
    worker TEXT,
    web INTEGER DEFAULT 0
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
    columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()}
    if "worker" not in columns:
        connection.execute("ALTER TABLE jobs ADD COLUMN worker TEXT")
        connection.commit()
    if "web" not in columns:
        connection.execute("ALTER TABLE jobs ADD COLUMN web INTEGER DEFAULT 0")
        connection.commit()
    return connection


def create(question: str, db_path: Path | None = None, web: bool = False) -> str:
    job_id = uuid.uuid4().hex[:12]
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO jobs(id, question, status, created_at, web) VALUES(?, ?, 'queued', ?, ?)",
            (job_id, question, _now(), int(bool(web))),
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


def claim_next(worker: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """原子领取一个 queued 任务；多进程并发时只有一个能拿到。"""
    with closing(_connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if not row:
            connection.commit()
            return None
        updated = connection.execute(
            "UPDATE jobs SET status = 'running', started_at = ?, worker = ? "
            "WHERE id = ? AND status = 'queued'",
            (_now(), worker, row["id"]),
        )
        connection.commit()
        if updated.rowcount != 1:
            return None
    return get(row["id"], db_path=db_path)


def cancel(job_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """只取消排队中的任务；运行中的会商无法中断。"""
    with closing(_connect(db_path)) as connection, connection:
        changed = connection.execute(
            "UPDATE jobs SET status = 'cancelled', finished_at = ? "
            "WHERE id = ? AND status = 'queued'",
            (_now(), job_id),
        ).rowcount
    row = get(job_id, db_path=db_path)
    if row and changed == 0 and row["status"] == "running":
        row["cancel_error"] = "任务已开始执行，无法取消"
    return row


def requeue_stale(db_path: Path | None = None) -> int:
    """服务启动时把上次崩溃留下的 running 任务放回队列。"""
    with closing(_connect(db_path)) as connection, connection:
        return connection.execute(
            "UPDATE jobs SET status = 'queued', worker = NULL WHERE status = 'running'"
        ).rowcount


def counts(db_path: Path | None = None) -> dict[str, int]:
    with closing(_connect(db_path)) as connection:
        rows = connection.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
    return {row["status"]: row["n"] for row in rows}
