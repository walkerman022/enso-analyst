#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""跨进程限流：SQLite 原子计数，多 worker 共享同一配额。

为什么不用内存：uvicorn 多进程时每个进程各有一份计数，限流失效。
表结构简单到可以手写 SQL，不引入 Redis。
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "rate.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS counters (
    identity TEXT NOT NULL,
    window INTEGER NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (identity, window)
)
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.execute(SCHEMA)
    return connection


def check(identity: str, limit: int, db_path: Path | None = None) -> bool:
    """返回 True 表示放行；False 表示超限。"""
    window = int(time.time() // 60)
    with closing(_connect(db_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT count FROM counters WHERE identity = ? AND window = ?",
            (identity, window),
        ).fetchone()
        current = row[0] if row else 0
        if current >= limit:
            connection.rollback()
            return False
        connection.execute(
            "INSERT INTO counters(identity, window, count) VALUES(?, ?, 1) "
            "ON CONFLICT(identity, window) DO UPDATE SET count = count + 1",
            (identity, window),
        )
        connection.commit()
        if window % 10 == 0:
            connection.execute("DELETE FROM counters WHERE window < ?", (window - 2,))
            connection.commit()
    return True
