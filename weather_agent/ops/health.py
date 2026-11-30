#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""业务化监测的最小闭环：每日拉数、判断新鲜度、记录状态。

为什么需要：
"业务化"不是界面好看，是数据断了有人知道。这里只做三件事：
1. 定时调用三个取数工具；
2. 用数据期判断是否超过阈值；
3. 把结果写 SQLite，供 /ops/status 和页面展示。

不做：分布式调度、告警平台、自动补数。那些超出单机项目边界。
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "ops.db"

# 指标：名称、取数函数、取期函数、新鲜度阈值（天）
SPECS: list[tuple[str, Callable[[], Any], Callable[[dict], str | None], int]] = []

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    indicator TEXT NOT NULL,
    period TEXT,
    updated_at TEXT,
    status TEXT NOT NULL,
    age_days INTEGER,
    latency_ms INTEGER,
    error TEXT
)
"""

_SEASON_CENTER = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def parse_period(text: str | None) -> date | None:
    """把 "ASO 2026" / "2026-10" 解析成用于计算天数的日期。"""
    if not text:
        return None
    raw = str(text).strip()
    try:
        if len(raw) >= 7 and raw[4] == "-":
            year, month = int(raw[:4]), int(raw[5:7])
            return date(year, month, 1)
        parts = raw.split()
        if len(parts) == 2 and parts[0].upper() in _SEASON_CENTER:
            return date(int(parts[1]), _SEASON_CENTER[parts[0].upper()], 15)
    except (ValueError, IndexError):
        return None
    return None


def freshness(period: date | None, threshold_days: int, today: date | None = None) -> tuple[str, int | None]:
    if period is None:
        return "unknown", None
    age = ((today or date.today()) - period).days
    return ("stale" if age > threshold_days else "fresh"), age


def record(indicator: str, period: str | None, updated_at: str | None, status: str,
           age_days: int | None, latency_ms: int, error: str | None = None,
           db_path: Path | None = None) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO checks(ts, indicator, period, updated_at, status, age_days, latency_ms, error) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), indicator, period,
             updated_at, status, age_days, latency_ms, error),
        )


def latest(db_path: Path | None = None) -> list[dict[str, Any]]:
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT c.* FROM checks c JOIN ("
            "  SELECT indicator, MAX(id) AS mid FROM checks GROUP BY indicator"
            ") m ON c.id = m.mid ORDER BY c.indicator"
        ).fetchall()
    return [dict(row) for row in rows]


def _specs() -> list[tuple[str, Callable[[], Any], Callable[[dict], str | None], int]]:
    from weather_agent.tools.enso_fetch import fetch_enso_index
    from weather_agent.tools.nino_regions import fetch_nino_regions
    from weather_agent.tools.soi import fetch_soi
    return [
        ("ONI", fetch_enso_index, lambda p: p.get("label") or p.get("period"), 90),
        ("SOI", fetch_soi, lambda p: (p.get("latest") or {}).get("period"), 45),
        ("Niño 分区", fetch_nino_regions, lambda p: (p.get("latest") or {}).get("period"), 45),
    ]


def run_checks(db_path: Path | None = None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name, fetch, pick_period, threshold in _specs():
        started = time.perf_counter()
        error = None
        period = None
        updated_at = None
        try:
            payload = fetch()
            if isinstance(payload, str):
                error = payload[:200]
                status, age = "error", None
            else:
                period = pick_period(payload)
                updated_at = payload.get("updated_at")
                status, age = freshness(parse_period(period), threshold)
        except Exception as exc:
            status, age = "error", None
            error = f"{type(exc).__name__}: {exc}"
        latency = int((time.perf_counter() - started) * 1000)
        record(name, period, updated_at, status, age, latency, error, db_path=db_path)
        result.append({"indicator": name, "period": period, "status": status,
                       "age_days": age, "latency_ms": latency, "error": error})
    return result
