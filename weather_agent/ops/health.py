#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""业务化数据监测：拉取、质检、新鲜度、修订检测、告警、可用率。

边界：
- 只做单机最小闭环，不引入 Airflow/Prometheus；
- 质检是规则式（值域、连续性、完整性），能挡住明显脏数据，不做统计异常检测；
- 告警只支持 webhook + 日志，不接值班平台。
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import urllib.request
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "ops.db"
LOGGER = logging.getLogger("weather_agent.ops")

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
    error TEXT,
    qc TEXT,
    revised INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS alert_state (
    indicator TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    ts TEXT NOT NULL
)
"""

_SEASON_CENTER = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}
RANGE = (-5.0, 5.0)


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(checks)").fetchall()}
    if "qc" not in columns:
        connection.execute("ALTER TABLE checks ADD COLUMN qc TEXT")
    if "revised" not in columns:
        connection.execute("ALTER TABLE checks ADD COLUMN revised INTEGER DEFAULT 0")
    connection.commit()
    return connection


def parse_period(text: str | None) -> date | None:
    if not text:
        return None
    raw = str(text).strip()
    try:
        if len(raw) >= 7 and raw[4] == "-":
            return date(int(raw[:4]), int(raw[5:7]), 1)
        parts = raw.split()
        if len(parts) == 2 and parts[0].upper() in _SEASON_CENTER:
            return date(int(parts[1]), _SEASON_CENTER[parts[0].upper()], 15)
    except (ValueError, IndexError):
        return None
    return None


def _month_gap(prev: date | None, cur: date | None) -> int | None:
    if prev is None or cur is None:
        return None
    return (cur.year - prev.year) * 12 + (cur.month - prev.month)


def freshness(period: date | None, threshold_days: int, today: date | None = None) -> tuple[str, int | None]:
    if period is None:
        return "unknown", None
    age = ((today or date.today()) - period).days
    return ("stale" if age > threshold_days else "fresh"), age


def record(indicator: str, period: str | None, updated_at: str | None, status: str,
           age_days: int | None, latency_ms: int, error: str | None = None,
           qc: list[str] | None = None, revised: bool = False,
           db_path: Path | None = None) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO checks(ts, indicator, period, updated_at, status, age_days, latency_ms, error, qc, revised) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), indicator, period,
             updated_at, status, age_days, latency_ms, error,
             json.dumps(qc or [], ensure_ascii=False), int(revised)),
        )


def latest(db_path: Path | None = None) -> list[dict[str, Any]]:
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT c.* FROM checks c JOIN ("
            "  SELECT indicator, MAX(id) AS mid FROM checks GROUP BY indicator"
            ") m ON c.id = m.mid ORDER BY c.indicator"
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["qc"] = json.loads(item.get("qc") or "[]")
        result.append(item)
    return result


def _previous(indicator: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT * FROM checks WHERE indicator = ? ORDER BY id DESC LIMIT 1", (indicator,)
        ).fetchone()
    return dict(row) if row else None


def _range_issues(label: str, values: list[float]) -> list[str]:
    issues = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            issues.append(f"{label} 不是数值")
            continue
        if not (RANGE[0] <= number <= RANGE[1]):
            issues.append(f"{label}={number} 超出合理范围 {RANGE}")
    return issues


def quality(indicator: str, payload: dict[str, Any]) -> list[str]:
    """规则式质检：完整性、值域、连续性。"""
    issues: list[str] = []
    if indicator == "ONI":
        if "value" not in payload:
            issues.append("缺少 value 字段")
        else:
            issues += _range_issues("ONI", [payload["value"]])
        rows = payload.get("data") or []
        if len(rows) >= 2:
            gap = _month_gap(parse_period(rows[-2].get("label") or rows[-2].get("period")),
                             parse_period(rows[-1].get("label") or rows[-1].get("period")))
            if gap not in (1, None):
                issues.append(f"最新两季间隔 {gap} 个月，疑似缺期")
    elif indicator == "SOI":
        latest_row = payload.get("latest") or {}
        if "soi" not in latest_row:
            issues.append("缺少 latest.soi 字段")
        else:
            issues += _range_issues("SOI", [latest_row["soi"]])
        rows = payload.get("data") or []
        if len(rows) >= 2:
            gap = _month_gap(parse_period(rows[-2].get("period")), parse_period(rows[-1].get("period")))
            if gap not in (1, None):
                issues.append(f"最新两月间隔 {gap} 个月，疑似缺测")
    elif indicator == "Niño 分区":
        latest_row = payload.get("latest") or {}
        keys = [key for key in ("nino1", "nino2", "nino3", "nino4") if key in latest_row]
        if len(keys) < 4:
            issues.append(f"分区字段不完整：{keys}")
        issues += _range_issues("分区距平", [latest_row[key] for key in keys])
    return issues


def _alert(indicator: str, old: str | None, new: str, period: str | None,
           issues: list[str], db_path: Path | None = None) -> None:
    """只在“进入异常”或“从异常恢复”时告警；首次检查不告警。"""
    bad = {"stale", "error", "invalid"}
    if old is None or old == new:
        return
    if new not in bad and old not in bad:
        return
    message = {
        "indicator": indicator, "from": old, "to": new, "period": period,
        "issues": issues, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    LOGGER.warning("ops alert %s", json.dumps(message, ensure_ascii=False))
    webhook = os.environ.get("WEATHER_OPS_WEBHOOK", "").strip()
    if not webhook:
        return
    try:
        request = urllib.request.Request(
            webhook, data=json.dumps(message, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(request, timeout=5).read()
    except Exception as exc:
        LOGGER.warning("ops webhook failed: %s", exc)


def run_checks(db_path: Path | None = None, retries: int = 2) -> list[dict[str, Any]]:
    from weather_agent.tools.enso_fetch import fetch_enso_index
    from weather_agent.tools.nino_regions import fetch_nino_regions
    from weather_agent.tools.soi import fetch_soi

    specs: list[tuple[str, Callable[[], Any], Callable[[dict], str | None], int]] = [
        ("ONI", fetch_enso_index, lambda p: p.get("label") or p.get("period"), 90),
        ("SOI", fetch_soi, lambda p: (p.get("latest") or {}).get("period"), 45),
        ("Niño 分区", fetch_nino_regions, lambda p: (p.get("latest") or {}).get("period"), 45),
    ]
    result: list[dict[str, Any]] = []
    for name, fetch, pick_period, threshold in specs:
        started = time.perf_counter()
        payload: Any = None
        error = None
        for attempt in range(retries + 1):
            try:
                payload = fetch()
                if not isinstance(payload, str):
                    break
                error = payload[:200]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))

        previous = _previous(name, db_path)
        old_status = previous["status"] if previous else None
        period = updated_at = None
        issues: list[str] = []
        revised = False
        if isinstance(payload, str) or payload is None:
            status, age = "error", None
        else:
            period = pick_period(payload)
            updated_at = payload.get("updated_at")
            issues = quality(name, payload)
            status, age = freshness(parse_period(period), threshold)
            if previous and previous.get("period") == period and previous.get("updated_at") != updated_at:
                revised = True
                issues.append("数据已修订（同一数据期 updated_at 变化）")
            if issues and status != "error":
                status = "invalid" if any(
                    word in issue for issue in issues
                    for word in ("超出", "缺少", "间隔", "不完整", "不是数值")
                ) else status

        latency = int((time.perf_counter() - started) * 1000)
        record(name, period, updated_at, status, age, latency, error, issues, revised, db_path=db_path)
        _alert(name, old_status, status, period, issues, db_path=db_path)
        result.append({"indicator": name, "period": period, "status": status,
                       "age_days": age, "latency_ms": latency, "error": error,
                       "qc": issues, "revised": revised})
    return result


def availability(days: int = 7, db_path: Path | None = None) -> dict[str, dict[str, Any]]:
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT indicator, status, COUNT(*) AS n FROM checks "
            "WHERE ts >= datetime('now', ?) GROUP BY indicator, status",
            (f"-{int(days)} days",),
        ).fetchall()
    stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = stats.setdefault(row["indicator"], {"total": 0, "ok": 0})
        item["total"] += row["n"]
        if row["status"] in ("fresh", "stale"):
            item["ok"] += row["n"]
    for item in stats.values():
        item["rate"] = round(item["ok"] / item["total"], 3) if item["total"] else None
    return stats
