#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""证据校验的索引优化对照：线性扫描 vs 排序索引 + 派生分桶。

跑法：python -m weather_agent.checks.bench_verify
输出：weather_agent/checks/verify_bench.json
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from weather_agent import evidence, number_check


def linear_match(number: float, tolerance: float, scope: str | None = None) -> dict[str, Any] | None:
    best, best_diff = None, tolerance
    for item in evidence.entries(scope):
        diff = abs(item["value"] - number)
        if diff <= best_diff:
            best, best_diff = item, diff
    return best


def linear_derived(number: float, tolerance: float, max_entries: int = 300,
                   scope: str | None = None) -> dict[str, Any] | None:
    values = [item["value"] for item in evidence.entries(scope)[:max_entries]]
    for index, left in enumerate(values):
        for right in values[index + 1:]:
            for expression, result in ((f"{left:g}-{right:g}", left - right),
                                       (f"{right:g}-{left:g}", right - left),
                                       (f"{left:g}+{right:g}", left + right)):
                if abs(result - number) <= tolerance:
                    return {"value": number, "source": "derived", "field": expression}
    return None


def build_ledger(size: int = 2000) -> None:
    random.seed(7)
    evidence.reset()
    for index in range(size):
        value = round(random.uniform(0.01, 5.0), 2)
        evidence.record("bench/source", {"anom": value}, object_label=f"P{index // 10}")


def bench(linear: bool, rounds: int = 15) -> dict[str, float]:
    original_match, original_derived = evidence.match, evidence.match_derived
    if linear:
        evidence.match, evidence.match_derived = linear_match, linear_derived
    try:
        text = "；".join(f"第{i}项为 {round(6.0 + i * 0.37, 2)}" for i in range(12))
        cold_start = time.perf_counter()
        number_check.verify(text)
        cold = (time.perf_counter() - cold_start) * 1000
        samples = []
        for _ in range(rounds):
            started = time.perf_counter()
            number_check.verify(text)
            samples.append((time.perf_counter() - started) * 1000)
        return {"cold_ms": round(cold, 1), "median_ms": round(statistics.median(samples), 1)}
    finally:
        evidence.match, evidence.match_derived = original_match, original_derived


def main() -> int:
    build_ledger()
    linear = bench(True)
    indexed = bench(False)
    summary = {"ledger": 2000, "numbers_per_verify": 12, "linear": linear, "indexed": indexed,
               "speedup_median": round(linear["median_ms"] / max(0.01, indexed["median_ms"]), 1)}
    Path("weather_agent/checks/verify_bench.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"线性：冷 {linear['cold_ms']} ms / 稳态 {linear['median_ms']} ms")
    print(f"索引：冷 {indexed['cold_ms']} ms / 稳态 {indexed['median_ms']} ms")
    print(f"稳态加速：{summary['speedup_median']}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
