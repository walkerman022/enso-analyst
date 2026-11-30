#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""服务压测与取消验证。

默认只跑 mock 并发（不花钱）：
- 20 个并发 /ask，handler 睡 200ms，看线程池排队与 p50/p95
加 --cancel 会真跑一场会商并在运行中取消（消耗模型调用）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("WEATHER_COUNCIL_WORKERS", "0")
os.environ.pop("WEATHER_API_KEY", None)
os.environ["WEATHER_RATE_LIMIT"] = "0"

import httpx  # noqa: E402

from weather_agent.service import api as api_mod  # noqa: E402


async def _burst(count: int) -> dict:
    original = api_mod._ask_sync
    api_mod._ask_sync = lambda body: time.sleep(0.2) or {"status": "ok", "answer": "mock"}
    transport = httpx.ASGITransport(app=api_mod.app)
    durations = []
    statuses = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async def one(index: int):
            started = time.perf_counter()
            response = await client.post("/ask", json={"question": f"q{index}"})
            durations.append(time.perf_counter() - started)
            statuses.append(response.status_code)

        try:
            await asyncio.gather(*(one(i) for i in range(count)))
        finally:
            api_mod._ask_sync = original
    ordered = sorted(durations)
    return {
        "requests": count,
        "ok": sum(1 for code in statuses if code == 200),
        "p50_s": round(statistics.median(ordered), 3),
        "p95_s": round(ordered[int(len(ordered) * 0.95) - 1], 3),
        "max_s": round(ordered[-1], 3),
        "throughput_rps": round(count / max(durations), 2),
    }


def _cancel_demo() -> dict:
    from fastapi.testclient import TestClient
    from weather_agent.service import api, store

    with TestClient(api.app) as client:
        job = client.post("/council", json={"question": "各组结论有分歧吗？"}).json()
        job_id = job["job_id"]
        deadline = time.time() + 20
        while time.time() < deadline:
            row = client.get(f"/jobs/{job_id}").json()
            if row["status"] == "running":
                break
            time.sleep(0.5)
        started = time.perf_counter()
        cancelled = client.post(f"/jobs/{job_id}/cancel")
        while time.time() < deadline + 40:
            row = client.get(f"/jobs/{job_id}").json()
            if row["status"] in ("cancelled", "done", "failed"):
                break
            time.sleep(0.5)
        return {
            "cancel_code": cancelled.status_code,
            "cancel_immediate_status": cancelled.json().get("status"),
            "final_status": row["status"],
            "seconds_to_stop": round(time.perf_counter() - started, 1),
            "run_id": row.get("run_id"),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()

    burst = asyncio.run(_burst(args.requests))
    print("mock 并发：", burst)
    results = {"burst": burst}
    if args.cancel:
        cancel = _cancel_demo()
        print("运行中取消：", cancel)
        results["cancel"] = cancel
    Path("weather_agent/checks/load_test.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
