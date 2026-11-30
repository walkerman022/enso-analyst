#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""故障注入：验证服务在超时、内部异常、任务取消时的行为。

不调用真实模型：直接替换 _ask_sync，专注服务层。
用法：python -m weather_agent.checks.eval_faults
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["WEATHER_COUNCIL_WORKERS"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from weather_agent.service import api as api_mod  # noqa: E402
from weather_agent.service import store  # noqa: E402


def main() -> int:
    results = []
    original = api_mod._ask_sync
    try:
        with TestClient(api_mod.app) as client:
            api_mod.ASK_TIMEOUT = 0.05
            api_mod._ask_sync = lambda body: time.sleep(0.2) or {"status": "ok"}
            timeout = client.post("/ask", json={"question": "慢请求"})
            results.append({"case": "超时", "code": timeout.status_code,
                            "pass": timeout.status_code == 504})

            def boom(body):
                raise RuntimeError("模拟工具崩溃")

            api_mod._ask_sync = boom
            failed = client.post("/ask", json={"question": "崩溃"})
            results.append({"case": "内部异常", "code": failed.status_code,
                            "pass": failed.status_code == 500})

        job_id = store.create("待取消任务")
        with TestClient(api_mod.app) as client:
            cancelled = client.post(f"/jobs/{job_id}/cancel")
            results.append({"case": "取消排队任务", "code": cancelled.status_code,
                            "pass": cancelled.status_code == 200
                            and cancelled.json().get("status") == "cancelled"})
    finally:
        api_mod._ask_sync = original

    passed = sum(item["pass"] for item in results)
    for item in results:
        print(f"[{'PASS' if item['pass'] else 'FAIL'}] {item['case']} -> {item['code']}")
    Path("weather_agent/checks/fault_injection.json").write_text(
        json.dumps({"passed": passed, "total": len(results), "results": results},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n故障注入：{passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
