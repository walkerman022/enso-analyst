#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""外部调度入口：cron / 计划任务直接调这个，不依赖 Web 服务进程。

用法：
    python -m weather_agent.ops.run
退出码：0 全部正常；1 存在 stale/error/invalid。
"""

from __future__ import annotations

import json

from weather_agent.ops.health import availability, run_checks


def main() -> int:
    results = run_checks()
    for item in results:
        print(f"{item['indicator']:<10} {str(item['period']):<10} {item['status']:<8} "
              f"age={item['age_days']} qc={item['qc']}")
    print("availability:", json.dumps(availability(7), ensure_ascii=False))
    bad = [item["indicator"] for item in results if item["status"] not in ("fresh", "stale")]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
