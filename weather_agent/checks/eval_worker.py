#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""常驻推理进程的耗时对照。

口径：
- 单次模式（use_worker=False）：每次重新起进程、import torch、加载权重。
- 常驻模式：第一次仍要冷启动，之后复用同一进程。

输出：weather_agent/checks/worker_timing.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from weather_agent.prediction import run_prediction


def timed(**kwargs) -> float:
    started = time.perf_counter()
    run_prediction(**kwargs)
    return round(time.perf_counter() - started, 2)


def main() -> int:
    one_shot = [timed(use_worker=False) for _ in range(2)]
    worker_first = timed(use_worker=True)
    worker_repeat = [timed(use_worker=True) for _ in range(3)]
    summary = {
        "one_shot_s": one_shot,
        "worker_first_s": worker_first,
        "worker_repeat_s": worker_repeat,
        "speedup_repeat": round(sum(one_shot) / len(one_shot) / (sum(worker_repeat) / len(worker_repeat)), 1),
    }
    Path("weather_agent/checks/worker_timing.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"单次子进程：{one_shot} s")
    print(f"常驻首次：{worker_first} s")
    print(f"常驻复用：{worker_repeat} s")
    print(f"复用相对单次加速：{summary['speedup_repeat']}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
