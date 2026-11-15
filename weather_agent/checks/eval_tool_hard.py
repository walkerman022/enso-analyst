#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""工具选择难样本评估：双意图、模糊指代、未来/当前歧义。

与 eval_tools.py 的区别：那边 20 条是单意图覆盖题，这边 8 条专挑容易路由错的问法。
判据：期望工具集合必须被覆盖，允许调用更多工具，但会记录平均工具数作为路径成本。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weather_agent.agent import ALL_TOOLS, build_agent
from weather_agent.checks.eval_tools import ToolRecorder

CASES = Path(__file__).resolve().parent / "tool_hard_cases.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="工具选择难样本评估")
    parser.add_argument("--gate", action="store_true", help="准确率低于 0.75 时返回非零")
    parser.add_argument("--out", default="weather_agent/checks/tool_hard.json")
    args = parser.parse_args(argv)

    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    recorder = ToolRecorder()
    agent = build_agent(tools=recorder.wrap(ALL_TOOLS))

    passed = 0
    tool_total = 0
    details = []
    for case in cases:
        recorder.reset()
        agent.run(case["q"])
        actual = set(recorder.names())
        tool_total += len(actual)
        ok = set(case["expect"]) <= actual
        passed += ok
        details.append({"q": case["q"], "expect": case["expect"],
                        "actual": sorted(actual), "ok": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {case['q'][:24]} 期望 {case['expect']} 实际 {sorted(actual)}")

    accuracy = passed / len(cases)
    avg_tools = tool_total / len(cases)
    print(f"难样本命中 {passed}/{len(cases)} = {accuracy:.1%}，平均工具调用 {avg_tools:.2f} 次")
    Path(args.out).write_text(json.dumps({"accuracy": accuracy, "avg_tools": avg_tools, "details": details},
                                         ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.gate and accuracy < 0.75:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
