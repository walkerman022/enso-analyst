#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""约束保留 A/B：对比"普通摘要"与"约束感知摘要"。

场景：用户先设定口径（NOAA 五季判据、只看东部型），随后几轮长回答触发压缩，
最后问"我们现在用的判定口径和区域范围是什么"。摘要若丢掉约束，回答就会回到默认口径。

用法：python -m weather_agent.checks.eval_constraint
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import weather_agent  # noqa: F401,E402
from weather_agent import evidence  # noqa: E402
from weather_agent.agent import build_agent  # noqa: E402
from weather_agent.summarizer import make_summarizer  # noqa: E402
from LightAgent.session import ContextBudget  # noqa: E402

CONSTRAINT = "以后统一按 NOAA 五季判据，只看东部型，时间统一用 ASO 2026。"
FILLERS = [
    "把最近 30 季的 ONI 全部列出来，不要省略。",
    "把最近 12 个月的 Niño3 和 Niño4 月度距平都列出来。",
    "把 1997 年那次事件的完整 ONI 序列列出来。",
    "把 2015 年那次事件的完整 ONI 序列列出来。",
]
FINAL = "我们约定的判定口径是什么？另外，我们限定只看哪种分型？"


def ask(agent, question: str) -> str:
    reply = agent.run(question)
    return reply if isinstance(reply, str) else str(reply)


def run(preserve: bool) -> dict[str, Any]:
    agent = build_agent()
    agent.context_budget = ContextBudget(max_tokens=9000, reserved_output_tokens=4096,
                                         chars_per_token=1.8, reserved_tools_tokens=4112)
    base_summarizer = make_summarizer(preserve_constraints=preserve)
    summary_calls: list[int] = []

    def counted(messages):
        summary_calls.append(1)
        return base_summarizer(messages)

    agent.context_compactor.summarizer = counted
    evidence.reset("default")
    ask(agent, CONSTRAINT)
    for question in FILLERS:
        ask(agent, question)
    answer = ask(agent, FINAL)
    return {
        "preserve": preserve,
        "answer": answer,
        "kept_judgement": ("五季" in answer or "NOAA" in answer),
        "kept_region": "东部型" in answer,
        "complied": ("五季" in answer or "NOAA" in answer) and "东部型" in answer,
        "summary_calls": len(summary_calls),
    }


def main() -> int:
    results = {"before": [], "after": []}
    for label, preserve in (("before", False), ("after", True)):
        for index in range(1):
            item = run(preserve)
            results[label].append(item)
            print(f"[{label} {index + 1}] 口径={item['kept_judgement']} 区域={item['kept_region']} 摘要调用={item['summary_calls']}")
            print("   ", item["answer"][:120].replace("\n", " "))
    before = sum(item["complied"] for item in results["before"])
    after = sum(item["complied"] for item in results["after"])
    summary = {"before": f"{before}/{len(results['before'])}", "after": f"{after}/{len(results['after'])}",
               "detail": results}
    Path("weather_agent/checks/constraint_ab.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n约束完整保留：改前 {summary['before']}，改后 {summary['after']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
