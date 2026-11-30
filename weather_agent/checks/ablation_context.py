#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""上下文管理消融：同一组多轮对话，对比"关闭压缩"与"开启压缩"的成本曲线。

为什么做这个实验：
面试反馈质疑"模型自带上下文，为什么要应用层压缩"。只讲道理没有说服力，
需要给出同输入下的 token 增长、单轮延迟，以及不压缩时在第几轮接近模型上限。

口径：
- 两种模式各起一个全新 Agent，历史由脚本手动维护（不写 session，避免干扰）。
- 关闭压缩 = 把 agent.context_budget 置 None；框架的压缩入口直接跳过。
- token 取 metrics.snapshot 的累计增量，包含输入与输出。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import weather_agent  # noqa: F401,E402
from weather_agent import evidence, metrics  # noqa: E402
from weather_agent.agent import build_agent  # noqa: E402
from LightAgent.session import ContextBudget  # noqa: E402

QUESTIONS = [
    "最新一期 ONI 是多少？",
    "那现在算不算厄尔尼诺？",
    "最近几个月的 SOI 怎么样？",
    "这次厄尔尼诺是东部型还是中部型？",
    "和 1997 年那次比，强度如何？",
    "历史上最强的一次暖事件峰值是多少？",
    "把最近五季的 ONI 序列列一下。",
    "连续几季超过 0.5 了？",
    "画一下最近 20 年的 ONI 趋势图。",
    "未来三个月的 ONI 大概怎么走？",
    "为什么这次偏强？海气是否一致？",
    "如果用一句话给值班同事汇报，怎么说？",
    "现在 Niño3.4 的绝对海温是多少？",
    "历史上最强的一次拉尼娜是哪次？",
    "这次事件是从哪一季开始算的？",
    "SOI 和 ONI 的方向一致吗？",
    "最近一次数据更新是什么时候？",
    "1997 和 2015 两次峰值差多少？",
    "如果 ONI 继续上升，会带来什么影响？",
    "总结一下当前的风险和不确定性。",
]


def run_mode(compact: bool, turns: int, budget: int = 0) -> dict[str, Any]:
    agent = build_agent()
    if not compact:
        agent.context_budget = None
    elif budget:
        agent.context_budget = ContextBudget(
            max_tokens=budget, reserved_output_tokens=4096,
            chars_per_token=1.8, reserved_tools_tokens=4112)
    history: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    evidence.reset("default")
    script = [QUESTIONS[i % len(QUESTIONS)] for i in range(turns)]
    for index, question in enumerate(script, start=1):
        before = metrics.snapshot(agent)
        started = time.perf_counter()
        try:
            reply = agent.run(question, history=history)
            failed = False
        except Exception as exc:  # 超窗会在这里抛出
            reply = f"[ERROR] {type(exc).__name__}: {exc}"
            failed = True
        latency = int((time.perf_counter() - started) * 1000)
        after = metrics.snapshot(agent)
        text = reply if isinstance(reply, str) else str(reply)
        rows.append({
            "turn": index,
            "question": question,
            "failed": failed,
            "latency_ms": latency,
            # 框架的 usage 按 run 重置，所以单轮用量直接取 after，不做差
            "tokens": int(after["tokens"]),
            "model_calls": int(after["model_calls"]),
            "tool_calls": int(after["tool_calls"]),
            "chars": len(text),
        })
        if failed:
            break
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": text})
    return {
        "compact": compact,
        "turns_completed": len([r for r in rows if not r["failed"]]),
        "failed": any(r["failed"] for r in rows),
        "rows": rows,
        "total_tokens": sum(r["tokens"] for r in rows),
        "total_latency_ms": sum(r["latency_ms"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="上下文压缩消融")
    parser.add_argument("--turns", type=int, default=len(QUESTIONS))
    parser.add_argument("--budget", type=int, default=0, help="开启压缩时使用的窗口（0 表示默认 32000）")
    parser.add_argument("--out", default="weather_agent/checks/ablation_context.json")
    args = parser.parse_args(argv)

    print("跑关闭压缩…")
    off = run_mode(False, args.turns)
    print("跑开启压缩…")
    on = run_mode(True, args.turns, args.budget)

    print(f"\n{'轮':>3} {'问题':<22} {'关压缩 token':>12} {'开压缩 token':>12} {'关延迟ms':>9} {'开延迟ms':>9}")
    for left, right in zip(off["rows"], on["rows"]):
        print(f"{left['turn']:>3} {left['question'][:20]:<22} {left['tokens']:>12} "
              f"{right['tokens']:>12} {left['latency_ms']:>9} {right['latency_ms']:>9}")
        if left["failed"] or right["failed"]:
            print("    出现失败，提前结束")
            break

    summary = {
        "off": {k: off[k] for k in ("turns_completed", "failed", "total_tokens", "total_latency_ms")},
        "on": {k: on[k] for k in ("turns_completed", "failed", "total_tokens", "total_latency_ms")},
        "questions": [QUESTIONS[i % len(QUESTIONS)] for i in range(args.turns)],
        "detail": {"off": off["rows"], "on": on["rows"]},
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n总计：关压缩 {off['total_tokens']} token / 开压缩 {on['total_tokens']} token")
    print(f"平均单轮：关 {off['total_tokens'] // max(1, off['turns_completed'])} / "
          f"开 {on['total_tokens'] // max(1, on['turns_completed'])} token")
    print(f"结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
