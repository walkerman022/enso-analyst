#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CLI 模式评估：把意图识别、工具闸门、预取、证据缺口一起测。

为什么单独做：
eval_set.py 直接调 build_agent，绕过了 CLI 的运行时层；它全过不代表闸门没误拦。
这里从真实入口启动子进程，检查意图标签、答案关键内容和是否出现 WRONG_TOOL。

用法：python -m weather_agent.checks.eval_cli
输出：weather_agent/checks/cli_eval.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

CASES = [
    {"id": "latest_oni", "q": "最新一期 ONI 是多少？", "tags": ["oni"], "need": ["ONI"]},
    {"id": "soi_alias", "q": "涛动指数最近怎么样？", "tags": ["soi"], "need": ["SOI"]},
    {"id": "air_sea", "q": "海洋和大气信号一致吗？", "tags": ["soi", "oni"], "need": ["SOI", "ONI"]},
    {"id": "judge", "q": "现在算不算厄尔尼诺？", "tags": ["oni"], "need": ["厄尔尼诺"]},
    {"id": "history", "q": "1997 年那次峰值是多少？", "tags": ["history"], "need": ["1997"]},
    {"id": "plot", "q": "画一下最近 20 年的 ONI 趋势图", "tags": ["plot"], "need": [".png"]},
    {"id": "definition", "q": "厄尔尼诺是什么意思？", "tags": ["definition"], "need": ["厄尔尼诺"]},
    {"id": "ambiguous", "q": "现在怎么样？", "tags": [], "need": ["需要确认"]},
    {"id": "chat", "q": "你好", "tags": [], "need": []},
]

TAG_RE = re.compile(r"\[intent\] required=(\[[^\]]*\])\s+effective=(\[[^\]]*\])")


def run_case(case: dict) -> dict:
    command = [sys.executable, "-m", "weather_agent.cli", "--debug", case["q"]]
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=180)
        output = (proc.stdout or "") + (proc.stderr or "")
        elapsed = time.perf_counter() - started
        code = proc.returncode
    except subprocess.TimeoutExpired:
        return {"id": case["id"], "ok": False, "reason": "超时", "elapsed_s": 180}

    match = TAG_RE.search(output)
    tags = json.loads(match.group(1).replace("'", '"')) if match else None
    answer = (proc.stdout or "").strip()
    missing = [word for word in case["need"] if word not in answer]
    wrong_tool = "[LA-TOOL:WRONG_TOOL]" in answer
    tags_ok = (set(case["tags"]) <= set(tags or [])) if case["tags"] else (tags == [])
    ok = (code == 0 and tags_ok and not missing and not wrong_tool)
    return {
        "id": case["id"], "ok": ok, "tags": tags, "expected_tags": case["tags"],
        "missing": missing, "wrong_tool_in_answer": wrong_tool,
        "elapsed_s": round(elapsed, 1), "answer_head": answer[:160],
    }


def main() -> int:
    results = [run_case(case) for case in CASES]
    passed = sum(item["ok"] for item in results)
    for item in results:
        status = "PASS" if item["ok"] else "FAIL"
        print(f"[{status}] {item['id']:<10} tags={item.get('tags')} "
              f"耗时={item.get('elapsed_s')}s 缺失={item.get('missing')}")
        if not item["ok"]:
            print(f"       期望 tags={item.get('expected_tags')}")
            print(f"       回答：{item.get('answer_head', '')}")
    summary = {"passed": passed, "total": len(results), "results": results}
    Path("weather_agent/checks/cli_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nCLI 评估：{passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
