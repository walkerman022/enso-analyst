#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预报会商：三个专家 Agent 各出一份意见，首席 Agent 汇总并指出分歧。

为什么值得多 Agent：
- 单个 Agent 看到 ONI 2.46 之后，后面所有判断都会往"强厄尔尼诺"靠；
- 海洋、大气、历史三套判据需要三份独立上下文，混在一个 prompt 里会互相覆盖；
- 业务上最有价值的一句话是"海洋和大气不一致，置信度中等"——单 Agent 几乎不会主动说。

编排方式：固定流水线（Python 控制），不是自由交接。
    海洋组 → 大气组 → 历史组 → 首席（只读三份报告，不给取数工具）

账本隔离：每个角色一个 scope（ocean / atmosphere / analog / council），
工具里不用改代码，编排层切 evidence.use_scope() 即可。

用法：
    cd D:\\AgentRoom\\LightAgent-0.11.1\\LightAgent-0.11.1
    python -m weather_agent.council "现在厄尔尼诺到什么程度了？"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from typing import Any, Callable

from weather_agent import evidence, metrics, number_check
from weather_agent.agent import build_agent
from weather_agent.tools import (
    analog_evolution,
    classify_enso_type,
    describe_enso_state,
    fetch_enso_index,
    fetch_nino_regions,
    fetch_oni,
    list_enso_history,
)
from weather_agent.tools.soi import fetch_soi

# ---- 角色定义 ----

BASE_RULES = """你是 ENSO 会商中的一个专家角色，只负责本领域的事实核查。

通用规则：
1. 所有数值必须来自工具返回，禁止凭记忆或推测；没查就说"未查询"。
2. 每个数值后面用括号注明数据期与来源，例如"ONI +2.46°C（ASO 2026，NOAA CPC）"。
3. 只陈述本领域能看到的事实，不做跨领域推断（例如海洋组不要评价大气环流）。
4. 不预测未来。如果数据只到某个季节，明确说"截至"。
5. 回答控制在 200 字以内，结构固定：结论 / 数值依据 / 数据期与来源 / 本组的不确定性。
"""

OCEAN_RULES = BASE_RULES + """
你的领域：海洋侧 ENSO 指标。
- 用 fetch_enso_index 取最新 ONI，用 describe_enso_state 取官方判据下的状态；
- 用 fetch_nino_regions + classify_enso_type 判断暖中心偏东还是偏中；
- 若分型所用月份与最新 ONI 不同期，必须点明时间差。
"""

ATMOSPHERE_RULES = BASE_RULES + """
你的领域：大气侧响应。
- 用 fetch_soi 取标准化 SOI：持续负值通常对应 El Niño（沃克环流减弱），持续正值对应 La Niña；
- 说明当前 SOI 的符号、量级和连续月数；
- 只能描述"大气是否已经响应"，不要判断海温未来怎么走。
"""

ANALOG_RULES = BASE_RULES + """
你的领域：历史类比。
- 用 list_enso_history 找历史事件，用 analog_evolution 看同类事件峰值之后 3/6/9/12 个季节的演变；
- 必须说明样本量（用了几个历史事件），样本少于 3 个时要明确说"样本有限"；
- 只给历史统计结果，不说"这次一定会怎样"。
"""

CHIEF_RULES = """你是 ENSO 会商的首席，负责汇总三个专家的意见。

规则：
1. 你没有任何取数工具，只能使用三份报告里的数值，禁止自行查询或引入外部数字。
2. 必须显式回答：三组意见一致的地方、不一致的地方、以及你给出结论的置信度。
3. 如果海洋与大气信号不一致，要说明"海气耦合是否完全建立"，并降低置信度。
4. 如果历史类比样本少于 3 个事件，要注明统计不可靠。
5. 输出格式固定，用中文：

## 结论
（一段话，含当前状态、强度、分型）

## 一致点
- ...

## 分歧／缺口
- ...（没有就写"无"）

## 置信度
高 / 中 / 低 —— 一句话理由

## 数据期
（各组结论对应的数据截止时间）
"""


@dataclass
class ExpertSpec:
    key: str
    name: str
    role: str
    instructions: str
    tools: list[Callable[..., Any]] = field(default_factory=list)


EXPERTS: list[ExpertSpec] = [
    ExpertSpec("ocean", "海洋监测组", "海洋侧 ENSO 指标分析", OCEAN_RULES,
               [fetch_enso_index, describe_enso_state, fetch_oni, fetch_nino_regions, classify_enso_type]),
    ExpertSpec("atmosphere", "大气监测组", "大气侧响应分析", ATMOSPHERE_RULES, [fetch_soi]),
    ExpertSpec("analog", "历史类比组", "历史事件类比", ANALOG_RULES,
               [fetch_oni, list_enso_history, analog_evolution]),
]

EXPERT_KEYS = [spec.key for spec in EXPERTS]

# 首席没有取数工具，但框架每轮会为内置工具扣 1 次；设 0 会直接触发 LA-BUDGET
CHIEF_TOOL_CALLS = 1


def run_expert(spec: ExpertSpec, question: str, *, store: Any = None,
               run_id: str = "", debug: bool = False,
               cancellation_token: Any = None) -> dict[str, Any]:
    """跑一个专家角色，返回它的报告和账本条目数。"""
    scope = f"{run_id}:{spec.key}" if run_id else spec.key
    token = evidence.use_scope(scope)
    try:
        agent = build_agent(
            name=spec.name,
            role=spec.role,
            instructions=spec.instructions,
            tools=spec.tools,
            guardrail_mode="annotate",
            guardrail_scope=scope,
            model_calls=10,
            tool_calls=15,
            debug=debug,
            session_store=store,
        )
        before = metrics.snapshot(agent)
        text = agent.run(question, session_id=f"{run_id}-{spec.key}" if run_id else None,
                         cancellation_token=cancellation_token)
        after = metrics.snapshot(agent)
        usage = {
            "model_calls": int(after["model_calls"]),
            "tool_calls": int(after["tool_calls"] - before["tool_calls"]),
            "tokens": int(after["tokens"] - before["tokens"]),
        }
    except Exception as exc:
        # 关键容错：一个专家挂了（限流/超时/预算超限），不能拖垮整场会商。
        # 已跑完的其余专家照常参与汇总，缺席信息在纪要里显式标注。
        text = (
            f"[LA-TOOL] {spec.name}未能产出意见：{type(exc).__name__}。"
            f"Guidance: 该组意见缺失，汇总时必须在『分歧/缺口』里注明本组缺席，不得虚构其结论。"
        )
        return {
            "key": spec.key,
            "name": spec.name,
            "report": text,
            "evidence_count": 0,
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "usage": {"model_calls": 0, "tool_calls": 0, "tokens": 0},
        }
    finally:
        evidence.reset_scope(token)
    text = text if isinstance(text, str) else str(text)
    cancelled = bool(cancellation_token is not None and cancellation_token.cancelled)
    return {
        "key": spec.key,
        "name": spec.name,
        "report": "[LA-CANCELLED] 已取消" if cancelled else text,
        "evidence_count": len(evidence.entries(scope)),
        "failed": cancelled,
        "error": "cancelled" if cancelled else None,
        "usage": usage,
    }


def _chief_query(question: str, reports: list[dict[str, Any]]) -> str:
    blocks = []
    for item in reports:
        blocks.append(f"### {item['name']}（{item['key']}）\n{item['report']}")
    joined = "\n\n".join(blocks)
    return (
        f"用户的问题：{question}\n\n"
        f"三位专家的报告如下，请按你的输出格式汇总：\n\n{joined}\n\n"
        f"注意：你只能使用以上报告中的数值；报告之间不一致时，必须在“分歧”里指出。"
    )


def run_council(question: str, *, debug: bool = False, verbose: bool = False,
                cancellation_token: Any = None) -> dict[str, Any]:
    """跑一次会商：三组专家 + 首席。"""
    # 每次会商从干净账本开始，避免上一次的数字被当成出处
    evidence.reset(None)
    started = time.perf_counter()
    run_id = f"council-{datetime.now().strftime('%Y%m%d%H%M%S%f')}-{uuid4().hex[:8]}"
    store = None
    try:
        from LightAgent.session import SqliteSessionStore
        from pathlib import Path as _Path
        data_dir = _Path(__file__).resolve().parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        store = SqliteSessionStore(data_dir / "sessions.db")
    except Exception:
        store = None

    reports: list[dict[str, Any]] = []
    for spec in EXPERTS:
        if cancellation_token is not None and cancellation_token.cancelled:
            reports.append({"key": spec.key, "name": spec.name, "report": "已取消",
                            "evidence_count": 0, "failed": True,
                            "error": "cancelled", "usage": {"model_calls": 0, "tool_calls": 0, "tokens": 0}})
            continue
        item = run_expert(spec, question, store=store, run_id=run_id, debug=debug,
                          cancellation_token=cancellation_token)
        reports.append(item)
        if verbose:
            print(f"\n===== {spec.name} =====")
            print(item["report"])

    # 首席的账本是三组的并集：它引用任何一组的数值都算有出处。
    # 按 run_id 前缀隔离，避免两场会商并发时互相污染。
    chief_scope = f"{run_id}:council"
    evidence.reset(chief_scope)
    merged = evidence.merge_into(
        chief_scope, [f"{run_id}:{key}" for key in EXPERT_KEYS])

    chief = build_agent(
        name="会商首席",
        role="ENSO 会商汇总",
        instructions=CHIEF_RULES,
        tools=[],              # 关键：不给取数工具，防止它自己另查一遍
        guardrail_mode="annotate",
        guardrail_scope=chief_scope,
        model_calls=3,
        tool_calls=CHIEF_TOOL_CALLS,
        debug=debug,
        session_store=store,
    )
    chief_before = metrics.snapshot(chief)
    if cancellation_token is not None and cancellation_token.cancelled:
        verdict = "[LA-CANCELLED] 会商已取消，未生成首席结论"
    else:
        chief_token = evidence.use_scope(chief_scope)
        try:
            verdict = chief.run(_chief_query(question, reports),
                                session_id=f"{run_id}-chief" if run_id else None,
                                cancellation_token=cancellation_token)
        finally:
            evidence.reset_scope(chief_token)
    chief_after = metrics.snapshot(chief)
    verdict = verdict if isinstance(verdict, str) else str(verdict)

    if verbose:
        print("\n===== 会商首席 =====")
        print(verdict)

    latency_ms = int((time.perf_counter() - started) * 1000)
    usage = {
        "model_calls": sum(item["usage"]["model_calls"] for item in reports) + int(chief_after["model_calls"]),
        "tool_calls": sum(item["usage"]["tool_calls"] for item in reports)
                       + int(chief_after["tool_calls"] - chief_before["tool_calls"]),
        "tokens": sum(item["usage"]["tokens"] for item in reports)
                  + int(chief_after["tokens"] - chief_before["tokens"]),
    }
    failed = any(item.get("failed") for item in reports)
    checked = number_check.verify(verdict, scope="council")
    guardrail_issues = len(checked.unverified) + len(checked.mismatched) + len(checked.bad_citations)
    metrics.record(
        mode="council",
        question=question,
        before={"model_calls": 0.0, "tool_calls": 0.0, "tokens": 0.0},
        after={"model_calls": usage["model_calls"], "tool_calls": usage["tool_calls"],
               "tokens": usage["tokens"]},
        latency_ms=latency_ms,
        guardrail_issues=guardrail_issues,
        citations=len(checked.citations),
        degraded=failed,
        success=not failed,
    )
    result = {
        "question": question,
        "run_id": run_id,
        "reports": reports,
        "verdict": verdict,
        "latency_ms": latency_ms,
        "usage": usage,
        "evidence": {key: len(evidence.entries(key)) for key in EXPERT_KEYS + ["council"]},
        "chief_evidence": merged,
        "guardrail_issues": guardrail_issues,
        "citations": len(checked.citations),
    }
    result["manifest"] = str(_write_manifest(result))
    return result


def _write_manifest(result: dict[str, Any], folder: Path | None = None) -> Path:
    """把整场会商的输入、三份报告、首席结论与用量落盘，供事后复现与审计。"""
    folder = folder or (Path(__file__).resolve().parent / "data" / "council_runs")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{result['run_id']}.json"
    payload = {
        "run_id": result.get("run_id"),
        "question": result.get("question"),
        "latency_ms": result.get("latency_ms"),
        "usage": result.get("usage"),
        "evidence": result.get("evidence"),
        "guardrail_issues": result.get("guardrail_issues"),
        "citations": result.get("citations"),
        "reports": [
            {"key": item["key"], "name": item["name"], "report": item["report"],
             "failed": item.get("failed", False), "error": item.get("error"),
             "evidence_count": item.get("evidence_count")}
            for item in result.get("reports", [])
        ],
        "verdict": result.get("verdict"),
    }
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    return path


def format_minutes(result: dict[str, Any]) -> str:
    """把会商结果排成一份可读的纪要（也可以直接 json.dumps）。"""
    lines = [f"# ENSO 会商纪要\n\n**问题**：{result['question']}\n"]
    if result.get("run_id"):
        lines.append(f"**运行 ID**：{result['run_id']}（会话事件按此前缀可查）\n")
    lines.append("## 首席结论\n")
    lines.append(result["verdict"].strip())
    lines.append("\n## 各组原始意见\n")
    for item in result["reports"]:
        marker = "缺席" if item.get("failed") else f"数值条目 {item['evidence_count']}"
        lines.append(f"### {item['name']}（{marker}）\n")
        lines.append(item["report"].strip())
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ENSO 预报会商（多 Agent）")
    parser.add_argument("query", nargs="*", help="要会商的问题")
    parser.add_argument("--verbose", action="store_true", help="打印每组原始意见")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出，便于程序消费")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    question = " ".join(args.query) or "当前 ENSO 状态如何？海气是否一致？"
    result = run_council(question, debug=args.debug, verbose=args.verbose)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if not args.verbose:
            print(format_minutes(result))
        else:
            print("\n===== 纪要 =====")
            print(format_minutes(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
