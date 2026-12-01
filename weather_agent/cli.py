#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""命令行入口。

用法（在项目根 `D:\\AgentRoom\\LightAgent-0.11.1\\LightAgent-0.11.1` 下运行）：
    python -m weather_agent.cli                     # 交互模式
    python -m weather_agent.cli "最近 ONI 多少"      # 单次提问
    python -m weather_agent.cli --strict "..."      # 数值无出处时直接拦截
    python -m weather_agent.cli --session demo1     # 跨进程保留对话

交互模式下输入 exit / quit 退出。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from weather_agent import evidence, metrics
from weather_agent.cached_agent import build_cached_agent
from weather_agent.router import should_convene
from weather_agent.tool_router import allowed_tools
from weather_agent import tool_guard, number_check, tool_semantics, intent as intent_mod, web_search, evidence
from weather_agent.evidence_requirements import missing_evidence


_DATA_WORDS = ("多少", "是多少", "最近", "现在", "当前", "历史", "预测", "未来",
               "趋势", "画", "对比", "峰值", "最强", "几季", "哪一年", "怎么样")


def merge_clarification(pending: str, answer: str) -> str:
    """把未决问题与用户的澄清合并，作为下一轮的真实问题。"""
    if not pending:
        return answer
    return f"{pending}\n用户补充：{answer}"


def _needs_data(question: str) -> bool:
    return any(word in (question or "") for word in _DATA_WORDS)


def _answer(agent, query: str, history: list[dict[str, str]], session_id: str | None = None,
            tool_names: list[str] | None = None, tags: list[str] | None = None) -> str:
    # 用了 session_id 就交给框架从会话记录里投影历史，不要再手动维护 history
    scope = evidence.current_scope()
    before = metrics.snapshot(agent)
    started = time.perf_counter()
    # 意图明确的问题：程序先取数，再让模型基于数据回答，避免"没调对工具"
    required = tool_guard.required_tools(query, tags)
    prefetched = tool_guard.prefetch(agent, required) if required else {}
    block = tool_guard.context_block(prefetched)
    web_hint = ("\n\n【本轮已开启联网检索】本地知识库没有结果时，必须调用 search_knowledge；"
                "它会返回网页结果，引用时标明来源链接。") if web_search.enabled() else ""
    effective_query = (f"{query}\n\n{block}" if block else query) + web_hint

    runtime_tools = None
    if tool_names:
        runtime_tools = [agent.loaded_tools[name] for name in tool_names if name in agent.loaded_tools]
    with tool_semantics.use_question(query, tags):
        reply = agent.run(effective_query, tools=runtime_tools,
                          history=None if session_id else history, session_id=session_id)
    text = reply if isinstance(reply, str) else str(reply)
    def _retry(reason: str) -> str | None:
        retry_query = f"{query}\n\n{block}\n\n{reason}" if block else f"{query}\n\n{reason}"
        if web_hint:
            retry_query += web_hint
        try:
            with tool_semantics.use_question(query, tags):
                reply2 = agent.run(retry_query, tools=runtime_tools,
                                   history=None if session_id else history, session_id=session_id)
            return reply2 if isinstance(reply2, str) else str(reply2)
        except Exception:
            return None

    if prefetched and tool_guard.missing(query, text, prefetched):
        retry_text = _retry("上一轮没有使用预取数据。本轮必须引用其中的具体数值，不要另行取数。")
        if retry_text and not tool_guard.missing(query, retry_text, prefetched):
            text = retry_text
        else:
            text = text + "\n\n" + tool_guard.fallback(prefetched)
    elif _needs_data(query):
        # 通用兜底：没有调工具，或答案里有无法核实的数值 → 纠正一次
        after_tools = metrics.snapshot(agent)["tool_calls"]
        tools_used = after_tools - before["tool_calls"]
        checked = number_check.verify(text, scope=scope)
        gaps = missing_evidence(query, tags=tags)
        no_tool = tools_used <= 0 and not prefetched
        if no_tool or gaps or not checked.ok:
            parts = []
            if no_tool:
                parts.append("没有调用任何数据工具")
            if gaps:
                parts.append("缺少必需证据：" + "、".join(gaps))
            if not checked.ok:
                parts.append("存在无法核实的数值")
            reason = ("上一轮" + "；".join(parts) + "。本轮必须调用能提供这些证据的工具，"
                      "再基于返回结果回答。")
            retry_text = _retry(reason)
            if retry_text:
                text = retry_text
                # 纠正后仍缺证据，就在回答里明确标出，不假装完整
                still = missing_evidence(query, tags=tags)
                if still:
                    text += "\n\n【证据缺口】本轮缺少：" + "、".join(still) + "。"
    latency_ms = int((time.perf_counter() - started) * 1000)
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": text})

    # 记录运行度量：失败不影响回答
    try:
        from weather_agent.number_check import verify

        checked = verify(text, scope=scope)
        metrics.record(
            mode="session" if session_id else "single",
            question=query,
            before=before,
            after=metrics.snapshot(agent),
            latency_ms=latency_ms,
            guardrail_issues=len(checked.unverified) + len(checked.mismatched) + len(checked.bad_citations),
            citations=len(checked.citations),
            success=not text.startswith("[LA-"),
            cache_hit=bool(getattr(agent, "last_hit", False)),
        )
    except Exception:
        pass
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ENSO 监测助手（CLI）")
    parser.add_argument("query", nargs="*", help="要问的问题；不给则进入交互模式")
    parser.add_argument("-i", "--interactive", action="store_true", help="连续问答模式")
    parser.add_argument("--strict", action="store_true", help="数值无出处时直接拦截")
    parser.add_argument("--session", help="会话名，用于跨进程保留对话（如 demo1）")
    parser.add_argument("--no-cache", action="store_true", help="关闭提示缓存（默认开启，TTL 10 分钟）")
    parser.add_argument("--web", action="store_true", help="开启联网搜索（默认关闭）")
    parser.add_argument("--debug", action="store_true", help="打印框架调试日志")
    parser.add_argument("--no-tool-gate", action="store_true", help="关闭运行时工具闸门（默认按问题领域限制工具）")
    parser.add_argument("--council", choices=("auto", "always", "never"), default="auto",
                        help="会商策略：auto 按问题升级（默认），always 强制会商，never 只用单 Agent")
    args = parser.parse_args(argv)
    if args.web:
        os.environ["WEB_SEARCH_ENABLED"] = "1"

    store = None
    if args.session:
        # 用框架自带的 SQLite 存储，不自己造轮子；库文件放在 weather_agent/data 下
        from LightAgent.session import SqliteSessionStore

        data_dir = Path(__file__).resolve().parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        store = SqliteSessionStore(data_dir / "sessions.db")

    agent = None

    def ensure_agent():
        nonlocal agent
        if agent is None:
            agent = build_cached_agent(
                guardrail_mode="block" if args.strict else "annotate",
                debug=args.debug,
                session_store=store,
                enabled=not args.no_cache,
            )
        return agent

    history: list[dict[str, str]] = []
    # 账本按"会话"清空而不是按轮次：多轮追问时常会引用上一轮查过的数值，
    # 每轮清空会把这种合法引用误判成编造。进程启动时清一次即可。
    evidence.reset()

    def use_council(query: str) -> bool:
        if args.council == "always":
            return True
        if args.council == "never":
            return False
        decision = should_convene(query)
        if args.debug:
            print(f"[router] {decision}", file=sys.stderr)
        return decision.convene

    warned_session = False
    pending_question = ""

    def answer_with_route(query: str) -> str:
        nonlocal warned_session, pending_question
        effective_question = merge_clarification(pending_question, query)
        pending_question = ""
        parsed = intent_mod.classify(effective_question)
        tags = intent_mod.effective_tags(parsed)
        if args.debug:
            print(f"[intent] required={parsed.required} effective={tags} "
                  f"confidence={parsed.confidence} source={parsed.source}", file=sys.stderr)
        if parsed.ambiguous and parsed.clarify:
            pending_question = effective_question
            return "需要确认：" + parsed.clarify
        if not use_council(query):
            agent = ensure_agent()
            names = None if args.no_tool_gate else allowed_tools(query, tags)
            if args.debug:
                if names:
                    print(f"[tool-gate] {len(names)} 个工具：{names}", file=sys.stderr)
            return _answer(agent, effective_question, history, args.session, tool_names=names,
                           tags=tags)
        from weather_agent.council import format_minutes, run_council
        if args.session and not warned_session:
            print("[提示] 会商是独立一轮，不接续 --session 的历史；本轮不使用会话上下文。",
                  file=sys.stderr)
            warned_session = True
        result = run_council(query, debug=args.debug)
        return format_minutes(result)

    if args.query and not args.interactive:
        print(answer_with_route(" ".join(args.query)))
        return 0

    print("ENSO 监测助手 · 连续问答（输入 exit 退出）")
    while True:
        try:
            query = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", ":q"}:
            break
        try:
            print(f"\n助手> {answer_with_route(query)}")
        except Exception as exc:  # 单轮失败不该带走整个会话
            print(f"\n[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
