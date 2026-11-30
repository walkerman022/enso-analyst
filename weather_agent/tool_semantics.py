#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""调用前语义闸门：按"这个工具能不能提供当前问题需要的指标"拦截错误调用。

和输出后校验的区别：
- 输出后校验只能发现问题，错误数据已经进了上下文；
- 这里在工具执行前就拒绝，错误数据根本不会产生。

能力标签是手工维护的，宁可少标，不要错标：标错会把正确调用拦掉。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable

_QUESTION: ContextVar[str] = ContextVar("current_question", default="")
_TAGS: ContextVar[list] = ContextVar("required_tags", default=[])
_CALLS: ContextVar[dict] = ContextVar("tool_calls_in_turn", default={})

PROVIDES: dict[str, set[str]] = {
    "fetch_enso_index": {"oni"},
    "fetch_oni": {"oni", "history"},
    "fetch_soi": {"soi"},
    "fetch_nino_regions": {"regions"},
    "classify_enso_type": {"regions", "type"},
    "describe_enso_state": {"oni", "state"},
    "list_enso_history": {"history", "oni"},
    "find_oni_extremes": {"history", "oni"},
    "analog_evolution": {"history", "oni"},
    "predict_enso": {"forecast"},
    "list_prediction_models": {"forecast"},
    "plot_enso_trend": {"plot"},
    "plot_enso_regions": {"plot"},
}

AUX = {"search_knowledge", "recall_preferences", "save_preference",
       "forget_preference", "safe_expression", "upload_file_to_oss"}

NEEDS: list[tuple[tuple[str, ...], set[str], str]] = [
    (("soi", "南方涛动"), {"soi"}, "fetch_soi"),
    (("分区", "nino3", "nino4", "nino1"), {"regions"}, "fetch_nino_regions"),
    (("预测", "未来", "接下来", "三个月"), {"forecast"}, "predict_enso"),
    (("历史", "峰值", "最强", "1997", "2015", "类比"), {"history"}, "fetch_oni / list_enso_history"),
    (("算不算", "是不是厄尔尼诺", "判定", "强度"), {"oni"}, "fetch_enso_index / describe_enso_state"),
]


def required(question: str) -> tuple[set[str], str]:
    text = (question or "").lower()
    needed: set[str] = set()
    hints: list[str] = []
    for keywords, tags, hint in NEEDS:
        if any(keyword in text for keyword in keywords):
            needed |= tags
            hints.append(hint)
    return needed, "；".join(hints)


def check_call(tool: str, question: str, tags: list[str] | None = None) -> str | None:
    """返回纠正消息；None 表示允许执行。"""
    if not question or tool in AUX:
        return None
    if tags is not None:
        from weather_agent.intent import EVIDENCE, tools_for
        if not tags:
            return None
        allowed = set(tools_for(tags))
        if not allowed or tool in allowed:
            return None
        if tool not in PROVIDES:
            return None
        needed = set(tags)
        hint = "、".join(EVIDENCE[tag]["label"] for tag in tags if tag in EVIDENCE)
        return (f"[LA-TOOL:WRONG_TOOL] 当前问题需要 {hint} 证据，"
                f"{tool} 不提供。请改用：{hint} 对应的工具。")
    needed, hint = required(question)
    if not needed:
        return None
    provides = PROVIDES.get(tool)
    if provides is None or provides & needed:
        return None
    return (f"[LA-TOOL:WRONG_TOOL] 当前问题需要 {'/'.join(sorted(needed))} 证据，"
            f"{tool} 不提供。请改用：{hint}。")


@contextmanager
def use_question(question: str, tags: list[str] | None = None):
    token = _QUESTION.set(question or "")
    tags_token = _TAGS.set(list(tags or []))
    calls_token = _CALLS.set({})
    try:
        yield
    finally:
        _CALLS.reset(calls_token)
        _TAGS.reset(tags_token)
        _QUESTION.reset(token)


def guard(func: Callable) -> Callable:
    """包在工具外层：先查语义，再查重复调用。"""
    name = (getattr(func, "tool_info", {}) or {}).get("tool_name", getattr(func, "__name__", ""))

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        question = _QUESTION.get()
        error = check_call(name, question, _TAGS.get() or None)
        if error:
            return error
        key = f"{name}:{args}:{sorted(kwargs.items())}"
        calls = dict(_CALLS.get())
        calls[key] = calls.get(key, 0) + 1
        _CALLS.set(calls)
        if calls[key] > 2:
            return f"[LA-TOOL:LOOP] {name} 已用相同参数调用 {calls[key] - 1} 次，结果不会变；请换参数或换工具。"
        return func(*args, **kwargs)

    wrapper.tool_info = getattr(func, "tool_info", {})
    return wrapper
