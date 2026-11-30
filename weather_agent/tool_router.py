#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""运行时工具闸门：按问题领域只把相关工具发给模型。

为什么需要它：
工具选择评估只能事后发现调错；要降低运行时调错的概率，最直接的办法是
“让不该用的工具根本不出现在请求里”。这不是提示词约束，是请求级硬约束。

保守原则：
- 只拦“明显单一领域”的问题；无法判断时返回 None，仍然发全部工具
- 每个领域都保留 describe_enso_state / search_knowledge，避免判错时完全失明
- 任何规则误判都可以用 --no-tool-gate 关闭
"""

from __future__ import annotations

ALWAYS = {"describe_enso_state", "search_knowledge"}

RULES: list[tuple[tuple[str, ...], set[str]]] = [
    (("soi", "南方涛动", "大气响应", "walker"), {"fetch_soi"}),
    (("分区", "nino3", "nino4", "nino1", "分型", "东部型", "中部型"),
     {"fetch_nino_regions", "classify_enso_type", "fetch_enso_index"}),
    (("预测", "未来", "接下来", "三个月", "怎么走", "演变"),
     {"predict_enso", "list_prediction_models", "fetch_enso_index"}),
    (("历史", "1997", "2015", "类比", "最强", "峰值", "极值"),
     {"fetch_oni", "list_enso_history", "find_oni_extremes", "analog_evolution"}),
    (("画", "绘图", "趋势图", "柱状图"),
     {"plot_enso_trend", "plot_enso_regions", "fetch_oni", "fetch_nino_regions"}),
    (("偏好", "记住", "以后都", "统一用"),
     {"save_preference", "forget_preference", "recall_preferences"}),
]

BASE = {"recall_preferences"}


def allowed_tools(question: str, tags: list[str] | None = None) -> list[str] | None:
    """返回本轮允许的工具名；None 表示不限制。tags 优先（语义判定）。"""
    if tags is not None:
        if not tags:
            return None
        from weather_agent.intent import tools_for
        tools = set(tools_for(tags))
        if not tools:
            return None
        return sorted(BASE | ALWAYS | tools)
    text = (question or "").lower()
    matched: set[str] = set()
    for keywords, tools in RULES:
        if any(keyword in text for keyword in keywords):
            matched |= tools
    if not matched:
        return None
    return sorted(BASE | ALWAYS | matched)
