#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""运行时兜底：对意图明确的问题，先由程序取数，再让模型基于数据作答。

为什么需要它：
评估只能在离线发现问题，真实用户只关心这一次答案对不对。对“预测/大气/分区”
这类意图明确的问题，把“是否调对工具”交给模型是多余的风险——程序可以直接调。

做法：
1. 按关键词判定必需工具；
2. 先执行该工具（带证据登记），把结果注入本轮上下文；
3. 模型回答后检查关键数值是否出现；
4. 缺失则补一次，仍缺失则把预取数据作为“关键数据”附在答案后，保证用户拿到正确数值。

边界：只覆盖意图明确的少数问题；模糊问题仍然交给模型自主选工具。
"""

from __future__ import annotations

import json
import re
from typing import Any

REQUIRED = [
    (("预测", "未来", "接下来", "三个月", "怎么走", "演变"), "predict_enso"),
    (("soi", "南方涛动"), "fetch_soi"),
    (("分区", "nino3", "nino4", "nino1"), "fetch_nino_regions"),
]


def required_tools(question: str, tags: list[str] | None = None) -> list[str]:
    if tags is not None:
        from weather_agent.intent import tools_for
        return [name for name in tools_for(tags)
                if name in ("predict_enso", "fetch_soi", "fetch_nino_regions")]
    text = (question or "").lower()
    names: list[str] = []
    for keywords, name in REQUIRED:
        if any(keyword in text for keyword in keywords) and name not in names:
            names.append(name)
    return names


def _compact(payload: Any, limit: int = 1600) -> str:
    text = json.dumps(payload, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…（截断）"


def prefetch(agent, names: list[str]) -> dict[str, Any]:
    """在模型之前执行必需工具；返回 name -> payload。"""
    results: dict[str, Any] = {}
    for name in names:
        func = getattr(agent, "loaded_tools", {}).get(name)
        if func is None:
            continue
        try:
            results[name] = func()
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return results


def context_block(results: dict[str, Any]) -> str:
    if not results:
        return ""
    parts = [f"- {name}: {_compact(payload)}" for name, payload in results.items()]
    return "【系统已预取的数据（必须基于这些数值回答，不要另编）】\n" + "\n".join(parts)


def _key_values(results: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for payload in results.values():
        if not isinstance(payload, dict):
            continue
        if "forecast" in payload:
            values += [f"{item['value']:.2f}" for item in payload["forecast"][:3]]
            values.append(str(payload.get("issued_from", "")))
        if "latest" in payload and isinstance(payload["latest"], dict):
            values += [f"{value:.2f}" for value in payload["latest"].values()
                       if isinstance(value, (int, float))]
        for item in (payload.get("data") or [])[-2:]:
            if isinstance(item, dict):
                values += [f"{value:.2f}" for value in item.values()
                           if isinstance(value, (int, float))]
    return [value for value in dict.fromkeys(values) if value]


def _numbers(text: str) -> list[float]:
    cleaned = (text or "").replace("−", "-").replace("﹣", "-")
    return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def missing(question: str, answer: str, results: dict[str, Any]) -> bool:
    """答案里是否缺少预取数据的关键数值（按数值比较，容忍负号与小数位差异）。"""
    values = _key_values(results)
    if not values:
        return False
    numbers = _numbers(answer)
    for value in values:
        try:
            target = float(value)
        except ValueError:
            continue
        if any(abs(item - target) <= 0.011 for item in numbers):
            return False
    return True


def fallback(results: dict[str, Any]) -> str:
    """模型始终没用预取数据时，把关键数值直接交给用户。"""
    parts = ["【关键数据（系统预取）】"]
    for name, payload in results.items():
        if not isinstance(payload, dict) or "error" in payload:
            continue
        if "forecast" in payload:
            rows = "；".join(f"{item['period']} {item['value']}" for item in payload["forecast"][:6])
            parts.append(f"- 预测（起报 {payload.get('issued_from')}）：{rows}")
        elif "latest" in payload:
            parts.append(f"- {name} 最新：{json.dumps(payload['latest'], ensure_ascii=False)}")
    return "\n".join(parts)
