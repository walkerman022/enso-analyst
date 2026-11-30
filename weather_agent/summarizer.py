#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对话摘要器：给上下文压缩器用，把"即将被丢弃的旧消息"压成一段简短说明。

为什么摘要里**禁止出现阿拉伯数字**：
本项目的输出护栏靠"答案里的数字能在账本里找到"来判定幻觉。摘要是一次模型改写，
如果它把"ONI 2.46"写成"约 2.5"，模型后面引用摘要里的数字，回查就会判成"无出处"。
所以摘要只保留"意图、前提、时间范围"，数值一律不带——要数据就让模型重新查。

三重保护：
1. 提示词明确禁止数字；
2. 生成后再做一次清洗（删掉阿拉伯数字与百分号）；
3. 模型调用失败 → 用确定性回退摘要（截取用户原话、同样去数字）。
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable

from weather_agent.credentials import load_credentials

# 匹配阿拉伯数字（含小数）和百分号。中文数字（"三"）不处理：
# 护栏的正则只认阿拉伯数字，中文数字本来就不参与回查。
_NUMBER_CLEANER = re.compile(r"\d+(?:\.\d+)?\s*%?")

SUMMARY_SYSTEM = """你在帮一个对话系统做上下文压缩。把你收到的旧对话压成一段不超过 150 字的说明。

硬性要求：
1. 禁止出现任何阿拉伯数字、小数、百分号。需要指代数据时写"先前查询的 ONI 结果"这类说法。
2. 只写三件事：用户在做什么、已经确认的前提、涉及的时间范围（用"早前""上一轮"这类相对说法）。
3. 不要复述助手的具体结论，不要评价，不要补充新信息。

4. 如果输入里带有"已有摘要"，必须把其中的意图、前提、范围合并进新摘要，不能丢掉。
   连续压缩时，旧摘要就是唯一还留着的早期信息。
5. 用户明确设定的口径、区域、范围、偏好必须保留，用原话或等价短语；不要用数字表达。

输出格式（三行，不加标题符号）：
意图：……
前提：……
范围：……"""


def strip_numbers(text: str) -> str:
    """删掉阿拉伯数字，用于摘要清洗。"""
    return _NUMBER_CLEANER.sub("", text or "")


# 约束句的判定词：只保留"用户设定了规则"的句子，不保留提问
_CONSTRAINT_MARKERS = (
    "按", "按照", "采用", "只看", "仅看", "只统计", "不要", "别", "必须",
    "统一", "以后", "记住", "口径", "偏好", "约束", "沿用",
)


def extract_constraints(messages: list[dict[str, Any]], limit: int = 8) -> list[str]:
    """从被丢弃的消息里抽取用户设定，用于在摘要中原文保留。

    为什么单独抽：模型摘要会丢约束（实测 A/B 保留率 0/3），而约束一旦丢了，
    后续回答会按默认口径走，且账本无法发现"口径错了"。
    """
    found: list[str] = []
    for message in messages:
        text = str(message.get("content", ""))
        if message.get("role") == "system" and "约束（沿用）：" in text:
            block = text.split("约束（沿用）：", 1)[1]
            for item in re.split(r"[；;]", block):
                item = strip_numbers(item).strip()[:40]
                if item and item not in found:
                    found.append(item)
        if message.get("role") != "user":
            continue
        for segment in re.split(r"[。；;\n]", text):
            segment = segment.strip()
            if not (6 <= len(segment) <= 80):
                continue
            if segment.endswith(("？", "?")):
                continue
            if any(marker in segment for marker in _CONSTRAINT_MARKERS):
                cleaned = strip_numbers(segment).strip().strip("。；; ")[:40]
                if cleaned and cleaned not in found:
                    found.append(cleaned)
            if len(found) >= limit:
                return found[:limit]
    return found[:limit]


def with_constraints(text: str, messages: list[dict[str, Any]], *, force: bool = False) -> str:
    """把约束清单原样附在摘要末尾；已出现的约束不重复（force=True 时强制附上）。"""
    items = extract_constraints(messages)
    if not force:
        items = [item for item in items if item not in text]
    if not items:
        return text
    return text.rstrip() + "\n约束（沿用）：" + "；".join(items)


def fallback_summary(messages: list[dict[str, Any]], limit: int = 240,
                     keep_constraints: bool = True) -> str:
    """确定性回退：截取用户原话，去掉数字。

    不如模型摘要连贯，但满足两条硬约束：一定不含数字、一定不会调用失败。
    """
    lines: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = strip_numbers(str(message.get("content", ""))).strip()
        if content:
            lines.append(content[:24].strip("。；; "))
    base = ("早前对话已压缩（内容为空）。" if not lines
            else "早前对话已压缩，用户先后问过：" + "；".join(lines[-4:]) + "。")
    return with_constraints(base, messages, force=True) if keep_constraints else base


def make_summarizer(
        *,
        model: str | None = None,
        timeout: float = 60.0,
        max_chars: int = 600,
        preserve_constraints: bool = True,
) -> Callable[[list[dict[str, Any]]], str]:
    """返回一个可直接传给 ContextCompactor 的摘要函数。"""
    credentials = load_credentials()
    from openai import OpenAI

    client = OpenAI(
        api_key=credentials["api_key"],
        base_url=credentials["base_url"],
        timeout=timeout,
        max_retries=0,
    )
    target_model = model or credentials["model"]
    cache: dict[str, str] = {}   # 同一批被丢弃的消息只摘要一次

    def summarize(messages: list[dict[str, Any]]) -> str:
        fingerprint = hashlib.sha1(
            "\n".join(str(item.get("content", "")) for item in messages).encode("utf-8")
        ).hexdigest()
        if fingerprint in cache:
            return cache[fingerprint]
        # 只把"用户说了什么"喂给模型，助手回复太长且容易带数字
        previous = [
            item for item in messages
            if item.get("role") == "system" and (item.get("metadata") or {}).get("compacted")
        ]
        history = "\n".join(
            f"{item.get('role')}: {str(item.get('content', ''))[:400]}"
            for item in messages
            if item.get("role") in ("user", "assistant")
        )
        if previous:
            history = (
                "已有摘要（必须合并进新摘要，不得丢弃）：\n"
                + str(previous[-1].get("content", ""))[:800]
                + "\n\n新增对话：\n"
                + history
            )
        try:
            response = client.chat.completions.create(
                model=target_model,
                messages=[
                    {"role": "system", "content": SUMMARY_SYSTEM},
                    {"role": "user", "content": history or "（无内容）"},
                ],
                temperature=0,
            )
            text = response.choices[0].message.content or ""
        except Exception:
            # 摘要失败不能影响主流程：退回确定性摘要
            return fallback_summary(messages) if preserve_constraints else fallback_summary(messages, keep_constraints=False)

        cleaned = strip_numbers(text).strip()
        if len(cleaned) < 10:
            cleaned = (fallback_summary(messages) if preserve_constraints
                       else fallback_summary(messages, keep_constraints=False))
        elif preserve_constraints:
            cleaned = with_constraints(cleaned, messages)[:max_chars + 200]
        else:
            cleaned = cleaned[:max_chars]
        if len(cache) < 8:
            cache[fingerprint] = cleaned
        return cleaned

    return summarize
