#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""证据类型覆盖检查：不判断"调了哪个工具"，只判断"该出现的证据类型有没有"。

为什么需要它：
工具调错但数值合法时，账本能证明"数有出处"，证明不了"出处对不对题"。
例如问 SOI，模型调了 ONI 工具，账本里全是合法的 ONI 值，声明校验会通过。

做法：
按问题类型定义必需证据（来源/字段），回答后检查账本里有没有这类记录。
没有 → 说明拿错了指标 → 运行时纠正一次，而不是等离线评估。
"""

from __future__ import annotations

from typing import Iterable

from weather_agent import evidence

REQUIREMENTS: list[tuple[tuple[str, ...], tuple[str, ...], str]] = [
    (("soi", "南方涛动"), ("SOI",), "SOI（大气侧）"),
    (("分区", "nino3", "nino4", "nino1"), ("NINO regions",), "Niño 分区距平"),
    (("预测", "未来", "接下来", "三个月"), ("forecast",), "模型预测"),
    (("历史", "峰值", "最强", "1997", "2015", "类比"), ("ONI",), "历史 ONI"),
    (("算不算", "是不是厄尔尼诺", "判定", "强度"), ("ONI",), "ONI 观测"),
]


def missing_evidence(question: str, scope: str = "default",
                     entries: Iterable[dict] | None = None,
                     tags: list[str] | None = None) -> list[str]:
    rows = list(entries if entries is not None else evidence.entries(scope))
    sources = [str(item.get("source", "")) for item in rows]
    if tags is not None:
        from weather_agent.intent import sources_for
        missing: list[str] = []
        for label, needle in sources_for(tags):
            if not any(needle.lower() in source.lower() for source in sources):
                missing.append(label)
        return missing
    text = (question or "").lower()
    missing: list[str] = []
    for keywords, needles, label in REQUIREMENTS:
        if not any(keyword in text for keyword in keywords):
            continue
        if not any(any(needle.lower() in source.lower() for needle in needles) for source in sources):
            if label not in missing:
                missing.append(label)
    return missing
