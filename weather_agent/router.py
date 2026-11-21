#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""会商路由：判断一个问题该不该升级到多角色会商。

为什么需要它：
会商延迟约 21 秒、调用五次模型，简单取数问题走会商是浪费；
但“海气是否一致”“各组为什么分歧”这类问题，单 Agent 给不出交叉验证。

判据是加权关键词，不是模型分类：
- 权重 2：明确的交叉验证诉求（一致/分歧/海气/各组/综合/会商）
- 权重 1：评估性诉求（为什么/强度/分型/到底/怎么定）
- 命中权重和 ≥ 2 才升级

为什么不用模型判断：路由本身多一次调用，且结果不可复现；
关键词规则可以写断言，误触发也能通过调整词表快速修正。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STRONG = {
    "会商": 2, "分歧": 2, "一致吗": 2, "是否一致": 2, "不一致": 2,
    "海气": 2, "各组": 2, "综合判断": 2, "综合评估": 2, "多角度": 2,
    "从海洋和大气": 2, "交叉验证": 2, "分别怎么看": 2,
}

WEAK = {
    "为什么": 1, "强度": 1, "分型": 1, "到底": 1, "怎么定": 1,
    "怎么判断": 1, "影响": 1, "对比": 1, "哪个更": 1,
}

ASSESSMENT = ("算不算", "是不是", "属于", "程度", "结论", "判定")

THRESHOLD = 2


@dataclass
class RouteDecision:
    convene: bool
    score: int
    reasons: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        label = "会商" if self.convene else "单 Agent"
        detail = "、".join(self.reasons) or "无触发词"
        return f"{label}（score={self.score}，{detail}）"


def should_convene(question: str) -> RouteDecision:
    """按关键词加权判断是否升级会商。"""
    text = (question or "").strip()
    score = 0
    reasons: list[str] = []
    for word, weight in STRONG.items():
        if word in text:
            score += weight
            reasons.append(f"{word}+{weight}")
    for word, weight in WEAK.items():
        if word in text:
            score += weight
            reasons.append(f"{word}+{weight}")
    if any(word in text for word in ASSESSMENT):
        score += 1
        reasons.append("评估性+1")
    # 纯取数/绘图问题即使带“对比”也不升级
    if re.search(r"(画|绘制|图|多少|是多少)$", text) and score < 3:
        return RouteDecision(False, score, reasons + ["取数/绘图降级"])
    return RouteDecision(score >= THRESHOLD, score, reasons)
