#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语义意图识别：把问题映射到"需要哪些证据"，而不是匹配关键词。

为什么不再用词表：
词表只能覆盖写过的说法，同义改写、否定、隐喻全漏。这里用一次模型调用做
结构化判定，输出固定的证据标签；不确定时明确返回 ambiguous，由上层追问，
而不是猜一个。

输出协议（严格 JSON）：
{"required": ["soi"], "ambiguous": false, "clarify": "", "reason": "..."}

required 只能取 EVIDENCE 里的 tag；空数组表示不需要特定证据（闲聊/定义题）。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from weather_agent.credentials import load_credentials

EVIDENCE: dict[str, dict[str, Any]] = {
    "soi": {
        "label": "SOI（大气侧）",
        "definition": "南方涛动指数，反映沃克环流/大气侧响应；与海洋侧 ONI 可能不一致",
        "sources": ("SOI",),
        "tools": ("fetch_soi",),
    },
    "oni": {
        "label": "ONI（海洋侧）",
        "definition": "Niño3.4 区海温距平三个月滑动平均，反映厄尔尼诺/拉尼娜状态",
        "sources": ("ONI",),
        "tools": ("fetch_enso_index", "fetch_oni", "describe_enso_state"),
    },
    "regions": {
        "label": "Niño 分区距平",
        "definition": "Niño1+2 / 3 / 4 各区海温距平，用于判断暖中心位置与分型",
        "sources": ("NINO regions",),
        "tools": ("fetch_nino_regions", "classify_enso_type"),
    },
    "forecast": {
        "label": "模型预测",
        "definition": "本地 ENSO 模型输出的未来 Niño3.4 z-score 预测，必须与观测区分",
        "sources": ("forecast",),
        "tools": ("predict_enso", "list_prediction_models"),
    },
    "history": {
        "label": "历史事件",
        "definition": "历史厄尔尼诺/拉尼娜事件、峰值、排名、类比演变",
        "sources": ("ONI",),
        "tools": ("fetch_oni", "list_enso_history", "find_oni_extremes", "analog_evolution"),
    },
    "plot": {
        "label": "绘图",
        "definition": "需要输出趋势图或分区柱状图",
        "sources": ("plot",),
        "tools": ("plot_enso_trend", "plot_enso_regions"),
    },
    "definition": {
        "label": "判据/定义",
        "definition": "需要解释术语、判定标准、口径，而非取当前数值",
        "sources": ("knowledge",),
        "tools": ("search_knowledge",),
    },
}

SYSTEM = """你是 ENSO 分析系统的意图解析器。你的任务不是回答问题，而是判断：
要回答用户这句话，必须拿到哪些证据。

可选证据标签（只能从这里选）：
- soi：大气侧南方涛动指数
- oni：海洋侧 Niño3.4 海温距平（ONI）
- regions：Niño 分区距平或分型
- forecast：模型预测（未来）
- history：历史事件、峰值、类比
- plot：需要画图
- definition：只需要解释定义/判据，不需要当前数值

规则：
1. 只列"回答所必需"的证据，不要多列。
2. 问题同时涉及多个指标时全部列出（例如"海气是否一致"需要 soi + oni）。
3. 出现否定（"不看 SOI""除了预测"）时，不要把被否定的标签列入。
4. 如果问题含糊到无法判断用户要海洋还是大气（例如"现在怎么样"），
   返回 ambiguous=true，并在 clarify 里写一句追问，required 留空。
5. 闲聊、自我介绍、感谢：required 留空，ambiguous=false。
6. 如果问题明显在要数据，但无法确定属于哪类证据（例如"现在怎么样""这个数据怎么看"），
   也返回 ambiguous=true，并在 clarify 里问清是海洋侧、大气侧还是分区。
7. 不要解释，不要输出 Markdown，只输出 JSON。

输出格式：
{"required": [], "ambiguous": false, "clarify": "", "reason": "", "confidence": 0.0,
 "scores": {"soi": 0.0, "oni": 0.0}}

confidence 表示你对 required 判定的把握，0 到 1；required 为空时填 0。
scores 只填你实际考虑过的标签，0 到 1；required 里的标签分数应最高。
如果两个标签分数接近、你无法确定，ambiguous 填 true，不要硬选。"""

_TAG_RE = re.compile(r"^[a-z_]+$")
_CACHE: dict[str, "Intent"] = {}


@dataclass
class Intent:
    required: list[str] = field(default_factory=list)
    ambiguous: bool = False
    clarify: str = ""
    reason: str = ""
    confidence: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    margin: float = 0.0
    conflict: bool = False
    source: str = "model"   # model / fallback / cache

    def labels(self) -> list[str]:
        return [EVIDENCE[tag]["label"] for tag in self.required if tag in EVIDENCE]


def parse_intent(text: str) -> Intent | None:
    """解析模型输出；非法返回 None，由调用方回退。"""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    required = payload.get("required") or []
    if not isinstance(required, list):
        return None
    tags = [str(tag).strip().lower() for tag in required if _TAG_RE.match(str(tag).strip().lower())]
    tags = [tag for tag in dict.fromkeys(tags) if tag in EVIDENCE]
    ambiguous = bool(payload.get("ambiguous"))
    try:
        confidence = float(payload.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    raw_scores = payload.get("scores") or {}
    scores: dict[str, float] = {}
    if isinstance(raw_scores, dict):
        for tag, value in raw_scores.items():
            key = str(tag).strip().lower()
            if key not in EVIDENCE:
                continue
            try:
                scores[key] = max(0.0, min(1.0, float(value)))
            except (TypeError, ValueError):
                continue
    return Intent(required=tags, ambiguous=ambiguous,
                  clarify=str(payload.get("clarify") or "").strip(),
                  reason=str(payload.get("reason") or "").strip(),
                  confidence=max(0.0, min(1.0, confidence)),
                  scores=scores, margin=_margin(tags, scores))


def keyword_fallback(question: str) -> Intent:
    """模型不可用时的降级：用原有词表，仍然不允许猜。"""
    text = (question or "").lower()
    hits = []
    for tag, meta in EVIDENCE.items():
        if any(word.lower() in text for word in (tag, meta["label"].split("（")[0])):
            hits.append(tag)
    return Intent(required=hits, confidence=0.5, source="fallback")


def _margin(required: list[str], scores: dict[str, float]) -> float:
    """主标签与最强未选标签的分数差；多标签取最小值。"""
    if not required or not scores:
        return 0.0
    chosen = [scores.get(tag, 0.0) for tag in required]
    others = [value for tag, value in scores.items() if tag not in required]
    if not others:
        return min(chosen)
    return min(chosen) - max(others)


def keyword_prior(question: str) -> set[str]:
    """高精度先验：只抓明确指标词，用来发现模型的明显矛盾。"""
    text = (question or "").lower()
    prior: set[str] = set()
    rules = {
        "soi": ("soi", "南方涛动", "涛动指数"),
        "oni": ("oni", "nino3.4", "niño3.4", "海温距平"),
        "regions": ("nino1", "nino2", "nino3", "nino4", "分区"),
        "forecast": ("预测", "预报", "未来三个月", "起报"),
        "history": ("1997", "2015", "历史峰值", "最强"),
    }
    for tag, words in rules.items():
        if any(word in text for word in words):
            prior.add(tag)
    return prior


_INDICATOR_TAGS = {"soi", "oni", "regions"}


def postprocess(result: Intent, question: str) -> Intent:
    """冲突检测 + 追问兜底。

    只比较“空间指标”标签：定义、绘图、预测、历史不是错指标，
    不能因为问题里出现 SOI 就要求模型必须选 soi。
    """
    prior = keyword_prior(question) & _INDICATOR_TAGS
    required = set(result.required) & _INDICATOR_TAGS
    if prior and required and not (prior & required):
        # 不改模型原始 confidence：它不是校准概率，篡改反而让日志失真。
        result.conflict = True
        result.ambiguous = True
        prior_labels = [EVIDENCE[tag]["label"] for tag in sorted(prior) if tag in EVIDENCE]
        result_labels = [EVIDENCE[tag]["label"] for tag in sorted(required) if tag in EVIDENCE]
        result.clarify = (f"你提到 {'、'.join(prior_labels)}，但我的理解是 "
                          f"{'、'.join(result_labels)}。请确认你要看哪个指标？")

    # 模型只给 ambiguous、不给追问文案时，补一句兜底，避免“标了含糊却直接回答”
    if result.ambiguous and not result.clarify:
        labels = [EVIDENCE[tag]["label"] for tag in result.required if tag in EVIDENCE]
        target = "、".join(labels) if labels else "SOI、ONI 或 Niño 分区"
        result.clarify = f"请确认你要看的具体指标和时间范围（例如：{target}）。"
    return result


def _cache_key(question: str) -> str:
    return hashlib.sha1((question or "").strip().lower().encode("utf-8")).hexdigest()


def classify(question: str, *, use_cache: bool = True) -> Intent:
    """调用模型做语义判定；失败回退词表，绝不让主流程崩。"""
    if not (question or "").strip():
        return Intent(source="fallback")
    key = _cache_key(question)
    if use_cache and key in _CACHE:
        cached = _CACHE[key]
        return Intent(required=list(cached.required), ambiguous=cached.ambiguous,
                      clarify=cached.clarify, reason=cached.reason,
                      confidence=cached.confidence, scores=dict(cached.scores),
                      margin=cached.margin, conflict=cached.conflict, source="cache")

    try:
        credentials = load_credentials()
        from openai import OpenAI
        client = OpenAI(api_key=credentials["api_key"], base_url=credentials["base_url"],
                        timeout=30.0, max_retries=1)
        response = client.chat.completions.create(
            model=credentials["model"],
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": question}],
            temperature=0,
        )
        parsed = parse_intent(response.choices[0].message.content or "")
    except Exception:
        parsed = None

    intent = postprocess(parsed or keyword_fallback(question), question)
    if use_cache:
        _CACHE[key] = intent
    return intent


def effective_tags(intent: "Intent", threshold: float = 0.6) -> list[str]:
    """低置信度不硬拦：宁可退回基线，也不要把正确调用误判成错工具。"""
    if intent.source != "model":
        return list(intent.required)
    if intent.conflict or (intent.scores and intent.margin < 0.08):
        return []
    return list(intent.required) if intent.confidence >= threshold else []


def uncovered(tags: list[str], available: list[str]) -> list[str]:
    """返回没有任何可用工具的标签，用于 fail-open，避免把问题卡死。"""
    return [tag for tag in tags if tag in EVIDENCE
            and not (set(EVIDENCE[tag]["tools"]) & set(available))]


def tools_for(tags: list[str]) -> list[str]:
    names: list[str] = []
    for tag in tags:
        meta = EVIDENCE.get(tag)
        if not meta:
            continue
        for name in meta["tools"]:
            if name not in names:
                names.append(name)
    return names


def sources_for(tags: list[str]) -> list[tuple[str, str]]:
    """返回 (标签文案, 来源特征)；供证据缺口检查使用。"""
    return [(meta["label"], meta["sources"][0]) for tag, meta in EVIDENCE.items() if tag in tags]
