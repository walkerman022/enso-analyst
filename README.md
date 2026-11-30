# ENSO 业务化监测与可信分析平台

**Operational Monitoring & Trustworthy Analytics for ENSO**

面向 ENSO 监测值班与科研分析场景，把"现在是什么状态、为什么、接下来怎么演变"变成一条
有证据链、有置信度、可复核的分析流程，而不是一次数据检索。

## 它解决什么问题

| 任务 | 典型提问 | 输出 | 成功标准 |
|---|---|---|---|
| **事件判定** | 现在算不算厄尔尼诺？强度多少？ | 判定结论 + 判据 + 数据期 + 置信度 | 与官方口径一致；数值零编造 |
| **归因分析** | 为什么这次偏强？海气是否一致？ | 海洋 / 大气 / 历史三侧证据 + 反证 + 分歧 | 每条结论至少两类证据；分歧必须列出 |
| **演变研判** | 未来三个月怎么走？和 1997 年像不像？ | 预测区间 + 历史类比 + 推翻当前判断的条件 | 预测显式标注，不与观测混淆 |

**目标用户**：气候监测值班人员、ENSO 方向科研人员。

**非目标**：通用气候问答、模型训练平台、面向公众的产品。

## 为什么不是 RAG 知识库

RAG 回答"资料里怎么写"，这个平台回答"当前状态是什么、证据够不够、哪里还有分歧"。

区别体现在三处：

1. **数据来自观测与预测工具，不是文档片段**：ONI、SOI、Niño 分区、历史事件、本地预测模型；
   知识库只用于判据定义和术语解释，是辅助角色。
2. **输出是分析结论，不是检索片段**：每条结论绑定数据期、来源与置信度，并强制列出反证。
3. **有校验层**：生成后逐项核对数值、时期与引用，而不是"检索到了就算有依据"。

## 可信是怎么做到的：证据溯源层

Prompt 里写"只能用工具结果"是约束，不是保证。平台把这件事做成确定性检查：

| 术语 | 含义 |
|---|---|
| **证据注册表（Evidence Registry）** | 工具返回前登记数值、字段、来源、所属时期、角色 |
| **证据溯源层（Evidence Provenance Layer）** | 注册表 + 查询接口 + 作用域隔离的整体 |
| **数值-时期绑定校验（Temporal Grounding）** | 判断"这个值是否属于这个时期"，而不只是"这个值存在" |
| **声明校验（Claim Verification）** | 生成后逐项核对回答中的数值、时期与引用 |
| **引用归因校验（Citation Attribution）** | 引用 id 必须来自本轮实际召回集合 |

校验覆盖三类问题：

- **数值编造**：回答里的数在注册表里找不到出处
- **时期错配**：数值真实，但挂到了错误的季节/月份
- **引用伪造**：引用了不存在的片段，或引用了本轮未召回的片段

发现问题的处置：`annotate` 标注后放行（默认），`--strict` 直接拦截。

## 核心能力

| 能力 | 实现 |
|---|---|
| 实时监测 | ONI、SOI、Niño 1+2/3/4 分区距平；数据期与更新时间显式返回 |
| 历史统计 | 极值事件、事件列表、历史类比演变（峰值后 +3/+6/+9/+12 季） |
| 判据与术语 | 本地知识库（Qdrant 向量 + 中文二元词频兜底），仅在需要定义时调用；界面/接口可开联网兜底 |
| 演变研判 | 本地训练的物理约束 ENSO 模型，独立环境常驻推理（首次冷启动约 7s，复用约 0.4s）；输出带 `kind=forecast`、起报月、数据截止 |
| 多角色会商 | 海洋 / 大气 / 历史三个隔离角色 + 无工具首席，强制输出一致点、分歧与置信度 |
| 自动路由 | 关键词加权判断是否升级会商；`--council auto/always/never` 可控 |
| 运行时工具闸门 | 按问题领域限制本轮工具子集（请求级硬约束），无法判断时不限制；`--no-tool-gate` 可关 |
| 语义意图层 | 用结构化 JSON 判定问题所需证据（SOI/ONI/分区/预测/历史）；歧义时追问，不猜 |
| 调用前语义闸门 | 按工具能力标签拦截“拿错指标”的调用（如问 SOI 却调 ONI），并拦截相同参数重复调用 |
| 运行时兜底 | 意图明确的问题由程序预取数据并注入；回答后检查**必需证据类型**（如 SOI/预测/分区）是否出现在账本，缺失则纠正一次，仍缺则标注证据缺口 |
| 长会话压缩 | 按轮裁剪 + 约束感知摘要；用户口径、区域、基准期原样保留 |
| 数据运维 | 每日检查 ONI / SOI / 分区：新鲜度、值域、连续性、字段完整性、修订检测；异常状态告警（webhook/日志）、近 7 天拉取成功率、`POST /ops/run` 手动触发 |
| 数据运维 | 每日检查 ONI / SOI / 分区：新鲜度、值域、连续性、字段完整性、修订检测；异常状态告警（webhook/日志）、近 7 天拉取成功率、`POST /ops/run` 手动触发 |
| HTTP 服务 | 浏览器交互界面 + `/ask` 同步问答、`/council` 异步任务（SQLite 状态、原子领取、崩溃恢复、运行中协作式取消）、`/health`、`/metrics`、API Key 与限流 |

17 个业务工具。

## 架构

```
接入层   CLI（--council / --session / --strict / --web）
   ↓
编排层   会商路由 · 单 Agent 循环 · 预算与超时 · 会话事件
   ↓
分析层   事件判定 · 归因分析 · 演变研判 · 会商汇总
   ↓
证据层   证据注册表（值 / 字段 / 来源 / 时期 / 角色）
         声明校验（数值 / 时期 / 引用）
   ↓
数据层   NOAA ONI · SOI · Niño 分区 · 本地预测模型 · 知识库
   ↓
观测层   事件流 · metrics · 会商清单（run_id） · 评估门禁
```

## 评估

| 层 | 检查内容 | 规模 | 是否进 CI |
|---|---|---|---|
| 代码级 | 证据绑定、压缩、隔离、预算、缓存、预测、路由 | 228 项断言 | 是 |
| 端到端 | 回答正确性（数据 / 知识 / 会商 / 预测） | 16 条 | 否（需 API） |
| 工具选择 | 期望工具出现在调用序列 | 20 条 + 8 条难样本 | 否 |
| CLI 链路 | 意图标签、闸门、预取、缺口重试一起测 | 9 条 | 否（需 API） |
| 故障注入 | 超时 504、内部异常 500、任务取消 | 3 条 | 是（不调模型） |
| 数据运维 | 值域/连续性质检、滞后判定、可用率 | 断言覆盖 | 是 |
| 并发压测 | 20 并发 /ask（mock），p95、吞吐 | 20 请求 | 否 |
| 检索 | recall@4 / MRR / nDCG@4 + 领域外误召回 | 30 + 10 条 | 关键词模式进 CI |
| 忠实度 | 引用句是否被引用片段支持 | 8 条回答 / 73 句 | 是（读离线结果） |
| 稳定性 | 同题三次，核心数值是否一致 | 5 题 × 3 次 | 否 |

```bash
python weather_agent/checks/ci_check.py                # 代码级门禁 + 基线对比
python weather_agent/checks/eval_set.py                # 端到端（需 API key）
python weather_agent/checks/eval_tools.py              # 工具选择
python -m weather_agent.checks.eval_stability          # 稳定性
```

CI 只跑不依赖模型密钥的检查；其余层本地跑，结果与历史基线人工对比。CLI 链路评估用 `python -m weather_agent.checks.eval_cli`。

## 快速开始

```bash
pip install -r requirements.txt

export DEEPSEEK_API_KEY=...          # chat model
export DEEPSEEK_BASE_URL=https://api.deepseek.com
export EMBEDDING_API_KEY=...         # Qwen embedding endpoint (DashScope compatible)
export EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export EMBEDDING_MODEL=qwen3.7-text-embedding-flash

python -m weather_agent.knowledge.build_index            # 构建知识库（一次）
python -m weather_agent.cli "现在算不算厄尔尼诺？"          # 自动决定是否升级会商
python -m weather_agent.cli --council never "..."         # 强制单 Agent
python -m weather_agent.cli --council always "..."        # 强制会商
python -m weather_agent.cli --session demo "那未来三个月呢？"
python -m weather_agent.cli --strict "ONI 最新值是多少？"  # 无出处直接拦截
python -m weather_agent.council "这次和 1997 年比怎么样？"
```

服务模式（浏览器打开 `http://127.0.0.1:8011/` 使用交互界面，`/docs` 是接口文档）：

```bash
uvicorn weather_agent.service.api:app --port 8011
curl -s http://127.0.0.1:8011/health
curl -s -X POST http://127.0.0.1:8011/ask -H "Content-Type: application/json" \
     -d '{"question":"最新一期 ONI 是多少？"}'
curl -s -X POST http://127.0.0.1:8011/council -H "Content-Type: application/json" \
     -d '{"question":"各组结论有分歧吗？"}'      # 返回 job_id
curl -s http://127.0.0.1:8011/jobs/<job_id>      # 轮询结果
curl -s -X POST http://127.0.0.1:8011/jobs/<job_id>/cancel  # 取消排队任务
```

联网搜索：界面输入框左侧有「联网」开关，或请求体传 `"web": true`；仅当本地知识库无结果或问题含“新闻/报道”时触发，结果来自 Bing，质量受查询词影响。

联网搜索：界面输入框左侧有「联网」开关，或请求体传 `"web": true`；仅当本地知识库无结果或问题含“新闻/报道”时触发，结果来自 Bing，质量受查询词影响。

服务安全与并发（环境变量）：

| 变量 | 作用 |
|---|---|
| `WEATHER_API_KEY` | 设置后必须带 `X-API-Key`，否则 401 |
| `WEATHER_RATE_LIMIT` | 每分钟请求数，默认 120；0 表示关闭 |
| `WEATHER_COUNCIL_WORKERS` | 会商 worker 数，默认 2；多进程共享 SQLite 原子领取 |
| `WEATHER_OPS_ENABLED` | 是否启用每日数据检查，默认 1 |
| `WEATHER_OPS_INTERVAL` | 检查间隔（秒），默认 86400 |
| `WEATHER_OPS_WEBHOOK` | 状态异常/恢复时 POST 的 webhook（可选） |
| `WEATHER_OPS_ENABLED` | 是否启用每日数据检查，默认 1 |
| `WEATHER_OPS_INTERVAL` | 检查间隔（秒），默认 86400 |
| `WEATHER_OPS_WEBHOOK` | 状态异常/恢复时 POST 的 webhook（可选） |

外部调度（不依赖服务进程，适合 Windows 计划任务 / cron）：

```bash
python -m weather_agent.ops.run   # 退出码 1 表示有 stale/error/invalid
```

预测需要 `weather_agent/models.json` 里配置的模型环境（独立解释器，带 PyTorch）；
Agent 进程本身不导入 torch。

## 目录

```
weather_agent/
  agent.py            assembly: instructions, tools, budget, guardrails
  prompts.py          19 rules, including forecast/observation separation
  evidence.py         证据注册表（value + source + field + object + role），按角色分域
  number_check.py     五级校验 + 引用归因
  cache.py            TTL text cache for upstream data
  router.py           会商路由（关键词加权）
  knowledge/          语料、切分、混合检索、引用注册
  tools/              数据、统计、绘图、检索、预测
  checks/             代码级断言、端到端评估、CI 门禁、基线
  council.py          三专家 + 无工具首席
  web_search.py       可选联网兜底
LightAgent/           agent framework (Apache-2.0, see README.zh-CN.md)
```

## 数据与限制

- ONI/SOI 来自 NOAA CPC；分区指数来自 NOAA PSL；知识库由 NOAA、CPC、CMA 页面与 24 张手写卡片构成。
- 预测模型训练数据截至 2026-02，实时预测能力受限；回答会显式给出 `data_through`，拒绝把预测表述为观测。
- 不支持多用户：偏好是全局的，会话无鉴权，两个 SQLite 库都假设单写入者。
- 未做结构化输出：定量校验依赖文本抽取，含多个时期或纯定性比较的句子只被部分覆盖。
- 只覆盖热带太平洋指标，未做全球遥相关（IOD、大西洋尼诺等）。
- 会商是无状态单轮，不接续多轮对话。

## 文档

- [实现细节](学习/气象Agent实现细节.md)
- [源码带读](学习/气象Agent带读.md)
- [面试复盘与改造方案](学习/面试复盘_六点改造.md)
- [上下文管理消融实验](学习/上下文管理消融.md)
- [约束感知摘要：方法优化](学习/约束感知摘要.md)
- [常驻推理进程：7.5s→0.4s](学习/常驻推理优化.md)
- [证据校验索引：87ms→0.1ms](学习/证据校验索引优化.md)

## License

The agent code in `weather_agent/` is released under the MIT License.
It builds on LightAgent v0.11.1 (Apache-2.0); the framework license is retained in `LICENSE`.

![CI](https://github.com/walkerman022/enso-analyst/actions/workflows/weather-agent.yml/badge.svg)
