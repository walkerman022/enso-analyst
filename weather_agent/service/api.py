#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HTTP 服务：同步问答 + 异步会商任务。

为什么单独做服务层：
- CLI 只能一个人在一个终端里跑，无法证明并发、排队、超时、任务恢复；
- /council 约 21 秒，必须异步化，否则连接会被占满；
- 每个请求带 request_id，日志和响应可对齐。

并发模型：
- /ask 用 4 线程池；超过排队，等待上限由客户端超时决定
- /council 用 2 线程池，任务状态落 SQLite，服务重启后仍可查询历史状态
"""

from __future__ import annotations

import asyncio
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from weather_agent import intent as intent_mod
from weather_agent import metrics, pipeline
from weather_agent.cached_agent import build_cached_agent
from weather_agent.council import format_minutes, run_council
from weather_agent.service import store
from weather_agent.tool_router import allowed_tools

ASK_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ask")
COUNCIL_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="council")
ASK_TIMEOUT = 120


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class CouncilBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _ask_sync(body: AskBody) -> dict[str, Any]:
    parsed = intent_mod.classify(body.question)
    if parsed.ambiguous and parsed.clarify:
        return {"status": "clarification", "question": parsed.clarify,
                "intent": parsed.required}
    tags = intent_mod.effective_tags(parsed)
    agent = build_cached_agent()
    names = allowed_tools(body.question, tags)
    text = pipeline.answer(agent, body.question, [], session_id=body.session_id,
                           tool_names=names, tags=tags)
    return {"status": "ok", "answer": text, "intent": tags,
            "confidence": parsed.confidence}


def _council_sync(job_id: str, question: str) -> None:
    store.update(job_id, status="running", started_at=store._now())
    try:
        result = run_council(question)
        store.update(job_id, status="done", finished_at=store._now(),
                     run_id=result.get("run_id"),
                     result=format_minutes(result))
    except Exception as exc:
        store.update(job_id, status="failed", finished_at=store._now(),
                     error=f"{type(exc).__name__}: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    ASK_POOL.shutdown(wait=False)
    COUNCIL_POOL.shutdown(wait=False)


app = FastAPI(title="ENSO 可信分析服务", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Elapsed-MS"] = str(int((time.perf_counter() - started) * 1000))
    return response


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "jobs": store.counts(), "ask_pool": ASK_POOL._max_workers,
            "council_pool": COUNCIL_POOL._max_workers}


@app.get("/metrics")
async def metrics_summary(limit: int = 100) -> dict[str, Any]:
    return metrics.summary(limit=limit)


@app.post("/ask")
async def ask(body: AskBody) -> JSONResponse:
    loop = asyncio.get_running_loop()
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(ASK_POOL, _ask_sync, body), timeout=ASK_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="问答超时，请缩小问题范围或稍后重试")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    return JSONResponse(result)


@app.post("/council", status_code=202)
async def council(body: CouncilBody) -> dict[str, Any]:
    job_id = store.create(body.question)
    loop = asyncio.get_running_loop()
    loop.run_in_executor(COUNCIL_POOL, _council_sync, job_id, body.question)
    return {"job_id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
async def job(job_id: str) -> dict[str, Any]:
    row = store.get(job_id)
    if not row:
        raise HTTPException(status_code=404, detail="job 不存在")
    return row
