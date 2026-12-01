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
import contextvars
import os
from pathlib import Path
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from weather_agent import evidence, intent as intent_mod
from weather_agent import metrics, obs, pipeline, web_search
from weather_agent.cached_agent import build_cached_agent
from weather_agent.council import format_minutes, run_council
from weather_agent.service import security, store
from weather_agent.ops import health as ops_health
from LightAgent.cancellation import CancellationToken
from weather_agent.tool_router import allowed_tools

ASK_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ask")
COUNCIL_WORKERS = int(os.environ.get("WEATHER_COUNCIL_WORKERS", "2") or 0)
ASK_TIMEOUT = 120
OPS_ENABLED = os.environ.get("WEATHER_OPS_ENABLED", "1") != "0"
OPS_INTERVAL = int(os.environ.get("WEATHER_OPS_INTERVAL", "86400") or 86400)
_STOP = threading.Event()
_TOKENS: dict[str, CancellationToken] = {}
_TOKEN_LOCK = threading.Lock()


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    web: bool = False


class CouncilBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    web: bool = False


def _ask_sync(body: AskBody) -> dict[str, Any]:
    parsed = intent_mod.classify(body.question)
    if parsed.ambiguous and parsed.clarify:
        return {"status": "clarification", "question": parsed.clarify,
                "intent": parsed.required}
    tags = intent_mod.effective_tags(parsed)
    agent = build_cached_agent()
    names = allowed_tools(body.question, tags)
    scope = f"http-{uuid.uuid4().hex}"
    token = evidence.use_scope(scope)
    try:
        with web_search.use_web(body.web):
            text = pipeline.answer(agent, body.question, [], session_id=body.session_id,
                                   tool_names=names, tags=tags)
    finally:
        evidence.reset_scope(token)
        evidence.reset(scope)
    return {"status": "ok", "answer": text, "intent": tags,
            "confidence": parsed.confidence, "web": body.web}


def _council_sync(job_id: str, question: str, job: dict | None = None) -> None:
    token = CancellationToken(run_id=job_id)
    with _TOKEN_LOCK:
        _TOKENS[job_id] = token
    try:
        with web_search.use_web(bool(job.get("web"))):
            result = run_council(question, cancellation_token=token)
        if token.cancelled:
            store.update(job_id, status="cancelled", finished_at=store._now(),
                         run_id=result.get("run_id"),
                         result="已取消：" + (token.reason or ""))
        else:
            store.update(job_id, status="done", finished_at=store._now(),
                         run_id=result.get("run_id"),
                         result=format_minutes(result))
    except Exception as exc:
        status = "cancelled" if token.cancelled else "failed"
        store.update(job_id, status=status, finished_at=store._now(),
                     error=f"{type(exc).__name__}: {exc}")
    finally:
        with _TOKEN_LOCK:
            _TOKENS.pop(job_id, None)


def _ops_worker() -> None:
    """每日检查数据新鲜度；失败不退出，下一轮继续。"""
    while not _STOP.is_set():
        try:
            ops_health.run_checks()
        except Exception:
            pass
        _STOP.wait(OPS_INTERVAL)


def _worker(name: str) -> None:
    """多进程安全：每个 worker 通过原子 UPDATE 领取任务。"""
    while not _STOP.is_set():
        job = store.claim_next(name)
        if not job:
            _STOP.wait(0.5)
            continue
        _council_sync(job["id"], job["question"], job)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.requeue_stale()
    threads = [threading.Thread(target=_worker, args=(f"worker-{index}",), daemon=True)
               for index in range(COUNCIL_WORKERS)]
    if OPS_ENABLED:
        threads.append(threading.Thread(target=_ops_worker, daemon=True))
    for thread in threads:
        thread.start()
    yield
    _STOP.set()
    ASK_POOL.shutdown(wait=False)


app = FastAPI(title="ENSO 可信分析服务", version="1.0", lifespan=lifespan)
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


@app.middleware("http")
async def request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = obs.set_request_id(request_id)
    started = time.perf_counter()
    obs.log("request.start", path=request.url.path, method=request.method)
    response = await call_next(request)
    elapsed = int((time.perf_counter() - started) * 1000)
    obs.log("request.end", path=request.url.path, status=response.status_code, elapsed_ms=elapsed)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Elapsed-MS"] = str(elapsed)
    obs.reset_request_id(token)
    return response


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(WEB_INDEX)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "jobs": store.counts(),
            "ask_pool": ASK_POOL._max_workers, "council_workers": COUNCIL_WORKERS}


@app.get("/ops/status")
async def ops_status() -> dict[str, Any]:
    rows = ops_health.latest()
    stale = [row["indicator"] for row in rows if row["status"] != "fresh"]
    return {"enabled": OPS_ENABLED, "interval_s": OPS_INTERVAL,
            "stale": stale, "indicators": rows, "availability": ops_health.availability(7)}


@app.post("/ops/run", dependencies=[Depends(security.guard)])
async def ops_run() -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    try:
        results = await asyncio.wait_for(
            loop.run_in_executor(ASK_POOL, ops_health.run_checks), timeout=180)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="数据检查超时")
    return {"results": results, "availability": ops_health.availability(7)}


@app.get("/metrics", dependencies=[Depends(security.guard)])
async def metrics_summary(limit: int = 100) -> dict[str, Any]:
    return metrics.summary(limit=limit)


@app.post("/ask", dependencies=[Depends(security.guard)])
async def ask(body: AskBody) -> JSONResponse:
    loop = asyncio.get_running_loop()
    try:
        context = contextvars.copy_context()
        result = await asyncio.wait_for(
            loop.run_in_executor(ASK_POOL, context.run, _ask_sync, body),
            timeout=ASK_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="问答超时，请缩小问题范围或稍后重试")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    return JSONResponse(result)


@app.post("/council", status_code=202, dependencies=[Depends(security.guard)])
async def council(body: CouncilBody) -> dict[str, Any]:
    job_id = store.create(body.question, web=body.web)
    return {"job_id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}", dependencies=[Depends(security.guard)])
async def job(job_id: str) -> dict[str, Any]:
    row = store.get(job_id)
    if not row:
        raise HTTPException(status_code=404, detail="job 不存在")
    return row


@app.post("/jobs/{job_id}/cancel", dependencies=[Depends(security.guard)])
async def cancel_job(job_id: str) -> dict[str, Any]:
    row = store.cancel(job_id)
    if not row:
        raise HTTPException(status_code=404, detail="job 不存在")
    if row["status"] == "cancelled":
        return row
    if row["status"] == "running":
        with _TOKEN_LOCK:
            token = _TOKENS.get(job_id)
        if token is None:
            raise HTTPException(status_code=409, detail="任务正在收尾，无法取消")
        token.cancel("用户请求取消")
        store.update(job_id, status="cancelling")
        row["status"] = "cancelling"
        return row
    raise HTTPException(status_code=409, detail=row.get("cancel_error") or "当前状态不可取消")
