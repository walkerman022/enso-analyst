#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""鉴权与限流：最小可用，不引入外部依赖。

约定：
- WEATHER_API_KEY 为空 → 不鉴权，响应头 X-Auth: disabled（本地开发）
- 设置后 → 必须带 X-API-Key，否则 401
- WEATHER_RATE_LIMIT 为每分钟请求数，默认 120，0 表示关闭
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque

from weather_agent.service import ratelimit

from fastapi import HTTPException, Request

_WINDOWS: dict[str, deque[float]] = defaultdict(deque)


def _identity(request: Request) -> str:
    return (request.headers.get("X-Client-ID")
            or request.headers.get("X-API-Key")
            or (request.client.host if request.client else "unknown"))


def guard(request: Request) -> None:
    expected = os.environ.get("WEATHER_API_KEY", "").strip()
    if expected and request.headers.get("X-API-Key", "") != expected:
        raise HTTPException(status_code=401, detail="无效或缺失的 X-API-Key")

    limit = int(os.environ.get("WEATHER_RATE_LIMIT", "120") or 0)
    if limit <= 0:
        return
    key = _identity(request)
    try:
        allowed = ratelimit.check(key, limit)
    except Exception:
        # 数据库不可用时退回进程内计数，不能让限流层把服务打挂
        now = time.time()
        window = _WINDOWS[key]
        while window and now - window[0] >= 60:
            window.popleft()
        allowed = len(window) < limit
        if allowed:
            window.append(now)
    if not allowed:
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试",
                            headers={"Retry-After": "60"})
