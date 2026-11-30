#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""请求级可观测上下文：request_id 贯穿日志与 metrics。"""

from __future__ import annotations

import logging
from contextvars import ContextVar

_REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="-")
LOGGER = logging.getLogger("weather_agent.request")


def set_request_id(value: str) -> object:
    return _REQUEST_ID.set(value or "-")


def reset_request_id(token: object) -> None:
    _REQUEST_ID.reset(token)


def current_request_id() -> str:
    return _REQUEST_ID.get()


def log(message: str, **fields: object) -> None:
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    LOGGER.info("request_id=%s %s %s", current_request_id(), message, detail)
