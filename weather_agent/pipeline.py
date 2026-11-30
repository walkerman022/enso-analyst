#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""共享问答管线：CLI 与 HTTP 服务走同一条路径，避免两套行为。"""

from weather_agent.cli import _answer as answer, _needs_data, merge_clarification

__all__ = ["answer", "needs_data", "merge_clarification"]
