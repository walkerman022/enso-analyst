#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""推理调用层：用子进程在模型环境里跑 infer_once.py，把 JSON 拿回来。

为什么用子进程而不是直接 import：
- Agent 环境（llm）没有 torch，模型环境（dy_enso）有；
- 进程隔离：模型崩了不会把 Agent 进程带下去；
- 模型侧可独立命令行验证，排障不用经过 Agent。

约定：infer_once.py 用 --json-only，stdout 只输出一行 JSON，日志走 stderr。
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any

from weather_agent.prediction.registry import PredictionError, get_model, resolve_window


_WORKERS: dict[tuple[str, str], "_Worker"] = {}
_WORKER_LOCK = threading.Lock()


class _Worker:
    """常驻推理进程的句柄；失败即销毁，由调用方回退到单次子进程。"""

    def __init__(self, python: str, repo: str) -> None:
        script = str(Path(__file__).resolve().parent / "worker.py")
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [python, "-u", script],
            cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
        )

    def alive(self) -> bool:
        return self.process.poll() is None

    def request(self, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        with self.lock:
            return self._request(payload, timeout)

    def _request(self, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        result: queue.Queue[str] = queue.Queue()

        def read_line() -> None:
            line = self.process.stdout.readline()
            result.put(line)

        threading.Thread(target=read_line, daemon=True).start()
        try:
            line = result.get(timeout=timeout)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError(f"常驻推理超时（>{timeout}s）") from exc
        if not line:
            self.close()
            raise RuntimeError("常驻推理进程提前退出")
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data

    def close(self) -> None:
        try:
            self.process.terminate()
        except Exception:
            pass


atexit.register(lambda: [worker.close() for worker in _WORKERS.values()])


def _get_worker(python: str, repo: str) -> _Worker:
    key = (python, repo)
    with _WORKER_LOCK:
        worker = _WORKERS.get(key)
        if worker is None or not worker.alive():
            worker = _Worker(python, repo)
            _WORKERS[key] = worker
        return worker


def _run_once(model: dict[str, Any], window: dict[str, Any], timeout: int, cpu: bool) -> dict[str, Any]:
    config = model["config"]
    command = [
        config["python"],
        "infer_once.py",
        "--ckpt", model["checkpoint"],
        "--nc", config["dataset"],
        "--start-idx", str(window["start_idx"]),
        "--input-frames", str(window["frames"]),
        "--lead", str(int(model["lead"])),
        "--json-only",
    ]
    if cpu:
        command.append("--cpu")

    try:
        completed = subprocess.run(
            command,
            cwd=config["repo"],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise PredictionError(f"推理超时（>{timeout}s）；模型环境可能被占用") from exc
    except FileNotFoundError as exc:
        raise PredictionError(f"找不到模型环境解释器：{config['python']}") from exc

    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-3:]
        raise PredictionError("推理失败：" + " | ".join(tail) if tail else "推理失败")

    payload = _parse_json(completed.stdout)
    return payload


def run_prediction(
        model_id: str | None = None,
        issued_month: str | None = None,
        *,
        timeout: int = 300,
        cpu: bool = True,
        use_worker: bool | None = None,
) -> dict[str, Any]:
    model = get_model(model_id)
    config = model["config"]
    window = resolve_window(model["model_id"], issued_month)
    if use_worker is None:
        use_worker = os.environ.get("WEATHER_PREDICT_WORKER", "1") != "0"

    payload: dict[str, Any] | None = None
    if use_worker:
        try:
            worker = _get_worker(config["python"], config["repo"])
            payload = worker.request({
                "ckpt": model["checkpoint"], "nc": config["dataset"],
                "start_idx": window["start_idx"], "frames": window["frames"],
                "lead": int(model["lead"]), "cpu": cpu,
            }, timeout)
        except Exception:
            payload = None

    if payload is None:
        payload = _run_once(model, window, timeout, cpu)

    payload["model_id"] = model["model_id"]
    payload["model_note"] = model.get("note", "")
    payload["input_window"] = window["input_window"]
    payload["data_through"] = window["data_through"]
    return payload


def _parse_json(stdout: str) -> dict[str, Any]:
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise PredictionError("推理输出里没有可解析的 JSON；检查 infer_once.py 是否被改动")


def model_paths(model_id: str | None = None) -> dict[str, str]:
    model = get_model(model_id)
    config = model["config"]
    checkpoint = Path(config["repo"]) / model["checkpoint"]
    return {"checkpoint": str(checkpoint), "exists": str(checkpoint.exists()).lower()}
