#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""常驻推理进程：加载一次模型，之后按行接收请求并返回 JSON。

为什么需要它：
单次调用要重新启动解释器、import torch（实测约 7 秒）、加载权重，总耗时 8.5 秒；
其中真正的前向计算只有 1 秒多。常驻进程把启动和加载摊掉，重复调用可降到 2 秒左右。

协议：
- stdin 每行一个 JSON：{"ckpt","nc","start_idx","frames","lead","cpu"}
- stdout 每行一个 JSON：成功为预测结果，失败为 {"error": "..."}
- 日志一律 stderr，保证 stdout 只有协议数据
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# 以模型仓库为工作目录启动，infer_once 可直接 import
sys.path.insert(0, str(Path.cwd()))
from infer_once import build_model, load_series, nino34_mask, phase_vector, regional_index  # noqa: E402

_CACHE: dict[tuple[str, str, str], tuple] = {}


def _artifacts(ckpt: str, nc: str, device: torch.device):
    key = (ckpt, nc, str(device))
    if key not in _CACHE:
        series, coords, times = load_series(nc)
        mask = nino34_mask(coords[0], coords[1])
        with contextlib.redirect_stdout(sys.stderr):
            model = build_model(device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=False)
            model.eval().to(device)
        _CACHE[key] = (series, times, mask, model)
    return _CACHE[key]


def _add_months(start_date: str, months: int) -> str:
    year, month = int(start_date[:4]), int(start_date[5:7])
    total = year * 12 + (month - 1) + months
    return f"{total // 12:04d}-{total % 12 + 1:02d}-01"


def predict(request: dict) -> dict:
    started = time.perf_counter()
    device = torch.device("cpu" if request.get("cpu", True) or not torch.cuda.is_available() else "cuda")
    series, times, mask, model = _artifacts(request["ckpt"], request["nc"], device)
    start_idx = int(request["start_idx"])
    frames_n = int(request.get("frames", 12))
    lead = int(request.get("lead", 12))
    if start_idx + frames_n > series.shape[0]:
        raise RuntimeError(f"输入窗口越界：需要到 {start_idx + frames_n}，数据只有 {series.shape[0]}")

    frames = series[start_idx: start_idx + frames_n].to(device)
    with torch.no_grad():
        model.set_phase_vector(phase_vector(frames, mask, device))
        er_frames = []
        for index in range(frames_n - 1):
            model(frames[index: index + 1], index == 0)
            er_frames.append(model._last_er_out)
        if model.use_mamba:
            model.set_mamba_bottleneck(model.run_mamba(er_frames))
        decoder_input = frames[-1:].clone()
        predictions = []
        for _ in range(lead):
            _, _, output_image, _, _ = model(decoder_input, decoding=True)
            predictions.append(regional_index(output_image, mask))
            decoder_input = output_image

    truth_start = start_idx + frames_n
    available = max(0, min(lead, series.shape[0] - truth_start))
    truth_frames = series[truth_start: truth_start + available]
    truths = [regional_index(truth_frames[i: i + 1].to(device), mask) for i in range(available)]
    issued = times[start_idx + frames_n - 1]
    periods = [_add_months(issued, i + 1) for i in range(lead)]
    pred = np.array(predictions)
    if available:
        obs = np.array(truths)
        rmse = float(np.sqrt(np.mean((pred[:available] - obs) ** 2)))
        corr = float(np.corrcoef(pred[:available], obs)[0, 1]) if available > 2 else None
    else:
        rmse, corr = None, None
    return {
        "kind": "forecast",
        "model": Path(request["ckpt"]).name,
        "issued_from": issued,
        "issued_window": [times[start_idx], issued],
        "data_through": times[-1],
        "lead_months": lead,
        "index": "Niño3.4 z-score（标准化距平，非 °C）",
        "forecast": [{"lead": i + 1, "period": periods[i], "value": round(float(v), 3)}
                     for i, v in enumerate(predictions)],
        "observed": [round(float(v), 3) for v in truths],
        "observed_available": available,
        "rmse_z": None if rmse is None else round(rmse, 3),
        "corr": None if corr is None else round(corr, 3),
        "note": "预测值，不是观测；指数为 Niño3.4 z-score，非摄氏度。",
        "elapsed_s": round(time.perf_counter() - started, 2),
        "device": str(device),
        "worker": True,
    }


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            result = predict(request)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        except Exception as exc:  # 单次失败不退出，返回错误让上层决定
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
