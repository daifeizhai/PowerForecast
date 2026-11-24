"""Evaluate a TimesFM fourth member against the frozen v3 production stack.

Compares, on the frozen dev/august panels and with the exact v3 stack
(causal level correction + fixed-alpha auxiliary blending):

* ``equal3`` -- current production members ``[chronos2, tirex2, hdsf_local]``;
* ``equal4`` -- add ``timesfm`` as a fourth uniformly weighted member;
* ``foundation3`` -- ``[chronos2, tirex2, timesfm]`` (drop the local model).

Acceptance is decided on dev_w1..w5 only (mean improvement and worst window
>= -0.05pp).  August is reported as a one-shot diagnostic, never for selection.

Usage:
    .venv\\Scripts\\python.exe scripts/research/lead_probe/timesfm_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from panel_tools import HORIZONS, load_panel, load_power_frame  # noqa: E402
from src.prediction.level import correct as correct_levels  # noqa: E402
from src.prediction.level import resolve_params  # noqa: E402

LEVEL_PARAMS = {
    "24h": resolve_params({"kind": "window", "est": "blend", "w": 0.4, "gamma": 0.25}),
    "3d": resolve_params({"kind": "day", "method": "day_lw_regime", "gate": 0.15,
                          "clip": [0.82, 1.22], "gamma": 0.30}),
}
# v3 fixed auxiliary alpha per horizon (horizon_overrides in the production config).
AUX_ALPHA = {"15min": 0.25, "4h": 0.25, "24h": 0.15, "3d": 0.20}
WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
AUGUST = "august"
PRED_DIR = ROOT / "results" / "research" / "lead_probe" / "timesfm"


def auxiliary_mean(panel: object) -> np.ndarray:
    names = [m for m in panel.members if m.startswith("aux_")]
    if not names:
        return np.full(panel.actual.shape, np.nan)
    values = np.stack([panel.member(n) for n in names])
    return np.nanmean(values, axis=0)


def stack(panel, prediction: np.ndarray, frame, alpha: float) -> np.ndarray:
    """Apply the frozen v3 stack: causal level correction + fixed-alpha auxiliary."""
    index = frame.index
    origins = pd.DatetimeIndex(panel.origins)
    if index.tz is not None:
        origins = origins.tz_localize("UTC")
    positions = index.get_indexer(origins)
    if (positions < 0).any():
        raise RuntimeError(f"{panel.window}/{panel.horizon} origins outside the power frame")
    context = 672
    history = np.stack([frame["total_power_kw"].to_numpy(float)[pos - context:pos] for pos in positions])
    targets = panel.targets.astype("datetime64[ns]")
    params = LEVEL_PARAMS.get(panel.horizon)
    if params is not None:
        prediction = correct_levels(history, context, targets, prediction, params)
    if alpha > 0:
        aux = auxiliary_mean(panel)
        available = np.isfinite(aux)
        blended = np.where(available, (1.0 - alpha) * prediction + alpha * aux, prediction)
        prediction = blended
    return np.maximum(np.asarray(prediction, float), 0.0)


def candidates(panel) -> dict[str, np.ndarray]:
    chronos = panel.member("chronos2")
    tirex = panel.member("tirex2")
    local = panel.member("hdsf_local")
    timesfm = load_timesfm(panel)
    equal3 = np.nanmean(np.stack([chronos, tirex, local]), axis=0)
    out = {
        "equal3": equal3,
        "equal4": np.nanmean(np.stack([chronos, tirex, local, timesfm]), axis=0),
        "foundation3": np.nanmean(np.stack([chronos, tirex, timesfm]), axis=0),
    }
    for share in (0.10, 0.20, 1.0 / 3.0):
        out[f"tfm_{share:.2f}"] = (1.0 - share) * equal3 + share * timesfm
    return out


def load_timesfm(panel) -> np.ndarray:
    path = PRED_DIR / panel.window / f"{panel.horizon}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["predictions"], float)
    if values.shape != panel.actual.shape:
        raise RuntimeError(f"timesfm shape {values.shape} != panel {panel.actual.shape}")
    return values


def evaluate() -> dict:
    frame = load_power_frame()
    result: dict[str, dict] = {}
    for window in WINDOWS + [AUGUST]:
        for horizon in HORIZONS:
            panel = load_panel(window, horizon)
            entry = result.setdefault(f"{window}/{horizon}", {})
            try:
                raw = candidates(panel)
                timesfm = load_timesfm(panel)
                entry["timesfm"] = panel.mape(timesfm)
            except FileNotFoundError:
                continue
            for name, prediction in raw.items():
                stacked = stack(panel, prediction, frame, AUX_ALPHA[horizon])
                entry[name] = panel.mape(stacked)
                entry[f"{name}_raw"] = panel.mape(prediction)
            entry["origins"] = int(len(panel.origins))
            entry["members"] = len(panel.members)
    return result


def summarize(result: dict) -> dict:
    summary: dict[str, dict] = {}
    for horizon in HORIZONS:
        rows: dict[str, dict] = {}
        for name in ("equal3", "equal4", "foundation3", "tfm_0.10", "tfm_0.20", "tfm_0.33"):
            values, base = [], []
            for window in WINDOWS:
                key = f"{window}/{horizon}"
                entry = result.get(key, {})
                if name in entry and "equal3" in entry:
                    values.append(entry[name])
                    base.append(entry["equal3"])
            if not values:
                continue
            deltas = [b - v for b, v in zip(base, values)]
            august = result.get(f"{AUGUST}/{horizon}", {}).get(name)
            rows[name] = {
                "dev_mean": float(np.mean(values)),
                "dev_delta": float(np.mean(deltas)),
                "dev_worst": float(min(deltas)),
                "august": float(august) if august is not None else None,
                "dev": [float(v) for v in values],
            }
        if rows:
            summary[horizon] = rows
    return summary


def main() -> int:
    result = evaluate()
    summary = summarize(result)
    output = {"per_window": result, "summary": summary,
              "aux_alpha": AUX_ALPHA, "level_params": LEVEL_PARAMS}
    path = ROOT / "results" / "research" / "lead_probe" / "timesfm_eval.json"
    path.write_text(json.dumps(output, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float), flush=True)
    print(f"saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
