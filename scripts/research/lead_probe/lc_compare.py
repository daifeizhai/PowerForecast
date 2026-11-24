"""Compare the 1344-point long-context screening runs against the frozen 672 panels.

Each ``configs/research/lc_w{I}.yaml`` run evaluates on a 4-hour origin grid so
the screening stays cheap.  Baseline numbers are recomputed from the frozen
``dev_w*`` panels restricted to exactly the same origins, using the production
v3 stack (equal3 + causal level + fixed-alpha auxiliary), so the only changed
variable is the foundation context length.

Usage:
    .venv\\Scripts\\python.exe scripts/research/lead_probe/lc_compare.py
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel_tools import HORIZONS, Panel, load_panel  # noqa: E402
from timesfm_eval import AUX_ALPHA, stack  # noqa: E402
from src.utils import load_config  # noqa: E402

WINDOWS = [f"dev_w{i}" for i in range(1, 6)]
RUN_ROOT = ROOT / "results" / "research" / "lc_runs"


def _mape(predicted: np.ndarray, actual: np.ndarray, valid: np.ndarray) -> float:
    keep = valid & np.isfinite(actual) & (np.abs(actual) > 1.0)
    if not keep.any():
        return float("nan")
    ratio = np.abs(actual[keep] - predicted[keep]) / np.abs(actual[keep])
    return float(100.0 * np.mean(ratio))


def _run_for(window: str) -> Path | None:
    config = load_config(ROOT / "configs" / "research" / f"{window.replace('dev', 'lc')}.yaml")
    expected = str(config["protocol"]["test_end"])
    candidates = []
    for run in sorted(RUN_ROOT.glob("*")):
        manifest = run / "manifest.json"
        if not manifest.is_file():
            continue
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if payload.get("status") != "completed":
            continue
        if str(payload.get("config", {}).get("protocol", {}).get("test_end")) == expected:
            candidates.append(run)
    return candidates[-1] if candidates else None


def _subset(panel: Panel, positions: np.ndarray) -> Panel:
    return Panel(panel.window, panel.horizon, panel.origins[positions], panel.targets[positions],
                 panel.valid[positions], panel.actual[positions], panel.predictions[positions], panel.members)


def evaluate() -> dict:
    result: dict[str, dict] = {}
    for window in WINDOWS:
        run = _run_for(window)
        if run is None:
            print(f"[{window}] no completed lc run", flush=True)
            continue
        predictions = pd.read_parquet(run / "predictions.parquet")
        predictions["origin_timestamp"] = pd.to_datetime(predictions["origin_timestamp"])
        for horizon in HORIZONS:
            panel = load_panel(window, horizon)
            rows = predictions[(predictions["horizon"] == horizon)]
            select = rows[rows["model"] == "standard_power"]
            if select.empty:
                continue
            run_origins = select["origin_timestamp"].to_numpy("datetime64[ns]")
            positions = np.flatnonzero(np.isin(panel.origins, run_origins))
            if len(positions) == 0:
                continue
            sub = _subset(panel, positions)
            entry: dict[str, float] = {"origins": int(len(positions))}
            # long-context run: replay the exact standard_power MAPE from its predictions
            for model in ("chronos2", "tirex2", "hdsf_local", "standard_power"):
                part = rows[rows["model"] == model]
                if part.empty:
                    continue
                actual = part["actual"].to_numpy(float)
                predicted = part["predicted"].to_numpy(float)
                valid = part["valid_label"].to_numpy(bool)
                entry[f"lc_{model}"] = _mape(predicted, actual, valid)
            # baseline: production v3 stack recomputed on the matched origin subset
            chronos = sub.member("chronos2")
            tirex = sub.member("tirex2")
            local = sub.member("hdsf_local")
            equal3 = np.nanmean(np.stack([chronos, tirex, local]), axis=0)
            stacked = stack(sub, equal3, __import__("timesfm_eval").load_power_frame(), AUX_ALPHA[horizon])
            entry["base_standard_power"] = sub.mape(stacked)
            entry["base_chronos2"] = sub.mape(chronos)
            entry["base_tirex2"] = sub.mape(tirex)
            entry["base_hdsf_local"] = sub.mape(local)
            entry["delta_standard_power"] = entry["base_standard_power"] - entry["lc_standard_power"]
            result[f"{window}/{horizon}"] = entry
    return result


def summarize(result: dict) -> dict:
    summary: dict[str, dict] = {}
    for horizon in HORIZONS:
        deltas, windows = [], []
        for window in WINDOWS:
            entry = result.get(f"{window}/{horizon}")
            if entry and "delta_standard_power" in entry:
                deltas.append(entry["delta_standard_power"])
                windows.append(window)
        if deltas:
            summary[horizon] = {"dev_delta": float(np.mean(deltas)), "dev_worst": float(min(deltas)),
                                "windows": windows, "deltas": [float(d) for d in deltas]}
    return summary


def main() -> int:
    result = evaluate()
    summary = summarize(result)
    output = {"per_window": result, "summary": summary}
    path = ROOT / "results" / "research" / "lead_probe" / "lc_compare.json"
    path.write_text(json.dumps(output, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float), flush=True)
    print(f"saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
