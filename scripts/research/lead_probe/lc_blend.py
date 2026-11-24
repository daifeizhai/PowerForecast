"""Evaluate shrunken long-context (1344) variants on the frozen dev panels.

The full 1344-point context helped 3d on three of four finished windows but hurt
dev_w2 badly.  This probe reuses the already-materialised long-context runs and
tests partial replacements so we can judge whether a dev-passing variant exists:

* ``blend{s}``        -- (1-s) * equal3(672) + s * equal3(1344)
* ``chronoslcs``      -- equal3 with chronos2 replaced by its 1344 variant
* ``alllc``           -- equal3 from all 1344 foundation members

Every candidate is passed through the production v3 stack (causal level +
fixed-alpha auxiliary) on the matched origin subset.

Usage:
    .venv\\Scripts\\python.exe scripts/research/lead_probe/lc_blend.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import timesfm_eval  # noqa: E402
from timesfm_eval import AUX_ALPHA, stack  # noqa: E402
from panel_tools import HORIZONS, Panel, load_panel  # noqa: E402
from src.utils import load_config  # noqa: E402

WINDOWS = [f"dev_w{i}" for i in range(1, 6)]
HORIZONS_OF_INTEREST = ("24h", "3d")
RUN_ROOT = ROOT / "results" / "research" / "lc_runs"
SHARES = (0.25, 0.5, 0.75)


def _mape(predicted, actual, valid):
    keep = valid & np.isfinite(actual) & (np.abs(actual) > 1.0)
    if not keep.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(actual[keep] - predicted[keep]) / np.abs(actual[keep])))


def _run_for(window):
    config = load_config(ROOT / "configs" / "research" / f"{window.replace('dev', 'lc')}.yaml")
    expected = str(config["protocol"]["test_end"])
    for run in sorted(RUN_ROOT.glob("*")):
        manifest = run / "manifest.json"
        if not manifest.is_file():
            continue
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if payload.get("status") != "completed":
            continue
        if str(payload.get("config", {}).get("protocol", {}).get("test_end")) == expected:
            return run
    return None


def _subset(panel, positions):
    return Panel(panel.window, panel.horizon, panel.origins[positions], panel.targets[positions],
                 panel.valid[positions], panel.actual[positions], panel.predictions[positions], panel.members)


def _series(rows, model, panel):
    part = rows[rows["model"] == model]
    arr = np.full((len(panel.origins), panel.targets.shape[1]), np.nan, dtype=float)
    origins = part["origin_timestamp"].to_numpy("datetime64[ns]")
    leads = part["lead"].to_numpy(int)
    order = np.searchsorted(panel.origins, origins)
    good = (order < len(panel.origins)) & (panel.origins[np.clip(order, 0, len(panel.origins) - 1)] == origins)
    arr[order[good], leads[good] - 1] = part["predicted"].to_numpy(float)[good]
    return arr


def main() -> int:
    frame = timesfm_eval.load_power_frame()
    results = {}
    for window in WINDOWS:
        run = _run_for(window)
        if run is None:
            continue
        rows = pd.read_parquet(run / "predictions.parquet")
        rows["origin_timestamp"] = pd.to_datetime(rows["origin_timestamp"])
        for horizon in HORIZONS_OF_INTEREST:
            panel = load_panel(window, horizon)
            part = rows[rows["horizon"] == horizon]
            standard = part[part["model"] == "standard_power"]
            run_origins = standard["origin_timestamp"].to_numpy("datetime64[ns]")
            positions = np.flatnonzero(np.isin(panel.origins, run_origins))
            if len(positions) == 0:
                continue
            sub = _subset(panel, positions)
            base3 = np.nanmean(np.stack([sub.member("chronos2"), sub.member("tirex2"), sub.member("hdsf_local")]), axis=0)
            lc_chronos = _series(part, "chronos2", sub)
            lc_tirex = _series(part, "tirex2", sub)
            lc_local = _series(part, "hdsf_local", sub)
            lc3 = np.nanmean(np.stack([lc_chronos, lc_tirex, lc_local]), axis=0)
            candidates = {"base": base3, "alllc": lc3, "chronoslcs": np.nanmean(np.stack([lc_chronos, sub.member("tirex2"), sub.member("hdsf_local")]), axis=0)}
            for share in SHARES:
                candidates[f"blend{share}"] = (1.0 - share) * base3 + share * lc3
            entry = {}
            for name, equal_pred in candidates.items():
                stacked = stack(sub, equal_pred, frame, AUX_ALPHA[horizon])
                entry[name] = _mape(stacked, sub.actual, sub.valid)
            base_score = entry["base"]
            for name in list(entry):
                entry[f"delta_{name}"] = base_score - entry[name]
            results[f"{window}/{horizon}"] = entry
    summary = {}
    for horizon in HORIZONS_OF_INTEREST:
        variants = ["alllc", "chronoslcs"] + [f"blend{s}" for s in SHARES]
        summary[horizon] = {}
        for variant in variants:
            deltas = []
            for window in WINDOWS:
                entry = results.get(f"{window}/{horizon}")
                if entry and f"delta_{variant}" in entry:
                    deltas.append(entry[f"delta_{variant}"])
            if deltas:
                summary[horizon][variant] = {"dev_delta": float(np.mean(deltas)),
                                             "dev_worst": float(min(deltas)),
                                             "deltas": [float(d) for d in deltas]}
    output = {"per_window": results, "summary": summary}
    path = ROOT / "results" / "research" / "lead_probe" / "lc_blend.json"
    path.write_text(json.dumps(output, indent=2, default=float), encoding="utf-8")
    for horizon, variants in summary.items():
        print(f"[{horizon}]")
        for variant, stats in variants.items():
            print(f"  {variant:12s} dev_delta={stats['dev_delta']:+.4f}  worst={stats['dev_worst']:+.4f}  {[round(d, 3) for d in stats['deltas']]}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
