"""Local evaluation helpers: read completed standard_power runs into arrays.

Mirrors ``scripts/research/panel_tools.Panel`` but reads ``predictions.parquet``
directly, so level-lab can work on dev windows before the shared panel is
rebuilt.  Official MAPE only depends on predictions + labels, so numbers match
the panel exactly (checked against panel/august in ``explore.py``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
HORIZONS = ("15min", "4h", "24h", "3d")


@dataclass
class RunWindow:
    name: str
    run_dir: Path
    protocol: dict
    preds: dict  # horizon -> dict(origins, actual, valid, members: dict name->array)

    def array(self, horizon: str, model: str) -> np.ndarray:
        return self.preds[horizon]["members"][model]

    def mape(self, horizon: str, predicted: np.ndarray) -> float:
        d = self.preds[horizon]
        a, v = d["actual"], d["valid"]
        m = v & np.isfinite(a) & np.isfinite(predicted) & (np.abs(a) > 1.0)
        if not m.any():
            return float("nan")
        return float(100.0 * np.mean(np.abs(a[m] - predicted[m]) / np.abs(a[m])))

    # -- level helpers ----------------------------------------------------- #
    def row_mean(self, horizon: str, predicted: np.ndarray) -> np.ndarray:
        """Mean of each prediction row over valid, finite target slots."""
        d = self.preds[horizon]
        m = d["valid"] & np.isfinite(predicted)
        out = np.full(predicted.shape[0], np.nan)
        for i in range(predicted.shape[0]):
            if m[i].any():
                out[i] = float(np.mean(predicted[i][m[i]]))
        return out

    def actual_mean(self, horizon: str, min_frac: float = 0.5) -> np.ndarray:
        """Mean of the *actual* window over valid, finite slots (NaN if too sparse)."""
        d = self.preds[horizon]
        a, v = d["actual"], d["valid"]
        m = v & np.isfinite(a)
        out = np.full(a.shape[0], np.nan)
        for i in range(a.shape[0]):
            if m[i].mean() >= min_frac:
                out[i] = float(np.mean(a[i][m[i]]))
        return out

    def finite_frac(self, horizon: str, predicted: np.ndarray | None = None) -> np.ndarray:
        d = self.preds[horizon]
        m = d["valid"] & np.isfinite(d["actual"])
        if predicted is not None:
            m = m & np.isfinite(predicted)
        return m.mean(axis=1)


def load_run(run_dir: str | Path, name: str) -> RunWindow:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest.get("config", {}).get("protocol", {})
    p = pd.read_parquet(run_dir / "predictions.parquet")
    preds = {}
    for horizon in HORIZONS:
        part = p[p.horizon == horizon]
        if part.empty:
            continue
        models = list(part.model.unique())
        base = part[["origin_timestamp", "lead"]].drop_duplicates()
        piv = part.pivot_table(index=["origin_timestamp", "lead"], columns="model",
                               values="predicted")
        act = part.pivot_table(index=["origin_timestamp", "lead"], values="actual")
        val = part.pivot_table(index=["origin_timestamp", "lead"], values="valid_label")
        tab = piv.join(act, how="inner").join(val, how="inner")
        tab = tab.sort_index()
        if tab.index.levels[0].tz is None:  # parquet timestamps are tz-naive UTC
            tab.index = tab.index.set_levels(
                tab.index.levels[0].tz_localize("UTC"), level=0)
        origins = np.sort(pd.DatetimeIndex(tab.index.get_level_values(0).unique()))
        pos = {o: i for i, o in enumerate(origins)}
        steps = int(tab.index.get_level_values(1).max()) + 1
        steps = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}[horizon]
        O = len(origins)
        actual = np.full((O, steps), np.nan)
        valid = np.zeros((O, steps), bool)
        arrays = {m: np.full((O, steps), np.nan) for m in models}
        for (o, lead), row in tab.iterrows():
            i = pos[o]
            j = int(lead) - 1
            if 0 <= j < steps:
                actual[i, j] = row["actual"]
                valid[i, j] = bool(row["valid_label"])
                for m in models:
                    arrays[m][i, j] = row[m]
        preds[horizon] = {"origins": pd.DatetimeIndex(origins), "actual": actual,
                          "valid": valid, "members": arrays}
    return RunWindow(name=name, run_dir=run_dir, protocol=protocol, preds=preds)


def dev_run_inventory(root: str = "results/research/dev_runs") -> dict[str, list[Path]]:
    """Map dev window name (dev_w1..) -> completed run dirs sorted by run id."""
    out: dict[str, list[Path]] = {}
    for d in sorted(Path(root).glob("*/")):
        mpath = d / "manifest.json"
        if not mpath.exists():
            continue
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if m.get("status") != "completed":
            continue
        te = str(m.get("config", {}).get("protocol", {}).get("test_end", ""))
        # window name from config path if present, else map by test_end
        cfg = str(m.get("config_path", "") or m.get("config", {}).get("path", ""))
        name = None
        for i in range(1, 6):
            if f"dev_w{i}" in cfg:
                name = f"dev_w{i}"
                break
        if name is None:
            mapping = {"2023-07-03": "dev_w1", "2023-07-10": "dev_w2",
                       "2023-07-17": "dev_w3", "2023-07-24": "dev_w4",
                       "2023-08-01": "dev_w5"}
            for k, v in mapping.items():
                if te.startswith(k):
                    name = v
        if name:
            out.setdefault(name, []).append(d)
    return out


def load_august() -> RunWindow:
    return load_run("results/runs/20261123T082136Z_669de9", "august")
