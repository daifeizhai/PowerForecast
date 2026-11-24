"""Loading and evaluation helpers for the shared member panel.

Panel layout (built by ``scripts/research/panel_build.py``):

    results/research/panel/<window>/meta.json
    results/research/panel/<window>/<horizon>.npz

Each npz stores one evaluation window x one horizon:

    origins_ns   (O,)    int64  forecast issuance times (UTC ns)
    targets_ns   (O,H)   int64  target timestamps (UTC ns; 0 where invalid)
    valid        (O,H)   bool   usable label mask (finite actual, in window)
    actual       (O,H)   float32 observed power kW
    predictions  (O,H,M) float32 member predictions kW (NaN where member absent)
    members      (M,)    <U32 member names
    window, horizon      0-d string

Official MAPE (mirrors ``src/standardized/metrics.score``): only entries with a
valid label and ``|actual| > threshold_kw`` count, then
``100 * mean(|actual - prediction| / |actual|)``.

History convention for level / regime estimators: at origin t the newest
available power observation is ``t - 15min`` (15-minute reporting latency), and
the newest 672 available points are ``(t - 672*15min) .. (t - 15min)``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PANEL_ROOT = Path("results/research/panel")
HORIZONS = ("15min", "4h", "24h", "3d")
STEP = pd.Timedelta(minutes=15)
CONTEXT_POINTS = 672
DATA_POWER = Path("data/processed/standard_inputs/seren/power.parquet")


def horizon_steps(horizon: str) -> int:
    return {"15min": 1, "4h": 16, "24h": 96, "3d": 288}[horizon]


def load_manifest(root: Path | str = PANEL_ROOT) -> dict:
    path = Path(root) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Panel:
    window: str
    horizon: str
    origins: np.ndarray  # datetime64[ns]
    targets: np.ndarray  # datetime64[ns], NaT where invalid
    valid: np.ndarray  # (O,H) bool
    actual: np.ndarray  # (O,H) float
    predictions: np.ndarray  # (O,H,M) float
    members: list[str]

    @property
    def steps(self) -> int:
        return self.predictions.shape[1]

    def member(self, name: str) -> np.ndarray:
        if name not in self.members:
            raise KeyError(f"member {name!r} not in {self.members}")
        return self.predictions[:, :, self.members.index(name)]

    def mape(self, predicted: np.ndarray, mask: np.ndarray | None = None,
             threshold: float = 1.0) -> float:
        """Official MAPE (%) over all valid labels; NaN if nothing eligible."""
        m = self.valid if mask is None else self.valid & np.asarray(mask, bool)
        keep = m & np.isfinite(self.actual) & (np.abs(self.actual) > threshold)
        if not keep.any():
            return float("nan")
        return float(100.0 * np.mean(np.abs(self.actual[keep] - predicted[keep])
                                     / np.abs(self.actual[keep])))

    def mape_per_origin(self, predicted: np.ndarray, threshold: float = 1.0) -> np.ndarray:
        """Per-origin MAPE (%); NaN where an origin has no eligible lead."""
        keep = self.valid & np.isfinite(self.actual) & (np.abs(self.actual) > threshold)
        rel = np.where(keep, np.abs(self.actual - predicted) / np.abs(self.actual), np.nan)
        out = np.full(len(self.origins), np.nan)
        any_ = keep.any(axis=1)
        out[any_] = 100.0 * np.nanmean(rel[any_], axis=1)
        return out

    def mape_per_lead(self, predicted: np.ndarray, threshold: float = 1.0) -> np.ndarray:
        keep = self.valid & np.isfinite(self.actual) & (np.abs(self.actual) > threshold)
        rel = np.where(keep, np.abs(self.actual - predicted) / np.abs(self.actual), np.nan)
        with np.errstate(invalid="ignore"):
            return 100.0 * np.nanmean(rel, axis=0)

    def mape_per_target_hour(self, predicted: np.ndarray, threshold: float = 1.0) -> dict[int, float]:
        keep = self.valid & np.isfinite(self.actual) & (np.abs(self.actual) > threshold)
        hours = pd.to_datetime(self.targets.ravel()).hour.to_numpy().reshape(self.targets.shape)
        rel = np.where(keep, np.abs(self.actual - predicted) / np.abs(self.actual), np.nan)
        out: dict[int, float] = {}
        for hour in range(24):
            sel = keep & (hours == hour)
            if sel.any():
                out[hour] = float(100.0 * np.nanmean(rel[sel]))
        return out


def load_panel(window: str, horizon: str, root: Path | str = PANEL_ROOT) -> Panel:
    path = Path(root) / window / f"{horizon}.npz"
    with np.load(path, allow_pickle=False) as z:
        return Panel(
            window=str(z["window"]),
            horizon=str(z["horizon"]),
            origins=z["origins_ns"].astype("datetime64[ns]"),
            targets=z["targets_ns"].astype("datetime64[ns]"),
            valid=z["valid"].astype(bool),
            actual=z["actual"].astype(np.float64),
            predictions=z["predictions"].astype(np.float64),
            members=[str(m) for m in z["members"]],
        )


def load_windows(root: Path | str = PANEL_ROOT) -> list[str]:
    manifest = load_manifest(root)
    return [entry["window"] for entry in manifest["windows"]]


def load_panel_set(
    root: Path | str = PANEL_ROOT,
    windows: list[str] | None = None,
    horizons: list[str] | None = None,
) -> dict[tuple[str, str], Panel]:
    """Load many panels: ``panels[(window, horizon)]``."""
    out: dict[tuple[str, str], Panel] = {}
    for window in windows or load_windows(root):
        for horizon in horizons or HORIZONS:
            try:
                out[(window, horizon)] = load_panel(window, horizon, root)
            except FileNotFoundError:
                continue
    return out


def load_power_frame(path: Path | str = DATA_POWER) -> pd.DataFrame:
    """Raw 15-minute series indexed by UTC timestamp (columns keep original names)."""
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp").sort_index()


def history_window(
    frame: pd.DataFrame, origin: pd.Timestamp, points: int = CONTEXT_POINTS,
) -> pd.DataFrame:
    """The ``points`` observations available at ``origin`` (newest is origin-15min)."""
    end = frame.index.get_indexer([pd.Timestamp(origin)], method="ffill")[0]
    start = max(0, end - points)
    return frame.iloc[start:end]


def target_window(frame: pd.DataFrame, origin: pd.Timestamp, steps: int) -> pd.DataFrame:
    """The label rows for the forecast window [origin, origin + steps*15min)."""
    start = frame.index.get_indexer([pd.Timestamp(origin)], method="bfill")[0]
    return frame.iloc[start:start + steps]
