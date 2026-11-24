"""Shared data / feature / evaluation utilities for the member-lab research line.

Contract reminders (see results/research/BRIEF.md):
- At origin ``t`` the newest available observation is ``t - 15min``; the newest
  672 available points are ``[t - 672*15min, t - 15min]`` (all indices below use
  ``h[s] = power[t - (s+1)*15min]``, so ``h[0]`` is the newest usable value).
- Forecast target for lead ``j`` (0-based) is the 15-minute interval starting at
  ``t + j*15min``; its 7-day-ago same-slot value is exactly ``h[671 - j]``.
- Only data with index position ``<= cutoff`` may be used for fitting/selection.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from panel_tools import load_panel, PANEL_ROOT  # noqa: E402

STEP = pd.Timedelta(minutes=15)
CONTEXT = 672
HORIZON_STEPS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}
HORIZONS = ("15min", "4h", "24h", "3d")
DATA_POWER = ROOT / "data" / "processed" / "standard_inputs" / "seren" / "power.parquet"
NODES_DIR = ROOT / "data" / "processed" / "standard_inputs" / "seren_nodes_train_20261102"
OUT_DIR = ROOT / "results" / "research" / "member_lab"

# train_end / validation_end / test_end for the shared dev windows + august
WINDOW_CUTOFFS = {
    "dev_w1": "2023-06-19T00:00:00Z",
    "dev_w2": "2023-06-26T00:00:00Z",
    "dev_w3": "2023-07-03T00:00:00Z",
    "dev_w4": "2023-07-10T00:00:00Z",
    "dev_w5": "2023-07-17T00:00:00Z",
    "august": "2023-07-24T00:00:00Z",
}
WINDOWS = tuple(WINDOW_CUTOFFS)


def _quiet_nan(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(*args, **kwargs)


def load_power_series() -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Contiguous 15-min power grid (kW, NaN = missing) + UTC timestamps."""
    frame = pd.read_parquet(DATA_POWER).sort_values("timestamp").reset_index(drop=True)
    ts = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
    diffs = np.diff(ts.asi8)
    assert np.all(diffs == STEP.value), "power.parquet is not a contiguous 15min grid"
    return frame["total_power_kw"].to_numpy(np.float64), ts


def positions_of(index: pd.DatetimeIndex, times: np.ndarray) -> np.ndarray:
    """Integer grid positions; raises if a timestamp is not on the grid.

    Panel npz stores origins as naive UTC ``datetime64[ns]`` while the power grid
    index is tz-aware UTC; normalise both sides to UTC before lookup.
    """
    stamps = pd.DatetimeIndex(times)
    if index.tz is not None and stamps.tz is None:
        stamps = stamps.tz_localize("UTC")
    elif index.tz is None and stamps.tz is not None:
        stamps = stamps.tz_convert("UTC").tz_localize(None)
    pos = index.get_indexer(stamps)
    if (pos < 0).any():
        raise ValueError(f"{int((pos < 0).sum())} timestamps are not on the 15min grid")
    return pos


def histories(power: np.ndarray, positions: np.ndarray, points: int = CONTEXT) -> np.ndarray:
    """[n, points] newest-first history: ``out[i, s] = power[origin - (s + 1)]``.

    So column 0 is the most recent 15-min point and column ``points - 1`` is the
    oldest one (``points`` = 672 -> exactly 7 days of history).  All feature
    builders below rely on this orientation: same-slot samples at ``d`` days back
    live at ``h[96*d - 1 - lead]``.
    """
    n = len(positions)
    out = np.full((n, points), np.nan)
    for i, p in enumerate(positions):
        start = p - points
        if start >= 0:
            out[i] = power[start:p][::-1]
        elif p > 0:  # leading padding: keep the available tail only
            out[i, points - p:] = power[0:p][::-1]
    return out


def selftest_geometry(power: np.ndarray) -> None:
    """Cheap assertion set guarding the newest-first history orientation."""
    pos = np.array([1000, 2000])
    hist = histories(power, pos)
    assert hist[0, 0] == power[999] or (not np.isfinite(power[999]) and not np.isfinite(hist[0, 0]))
    assert hist.shape[1] == CONTEXT
    blk = level_block(hist)
    # block 0 must be the most recent 24h: within 1e-9 of nanmean(power[p-96:p])
    for i, p in enumerate(pos):
        expect = _quiet_nan(np.nanmean, power[p - 96:p])
        got = blk[i, 0]
        assert (np.isnan(expect) and np.isnan(got)) or abs(expect - got) < 1e-9, (expect, got)
    # same-slot value at lead j, d days back == power[origin + j - 96*d]
    for d, j in ((7, 0), (7, 95), (4, 287), (1, 0)):
        s = 96 * d - 1 - j
        assert hist[1, s] == power[pos[1] - 96 * d + j] or 96 * d - 1 - j >= CONTEXT


# --------------------------------------------------------------------------- #
# causal origin / training-pair construction
# --------------------------------------------------------------------------- #

def train_origins(power: np.ndarray, cutoff_pos: int, horizon: int,
                  min_frac: float = 0.8, points: int = CONTEXT,
                  stride: int = 1) -> np.ndarray:
    """Origins whose *labels* all end before ``cutoff_pos`` (train_end)."""
    last = cutoff_pos - horizon  # target positions p..p+h-1 must be < cutoff_pos
    if last <= points:
        return np.empty(0, dtype=int)
    pos = np.arange(points, last + 1, stride)
    hist = histories(power, pos, points)
    frac = np.isfinite(hist).mean(axis=1)
    return pos[frac >= min_frac]


def sample_leads(n_origins: int, horizon: int, max_pairs: int, seed: int = 0) -> np.ndarray:
    """Per-origin lead lists (always contains lead 0), bounded total pairs."""
    rng = np.random.default_rng(seed)
    k = min(horizon, max(1, max_pairs // max(n_origins, 1)))
    if k >= horizon:
        return np.tile(np.arange(horizon), (n_origins, 1))
    rows = []
    for _ in range(n_origins):
        draws = rng.choice(np.arange(1, horizon), k - 1, replace=False)
        rows.append(np.sort(np.r_[0, draws]))
    return np.stack(rows)


# --------------------------------------------------------------------------- #
# feature builders
# --------------------------------------------------------------------------- #

def level_block(path_hist: np.ndarray) -> np.ndarray:
    """[n,7] mean of each 24h block; block 0 = most recent 24h."""
    n = path_hist.shape[0]
    return _quiet_nan(np.nanmean, path_hist.reshape(n, 7, 96), axis=2)


def _maybe_divide(a, b):
    out = np.asarray(a, float) / np.where(np.abs(b) > 1e-9, b, np.nan)
    return out


def origin_features(hist: np.ndarray, ref_kind: str = "blend") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per-origin causal level/shape summary + the reference level used as scale."""
    n, points = hist.shape
    blk = level_block(hist)                      # [n,7]
    lev96 = blk[:, 0]
    lev192 = _quiet_nan(np.nanmean, blk[:, :2], axis=1)
    lev288 = _quiet_nan(np.nanmean, blk[:, :3], axis=1)
    lev672 = _quiet_nan(np.nanmean, blk, axis=1)
    if ref_kind == "lev672":
        ref = lev672
    elif ref_kind == "lev96":
        ref = lev96
    else:  # blend of recent day and recent week
        ref = 0.5 * (lev96 + lev672)
    ref = np.where(np.isfinite(ref) & (ref > 0), ref, np.nan)
    # fall back for the few origins with a fully missing 24h block
    fallback = _quiet_nan(np.nanmean, hist[:, :96], axis=1)
    ref = np.where(np.isfinite(ref), ref, fallback)

    h0 = hist[:, 0]
    blk_p90 = _quiet_nan(np.nanpercentile, blk, 90, axis=1)
    feats, names = [], []

    def add(name, arr):
        feats.append(np.asarray(arr, np.float64))
        names.append(name)

    add("lev96_ref", _maybe_divide(lev96, ref))
    add("lev192_ref", _maybe_divide(lev192, ref))
    add("lev288_ref", _maybe_divide(lev288, ref))
    add("lev672_ref", _maybe_divide(lev672, ref))
    for d in range(7):
        add(f"blk_d{d}_ref", _maybe_divide(blk[:, d], ref))
    # day-over-day changes (damped by ref scale)
    for d in range(6):
        add(f"blk_chg_{d}", (blk[:, d] - blk[:, d + 1]) / ref)
    # linear trend over the 7 daily blocks (per day, /ref)
    x = np.arange(7) - 3.0
    add("blk_slope", np.nansum(blk * x, axis=1) / np.sum(x * x) / ref)
    add("blk_p90_ref", _maybe_divide(blk_p90, ref))
    add("last_obs_ref", _maybe_divide(h0, ref))
    add("last_obs_lev96", _maybe_divide(h0, lev96))
    add("last_obs_lev672", _maybe_divide(h0, lev672))
    # recent variability
    last96 = hist[:, :96]
    add("std96_lev96", _maybe_divide(_quiet_nan(np.nanstd, last96, axis=1), lev96))
    add("std672_lev672", _maybe_divide(_quiet_nan(np.nanstd, hist, axis=1), lev672))
    add("range96_lev96", _maybe_divide(_quiet_nan(np.nanmax, last96, axis=1)
                                       - _quiet_nan(np.nanmin, last96, axis=1), lev96))
    # day-part means of the most recent 24h relative to its own mean
    part = _quiet_nan(np.nanmean, last96.reshape(n, 4, 24), axis=2)
    for p in range(4):
        add(f"part{p}_lev96", _maybe_divide(part[:, p], lev96))
    # missingness / staleness
    finite = np.isfinite(hist)
    add("hist_finite_frac", finite.mean(axis=1))
    add("last96_finite_frac", finite[:, :96].mean(axis=1))
    age = np.argmax(finite, axis=1)  # first finite index (0 = newest observed)
    add("newest_age_slots", np.where(finite.any(axis=1), age, 999).astype(float))
    return np.column_stack(feats), ref, names


def lead_features(hist: np.ndarray, ref: np.ndarray, leads: np.ndarray,
                  hist_row: np.ndarray, target_slots: np.ndarray,
                  target_dow: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per (origin, lead) features.

    ``leads`` is [P] of 0-based lead indices; ``hist_row`` [P] indexes ``hist``
    rows (origin repeated for each sampled lead). Same-slot values are taken at
    ``h[96*d - 1 - lead]`` for d = 1..7 days back (NaN when outside the 672-pt
    context), which is causal by construction.
    """
    blk = level_block(hist)
    n = hist.shape[0]
    P = len(leads)
    ref_p = ref[hist_row]
    rows = np.arange(P)
    h_rows = hist[hist_row]
    blk_p = blk[hist_row]
    feats, names = [], []

    sc_stack, raw_stack = [], []
    for d in range(1, 8):
        s = 96 * d - 1 - leads
        ok = (s >= 0) & (s < hist.shape[1])
        s_safe = np.clip(s, 0, hist.shape[1] - 1)
        val = np.where(ok, h_rows[rows, s_safe], np.nan)
        # same-slot shape relative to the 24h block it lives in
        blk_idx = np.clip(s_safe // 96, 0, 6)
        day_mean = np.where(ok, blk_p[rows, blk_idx], np.nan)
        sc = _maybe_divide(val, day_mean)
        raw = _maybe_divide(val, ref_p)
        sc_stack.append(sc)
        raw_stack.append(raw)
        feats.append(np.where(ok, sc, np.nan))
        names.append(f"ss{d}_shape")
        feats.append(np.where(ok, raw, np.nan))
        names.append(f"ss{d}_raw")
    S = np.vstack(sc_stack)  # [7, P]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sc_mean = np.nanmean(S, axis=0)
        sc_std = np.nanstd(S, axis=0)
        R = np.vstack(raw_stack)
        raw_mean = np.nanmean(R, axis=0)
    feats += [sc_mean, sc_std, raw_mean]
    names += ["ss_shape_mean", "ss_shape_std", "ss_raw_mean"]
    # daily cycle of the target timestamp (deterministic, known at origin)
    hour = (target_slots % 96) / 4.0
    feats += [leads.astype(float), np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0),
              np.sin(2 * np.pi * target_dow / 7.0), np.cos(2 * np.pi * target_dow / 7.0),
              (target_dow >= 5).astype(float)]
    names += ["lead", "slot_sin", "slot_cos", "dow_sin", "dow_cos", "is_weekend"]
    return np.column_stack(feats), names


def build_pairs(power: np.ndarray, origin_pos: np.ndarray, horizon: int,
                max_pairs: int, seed: int = 0, sample: bool = True) -> dict:
    """Assemble a training/eval pair set from raw series positions."""
    hist = histories(power, origin_pos)
    feats_o, ref, names_o = origin_features(hist)
    if sample:
        leads = sample_leads(len(origin_pos), horizon, max_pairs, seed)
    else:
        leads = np.tile(np.arange(horizon), (len(origin_pos), 1))
    row_ids = np.repeat(np.arange(len(origin_pos)), leads.shape[1])
    flat_leads = leads.ravel()
    target_pos = origin_pos[row_ids] + flat_leads
    y = power[target_pos]
    target_dow = ((origin_pos[row_ids] + flat_leads + 0) % (7 * 96)) // 96  # placeholder, replaced below
    return {"origin_pos": origin_pos, "hist": hist, "feat_o": feats_o, "ref": ref,
            "names_o": names_o, "row_ids": row_ids, "flat_leads": flat_leads,
            "target_pos": target_pos, "y": y}


def target_calendar(index: pd.DatetimeIndex, target_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target timestamp slot-of-day (0..95) and day-of-week (0=Mon) from positions."""
    # vectorised: timestamps may be derived directly from the index when in range
    times = index[target_pos]
    slot = times.hour.to_numpy() * 4 + times.minute.to_numpy() // 15
    dow = times.dayofweek.to_numpy()
    return slot, dow


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #

def cross_features(pairs: dict, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """[P, F] design matrix for a pair set (origin features repeated + lead feats)."""
    row_ids = pairs["row_ids"]
    leads = pairs["flat_leads"]
    slot, dow = target_calendar(index, pairs["target_pos"])
    lf, names_l = lead_features(pairs["hist"], pairs["ref"], leads, row_ids, slot, dow)
    x = np.column_stack([pairs["feat_o"][row_ids], lf]).astype(np.float32)
    return x, pairs["y"], pairs["names_o"] + names_l


def fit_gbm(x: np.ndarray, y: np.ndarray, weight: np.ndarray, names: list[str],
            params: dict | None = None, seed: int = 20261124) -> object:
    import lightgbm as lgb
    p = {"objective": "regression_l1", "metric": "None", "verbosity": -1,
         "num_threads": 4, "learning_rate": 0.04, "num_leaves": 31,
         "min_data_in_leaf": 200, "lambda_l2": 20.0, "feature_fraction": 0.8,
         "bagging_fraction": 0.9, "bagging_freq": 1, "deterministic": True,
         "force_col_wise": True, "seed": seed}
    p.update(params or {})
    rounds = int(p.pop("num_boost_round", 400))
    ds = lgb.Dataset(x, label=y, weight=weight, feature_name=names)
    return lgb.train(p, ds, num_boost_round=rounds)


# --------------------------------------------------------------------------- #
# evaluation helpers
# --------------------------------------------------------------------------- #

def window_panel(window: str, horizon: str):
    return load_panel(window, horizon)


def panel_origins_positions(index: pd.DatetimeIndex, panel) -> np.ndarray:
    return positions_of(index, panel.origins)


def predict_member_on_panel(booster, power, index, panel, ref_kind="blend",
                            target_transform="ratio") -> np.ndarray:
    """Full [O,H] member prediction for a panel, causally from history only."""
    origins = panel_origins_positions(index, panel)
    H = panel.predictions.shape[1]
    hist = histories(power, origins)
    feat_o, ref, names_o = origin_features(hist, ref_kind)
    O = len(origins)
    slot_all = np.zeros((O, H))
    dow_all = np.zeros((O, H))
    tslot, tdow = target_calendar(index, (origins[:, None] + np.arange(H)[None, :]).ravel())
    slot_all = tslot.reshape(O, H)
    dow_all = tdow.reshape(O, H)
    out = np.full((O, H), np.nan)
    chunk = max(1, 200000 // max(H, 1))
    for start in range(0, O, chunk):
        stop = min(O, start + chunk)
        n = stop - start
        rows = np.repeat(np.arange(start, stop), H)
        leads = np.tile(np.arange(H), n)
        lf, _ = lead_features(hist[start:stop], ref[start:stop], leads,
                              rows - start, slot_all[start:stop].ravel(), dow_all[start:stop].ravel())
        x = np.column_stack([feat_o[rows], lf]).astype(np.float32)
        pred = booster.predict(x, num_threads=4).reshape(n, H)
        base = ref[start:stop, None]
        if target_transform == "ratio":
            out[start:stop] = base * (1.0 + pred)
        elif target_transform == "logratio":
            out[start:stop] = base * np.exp(np.clip(pred, -3, 3))
        elif target_transform == "lastobs":
            out[start:stop] = hist[start:stop, 0:1] * (1.0 + pred)
        else:
            raise ValueError(target_transform)
    return np.maximum(out, 0.0)


def mape_arrays(actual, pred, valid, threshold=1.0) -> float:
    keep = np.asarray(valid, bool) & np.isfinite(actual) & np.isfinite(pred) & (np.abs(actual) > threshold)
    if not keep.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(actual[keep] - pred[keep]) / np.abs(actual[keep])))


def _recover_mix(panel) -> float:
    """Recover the HDSF foundation/with-local mix from the panel members (diagnostic)."""
    a = panel.member("hdsf_foundation_only")
    b = panel.member("hdsf_with_local")
    c = panel.member("hdsf")
    mask = panel.valid & np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (np.abs(panel.actual) > 1.0)
    da = (b - a)[mask]
    dc = (c - a)[mask]
    denom = float(np.sum(da * da))
    if denom <= 0:
        return float("nan")
    return float(np.clip(np.sum(dc * da) / denom, 0.0, 1.0))


def blend_table(panel, mine: np.ndarray, with_mix: bool = True) -> dict[str, float]:
    """MAPE of the member stand-alone and inside causal fusion proxies."""
    names = panel.members
    out: dict[str, float] = {}

    def m(x):
        return panel.mape(x)

    out["member"] = m(mine)
    chron = panel.member("chronos2")
    tirex = panel.member("tirex2")
    main = panel.member("main_equal_weights")
    out["main_equal"] = m(main)
    out["equal3"] = m((chron + tirex + mine) / 3.0)
    out["half_main"] = m(0.5 * main + 0.5 * mine)
    out["chronos2"] = m(chron)
    out["tirex2"] = m(tirex)
    if "hdsf" in names:
        hdsf = panel.member("hdsf")
        out["hdsf"] = m(hdsf)
        out["half_hdsf"] = m(0.5 * hdsf + 0.5 * mine)
        hdsf_eq = panel.member("hdsf_equal_weights")
        out["hdsf_equal"] = m(hdsf_eq)
        out["hdsf_equal_4way"] = m((3.0 * hdsf_eq + mine) / 4.0)
        hf = panel.member("hdsf_foundation_only")
        hw = panel.member("hdsf_with_local")
        out["hdsf_foundation"] = m(hf)
        out["hdsf_with_local"] = m(hw)
        if with_mix:
            mix = _recover_mix(panel)
            eq3 = (chron + tirex + mine) / 3.0
            out["hdsf_style_mine"] = m((1.0 - mix) * hf + mix * eq3)
            out["_mix"] = mix
    if "hdsf_local" in names:
        local = panel.member("hdsf_local")
        out["hdsf_local"] = m(local)
        out["equal3_local"] = m((chron + tirex + local) / 3.0)
        out["hdsf_local_replace"] = panel.mape((chron + tirex + mine) / 3.0)  # same as equal3
        out["blend_local_half"] = m(0.5 * local + 0.5 * main)
    return out


def report_blends(preds: dict[tuple[str, str], np.ndarray], path: Path | None = None,
                  label: str = "") -> dict:
    """Evaluate a member (per window/horizon) with blend_table; print + save json."""
    rows: dict[str, dict] = {}
    for window in WINDOWS:
        for horizon in HORIZONS:
            key = (window, horizon)
            if key not in preds:
                continue
            try:
                panel = load_panel(window, horizon)
            except FileNotFoundError:
                continue
            rows[f"{window}/{horizon}"] = blend_table(panel, preds[key])
    agg: dict[str, float] = {}
    keys = [k for k in next(iter(rows.values()))] if rows else []
    for k in keys:
        vals = [r[k] for r in rows.values() if np.isfinite(r.get(k, np.nan))]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    summary = {"label": label, "per_cell": rows, "mean": agg}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return summary


def print_blend_table(summary: dict, keys: list[str] | None = None):
    rows = summary["per_cell"]
    mean = summary["mean"]
    if keys is None:
        keys = list(mean)
    print(f"\n### {summary.get('label','')}")
    print(f"{'cell':16s}" + "".join(f"{k[:11]:>12s}" for k in keys))
    for cell, r in rows.items():
        print(f"{cell:16s}" + "".join(f"{r.get(k, float('nan')):12.3f}" for k in keys))
    print(f"{'MEAN':16s}" + "".join(f"{mean.get(k, float('nan')):12.3f}" for k in keys))
