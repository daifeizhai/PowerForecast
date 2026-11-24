"""GBM v2: richer causal-history member forecaster with optional pooled-node training.

Design
------
* Per (origin, lead) training pair.  Origin summary features are all *scale-free*
  ratios (history / reference level, block means / reference, ...), so the same
  model can be trained on the cluster-total series *and* on the 247 per-node
  series of the pooled training pool (data/processed/standard_inputs/
  seren_nodes_train_20261102), which multiplies the amount of shape information.
* Per-lead features: same-slot samples at ``h[96*d - 1 - lead]`` for d = 1..7
  days back, expressed both as "shape within that day" (value / that day's mean)
  and "raw relative level" (value / reference level).  These are exactly the
  hand-built profile/weekday members, but the tree learns how to blend them.
* Target: ``r = y / ref - 1`` (or ``log(y/ref)``).  Sample weight mimics MAPE
  (``ref/|y|``, clipped) so the fitted loss is close to the official metric.
* The reference level ``ref`` is the one from ``common.origin_features``:
  0.5 * (last-24h mean + last-7-day mean), which is the strongest simple
  history-only level estimator from the Lead's probe (24h: 3.87%).
* No test labels ever touch fitting / variant selection: training labels are
  strictly < cutoff (protocol.train_end of each window; august = 2023-07-24).

Usage
-----
    python run_v2.py --variants base pooled --horizons 4h,24h,3d \
        --windows august,dev_w1,dev_w2
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PRED_DIR = C.OUT_DIR / "preds"
RESULT_DIR = C.OUT_DIR

VARIANTS: dict[str, dict] = {
    # cluster-only, base feature set, delta(target) target, deep-ish trees
    "base": dict(use_nodes=False, transform="delta", weights="mape",
                 recent_tau=None, max_pairs=320_000, rounds=320),
    # cluster-only, enrich v2 features
    "enrich": dict(use_nodes=False, transform="delta", weights="mape",
                   recent_tau=None, max_pairs=320_000, rounds=320),
    # pooled node training + enrich features
    "pooled": dict(use_nodes=True, transform="delta", weights="mape",
                   recent_tau=None, max_pairs=320_000, rounds=320),
    # pooled + recency weighting (exp(-age_days/45))
    "pooled_rec": dict(use_nodes=True, transform="delta", weights="mape",
                       recent_tau=45.0, max_pairs=320_000, rounds=320),
    # pooled + log-ratio target
    "pooled_log": dict(use_nodes=True, transform="logratio", weights="mape",
                       recent_tau=None, max_pairs=320_000, rounds=320),
    # HYBRID: profile x level anchor + shallow GBM residual correction
    "hyb": dict(use_nodes=False, transform="resid", weights="mape",
                recent_tau=None, max_pairs=280_000, rounds=240,
                params={"num_leaves": 15, "min_data_in_leaf": 150,
                        "learning_rate": 0.05}),
    # HYBRID with pooled node pre-training
    "hyb_pooled": dict(use_nodes=True, transform="resid", weights="mape",
                       recent_tau=None, max_pairs=280_000, rounds=240,
                       params={"num_leaves": 15, "min_data_in_leaf": 150,
                               "learning_rate": 0.05}),
    # HYBRID with deep trees (capacity reference)
    "hyb_deep": dict(use_nodes=False, transform="resid", weights="mape",
                     recent_tau=None, max_pairs=280_000, rounds=320),
    # HYBRID but level-neutral: per-origin window mean forced onto ref (shape only)
    "hyb_neutral": dict(use_nodes=False, transform="resid", weights="mape",
                        recent_tau=None, max_pairs=280_000, rounds=240,
                        level_neutral=True,
                        params={"num_leaves": 15, "min_data_in_leaf": 150,
                                "learning_rate": 0.05}),
    # reduced-budget twin of hyb_neutral (CPU-contention fallback for 3d):
    # 100k pairs, 140 rounds. Used only if the full-budget run cannot finish;
    # reported explicitly as a different training budget.
    "hyb_lite": dict(use_nodes=False, transform="resid", weights="mape",
                     recent_tau=None, max_pairs=100_000, rounds=140,
                     level_neutral=True,
                     params={"num_leaves": 15, "min_data_in_leaf": 150,
                             "learning_rate": 0.05}),
    # short-horizon member: persistence anchor (last observation) + GBM delta
    "anchor": dict(use_nodes=False, transform="lastobs", weights="mape",
                   recent_tau=None, max_pairs=280_000, rounds=240,
                   params={"num_leaves": 15, "min_data_in_leaf": 150,
                           "learning_rate": 0.05}),
    # short-horizon, level-neutral variant of the anchor member (h>=2 only)
    "anchor_neutral": dict(use_nodes=False, transform="lastobs", weights="mape",
                           recent_tau=None, max_pairs=280_000, rounds=240,
                           level_neutral=True,
                           params={"num_leaves": 15, "min_data_in_leaf": 150,
                                   "learning_rate": 0.05}),
}


# --------------------------------------------------------------------------- #
# data pools
# --------------------------------------------------------------------------- #

def load_node_pool(cutoff_pos: int, n_nodes: int | None = None,
                   grid_len: int | None = None) -> list[np.ndarray]:
    """Node series on the same 15-min grid, padded to ``grid_len`` with NaN."""
    files = sorted(glob.glob(str(C.NODES_DIR / "series_*.parquet")))
    if n_nodes is not None:
        files = files[:n_nodes]
    out = []
    for path in files:
        frame = pd.read_parquet(path)
        vals = frame["total_power_kw"].to_numpy(np.float64)
        vals = vals[:cutoff_pos]
        if grid_len is not None:
            vals = np.pad(vals, (0, max(0, grid_len - len(vals))),
                          constant_values=np.nan)
        out.append(vals)
    return out


def _series_origins(series: np.ndarray, cutoff_pos: int, horizon: int,
                    points: int, min_frac: float) -> np.ndarray:
    last = min(cutoff_pos, len(series)) - horizon
    if last <= points:
        return np.empty(0, dtype=int)
    pos = np.arange(points, last + 1)
    hist = C.histories(series, pos, points)
    frac = np.isfinite(hist).mean(axis=1)
    return pos[frac >= min_frac]


def build_pairs_for_series(series: np.ndarray, index: pd.DatetimeIndex,
                           cutoff_pos: int, horizon: int, max_pairs: int,
                           seed: int, sample: bool = True,
                           n_origin_cap: int | None = None,
                           points: int = C.CONTEXT,
                           min_frac: float = 0.85) -> dict:
    """Assemble a pair set for one series (cluster total or one node)."""
    origins = _series_origins(series, cutoff_pos, horizon, points, min_frac)
    if n_origin_cap is not None and len(origins) > n_origin_cap:
        step = int(np.ceil(len(origins) / n_origin_cap))
        origins = origins[::step]
    if len(origins) == 0:
        return {"empty": True}
    hist = C.histories(series, origins, points)
    feat_o, ref, names_o = C.origin_features(hist)
    if sample:
        leads = C.sample_leads(len(origins), horizon, max_pairs, seed)
    else:
        leads = np.tile(np.arange(horizon), (len(origins), 1))
    row_ids = np.repeat(np.arange(len(origins)), leads.shape[1])
    flat_leads = leads.ravel()
    target_pos = origins[row_ids] + flat_leads
    ok = target_pos < len(series)
    target_pos = np.clip(target_pos, 0, len(series) - 1)
    y = np.where(ok, series[target_pos], np.nan)
    return {"origin_pos": origins, "hist": hist, "feat_o": feat_o, "ref": ref,
            "names_o": names_o, "row_ids": row_ids, "flat_leads": flat_leads,
            "target_pos": target_pos, "y": y}


# --------------------------------------------------------------------------- #
# v2 feature enrichment
# --------------------------------------------------------------------------- #

def _extra_origin_features(hist: np.ndarray) -> tuple[list[np.ndarray], list[str]]:
    """Scale-free per-origin extras (constant across leads)."""
    n, points = hist.shape
    blk = C.level_block(hist)
    ref = 0.5 * (blk[:, 0] + C._quiet_nan(np.nanmean, blk, axis=1))
    ref = np.where(np.isfinite(ref) & (np.abs(ref) > 1e-9), ref, np.nan)
    last96 = hist[:, :96]
    step = np.abs(np.diff(last96, axis=1))
    vol = C._quiet_nan(np.nanmean, step, axis=1)
    day_chg = np.abs(np.diff(blk, axis=1))
    day_vol = C._quiet_nan(np.nanmean, day_chg, axis=1)
    # longest NaN run in the last 24h and in the whole context
    finite = np.isfinite(hist)
    runs = []
    for row in finite[:, :96]:
        best = cur = 0
        for f in row:
            cur = cur + 1 if not f else 0
            best = max(best, cur)
        runs.append(best / 96.0)
    runs = np.asarray(runs, float)
    flat = finite.mean(axis=1)
    out = [vol / ref, day_vol / ref, runs, np.abs(blk[:, 0] - blk[:, 6]) / ref,
           C._quiet_nan(np.nanmax, blk, axis=1) / C._quiet_nan(np.nanmin, blk, axis=1)]
    names = ["vol_1step_ref", "day_abs_chg_ref", "longest_nan_run96",
             "lev96_minus_lev672_ref", "blk_max_min_ratio"]
    return out, names


def _extra_lead_features(hist: np.ndarray, ref: np.ndarray, leads: np.ndarray,
                         hist_row: np.ndarray, target_slots: np.ndarray,
                         target_dow: np.ndarray) -> tuple[list[np.ndarray], list[str]]:
    """Extra per-pair features: calendar integers + same-slot shape dispersion."""
    blk = C.level_block(hist)
    P = len(leads)
    h_rows = hist[hist_row]
    blk_p = blk[hist_row]
    ref_p = ref[hist_row]
    sc_stack = []
    for d in range(1, 8):
        s = 96 * d - 1 - leads
        ok = (s >= 0) & (s < hist.shape[1])
        s_safe = np.clip(s, 0, hist.shape[1] - 1)
        val = np.where(ok, h_rows[np.arange(P), s_safe], np.nan)
        blk_idx = np.clip(s_safe // 96, 0, 6)
        sc = C._maybe_divide(val, np.where(ok, blk_p[np.arange(P), blk_idx], np.nan))
        sc_stack.append(sc)
    S = np.vstack(sc_stack)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            smin = np.nanmin(S, axis=0)
            smax = np.nanmax(S, axis=0)
            srange = smax - smin
            first, second = S[0], S[1]
    hour = (target_slots % 96) / 4.0
    slot = target_slots % 96
    extras = [slot.astype(float), hour, target_dow.astype(float),
              (leads // 96).astype(float),
              smin, smax, srange,
              C._maybe_divide(first, second),   # yesterday vs 2-days-ago shape
              C._maybe_divide(S[6], smax)]      # last week shape / weekly max shape
    names = ["slot_num", "hour_num", "dow_num", "lead_day",
             "ss_shape_min", "ss_shape_max", "ss_shape_range",
             "ss1_over_ss2_shape", "ss7_over_max_shape"]
    return extras, names


def profile_baseline(hist: np.ndarray, ref: np.ndarray, leads: np.ndarray,
                     hist_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hand-built profile anchor: ``ref * mean_d(shape at target slot on day d)``.

    ``shape`` is the same-slot value divided by the mean of its own 24h block, so
    the baseline is level-anchored (ref) and shape-anchored (recent profile).
    Returns baseline [P] and the number of contributing days [P] (for diagnostics).
    """
    h_rows = hist[hist_row]
    ref_p = ref[hist_row]
    blk = C.level_block(hist)[hist_row]
    P = len(leads)
    rows = np.arange(P)
    shapes, counts = [], np.zeros(P)
    for d in range(1, 8):
        s = 96 * d - 1 - leads
        ok = (s >= 0) & (s < hist.shape[1])
        s_safe = np.clip(s, 0, hist.shape[1] - 1)
        val = np.where(ok, h_rows[rows, s_safe], np.nan)
        day_mean = np.where(ok, blk[rows, d - 1], np.nan)
        shape = C._maybe_divide(val, day_mean)
        shapes.append(shape)
        counts += np.where(np.isfinite(shape), 1.0, 0.0)
    S = np.vstack(shapes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        shape_mean = np.nanmean(S, axis=0)
    baseline = ref_p * np.where(np.isfinite(shape_mean), shape_mean, 1.0)
    return baseline, counts


def cross_features_v2(pairs: dict, index: pd.DatetimeIndex,
                      enrich: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    row_ids = pairs["row_ids"]
    leads = pairs["flat_leads"]
    slot, dow = C.target_calendar(index, pairs["target_pos"])
    hist = pairs["hist"]
    lf, names_l = C.lead_features(hist, pairs["ref"], leads, row_ids, slot, dow)
    xs = [pairs["feat_o"][row_ids], lf]
    names = list(pairs["names_o"]) + names_l
    if enrich:
        of, names_of = _extra_origin_features(hist)
        xs.append(np.column_stack(of)[row_ids])
        el, names_el = _extra_lead_features(hist, pairs["ref"], leads, row_ids, slot, dow)
        xs.append(np.column_stack(el))
        names = names + names_of + names_el
    return np.column_stack(xs).astype(np.float32), pairs["y"], names


# --------------------------------------------------------------------------- #
# training-set assembly
# --------------------------------------------------------------------------- #

def assemble_training(power: np.ndarray, index: pd.DatetimeIndex, cutoff_pos: int,
                      horizon: int, variant: dict, seed: int = 20261124,
                      n_nodes: int | None = None, node_origin_cap: int = 320,
                      verbose: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    grids: list[dict] = []
    cluster = build_pairs_for_series(power, index, cutoff_pos, horizon,
                                     variant["max_pairs"], seed)
    if cluster.get("empty"):
        raise RuntimeError("no cluster training origins")
    grids.append(cluster)
    if variant["use_nodes"]:
        t0 = time.time()
        nodes = load_node_pool(cutoff_pos, n_nodes=n_nodes, grid_len=len(power))
        for i, series in enumerate(nodes):
            p = build_pairs_for_series(series, index, cutoff_pos, horizon,
                                       max_pairs=10**9, seed=seed + i,
                                       sample=True, n_origin_cap=node_origin_cap,
                                       min_frac=0.9)
            if not p.get("empty"):
                grids.append(p)
        if verbose:
            print(f"  node pool: {len(nodes)} series, {time.time()-t0:.1f}s", flush=True)
    xs, ys, ws, names = [], [], [], None
    resid = variant.get("transform") == "resid"
    logt = variant.get("transform") == "logratio"
    for pairs in grids:
        x, y, nm = cross_features_v2(pairs, index, enrich=variant.get("enrich", True))
        ref = pairs["ref"][pairs["row_ids"]]
        leads = pairs["flat_leads"]
        if resid:
            base, _ = profile_baseline(pairs["hist"], pairs["ref"], leads, pairs["row_ids"])
        elif variant.get("transform") == "lastobs":
            base = pairs["hist"][pairs["row_ids"], 0]
        else:
            base = ref
        keep = (np.isfinite(y) & np.isfinite(base) & (np.abs(base) > 1e-6))
        x, y, ref, base = x[keep], y[keep], ref[keep], base[keep]
        # MAPE-like weight: relative-level error emphasis, bounded for stability
        w = np.clip(base / np.maximum(np.abs(y), 1e-6), 0.25, 4.0)
        if variant.get("weights") == "none":
            w = np.ones_like(w)
        if variant.get("recent_tau"):
            ages = (cutoff_pos - pairs["origin_pos"][pairs["row_ids"][np.where(keep)[0]]]) / 96.0
            w = w * np.exp(-np.maximum(ages, 0.0) / float(variant["recent_tau"]))
        xs.append(x)
        if logt:
            ys.append(np.log(np.maximum(y / base, 1e-3)))
        else:
            ys.append(y / base - 1.0)
        ws.append(w)
        names = nm
    x = np.vstack(xs)
    y = np.concatenate(ys)
    w = np.concatenate(ws)
    # drop non-finite targets, clip extreme ratios
    keep = np.isfinite(y)
    x, y, w = x[keep], y[keep], w[keep]
    lo, hi = np.percentile(y, [0.1, 99.9])
    keep = (y >= lo) & (y <= hi)
    x, y, w = x[keep], y[keep], w[keep]
    w = w / np.mean(w)
    if verbose:
        print(f"  training pairs: {len(y)}  (horizon {horizon}, {variant['transform']}, "
              f"target mean {float(np.average(y, weights=w)):.4f})", flush=True)
    return x, y, w, names


def fit_v2(x, y, w, names, variant: dict, seed: int = 20261124):
    params = {"num_leaves": 31, "min_data_in_leaf": 200, "learning_rate": 0.04,
              "feature_fraction": 0.75, "bagging_fraction": 0.9, "bagging_freq": 1,
              "num_boost_round": int(variant.get("rounds") or 320)}
    if variant.get("transform") in ("logratio",):
        params["learning_rate"] = 0.05
    params.update(variant.get("params") or {})
    return C.fit_gbm(x, y, w, names, params, seed=seed)


# --------------------------------------------------------------------------- #
# prediction
# --------------------------------------------------------------------------- #

def predict_on_panel(booster, power, index, panel, variant: dict) -> np.ndarray:
    origins = C.panel_origins_positions(index, panel)
    H = panel.predictions.shape[1]
    hist = C.histories(power, origins)
    feat_o, ref, names_o = C.origin_features(hist)
    O = len(origins)
    tslot, tdow = C.target_calendar(index, (origins[:, None] + np.arange(H)[None, :]).ravel())
    slot_all = tslot.reshape(O, H)
    dow_all = tdow.reshape(O, H)
    of, names_of = _extra_origin_features(hist) if variant.get("enrich", True) else ([], [])
    of_mat = np.column_stack(of) if of else None
    out = np.full((O, H), np.nan)
    chunk = max(1, 120_000 // max(H, 1))
    for start in range(0, O, chunk):
        stop = min(O, start + chunk)
        rows = np.repeat(np.arange(start, stop), H)
        leads = np.tile(np.arange(H), stop - start)
        lf, _ = C.lead_features(hist[start:stop], ref[start:stop], leads,
                                rows - start, slot_all[start:stop].ravel(),
                                dow_all[start:stop].ravel())
        parts = [feat_o[rows], lf]
        if of_mat is not None:
            parts.append(of_mat[rows])
            el, _ = _extra_lead_features(hist[start:stop], ref[start:stop], leads,
                                        rows - start, slot_all[start:stop].ravel(),
                                        dow_all[start:stop].ravel())
            parts.append(np.column_stack(el))
        x = np.column_stack(parts).astype(np.float32)
        pred = booster.predict(x, num_threads=4).reshape(stop - start, H)
        if variant["transform"] == "resid":
            base_p, _ = profile_baseline(hist[start:stop], ref[start:stop], leads,
                                         rows - start)
            base = base_p.reshape(stop - start, H)
        elif variant["transform"] == "lastobs":
            base = np.repeat(hist[start:stop, 0:1], H, axis=1)
        else:
            base = ref[start:stop, None]
        if variant["transform"] == "logratio":
            out[start:stop] = base * np.exp(np.clip(pred, -2.0, 2.0))
        else:
            out[start:stop] = base * (1.0 + np.clip(pred, -0.95, 4.0))
    if variant.get("level_neutral"):
        # force each origin's window mean onto the level anchor (learn shape only)
        win_mean = np.nanmean(out, axis=1, keepdims=True)
        out = out * (ref[:, None] / np.maximum(win_mean, 1e-9))
    return np.maximum(out, 0.0)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base,pooled")
    ap.add_argument("--horizons", default="15min,4h,24h,3d")
    ap.add_argument("--windows", default="august,dev_w1,dev_w2")
    ap.add_argument("--n-nodes", type=int, default=None)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--per-window", action="store_true",
                    help="train a separate model per window using that window's "
                         "protocol.train_end cutoff (causal, required for dev eval)")
    args = ap.parse_args()
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    power, index = C.load_power_series()
    windows = [w for w in args.windows.split(",") if (C.PANEL_ROOT / w).exists()]
    variants = [v for v in args.variants.split(",") if v in VARIANTS]
    horizons = [h for h in args.horizons.split(",") if h in C.HORIZON_STEPS]
    results: dict[str, dict] = {}

    for vname in variants:
        variant = dict(VARIANTS[vname])
        variant["enrich"] = vname != "base"
        for horizon in horizons:
            hsteps = C.HORIZON_STEPS[horizon]
            for window in (windows if args.per_window else windows):
                try:
                    panel = C.load_panel(window, horizon)
                except FileNotFoundError:
                    continue
                cutoff = (C.WINDOW_CUTOFFS[window] if args.per_window
                          else C.WINDOW_CUTOFFS["august"])
                cutoff_pos = int(C.positions_of(
                    index, np.array([np.datetime64(cutoff.rstrip("Z"))]))[0])
                print(f"[{vname}/{horizon}/{window}] train cutoff {cutoff} "
                      f"pos={cutoff_pos}", flush=True)
                t0 = time.time()
                x, y, w, names = assemble_training(power, index, cutoff_pos, hsteps,
                                                   variant, n_nodes=args.n_nodes)
                booster = fit_v2(x, y, w, names, variant)
                print(f"  fit {time.time()-t0:.1f}s, {booster.num_trees()} trees, "
                      f"{len(names)} features", flush=True)
                pred = predict_on_panel(booster, power, index, panel, variant)
                np.savez_compressed(
                    PRED_DIR / f"{args.tag}_{vname}_{window}_{horizon}.npz",
                    pred=pred.astype(np.float32))
                s = C.blend_table(panel, pred)
                results[f"{vname}/{window}/{horizon}"] = s
                print(f"  {window}/{horizon}: member={s['member']:.3f} "
                      f"equal3={s['equal3']:.3f} half_main={s['half_main']:.3f} "
                      f"hdsf_equal_4way={s['hdsf_equal_4way']:.3f} "
                      f"hdsf_style={s['hdsf_style_mine']:.3f} "
                      f"| main={s['main_equal']:.3f} hdsf={s['hdsf']:.3f} "
                      f"hdsf_equal={s['hdsf_equal']:.3f} "
                      f"hdsf_local={s.get('hdsf_local', float('nan')):.3f}", flush=True)

    (RESULT_DIR / f"{args.tag}_metrics.json").write_text(
        json.dumps(results, indent=1, default=float), encoding="utf-8")
    print(f"\nsaved {RESULT_DIR / (args.tag + '_metrics.json')}")

    # compact summary: mean over windows for each variant/horizon
    keys = ["member", "equal3", "half_main", "hdsf_equal_4way", "hdsf_style_mine",
            "main_equal", "hdsf", "hdsf_equal", "hdsf_local"]
    print(f"\n{'variant/horizon':22s}{'n':>4s}" + "".join(f"{k:>16s}" for k in keys))
    for vname in variants:
        for horizon in horizons:
            cells = [k for k in results if k.startswith(f"{vname}/") and k.endswith(f"/{horizon}")]
            if not cells:
                continue
            means = {k: float(np.mean([results[c].get(k, np.nan) for c in cells])) for k in keys}
            print(f"{vname + '/' + horizon:22s}{len(cells):4d}"
                  + "".join(f"{means[k]:16.3f}" for k in keys))


if __name__ == "__main__":
    main()
