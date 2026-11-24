"""Round-3: causal utilization signals for level estimation (level-lab).

Baseline = production v3 pipeline on equal3 base:
  equal3 -> causal level (24h: window blend w=0.40 gamma=0.25;
                              3d: day_lw_regime gate=0.15 clip[0.82,1.22] gamma=0.30)
         -> fixed-alpha aux (24h alpha=0.15, 3d alpha=0.20; all-present aux fields, per-cell nanmean)

Candidates: a multiplicative "load ratio" applied to the level target(s):
  1) raw utilization history: mean(last 96 available slots)/mean(last 672 available slots),
     available = timestamp <= origin - 30min (strict causality);
  2) aux-layer utilization forecast: mean(aux_* predicted utilization over target window/lead-piece)
     / mean(last 96 observed utilization as-of origin-30min).

Dev-only selection (dev_w1..w5); august diagnostics only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(HERE))
import panel_tools as pt  # noqa: E402
import levelcorr as LC  # noqa: E402

OUT = ROOT / "results" / "research" / "level_lab" / "util"
OUT.mkdir(parents=True, exist_ok=True)

STEP_NS = 15 * 60 * 1_000_000_000
DAY_NS = 96 * STEP_NS
DEV = ("dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5")
WINDOWS = DEV + ("august",)
HORIZONS = ("24h", "3d")
ALPHA = {"24h": 0.15, "3d": 0.20}
RULES = {
    "24h": {"kind": "window", "gamma": 0.25, "params": {"est": "blend", "w": 0.40}},
    "3d": {"kind": "day", "gamma": 0.30,
           "params": {"method": "day_lw_regime", "gate": 0.15,
                      "clip": (0.82, 1.22), "damp": 1.0}},
}
UTIL_FIELDS = {"gpu": "gpu_utilization", "cpu": "cpu_utilization",
               "mem": "memory_utilization"}
AUX_FIELDS = {"gpu": "aux_gpu_utilization", "cpu": "aux_cpu_utilization",
              "mem": "aux_memory_utilization"}


# ---------------------------------------------------------------- primitives
def equal3(panel):
    return np.nanmean(np.stack([panel.member(n) for n in
                                ("chronos2", "tirex2", "hdsf_local")], axis=0), axis=0)


def aux_mean(panel):
    cols = [panel.member(n) for n in AUX_FIELDS.values() if n in panel.members]
    return np.nanmean(np.stack(cols, axis=0), axis=0) if cols else None


def blend(main, aux, alpha):
    if aux is None or alpha <= 0:
        return main
    return np.clip(main * (1.0 - alpha) + alpha * aux, 0.0, None)


def _day_ids_from_origins(origin_i8, steps):
    """(O,H) UTC day id matrix from tz-naive int64 ns origins."""
    lead_ns = np.arange(1, steps + 1, dtype=np.int64) * STEP_NS
    fut = origin_i8[:, None] + lead_ns[None, :]
    return fut // DAY_NS


def _asof_cut(idx_i8, origin_i8, delay_slots=2):
    """count of timestamps <= origin - delay_slots*STEP (strict causality)."""
    return np.searchsorted(idx_i8, origin_i8 - delay_slots * STEP_NS, side="right")


def level_targets(hist, origin_np, steps, horizon, ratio=None):
    """Level target(s) for one origin; returns (kind, payload, ref_scale_flag)."""
    rule = RULES[horizon]
    if rule["kind"] == "window":
        L = LC.estimate_level(hist, steps, rule["params"])
        if ratio is not None:
            L = L * float(ratio)
        return "window", L
    levels, piece_ids = LC.estimate_day_levels(hist, origin_np, steps, rule["params"])
    if ratio is not None:
        levels = levels * np.asarray(ratio, np.float64)
    return "day", (levels, piece_ids)


def correct(panel, frame, horizon, ratio=None, per_lead_ratio=False):
    """Apply v3 level correction (with optional multiplicative ratio) to equal3."""
    pred = equal3(panel)
    O = pred.shape[0]
    steps = panel.steps
    origins_tz = pd.DatetimeIndex(panel.origins).tz_localize("UTC")
    idx = frame.index
    idx_i8 = idx.values.astype("int64")
    origin_i8 = origins_tz.values.astype("int64")
    power = frame["total_power_kw"].to_numpy(np.float64)
    # raw slot position of origin itself (target start); history ends at pos-1 (origin-15min)
    pos = idx.get_indexer(origins_tz, method="ffill")
    out = pred.copy()
    if horizon == "24h":
        gamma = RULES["24h"]["gamma"]
        for i, p in enumerate(pos):
            hist = power[max(0, p - 672):p]
            r = None if ratio is None else float(ratio[i])
            kind, L = level_targets(hist, origins_tz[i].to_datetime64(), steps, horizon, r)
            ref = np.nanmean(pred[i])
            if not np.isfinite(ref) or ref <= 0 or not np.isfinite(L):
                continue
            out[i] = pred[i] * (1.0 + gamma * (L / ref - 1.0))
    else:
        gamma = RULES["3d"]["gamma"]
        day_ids = _day_ids_from_origins(origin_i8, steps)
        for i, p in enumerate(pos):
            hist = power[max(0, p - 672):p]
            if ratio is not None:
                if per_lead_ratio:
                    rat = np.asarray(ratio[i], np.float64)  # (H,) piece-level ratios
                else:
                    rat = float(ratio[i])
            else:
                rat = None
            kind, (levels, piece_ids) = level_targets(
                hist, origins_tz[i].to_datetime64(), steps, horizon, rat)
            # broadcast a scalar piece ratio to all pieces if given as (n_pieces,)
            row = out[i]
            for pid in np.unique(piece_ids):
                m = piece_ids == pid
                tgt = levels[m]
                tgt = tgt[np.isfinite(tgt)]
                if tgt.size == 0:
                    continue
                ref = np.nanmean(row[m])
                if not np.isfinite(ref) or ref <= 0:
                    continue
                t = float(np.mean(tgt))
                row[m] = row[m] * (1.0 + gamma * (t / ref - 1.0))
            out[i] = row
    return np.clip(out, 0.0, None)


# ---------------------------------------------------------------- utilization ratios
def raw_ratios(frame, origins_tz, fields):
    """recent96 / past672 ratio, available = ts <= origin-30min; per field then nanmean."""
    idx_i8 = frame.index.values.astype("int64")
    origin_i8 = origins_tz.values.astype("int64")
    cuts = _asof_cut(idx_i8, origin_i8, delay_slots=2)
    O = len(origins_tz)
    ratios = np.full((len(fields), O), np.nan)
    for j, f in enumerate(fields):
        vals = frame[UTIL_FIELDS[f]].to_numpy(np.float64)
        for i, c in enumerate(cuts):
            if c < 16:
                continue
            avail = vals[:c]
            avail = avail[np.isfinite(avail)]
            if avail.size < 16:
                continue
            recent = float(np.mean(avail[-96:]))
            past = float(np.mean(avail[-672:]))
            if past > 0 and np.isfinite(recent) and np.isfinite(past):
                ratios[j, i] = recent / past
    return np.nanmean(ratios, axis=0)


def recent_obs(frame, origins_tz, fields):
    """mean(last 96 available utilization slots) per field, as-of origin-30min."""
    idx_i8 = frame.index.values.astype("int64")
    origin_i8 = origins_tz.values.astype("int64")
    cuts = _asof_cut(idx_i8, origin_i8, delay_slots=2)
    O = len(origins_tz)
    obs = np.full((len(fields), O), np.nan)
    for j, f in enumerate(fields):
        vals = frame[UTIL_FIELDS[f]].to_numpy(np.float64)
        for i, c in enumerate(cuts):
            if c < 16:
                continue
            avail = vals[:c]
            avail = avail[np.isfinite(avail)]
            if avail.size >= 16:
                obs[j, i] = float(np.mean(avail[-96:]))
    return obs


def aux_ratios(panel, frame, origins_tz, fields, per_piece=False):
    """future predicted utilization mean / recent observed utilization, per origin (or per piece)."""
    obs = recent_obs(frame, origins_tz, fields)  # (F,O)
    cols = []
    for f in fields:
        name = AUX_FIELDS[f]
        if name not in panel.members:
            continue
        pred = panel.member(name)  # (O,H)
        if per_piece:
            origin_i8 = origins_tz.values.astype("int64")
            day_ids = _day_ids_from_origins(origin_i8, panel.steps)
            piece = np.full(pred.shape, np.nan)
            for i in range(pred.shape[0]):
                for pid in np.unique(day_ids[i]):
                    m = day_ids[i] == pid
                    pv = pred[i, m]
                    pv = pv[np.isfinite(pv)]
                    if pv.size:
                        piece[i, m] = float(np.mean(pv))
            cols.append(piece / obs[list(fields).index(f)][:, None])
        else:
            mu = np.nanmean(pred, axis=1)
            cols.append(mu / obs[list(fields).index(f)])
    if not cols:
        return None
    return np.nanmean(np.stack(cols, axis=0), axis=0)


# ---------------------------------------------------------------- evaluation
def main() -> None:
    frame = pt.load_power_frame()
    util_cols = [c for c in UTIL_FIELDS.values() if c in frame.columns]
    fields_all = [k for k, v in UTIL_FIELDS.items() if v in frame.columns]
    print("utilization cols:", util_cols)

    variants = {}
    # raw history ratios
    variants["raw_gpu"] = ("raw", ["gpu"], 1.0, (0.85, 1.20), False)
    variants["raw_gpu_k05"] = ("raw", ["gpu"], 0.5, (0.85, 1.20), False)
    variants["raw_all"] = ("raw", fields_all, 1.0, (0.85, 1.20), False)
    variants["raw_all_k05"] = ("raw", fields_all, 0.5, (0.85, 1.20), False)
    variants["raw_gpu_clip10"] = ("raw", ["gpu"], 1.0, (0.90, 1.10), False)
    # aux forecast ratios
    variants["aux_gpu"] = ("aux", ["gpu"], 1.0, (0.85, 1.20), False)
    variants["aux_gpu_k05"] = ("aux", ["gpu"], 0.5, (0.85, 1.20), False)
    variants["aux_all"] = ("aux", fields_all, 1.0, (0.85, 1.20), False)
    variants["aux_all_k05"] = ("aux", fields_all, 0.5, (0.85, 1.20), False)
    variants["aux_gpu_3dpiece"] = ("aux", ["gpu"], 1.0, (0.85, 1.20), True)
    variants["aux_all_3dpiece"] = ("aux", fields_all, 1.0, (0.85, 1.20), True)
    variants["aux_gpu_k05_3dpiece"] = ("aux", ["gpu"], 0.5, (0.85, 1.20), True)

    report = {"config": {"main_fusion": "equal3", "alpha": ALPHA,
                         "level_rules": {h: {"gamma": RULES[h]["gamma"],
                                             "params": str(RULES[h]["params"])}
                                         for h in HORIZONS},
                         "raw_util_delay": "origin-30min"},
              "windows": {}, "dev_summary": {}, "variants": {k: list(v[:4]) + [v[4]]
                                                             for k, v in variants.items()}}

    ratio_cache = {}
    for window in WINDOWS:
        report["windows"][window] = {}
        for horizon in HORIZONS:
            panel = pt.load_panel(window, horizon)
            origins_tz = pd.DatetimeIndex(panel.origins).tz_localize("UTC")
            eq = equal3(panel)
            aux = aux_mean(panel)
            m_eq = float(panel.mape(eq))
            base_level = correct(panel, frame, horizon)
            base = blend(base_level, aux, ALPHA[horizon])
            m_base = float(panel.mape(base))
            row = {"equal3": round(m_eq, 4), "v3_base": round(m_base, 4)}
            # per-horizon ratio arrays
            for name, (mode, fields, kappa, clip, per_piece) in variants.items():
                if per_piece and horizon != "3d":
                    continue
                key = (window, horizon, mode, tuple(fields), per_piece)
                if key not in ratio_cache:
                    if mode == "raw":
                        arr = raw_ratios(frame, origins_tz, fields)
                    else:
                        arr = aux_ratios(panel, frame, origins_tz, fields, per_piece=per_piece)
                    ratio_cache[key] = arr
                arr = ratio_cache[key]
                if arr is None:
                    continue
                arr = np.where(np.isfinite(arr), arr, 1.0)
                eff = np.clip(arr, clip[0], clip[1]) ** kappa
                lvl = correct(panel, frame, horizon, ratio=eff, per_lead_ratio=per_piece)
                cand = blend(lvl, aux, ALPHA[horizon])
                row[name] = round(float(panel.mape(cand)), 4)
            report["windows"][window][horizon] = row

    # aggregates
    print(f"\n{'h':5s} {'variant':22s} {'dev_mean':>9s} {'mean_d':>8s} "
          f"{'worst_d':>8s} {'wins':>5s} {'aug':>8s} {'aug_d':>8s}")
    for horizon in HORIZONS:
        rows = [report["windows"][w][horizon] for w in DEV]
        base_mean = float(np.mean([r["v3_base"] for r in rows]))
        base_aug = report["windows"]["august"][horizon]["v3_base"]
        print(f"{horizon:5s} {'v3_base':22s} {base_mean:9.4f} {0.0:+8.4f} "
              f"{0.0:+8.4f} {0:5d} {base_aug:8.4f} {0.0:+8.4f}")
        summary = {"v3_base": {"dev_mean": round(base_mean, 4), "august": round(base_aug, 4)}}
        eq_mean = float(np.mean([r["equal3"] for r in rows]))
        for name in variants:
            vals = [r.get(name) for r in rows]
            if any(v is None for v in vals):
                continue
            ds = [base - v for v, base in zip(vals, [r["v3_base"] for r in rows])]
            mean_d = float(np.mean(ds))
            worst = float(min(ds))
            aug = report["windows"]["august"][horizon].get(name)
            aug_d = (base_aug - aug) if aug is not None else None
            summary[name] = {"dev_mean_mape": round(float(np.mean(vals)), 4),
                             "dev_mean_delta_vs_base": round(mean_d, 4),
                             "dev_worst_delta_vs_base": round(worst, 4),
                             "wins": int(sum(1 for d in ds if d > 0)),
                             "august": round(aug, 4) if aug is not None else None,
                             "august_delta_vs_base": round(aug_d, 4) if aug_d is not None else None,
                             "dev_pass": bool(mean_d > 0 and worst >= -0.05)}
            print(f"{horizon:5s} {name:22s} {summary[name]['dev_mean_mape']:9.4f} "
                  f"{mean_d:+8.4f} {worst:+8.4f} {summary[name]['wins']:5d} "
                  f"{(aug if aug is not None else float('nan')):8.4f} "
                  f"{(aug_d if aug_d is not None else float('nan')):+8.4f}")
        report["dev_summary"][horizon] = summary

    (OUT / "stage5_util.json").write_text(json.dumps(report, indent=1, default=float),
                                         encoding="utf-8")
    print("\nsaved", OUT / "stage5_util.json")


if __name__ == "__main__":
    main()
