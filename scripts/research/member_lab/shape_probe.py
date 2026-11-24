"""Shape lower-bound probe for the 3d architecture question.

Question (Lead): can a new member lower the shape floor of the production
3-member equal blend at 3d?  Current evidence: main_equal 3d shape-oracle ~5.72.

For each window we decompose:
    MAPE        = official metric on the blend
    level_mape  = 100*mean |mean_lead(pred) - mean_lead(actual)| / |mean_lead(actual)|
    shape_mape  = 100*mean |pred/mean(pred) - actual/mean(actual)|
    oracle_shape= MAPE obtained with the TRUE window level applied to the blend's
                  own normalised shape (i.e. lower bound of the blend if its level
                  were perfect) -- this is the "shape floor".

Blends compared (3d, dev_w1..w5 + august diagnostic):
    main_equal  = mean(chronos2, tirex2)
    equal3      = hdsf_equal_weights (production: chron+tirex+hdsf_local)
    equal3_new  = mean(chronos2, tirex2, new_member)   # replace local slot
    equal3_4way = mean(chron+tirex+hdsf_local+new)     # 4th member (reference)

Usage:
    .venv\\Scripts\\python.exe scripts/research/member_lab/shape_probe.py \
        --tag candD --variant hyb_lite --horizon 3d --level-mode mix_ref_last1_50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from level_variants import level_candidates  # noqa: E402

DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ALL = DEV + ["august"]


def shape_stats(panel, pred):
    keep = panel.valid & np.isfinite(panel.actual) & (np.abs(panel.actual) > 1.0)
    a, p = panel.actual, pred
    am = np.nanmean(np.where(keep, a, np.nan), axis=1)
    pm = np.nanmean(np.where(keep, p, np.nan), axis=1)
    ok = np.isfinite(am) & np.isfinite(pm) & (np.abs(am) > 1.0) & (np.abs(pm) > 1e-9)
    amc = np.where(ok, am, np.nan)[:, None]
    pmc = np.where(ok, pm, np.nan)[:, None]
    an_own = a / amc
    pn_own = p / pmc
    sk = keep & np.isfinite(an_own) & np.isfinite(pn_own)
    return {
        "mape": C.mape_arrays(a, p, keep),
        "level_mape": float(100.0 * np.mean(np.abs(pm[ok] - am[ok]) / np.abs(am[ok]))),
        "shape_mape": float(100.0 * np.mean(np.abs(pn_own[sk] - an_own[sk]))),
        "oracle_shape": C.mape_arrays(a, pn_own * amc, keep),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="candD")
    ap.add_argument("--variant", default="hyb_lite")
    ap.add_argument("--horizon", default="3d")
    ap.add_argument("--level-mode", default="mix_ref_last1_50")
    ap.add_argument("--windows", default=",".join(ALL))
    args = ap.parse_args()

    power, index = C.load_power_series()
    rows: dict[str, dict] = {}
    for window in args.windows.split(","):
        npz = C.OUT_DIR / "preds" / f"{args.tag}_{args.variant}_{window}_{args.horizon}.npz"
        if not npz.exists():
            print(f"missing {npz.name}")
            continue
        panel = C.load_panel(window, args.horizon)
        pred = np.load(npz)["pred"].astype(float)
        origins = C.panel_origins_positions(index, panel)
        hist = C.histories(power, origins)
        _, ref, _ = C.origin_features(hist)
        lev = level_candidates(hist, ref)[args.level_mode]
        lev = np.where(np.isfinite(lev) & (lev > 0), lev, ref)
        mine = np.maximum((pred / np.maximum(ref, 1e-9)[:, None]) * lev[:, None], 0.0)
        chron = panel.member("chronos2")
        tirex = panel.member("tirex2")
        local = panel.member("hdsf_local")
        equal3 = panel.member("hdsf_equal_weights")
        if not np.all(np.isfinite(equal3)):
            equal3 = np.nanmean(np.stack([chron, tirex, local]), axis=0)
        blends = {
            "main_equal": np.nanmean(np.stack([chron, tirex]), axis=0),
            "equal3_prod": equal3,
            "equal3_new": np.nanmean(np.stack([chron, tirex, mine]), axis=0),
            "equal3_4way": np.nanmean(np.stack([chron, tirex, local, mine]), axis=0),
            "member_new": mine,
            "hdsf_local": local,
        }
        cell = {}
        for name, p in blends.items():
            cell[name] = shape_stats(panel, p)
        rows[window] = cell
        print(f"--- {window}/{args.horizon}")
        for name in ["main_equal", "equal3_prod", "equal3_new", "equal3_4way",
                     "member_new", "hdsf_local"]:
            s = cell[name]
            print(f"  {name:12s} mape={s['mape']:7.3f} shape={s['shape_mape']:6.3f} "
                  f"oracle_shape={s['oracle_shape']:6.3f} level={s['level_mape']:6.2f}")

    # aggregate
    print("\n### aggregate (dev mean; august diag)")
    tbl = ["| blend | dev mape | dev shape | dev oracle_shape | august mape | "
           "august shape | august oracle_shape |", "|---|---|---|---|---|---|---|"]
    agg = {}
    for name in ["main_equal", "equal3_prod", "equal3_new", "equal3_4way",
                 "member_new", "hdsf_local"]:
        dev = [rows[w][name] for w in DEV if w in rows]
        aug = rows.get("august", {}).get(name)
        if not dev:
            continue
        agg[name] = {
            "dev_mape": float(np.mean([r["mape"] for r in dev])),
            "dev_shape": float(np.mean([r["shape_mape"] for r in dev])),
            "dev_oracle_shape": float(np.mean([r["oracle_shape"] for r in dev])),
            "august": aug,
        }
        tbl.append(
            f"| {name} | {agg[name]['dev_mape']:.3f} | {agg[name]['dev_shape']:.3f} | "
            f"{agg[name]['dev_oracle_shape']:.3f} | "
            f"{aug['mape'] if aug else float('nan'):.3f} | "
            f"{aug['shape_mape'] if aug else float('nan'):.3f} | "
            f"{aug['oracle_shape'] if aug else float('nan'):.3f} |")
    text = "\n".join(tbl)
    print("\n" + text)
    out = C.OUT_DIR / f"shape_probe_{args.tag}_{args.variant}_{args.horizon}.json"
    out.write_text(json.dumps({"cells": rows, "agg": agg}, indent=1, default=float),
                   encoding="utf-8")
    (C.OUT_DIR / f"shape_probe_{args.tag}_{args.variant}_{args.horizon}.md").write_text(
        text, encoding="utf-8")
    print(f"\nsaved {out.name}")


if __name__ == "__main__":
    main()
