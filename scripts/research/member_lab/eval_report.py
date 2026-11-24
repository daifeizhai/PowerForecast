"""Evaluate saved member-lab candidates on dev_w1..w5 (+august) and build the
report tables: standalone / equal-blend / HDSF-style blend, with same-member-count
controls, plus level-vs-shape decomposition.

Usage:
    .venv\\Scripts\\python.exe scripts/research/member_lab/eval_report.py \
        --tag candA --variant hyb_neutral --horizons 24h,3d
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PRED_DIR = C.OUT_DIR / "preds"
DEV_WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ALL_WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5", "august"]


def _masked(panel, pred):
    keep = (panel.valid & np.isfinite(pred) & np.isfinite(panel.actual)
            & (np.abs(panel.actual) > 1.0))
    return keep


def decompose(panel, pred: np.ndarray) -> dict[str, float]:
    """Level vs shape decomposition (MAPE-like, % of actual level)."""
    a = panel.actual.astype(float)
    p = pred.astype(float)
    keep = _masked(panel, p)
    out: dict[str, float] = {}
    am = np.nanmean(np.where(keep, a, np.nan), axis=1)
    pm = np.nanmean(np.where(keep, p, np.nan), axis=1)
    ok = np.isfinite(am) & np.isfinite(pm) & (np.abs(am) > 1.0) & (np.abs(pm) > 1e-9)
    out["level_mape"] = float(100.0 * np.mean(np.abs(pm[ok] - am[ok]) / np.abs(am[ok])))
    out["level_ratio"] = float(np.mean(pm[ok] / am[ok]))
    am_c = np.where(ok, am, np.nan)[:, None]
    pm_c = np.where(ok, pm, np.nan)[:, None]
    an_own = a / am_c          # actual shape (window-mean normalised)
    pn_own = p / pm_c          # predicted shape (window-mean normalised)
    sk = keep & np.isfinite(an_own) & np.isfinite(pn_own)
    out["shape_mape"] = float(100.0 * np.mean(np.abs(pn_own[sk] - an_own[sk])))
    # oracle: true window level x predicted shape  (lower bound if level were perfect)
    oracle = pn_own * am_c
    out["oracle_shape_mape"] = C.mape_arrays(a, oracle, keep)
    return out


def eval_cell(panel, pred: np.ndarray) -> dict[str, float]:
    base = C.blend_table(panel, pred)
    base.update(decompose(panel, pred))
    # same-member-count controls (replace protocol)
    chron = panel.member("chronos2")
    tirex = panel.member("tirex2")
    local = panel.member("hdsf_local") if "hdsf_local" in panel.members else None
    if local is not None:
        base["d_equal3_replace_local"] = base["equal3_local"] - base["equal3"]
        base["d_halfmain"] = base["main_equal"] - base["half_main"]
        base["d_member_vs_local"] = base["hdsf_local"] - base["member"]
    if "hdsf" in panel.members:
        base["d_hdsf_style"] = base["hdsf"] - base["hdsf_style_mine"]
        base["d_hdsf_4way"] = base["hdsf_equal"] - base["hdsf_equal_4way"]
        base["d_hdsf_foundation"] = base["hdsf_foundation"] - base["hdsf_style_mine"]
    return {k: float(v) for k, v in base.items() if np.isfinite(v)}


def load_pred(tag: str, variant: str, window: str, horizon: str):
    path = PRED_DIR / f"{tag}_{variant}_{window}_{horizon}.npz"
    if not path.exists():
        return None
    return np.load(path)["pred"].astype(float)


def fmt_table(rows: dict[str, dict], keys: list[str], title: str) -> list[str]:
    lines = [f"### {title}", ""]
    lines.append("| cell | " + " | ".join(keys) + " |")
    lines.append("|---|" + "---|" * len(keys))
    for cell, r in rows.items():
        cells = []
        for k in keys:
            v = r.get(k, float("nan"))
            cells.append(f"{v:.3f}" if np.isfinite(v) else "-")
        lines.append(f"| {cell} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="candA")
    ap.add_argument("--variant", default="hyb_neutral")
    ap.add_argument("--horizons", default="24h,3d")
    ap.add_argument("--windows", default=",".join(ALL_WINDOWS))
    args = ap.parse_args()
    horizons = [h for h in args.horizons.split(",") if h in C.HORIZON_STEPS]
    windows = [w for w in args.windows.split(",")]

    cells: dict[str, dict] = {}
    for window in windows:
        for horizon in horizons:
            pred = load_pred(args.tag, args.variant, window, horizon)
            if pred is None:
                continue
            panel = C.load_panel(window, horizon)
            if pred.shape != panel.actual.shape:
                print(f"shape mismatch {window}/{horizon}: {pred.shape} vs {panel.actual.shape}")
                continue
            cells[f"{window}/{horizon}"] = eval_cell(panel, pred)

    if not cells:
        print("no saved predictions found")
        return

    keys_main = ["member", "hdsf_local", "equal3", "equal3_local", "main_equal",
                 "half_main", "hdsf_style_mine", "hdsf", "hdsf_foundation",
                 "hdsf_equal_4way", "hdsf_equal"]
    keys_dec = ["level_mape", "level_ratio", "shape_mape", "oracle_shape_mape"]
    keys_delta = ["d_equal3_replace_local", "d_member_vs_local", "d_halfmain",
                  "d_hdsf_style", "d_hdsf_4way"]

    lines: list[str] = []
    lines += fmt_table(cells, [k for k in keys_main if any(k in r for r in cells.values())],
                       f"MAPE per cell — {args.tag}/{args.variant}")
    lines.append("")

    # aggregate dev windows only
    agg: dict[str, dict[str, float]] = {}
    for horizon in horizons:
        sel = [r for c, r in cells.items() if c.endswith(f"/{horizon}")
               and c.split("/")[0] in DEV_WINDOWS]
        if not sel:
            continue
        agg[horizon] = {}
        for k in keys_main + keys_dec + keys_delta:
            vals = np.array([r[k] for r in sel if k in r and np.isfinite(r[k])])
            if not len(vals):
                continue
            agg[horizon][f"{k}_mean"] = float(vals.mean())
            agg[horizon][f"{k}_worst"] = float(vals.min() if k.startswith("d_") else vals.max())

    lines.append("### dev_w1..w5 aggregate (mean / worst)")
    lines.append("")
    lines.append("| horizon | " + " | ".join(
        ["member", "hdsf_local", "equal3", "equal3_local", "d_equal3(mean/worst)",
         "main_equal vs half_main", "hdsf_style vs hdsf", "level_mape", "oracle_shape"]) + " |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for horizon in horizons:
        a = agg.get(horizon)
        if not a:
            continue
        def g(k):
            return a.get(k, float("nan"))
        lines.append(
            f"| {horizon} | {g('member_mean'):.3f} | {g('hdsf_local_mean'):.3f} | "
            f"{g('equal3_mean'):.3f} | {g('equal3_local_mean'):.3f} | "
            f"{g('d_equal3_replace_local_mean'):+.3f} / {g('d_equal3_replace_local_worst'):+.3f} | "
            f"{g('main_equal_mean'):.3f} vs {g('half_main_mean'):.3f} | "
            f"{g('hdsf_mean'):.3f} vs {g('hdsf_style_mine_mean'):.3f} | "
            f"{g('level_mape_mean'):.2f} | {g('oracle_shape_mape_mean'):.3f} |")
    lines.append("")

    # august (diagnostic only)
    aug = {c: r for c, r in cells.items() if c.startswith("august/")}
    if aug:
        lines += fmt_table(aug, [k for k in keys_main if any(k in r for r in aug.values())],
                           "August — one-time diagnostic (NOT used for selection)")
        lines.append("")
        lines.append("| horizon | " + " | ".join(
            ["member", "equal3", "equal3_local", "hdsf_style", "hdsf", "level_mape",
             "oracle_shape", "shape_mape", "level_ratio"]) + " |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for horizon in horizons:
            r = aug.get(f"august/{horizon}")
            if not r:
                continue
            lines.append(
                f"| {horizon} | {r['member']:.3f} | {r['equal3']:.3f} | "
                f"{r.get('equal3_local', float('nan')):.3f} | "
                f"{r.get('hdsf_style_mine', float('nan')):.3f} | "
                f"{r.get('hdsf', float('nan')):.3f} | {r.get('level_mape', float('nan')):.2f} | "
                f"{r.get('oracle_shape_mape', float('nan')):.3f} | "
                f"{r.get('shape_mape', float('nan')):.3f} | "
                f"{r.get('level_ratio', float('nan')):.4f} |")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    out = C.OUT_DIR / f"eval_{args.tag}_{args.variant}.json"
    out.write_text(json.dumps({"cells": cells, "agg": agg}, indent=1, default=float),
                   encoding="utf-8")
    md = C.OUT_DIR / f"eval_{args.tag}_{args.variant}.md"
    md.write_text(text, encoding="utf-8")
    print(f"\nsaved {out} and {md}")


if __name__ == "__main__":
    main()

