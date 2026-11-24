"""Post-hoc level variants for a level-neutral member: swap the per-origin level
anchor (causal history-only) while keeping the learned shape (pred / ref).

This is exactly the "shape x level" interface requested by the Lead: the member
kind outputs shape and takes a `level_mode` parameter; the level policy is chosen
on dev_w1..w5 only, August is one-time confirmation.

Usage:
    .venv\\Scripts\\python.exe scripts/research/member_lab/level_variants.py \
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
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ALL = DEV + ["august"]


def level_candidates(hist: np.ndarray, ref: np.ndarray) -> dict[str, np.ndarray]:
    blk = C.level_block(hist)
    lev96 = blk[:, 0]
    lev288 = C._quiet_nan(np.nanmean, blk[:, :3], axis=1)
    lev672 = C._quiet_nan(np.nanmean, blk, axis=1)
    last1 = hist[:, 0]
    return {
        "ref": ref,
        "last1": last1,
        "lev96": lev96,
        "lev288": lev288,
        "lev672": lev672,
        "mix_ref_last1_50": 0.5 * (ref + last1),
        "mix_ref_last1_25": 0.75 * ref + 0.25 * last1,
        "mix_ref_last1_75": 0.25 * ref + 0.75 * last1,
        "mix_ref_last1_lev96": (ref + last1 + lev96) / 3.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="candA")
    ap.add_argument("--variant", default="hyb_neutral")
    ap.add_argument("--horizons", default="24h,3d")
    ap.add_argument("--windows", default=",".join(ALL))
    args = ap.parse_args()
    horizons = [h for h in args.horizons.split(",") if h in C.HORIZON_STEPS]
    windows = [w for w in args.windows.split(",")]

    power, index = C.load_power_series()
    cells: dict[str, dict] = {}

    for window in windows:
        for horizon in horizons:
            path = PRED_DIR / f"{args.tag}_{args.variant}_{window}_{horizon}.npz"
            if not path.exists():
                print(f"missing {path.name}")
                continue
            pred = np.load(path)["pred"].astype(float)
            panel = C.load_panel(window, horizon)
            if pred.shape != panel.actual.shape:
                print(f"shape mismatch {window}/{horizon}")
                continue
            origins = C.panel_origins_positions(index, panel)
            hist = C.histories(power, origins)
            _, ref, _ = C.origin_features(hist)
            shape = pred / np.maximum(ref, 1e-9)[:, None]
            levels = level_candidates(hist, ref)
            for lname, lev in levels.items():
                lev = np.where(np.isfinite(lev) & (lev > 0), lev, ref)
                lpred = np.maximum(shape * lev[:, None], 0.0)
                r = C.blend_table(panel, lpred)
                out = {"member": r["member"], "equal3": r["equal3"],
                       "main_equal": r["main_equal"], "half_main": r["half_main"]}
                if "hdsf_local" in panel.members:
                    out["equal3_local"] = r["equal3_local"]
                    out["d_equal3_replace_local"] = r["equal3_local"] - r["equal3"]
                    out["d_halfmain"] = r["main_equal"] - r["half_main"]
                if "hdsf" in panel.members:
                    out["hdsf"] = r["hdsf"]
                    out["hdsf_style_mine"] = r.get("hdsf_style_mine", float("nan"))
                    out["d_hdsf_style"] = r["hdsf"] - r.get("hdsf_style_mine", float("nan"))
                    out["hdsf_equal"] = r["hdsf_equal"]
                    out["hdsf_equal_4way"] = r["hdsf_equal_4way"]
                # level diagnostics
                keep = (panel.valid & np.isfinite(panel.actual)
                        & (np.abs(panel.actual) > 1.0))
                am = np.nanmean(np.where(keep, panel.actual, np.nan), axis=1)
                lm = np.nanmean(np.where(keep, lpred, np.nan), axis=1)
                ok = np.isfinite(am) & np.isfinite(lm) & (np.abs(am) > 1.0)
                out["level_mape"] = float(100.0 * np.mean(np.abs(lm[ok] - am[ok]) / np.abs(am[ok])))
                cells[f"{window}/{horizon}/{lname}"] = out
                print(f"{window}/{horizon}/{lname:22s} member={out['member']:7.3f} "
                      f"equal3={out['equal3']:7.3f} "
                      f"local={out.get('equal3_local', float('nan')):7.3f} "
                      f"d_eq3={out.get('d_equal3_replace_local', float('nan')):+7.3f} "
                      f"lev_mape={out['level_mape']:6.2f}", flush=True)

    lines: list[str] = []
    lines.append("| horizon | level_mode | member(dev mean) | d_equal3 mean | d_equal3 worst "
                 "| level_mape | august member | august d_equal3 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    agg: dict[str, dict] = {}
    for horizon in horizons:
        for lname in ["ref", "last1", "lev96", "lev288", "lev672", "mix_ref_last1_50",
                      "mix_ref_last1_25", "mix_ref_last1_75", "mix_ref_last1_lev96"]:
            rows = [r for k, r in cells.items()
                    if k.startswith(tuple(f"{w}/" for w in DEV)) and f"/{horizon}/" in k
                    and k.endswith(f"/{lname}")]
            if not rows:
                continue
            ds = np.array([r.get("d_equal3_replace_local", np.nan) for r in rows])
            ds = ds[np.isfinite(ds)]
            aug = cells.get(f"august/{horizon}/{lname}")
            mean_member = float(np.mean([r["member"] for r in rows]))
            mean_lev = float(np.mean([r["level_mape"] for r in rows]))
            agg[f"{horizon}/{lname}"] = {
                "member_mean": mean_member, "level_mape_mean": mean_lev,
                "d_equal3_mean": float(ds.mean()) if len(ds) else float("nan"),
                "d_equal3_worst": float(ds.min()) if len(ds) else float("nan"),
                "august": aug,
            }
            lines.append(
                f"| {horizon} | {lname} | {mean_member:.3f} | "
                f"{agg[f'{horizon}/{lname}']['d_equal3_mean']:+.3f} | "
                f"{agg[f'{horizon}/{lname}']['d_equal3_worst']:+.3f} | {mean_lev:.2f} | "
                f"{aug['member'] if aug else float('nan'):.3f} | "
                f"{aug.get('d_equal3_replace_local', float('nan')) if aug else float('nan'):+.3f} |")
    text = "\n".join(lines)
    print("\n" + text)
    out = C.OUT_DIR / f"levels_{args.tag}_{args.variant}.json"
    if out.exists():
        # merge: different calls cover different horizons/windows; never drop cells
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            merged = dict(old.get("cells", {}))
            merged.update(cells)
            cells = merged
        except Exception:
            pass
    # aggregate table for the horizons/windows present in this call only (printed above);
    # the json keeps the merged cells for the final table builder.
    out.write_text(json.dumps({"cells": cells, "agg": agg}, indent=1, default=float),
                   encoding="utf-8")
    md = C.OUT_DIR / f"levels_{args.tag}_{args.variant}.md"
    md.write_text(text, encoding="utf-8")
    print(f"\nsaved {out} and {md}")


if __name__ == "__main__":
    main()
