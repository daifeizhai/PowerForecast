"""Consolidated acceptance tables for the member-lab candidates.

Main protocol (Lead, 2026-11-24 16:59): production main fusion becomes
`equal3 = mean(chronos2, tirex2, hdsf_local)` (main_fusion='hdsf_equal').  So the
primary control for a new member is the SAME-MEMBER-COUNT replacement:

    equal3'   = mean(chronos2, tirex2, new_member)      (our `equal3`)
    equal3    = mean(chronos2, tirex2, hdsf_local)      (production, our `equal3_local`)
    gain      = equal3 - equal3'                        (our `d_equal3_replace_local`)

Acceptance: dev_w1..w5 mean gain > 0 AND worst window gain >= -0.05pp.
August is a one-time diagnostic, never used for selection.

Recommended config per horizon (selected on dev only, see REPORT):
    15min : candB / anchor        (raw prediction, last-observed anchor)
    4h    : <filled after levels> 
    24h   : candA / hyb_neutral   level_mode='mix_ref_last1_50'
    3d    : <filled after levels>

Usage:
    .venv\\Scripts\\python.exe scripts/research/member_lab/final_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ALL = DEV + ["august"]

# horizon -> (tag, variant, level_mode or None)
# 4h: best attempt (anchor) FAILED the criterion -> listed as evidence of non-adoption.
RECOMMENDED: dict[str, tuple[str, str, str | None]] = {
    "15min": ("candB", "anchor", None),
    "4h": ("candB", "anchor", None),
    "24h": ("candA", "hyb_neutral", "mix_ref_last1_50"),
    "3d": ("candD", "hyb_lite", "mix_ref_last1_50"),
}
# what to use when the recommended level_mode is absent (levels json not run yet)
HORIZONS = ["15min", "4h", "24h", "3d"]


def load_rows(tag: str, variant: str, level_mode: str | None):
    if level_mode is None:
        path = C.OUT_DIR / f"eval_{tag}_{variant}.json"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        get = lambda w, h: cells.get(f"{w}/{h}")  # noqa: E731
    else:
        path = C.OUT_DIR / f"levels_{tag}_{variant}.json"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        get = lambda w, h: cells.get(f"{w}/{h}/{level_mode}")  # noqa: E731
    return get


def fmt(v, prec=3, plus=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:+.{prec}f}" if plus else f"{v:.{prec}f}"


def main() -> None:
    report: dict[str, dict] = {}
    md_lines: list[str] = []
    for horizon in HORIZONS:
        tag, variant, level_mode = RECOMMENDED[horizon]
        get = load_rows(tag, variant, level_mode)
        rows = {}
        for w in ALL:
            r = get(w, horizon)
            if r is None:
                continue
            prod = r.get("equal3_local")
            cand = r.get("equal3")
            delta = None if prod is None or cand is None else prod - cand
            rows[w] = {
                "member": r.get("member"),
                "prod_equal3": prod,
                "cand_equal3": cand,
                "delta": delta,
                "half_main": r.get("half_main"),
                "d_halfmain": r.get("d_halfmain"),
                "hdsf": r.get("hdsf"),
                "hdsf_style_mine": r.get("hdsf_style_mine"),
                "d_hdsf_style": r.get("d_hdsf_style"),
                "hdsf_equal": r.get("hdsf_equal"),
                "hdsf_equal_4way": r.get("hdsf_equal_4way"),
                "level_mape": r.get("level_mape"),
            }
        dev = [w for w in DEV if w in rows]
        ds = np.array([rows[w]["delta"] for w in dev if rows[w]["delta"] is not None])
        dev_mean = float(ds.mean()) if len(ds) else float("nan")
        dev_worst = float(ds.min()) if len(ds) else float("nan")
        member_mean = float(np.nanmean([rows[w]["member"] for w in dev])) if dev else float("nan")
        prod_mean = float(np.nanmean([rows[w]["prod_equal3"] for w in dev])) if dev else float("nan")
        cand_mean = float(np.nanmean([rows[w]["cand_equal3"] for w in dev])) if dev else float("nan")
        report[horizon] = {
            "tag": tag, "variant": variant, "level_mode": level_mode,
            "rows": rows, "dev_member_mean": member_mean,
            "dev_prod_equal3_mean": prod_mean, "dev_cand_equal3_mean": cand_mean,
            "dev_delta_mean": dev_mean, "dev_delta_worst": dev_worst,
            "pass": bool(np.isfinite(dev_mean) and dev_mean > 0 and dev_worst >= -0.05),
        }
        # markdown
        md_lines.append(f"### {horizon} — `{tag}/{variant}`"
                        + (f" level_mode=`{level_mode}`" if level_mode else ""))
        md_lines.append("")
        md_lines.append("| window | member standalone | equal3 (prod, +hdsf_local) | "
                        "equal3' (replace w/ new member) | gain | half_main | d_halfmain | "
                        "d_hdsf_style |")
        md_lines.append("|---|---|---|---|---|---|---|---|")
        order = dev + (["august"] if "august" in rows else [])
        for w in order:
            r = rows[w]
            md_lines.append(
                f"| {w}{' (diag)' if w == 'august' else ''} | {fmt(r['member'])} | "
                f"{fmt(r['prod_equal3'])} | {fmt(r['cand_equal3'])} | "
                f"**{fmt(r['delta'], plus=True)}** | {fmt(r['half_main'])} | "
                f"{fmt(r['d_halfmain'], plus=True)} | {fmt(r['d_hdsf_style'], plus=True)} |")
        md_lines.append(f"| **dev mean** | {fmt(member_mean)} | {fmt(prod_mean)} | "
                        f"{fmt(cand_mean)} | **{fmt(dev_mean, plus=True)}** | - | - | - |")
        md_lines.append(f"| **dev worst** | - | - | - | **{fmt(dev_worst, plus=True)}** | - | - | - |")
        md_lines.append(f"\n=> pass = {report[horizon]['pass']} "
                        f"(mean > 0 and worst >= -0.05pp)\n")
    text = "\n".join(md_lines)
    print(text)
    out = C.OUT_DIR / "final_table.json"
    out.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    (C.OUT_DIR / "final_table.md").write_text(text, encoding="utf-8")
    print(f"\nsaved {out} and final_table.md")


if __name__ == "__main__":
    main()
