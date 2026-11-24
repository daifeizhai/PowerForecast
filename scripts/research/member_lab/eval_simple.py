"""Evaluate the training-free shape/level members on a configurable window set.

Usage: python eval_simple.py [window ...]
Defaults to all panels currently present. For each candidate prints stand-alone
MAPE per (window, horizon) and the fusion-proxy table from common.blend_table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from explore_simple import build_simple_members, predict_simple  # noqa: E402

CANDIDATES = ("seasonal7", "weekday7_blend", "prof6_blend", "prof4_7_blend",
              "shapeblend_prof6_weekday7", "shapeblend_prof6_seas7")


def main() -> None:
    windows = sys.argv[1:] or [w for w in ("august", "dev_w1", "dev_w2") if (C.PANEL_ROOT / w).exists()]
    power, index = C.load_power_series()
    preds: dict[tuple[str, str], np.ndarray] = {}
    rows: dict[str, list[float]] = {}
    cells: list[str] = []
    for window in windows:
        for horizon in C.HORIZONS:
            try:
                panel = C.load_panel(window, horizon)
            except FileNotFoundError:
                continue
            print(f"predict {window}/{horizon} ...", flush=True)
            members = predict_simple(power, index, panel,
                                     lambda h, l, r, n: build_simple_members(h, l, r, n))
            cell = f"{window}/{horizon}"
            cells.append(cell)
            for name, pred in members.items():
                rows.setdefault(name, []).append(C.mape_arrays(panel.actual, pred, panel.valid))
    print(f"\n{'member':30s}" + "".join(f"{c:>15s}" for c in cells))
    for name in sorted(rows, key=lambda k: np.nanmean(rows[k])):
        print(f"{name:30s}" + "".join(f"{v:15.3f}" for v in rows[name]))

    # blend proxies for the candidate shortlist
    print("\n=== blend proxies ===")
    keys = ["member", "equal3", "half_main", "hdsf_equal_4way", "hdsf_style_mine",
            "main_equal", "hdsf", "hdsf_equal", "hdsf_local"]
    print(f"{'cell':16s}{'member':26s}" + "".join(f"{k:>13s}" for k in keys))
    for window in windows:
        for horizon in C.HORIZONS:
            try:
                panel = C.load_panel(window, horizon)
            except FileNotFoundError:
                continue
            members = predict_simple(power, index, panel,
                                     lambda h, l, r, n: build_simple_members(h, l, r, n))
            for name in CANDIDATES:
                if name not in members:
                    continue
                s = C.blend_table(panel, members[name])
                print(f"{window+'/'+horizon:16s}{name:26s}"
                      + "".join(f"{s.get(k, float('nan')):13.3f}" for k in keys))


if __name__ == "__main__":
    main()
