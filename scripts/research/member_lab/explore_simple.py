"""Explore simple, training-free history-only members on the shared dev panels.

Candidates are *shape x level* constructions that use only <=origin history:
- persistence / previous-day-slot / 7-day-ago-slot (true weekday same-slot sample)
- daily profile (robust average same-slot shape over recent days) x level
- weekday sample (7d-ago same-slot) rescaled by recent level ratio
All are evaluated stand-alone and inside causal fusion proxies (see common.blend_table).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def _same_slot(hist: np.ndarray, leads: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    """[O,H] value from d days before each target slot + availability mask."""
    n = hist.shape[0]
    H = len(leads)
    s = 96 * d - 1 - leads[None, :]                     # [1,H]
    ok = (s >= 0) & (s < hist.shape[1])                 # [1,H]
    s_safe = np.clip(np.broadcast_to(s, (n, H)), 0, hist.shape[1] - 1)
    val = np.take_along_axis(hist, s_safe.astype(int), axis=1)
    return np.where(ok, val, np.nan), ok


def _blocks(hist: np.ndarray) -> np.ndarray:
    return C._quiet_nan(np.nanmean, hist.reshape(len(hist), 7, 96), axis=2)


def _nanmean_stack(stack: list[np.ndarray]) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return C._quiet_nan(np.nanmean, np.stack(stack, axis=0), axis=0)


def build_simple_members(hist: np.ndarray, leads: np.ndarray, ref: np.ndarray,
                         names: list[str]) -> dict[str, np.ndarray]:
    """hist: [O,672] newest-first; leads: [H] 0-based; ref: [O] scale level."""
    blk = _blocks(hist)
    n, H = len(hist), len(leads)
    out: dict[str, np.ndarray] = {}
    ss = {}
    for d in range(1, 8):
        ss[d], _ = _same_slot(hist, leads, d)

    lev96 = blk[:, 0:1]
    lev288 = C._quiet_nan(np.nanmean, blk[:, :3], axis=1)[:, None]
    lev672 = C._quiet_nan(np.nanmean, blk, axis=1)[:, None]
    lev_blend = 0.5 * (lev96 + lev672)
    recent = lev96 / np.where(np.abs(lev672) > 1e-9, lev672, np.nan)

    # persistence / previous day slot
    out["persistence"] = np.repeat(hist[:, 0:1], H, axis=1)
    days = np.arange(H) // 96
    prev_day = np.where(days == 0, ss[1], np.nan)
    # for leads beyond day 1 use the same-slot d=2,3... sample as "previous day"
    for d in range(2, 8):
        prev_day = np.where(np.isfinite(prev_day), prev_day, ss[d])
    out["prev_day_slot"] = prev_day

    # true 7-day-ago same weekday+slot (always available, 672pt context)
    out["seasonal7"] = ss[7]

    # daily profile: avg same-slot shape over recent days, rescaled by level
    shape_days = {d: ss[d] / np.where(np.abs(blk[:, d - 1:d]) > 1e-9, blk[:, d - 1:d], np.nan)
                  for d in range(1, 8)}
    prof_shape = _nanmean_stack([shape_days[d] for d in range(1, 7)])  # 6 recent days
    prof_shape_recent = _nanmean_stack([shape_days[d] for d in range(1, 4)])
    prof_shape_old = _nanmean_stack([shape_days[d] for d in range(4, 8)])
    for tag, shp in (("prof6", prof_shape), ("prof3", prof_shape_recent),
                     ("prof4_7", prof_shape_old)):
        for ltag, lev in (("lev96", lev96), ("lev288", lev288), ("blend", lev_blend),
                          ("lev672", lev672)):
            out[f"{tag}_{ltag}"] = np.maximum(lev * shp, 0.0)

    # weekday sample (7d back) rescaled by level ratio
    wk_shape = ss[7] / np.where(np.abs(blk[:, 6:7]) > 1e-9, blk[:, 6:7], np.nan)
    for ltag, lev in (("lev96", lev96), ("lev288", lev288), ("blend", lev_blend),
                      ("lev672", lev672)):
        out[f"weekday7_{ltag}"] = np.maximum(lev * wk_shape, 0.0)

    # simple 50/50 shape blends
    out["shapeblend_prof6_weekday7"] = 0.5 * (out["prof6_blend"] + out["weekday7_blend"])
    out["shapeblend_prof6_seas7"] = 0.5 * (out["prof6_blend"] + out["seasonal7"])
    # trend-damped weekday sample: scale by sqrt of recent level ratio
    scale = np.sqrt(np.clip(recent, 0.5, 2.0))
    scale = np.where(np.isfinite(scale), scale, 1.0)
    out["weekday7_lev96_damped"] = np.maximum(lev96 * wk_shape * scale, 0.0)
    return out


def predict_simple(power, index, panel, member_fn) -> dict[str, np.ndarray]:
    origins = C.panel_origins_positions(index, panel)
    H = panel.predictions.shape[1]
    hist = C.histories(power, origins)
    feat, ref, names = C.origin_features(hist)
    leads = np.arange(H)
    return member_fn(hist, leads, ref, names)


def main() -> None:
    power, index = C.load_power_series()
    print(f"power: {len(power)} points, {np.isfinite(power).mean():.3f} finite, "
          f"{index[0]} -> {index[-1]}")
    windows = [w for w in ("dev_w1", "dev_w2") if (C.PANEL_ROOT / w).exists()]
    horizons = ["15min", "4h", "24h", "3d"]
    stack_report: dict[str, list[dict]] = {}
    for window in windows:
        for horizon in horizons:
            try:
                panel = C.load_panel(window, horizon)
            except FileNotFoundError:
                continue
            members = predict_simple(power, index, panel,
                                     lambda h, l, r, n: build_simple_members(h, l, r, n))
            for name, pred in members.items():
                stack_report.setdefault(name, []).append((f"{window}/{horizon}",
                                                          C.mape_arrays(panel.actual, pred, panel.valid)))
    # print compact matrix
    cells = [f"{w}/{h}" for w in windows for h in horizons]
    print(f"\n{'member':28s}" + "".join(f"{c:>16s}" for c in cells))
    rows = []
    for name, vals in stack_report.items():
        d = dict(vals)
        full = [d.get(c, float("nan")) for c in cells]
        mean = float(np.nanmean([v for v in full if np.isfinite(v)]))
        rows.append((mean, name, full))
    for mean, name, full in sorted(rows):
        print(f"{name:28s}" + "".join(f"{v:16.3f}" for v in full) + f"   mean={mean:6.3f}")

    # blend proxies for the most promising training-free shapes
    print("\n=== blend proxies (dev_w1/dev_w2) ===")
    summs = []
    for window in windows:
        for horizon in horizons:
            try:
                panel = C.load_panel(window, horizon)
            except FileNotFoundError:
                continue
            members = predict_simple(power, index, panel,
                                     lambda h, l, r, n: build_simple_members(h, l, r, n))
            for name in ("prof6_blend", "weekday7_blend", "seasonal7",
                         "shapeblend_prof6_weekday7"):
                s = C.blend_table(panel, members[name])
                summs.append((f"{window}/{horizon}", name, s))
    keys = ["member", "equal3", "half_main", "equal3_local", "hdsf_equal_4way",
            "hdsf_style_mine", "main_equal", "hdsf", "hdsf_equal"]
    print(f"{'cell':14s}{'member':24s}" + "".join(f"{k:>12s}" for k in keys))
    for cell, name, s in summs:
        print(f"{cell:14s}{name:24s}" + "".join(f"{s.get(k, float('nan')):12.3f}" for k in keys))


if __name__ == "__main__":
    main()
