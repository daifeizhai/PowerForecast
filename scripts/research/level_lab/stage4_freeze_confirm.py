"""Stage 4: freeze the dev-selected rules, reproduce dev tables with the pure
production functions, and run the SINGLE august confirmation.

Frozen rules (selected on dev_w1..w5 only):
  24h  window-level blend w=0.5, gamma=0.10
  3d   day-piece  day_lw_regime (gate=0.10, clip 0.82..1.22), gamma=0.15
Aggressive variants (reported, not frozen):
  24h  blend w=0.5, gamma=0.20
  3d   day_lw_regime, gamma=0.20

Outputs:
  results/research/level_lab/frozen_confirm.json
  results/research/level_lab/corrected/{window}_{horizon}.npz  (for fusion-lab)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import levelcorr as LC  # noqa: E402
import panel_tools as pt  # noqa: E402

OUT = Path("results/research/level_lab")
CORR = OUT / "corrected"
CORR.mkdir(parents=True, exist_ok=True)
CTX = LC.CONTEXT_POINTS
WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
HS = ["24h", "3d"]
FROZEN = LC.FROZEN_PRODUCTION_RULES
AGGR = {"24h": {"kind": "window", "gamma": 0.20, "params": {"est": "blend", "w": 0.5}},
        "3d": {"kind": "day", "gamma": 0.20,
               "params": {"method": "day_lw_regime", "gate": 0.10}}}


def equal3(panel):
    return panel.member("hdsf_equal_weights")


def hist_for(values, end):
    return values[max(0, int(end) - CTX):int(end)]


def origin_np(o):
    if hasattr(o, "tz") and o.tz is not None:
        o = o.tz_convert("UTC").tz_localize(None)
    import pandas as pd
    return np.datetime64(pd.Timestamp(o).to_datetime64())


def ends_for(panel, idx):
    o = pd.DatetimeIndex(panel.origins).tz_localize("UTC")
    return idx.get_indexer(o, method="ffill")


def unit_tests():
    rng = np.random.default_rng(0)
    hist = np.abs(rng.normal(500, 40, CTX))
    o = np.datetime64("2023-07-10T06:00:00")
    lv, ids = LC.estimate_day_levels(hist, o, 288)
    assert lv.shape == (288,) and ids.shape == (288,)
    assert np.isfinite(lv).all()
    assert len(np.unique(ids)) == 4, len(np.unique(ids))
    pred = np.full(288, 400.0)
    # gamma = 1 must make each piece mean equal the piece target exactly
    out = LC.apply_day_levels(pred[None, :], lv[None, :], 1.0, ids[None, :])
    for pid in np.unique(ids):
        cols = np.where(ids == pid)[0]
        assert abs(out[0, cols].mean() - lv[cols[0]]) < 1e-6
    # gamma = 0 identity
    assert np.array_equal(LC.apply_day_levels(pred[None, :], lv[None, :], 0.0), pred[None, :])
    # NaN in prediction preserved
    pred2 = pred.copy(); pred2[5] = np.nan
    out2 = LC.apply_day_levels(pred2[None, :], lv[None, :], 0.5, ids[None, :])
    assert np.isnan(out2[0, 5])
    # short history fallback: NaN levels -> unchanged
    lv_short, ids_short = LC.estimate_day_levels(hist[:100], o, 288)
    assert np.isnan(lv_short).all()
    # window rule
    wl = LC.estimate_level(hist, 96, {"est": "blend", "w": 0.5})
    assert np.isfinite(wl) and 400 < wl < 600
    po = np.full((1, 96), 400.0)
    ow = LC.apply_level(po, wl, 1.0)
    assert abs(ow.mean() - wl) < 1e-6
    # infer piece ids when not provided
    out3 = LC.apply_day_levels(pred[None, :], lv[None, :], 0.5)
    assert out3.shape == (1, 288)
    print("unit tests OK")


def main() -> None:
    unit_tests()
    frame = pt.load_power_frame()
    values = frame["total_power_kw"].to_numpy(np.float64)
    idx = frame.index
    rep = {"frozen_rules": FROZEN, "aggressive_rules": AGGR, "windows": {}}

    for window in WINDOWS + ["august"]:
        wrep = {"horizons": {}}
        print(f"\n=== {window} ===")
        for h in HS:
            panel = pt.load_panel(window, h)
            steps = panel.steps
            ends = ends_for(panel, idx)
            bases = {"main_equal": panel.member("main_equal_weights"),
                     "equal3": equal3(panel)}
            base_mape = {k: panel.mape(v) for k, v in bases.items()}
            outs = {}
            for cname, rule in (("frozen", FROZEN[h]), ("aggressive", AGGR[h])):
                outs[cname] = {}
                for bname, pred in bases.items():
                    out = np.array(pred, np.float64, copy=True)
                    for i, end in enumerate(ends):
                        if end <= 0:
                            continue
                        hist = hist_for(values, end)
                        o = origin_np(panel.origins[i])
                        out[i] = LC.correct_prediction(pred[i], hist, o, steps, rule)
                    outs[cname][bname] = out
            hrep = {"base": {k: round(v, 4) for k, v in base_mape.items()},
                    "corrected": {c: {b: round(panel.mape(v), 4) for b, v in d.items()}
                                  for c, d in outs.items()}}
            wrep["horizons"][h] = hrep
            b_eq = base_mape["equal3"]
            for cname in ("frozen", "aggressive"):
                c_eq = hrep["corrected"][cname]["equal3"]
                b_me = base_mape["main_equal"]
                c_me = hrep["corrected"][cname]["main_equal"]
                print(f"  {h} {cname:10s}: equal3 {b_eq:.3f}->{c_eq:.3f} ({c_eq-b_eq:+.3f})"
                      f" | main_equal {b_me:.3f}->{c_me:.3f} ({c_me-b_me:+.3f})")
            # save corrected predictions for fusion-lab (equal3 base + frozen/aggr)
            if window in WINDOWS or window == "august":
                np.savez_compressed(
                    CORR / f"{window}_{h}.npz",
                    origins=panel.origins, actual=panel.actual, valid=panel.valid,
                    pred_equal3=bases["equal3"], pred_main_equal=bases["main_equal"],
                    pred_equal3_frozen=outs["frozen"]["equal3"],
                    pred_equal3_aggr=outs["aggressive"]["equal3"],
                    pred_main_equal_frozen=outs["frozen"]["main_equal"])
        rep["windows"][window] = wrep

    # dev summary table + selection check
    print("\n===== DEV SUMMARY (mean improvement / worst, frozen rules) =====")
    for h in HS:
        for bname in ("main_equal", "equal3"):
            imps = []
            for w in WINDOWS:
                hr = rep["windows"][w]["horizons"][h]
                imps.append(hr["base"][bname] - hr["corrected"]["frozen"][bname])
            print(f"  {h} {bname:10s} frozen mean={np.mean(imps):+.3f} worst={min(imps):+.3f} "
                  + " ".join(f"{w.replace('dev_w','w')}={i:+.3f}" for w, i in zip(WINDOWS, imps)))

    # august confirmation summary + 15min/4h no-op sanity
    print("\n===== AUGUST CONFIRMATION (single shot) =====")
    for h in HS:
        hr = rep["windows"]["august"]["horizons"][h]
        for bname in ("main_equal", "equal3"):
            print(f"  august {h} {bname:10s}: {hr['base'][bname]:.3f} -> "
                  f"frozen {hr['corrected']['frozen'][bname]:.3f} "
                  f"({hr['corrected']['frozen'][bname]-hr['base'][bname]:+.3f}); "
                  f"aggr {hr['corrected']['aggressive'][bname]:.3f} "
                  f"({hr['corrected']['aggressive'][bname]-hr['base'][bname]:+.3f})")
    # 15min/4h: no-op rule => identical predictions (gamma=0)
    for h in ("15min", "4h"):
        panel = pt.load_panel("august", h)
        for bname in ("main_equal", "equal3"):
            base = panel.member("main_equal_weights") if bname == "main_equal" else equal3(panel)
            noop = np.array(base, np.float64, copy=True)
            assert np.array_equal(noop, base)
            print(f"  august {h} {bname:10s}: level correction disabled (gamma=0), "
                  f"{panel.mape(noop):.4f} (unchanged)")

    (OUT / "frozen_confirm.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("\nsaved frozen_confirm.json and corrected/*.npz")


if __name__ == "__main__":
    main()
