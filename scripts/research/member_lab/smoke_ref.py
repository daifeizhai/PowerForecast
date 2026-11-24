"""Minimal smoke test for ``profile_hybrid_ref.ProfileHybridModel`` (REPORT.md §7/§9).

Runs a small, causal fit/predict/state roundtrip on dev_w1 so the class can be
verified before production wiring. Does NOT read test labels for tuning; the pane
is only used to compute the reported MAPE for a sanity assertion.

Usage (repo root, PowerShell):
  $env:PYTHONIOENCODING='utf-8'
  .venv\\Scripts\\python.exe scripts/research/member_lab/smoke_ref.py          # fast (~1min)
  .venv\\Scripts\\python.exe scripts/research/member_lab/smoke_ref.py --full   # exact repro
                                                                              # of candB npz
                                                                              # (~2-3min)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from profile_hybrid_ref import ProfileHybridModel, level_candidates  # noqa: E402

PRED_DIR = C.OUT_DIR / "preds"
CASES = [
    # (mode, horizon, window, reported MAPE of the winning candidate, tol)
    ("anchor", "15min", "dev_w1", 3.433, 0.60),
    ("level_blend", "24h", "dev_w1", 8.929, 1.20),
]


def cutoff_pos(index, window: str) -> int:
    cutoff = C.WINDOW_CUTOFFS[window]
    return int(C.positions_of(index, np.array([np.datetime64(cutoff.rstrip("Z"))]))[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="use the reported training budget (280k pairs / 240 rounds) "
                         "and compare against the saved candB/candA npz exactly")
    args = ap.parse_args()

    power, index = C.load_power_series()
    print(f"power: {len(power)} pts, {np.mean(np.isfinite(power)):.3f} finite")

    ok = True
    for mode, horizon, window, reported, tol in CASES:
        hsteps = C.HORIZON_STEPS[horizon]
        cp = cutoff_pos(index, window)
        panel = C.load_panel(window, horizon)
        model = ProfileHybridModel(
            mode=mode,
            level_mode="mix_ref_last1_50",
            max_pairs=280_000 if args.full else 60_000,
            rounds=240 if args.full else 100,
        )
        t0 = time.time()
        model.fit_compact(power, index, cp, hsteps)
        t_fit = time.time() - t0
        pred = model.predict(power, index, panel, hsteps)
        mape = C.mape_arrays(panel.actual, pred, panel.valid)
        print(f"[{mode}/{horizon}/{window}] fit {t_fit:.1f}s "
              f"audit={model.fit_audit['n_pairs']} pairs/"
              f"{model.fit_audit['trees']} trees/{model.fit_audit['n_features']} feats "
              f"-> shape {pred.shape} MAPE {mape:.3f} "
              f"(reported {reported:.3f}{'' if args.full else ', fast-budget'})")
        assert pred.shape == panel.actual.shape, (pred.shape, panel.actual.shape)
        assert np.all(np.isfinite(pred)) and np.all(pred >= 0.0)
        assert mape < reported + tol, f"MAPE {mape:.3f} exceeds reported+tol"
        if args.full:
            tag = "candB" if mode == "anchor" else "candA"
            variant = "anchor" if mode == "anchor" else "hyb_neutral"
            path = PRED_DIR / f"{tag}_{variant}_{window}_{horizon}.npz"
            if path.exists():
                raw = np.load(path)["pred"].astype(float)
                if mode == "anchor":
                    ref = raw
                else:
                    # candA npz is the ref-level (level_neutral) member; the reported
                    # level_blend member = shape x mix_ref_last1_50 level.
                    origins = C.panel_origins_positions(index, panel)
                    hist = C.histories(power, origins)
                    lv = C.origin_features(hist)[1]
                    level = level_candidates(hist, lv)["mix_ref_last1_50"]
                    ref = raw * (level[:, None] /
                                 np.maximum(raw.mean(axis=1, keepdims=True), 1e-9))
                diff = float(np.max(np.abs(pred - ref)))
                print(f"  exact-repro check vs {path.name}: max|diff|={diff:.4g} "
                      f"rel={diff / max(float(np.mean(np.abs(ref))), 1e-9):.2e}")
                ok &= diff < 1e-2 * max(float(np.mean(np.abs(ref))), 1.0)
            else:
                print(f"  (no saved ref at {path.name})")
        # state roundtrip
        state = model.state_dict()
        clone = ProfileHybridModel.from_state(state)
        pred2 = clone.predict(power, index, panel, hsteps)
        same = bool(np.allclose(pred, pred2, atol=1e-6))
        print(f"  state_dict/from_state roundtrip identical: {same}")
        ok &= same

    print("\nSMOKE:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
