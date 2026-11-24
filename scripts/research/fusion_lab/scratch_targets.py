"""Scratch: verify how to recover holdout targets for the transfer testbed.

fit_members.npz has targets/valid.  holdout_members.npz does not.  We need the
production alignment rule (target time = origin + (lead+1)*15min) to rebuild
actuals from the standard power frame.  Verify the rule on fit_members (which
has both), then apply it to the holdout origins.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STEP = np.timedelta64(15, "m")
POWER = ROOT / "data/processed/standard_inputs/seren/power.parquet"
T = ROOT / "results/seren_member_fusion_transfer"


def load_power() -> pd.DataFrame:
    df = pd.read_parquet(POWER)
    print("power frame columns:", list(df.columns), "shape", df.shape)
    return df


def main() -> None:
    df = load_power()
    # figure out time column
    tcol = None
    for cand in ("timestamp", "time", "datetime", "slot"):
        if cand in df.columns:
            tcol = cand
            break
    print("time col:", tcol, "index:", df.index[:3].tolist(), df.index.dtype)
    fit = np.load(T / "fit_20261124/fit_members.npz")
    for h in ("15min", "4h", "24h", "3d"):
        origins = fit[f"{h}__origins"]
        targets = fit[f"{h}__targets"]
        valid = fit[f"{h}__valid"]
        avail = fit[f"{h}__available"]
        pred = fit[f"{h}__predictions"]
        print(f"--- {h}: origins {origins[0]} -> {origins[-1]} n={len(origins)}, "
              f"avail[0,0]={avail[0,0]}, pred {pred.shape}")
        # rule: target time = origin + (lead+1)*15min
        leads = np.arange(targets.shape[1])
        rule = origins[:, None].astype("datetime64[ns]") + (leads[None, :] + 1) * STEP
        print("   rule==available:", bool(np.all(rule == avail)),
              " maxdiff:", np.max(np.abs(rule - avail)))
        # try lead*15min
        rule0 = origins[:, None].astype("datetime64[ns]") + leads[None, :] * STEP
        print("   lead-only rule match:", bool(np.all(rule0 == avail)))
    # check holdout origins ranges
    for w in ("holdout_july09", "holdout_july24"):
        hd = np.load(T / w / "holdout_members.npz")
        for h in ("15min", "4h", "24h", "3d"):
            o = hd[f"{h}__origins"]
            print(w, h, "origins", o[0], "->", o[-1], "n", len(o),
                  "| prediction shape", hd[f"{h}__predictions"].shape)
    print("fit file members order unknown; holdout 7 cols expected =",
          ["chronos2", "tirex2", "hdsf_local", "main_equal_weights",
           "hdsf_equal_weights", "hdsf_global_weights", "hdsf"])
    print(df.head(3))


if __name__ == "__main__":
    main()
