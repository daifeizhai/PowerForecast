"""Scratch 2: verify target alignment + holdout column identity for the
transfer testbed (results/seren_member_fusion_transfer)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STEP = np.timedelta64(15, "m")
POWER = ROOT / "data/processed/standard_inputs/seren/power.parquet"
T = ROOT / "results/seren_member_fusion_transfer"


def power_map() -> dict:
    df = pd.read_parquet(POWER)
    ts = pd.to_datetime(df["timestamp"]).to_numpy().astype("datetime64[ns]")
    vals = df["total_power_kw"].to_numpy(dtype=np.float64)
    return dict(zip(ts.astype("int64"), vals))


def mape(pred, actual, valid):
    keep = valid & np.isfinite(actual) & (np.abs(actual) > 1.0)
    if not keep.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(actual[keep] - pred[keep]) / np.abs(actual[keep])))


def main() -> None:
    pm = power_map()
    fit = np.load(T / "fit_20261124/fit_members.npz")
    for h in ("15min", "4h"):
        o = fit[f"{h}__origins"].astype("datetime64[ns]")
        tg = fit[f"{h}__targets"]
        va = fit[f"{h}__valid"]
        av = fit[f"{h}__available"].astype("datetime64[ns]")
        leads = np.arange(tg.shape[1])
        for shift in (1, 2):
            rule = o[:, None] + (leads[None, :] + shift) * STEP
            print(h, "shift", shift, "avail match", bool(np.all(rule == av)))
        # verify targets from power frame
        lookup = np.vectorize(lambda x: pm.get(int(x), np.nan))(av.astype("int64"))
        ok = np.isfinite(lookup) & np.isfinite(tg)
        diff = np.abs(lookup[ok] - tg[ok])
        print(h, "target check finite pairs", ok.sum(), "maxdiff", diff.max() if ok.any() else None)

    # holdout: reconstruct actuals and match prior metrics file
    hd = np.load(T / "holdout_july09/holdout_members.npz")
    prior = {}
    for line in (T / "scores_july09/test_metrics.csv").read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split(",")
        prior[(parts[0], parts[1])] = float(parts[8])  # MAPE column
    print("prior keys:", list(prior)[:8])
    for h in ("15min", "4h", "24h", "3d"):
        o = hd[f"{h}__origins"].astype("datetime64[ns]")
        pred = hd[f"{h}__predictions"]
        L = pred.shape[1]
        leads = np.arange(L)
        av = o[:, None] + (leads[None, :] + 2) * STEP
        actual = np.vectorize(lambda x: pm.get(int(x), np.nan))(av.astype("int64"))
        valid = np.isfinite(actual)
        maps = [mape(pred[:, :, j], actual, valid) for j in range(pred.shape[2])]
        print(f"--- {h} recomputed col MAPEs:", [round(m, 4) for m in maps])
        print("    prior file values:", {n: round(v, 4) for (hh, n), v in prior.items() if hh == h})


if __name__ == "__main__":
    main()
