"""Stage 1 exploration: regime structure + accuracy of history-only level estimators.

Runs entirely on the raw 15-minute power series + already-completed run
predictions.  No foundation-model inference.

Scoring target for a level estimator at origin t:
    actual window mean = mean(power[t : t+steps])   (steps=96/288)
    error % = |est - actual| / actual * 100
Window MAPE numbers are "level error", directly comparable to probe4.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levellib as L
import panel_local as PL

OUT = Path("results/research/level_lab")
OUT.mkdir(parents=True, exist_ok=True)
STEP = L.STEP
DAY = L.DAY_SLOTS
HORIZONS = {"24h": 96, "3d": 288}

DEV = {
    "dev_w1": ("2023-06-26T00:00:00Z", "2023-07-03T00:00:00Z", "2023-06-19T00:00:00Z"),
    "dev_w2": ("2023-07-03T00:00:00Z", "2023-07-10T00:00:00Z", "2023-06-26T00:00:00Z"),
    "dev_w3": ("2023-07-10T00:00:00Z", "2023-07-17T00:00:00Z", "2023-07-03T00:00:00Z"),
    "dev_w4": ("2023-07-17T00:00:00Z", "2023-07-24T00:00:00Z", "2023-07-10T00:00:00Z"),
    "dev_w5": ("2023-07-24T00:00:00Z", "2023-08-01T00:00:00Z", "2023-07-17T00:00:00Z"),
}
AUGUST = ("2023-08-01T00:00:00Z", "2023-08-09T16:00:00Z", "2023-07-24T00:00:00Z")


def window_dataset(pl: L.PowerLevel, test_start: str, test_end: str,
                   horizon: str, stride: int):
    """Origins on the evaluation grid + actual window means (from raw labels)."""
    steps = HORIZONS[horizon]
    ts = pd.Timestamp(test_start)
    te = pd.Timestamp(test_end)
    assert ts in pl.pos_of_origin, f"origin {ts} off grid"
    p0 = pl.origin_pos(ts)
    # number of labels strictly before ``te`` (works when te is past the end)
    p_te = int(pl.index.searchsorted(pd.Timestamp(te)))
    origins, actual_means = [], []
    p = p0
    while p + steps <= p_te:
        y = pl.power[p:p + steps]
        fin = np.isfinite(y)
        if fin.mean() >= 0.9:
            origins.append(pl.index[p])
            actual_means.append(float(np.mean(y[fin])))
        p += stride
    return pd.DatetimeIndex(origins), np.asarray(actual_means)


def estimator_table(pl: L.PowerLevel, factors: np.ndarray, horizon: str,
                    origins: pd.DatetimeIndex) -> pd.DataFrame:
    steps = HORIZONS[horizon]
    rows = []
    for origin in origins:
        hist = pl.history(origin)
        row = {"origin": origin}
        row["last1"] = pl.est_last_days(hist, 1)
        row["last2"] = pl.est_last_days(hist, 2)
        row["last3"] = pl.est_last_days(hist, 3)
        row["last5"] = pl.est_last_days(hist, 5)
        row["last7"] = pl.est_last_days(hist, 7)
        row["ewma_h2"] = pl.est_ewma_daily(hist, 2)
        row["ewma_h5"] = pl.est_ewma_daily(hist, 5)
        row["trend_d05"] = pl.est_trend(hist, 0.5)
        row["trend_d10"] = pl.est_trend(hist, 1.0)
        row["regime_g02"] = pl.est_regime_blend(hist, 0.02, 1.0)
        row["regime_g05"] = pl.est_regime_blend(hist, 0.05, 1.0)
        row["regime_half"] = pl.est_regime_blend(hist, 0.02, 0.5)
        row["weekday_adj"] = pl.est_weekday_adjusted(origin, steps, factors)
        base3 = row["last3"]
        if np.isfinite(base3):
            back = pd.date_range(pd.Timestamp(origin) - 3 * DAY * STEP,
                                 periods=3 * DAY, freq=STEP)
            comp_hist = float(np.mean(np.exp(factors[back.dayofweek.to_numpy()])))
            fut = pd.date_range(pd.Timestamp(origin), periods=steps, freq=STEP)
            comp_fut = float(np.mean(np.exp(factors[fut.dayofweek.to_numpy()])))
            row["weekday_last3"] = base3 / comp_hist * comp_fut
            base7 = row["last7"]
            back7 = pd.date_range(pd.Timestamp(origin) - 7 * DAY * STEP,
                                  periods=7 * DAY, freq=STEP)
            comp_hist7 = float(np.mean(np.exp(factors[back7.dayofweek.to_numpy()])))
            row["weekday_adj2"] = base7 / comp_hist7 * comp_fut
        else:
            row["weekday_last3"] = np.nan
            row["weekday_adj2"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def level_errors(est_df: pd.DataFrame, actual: np.ndarray) -> dict:
    return {c: L.level_mape(est_df[c].to_numpy(float), actual)
            for c in est_df.columns if c != "origin"}


def apply_sweep(pred: np.ndarray, level_hist: np.ndarray, pred_mean: np.ndarray,
                lam: float, rw: PL.RunWindow, horizon: str) -> float:
    tgt = lam * level_hist + (1.0 - lam) * pred_mean
    p2 = pred.copy()
    for i in range(p2.shape[0]):
        fin = np.isfinite(p2[i])
        cur = float(np.mean(p2[i][fin])) if fin.any() else np.nan
        if cur > 1e-6 and np.isfinite(tgt[i]):
            p2[i][fin] *= tgt[i] / cur
        p2[i] = np.maximum(p2[i], 0.0)
    return rw.mape(horizon, p2)


def diagnose_regime(pl: L.PowerLevel):
    print("=== regime / weekday diagnostics (full sample, understanding only) ===")
    daily = pl.daily.dropna()
    logs = np.log(daily.to_numpy(float))
    dow = daily.index.dayofweek.to_numpy()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    def factors(sl):
        sub, dsub = logs[sl], dow[sl]
        acc = {d: [] for d in range(7)}
        for i in range(len(sub) - 6):
            b = sub[i:i + 7] - np.mean(sub[i:i + 7])
            for j in range(7):
                acc[int(dsub[i + j])].append(b[j])
        g = np.array([np.mean(acc[d]) if acc[d] else 0.0 for d in range(7)])
        return g - g.mean()

    f_all = factors(slice(None))
    f_first = factors(slice(0, len(logs) // 2))
    f_second = factors(slice(len(logs) // 2, None))
    for nm, g in (("all", f_all), ("first", f_first), ("second", f_second)):
        print(f"  weekday log-factor {nm:6s}:",
              {n: round(float(v), 4) for n, v in zip(names, g)})
    for k in (1, 2, 3, 7):
        c = np.corrcoef(daily.to_numpy(float)[k:], daily.to_numpy(float)[:-k])[0, 1]
        print(f"  corr(daily_mean[t], daily_mean[t-{k}]) = {c:.3f}")
    r = np.abs(np.log(daily.to_numpy(float)[1:] / daily.to_numpy(float)[:-1]))
    print(f"  |daily log change|: mean={np.mean(r)*100:.2f}% "
          f"p90={np.percentile(r,90)*100:.2f}% max={np.max(r)*100:.2f}%")
    wk = daily.groupby(daily.index.to_period("W")).agg(["mean", "min", "max"])
    print("  per-week daily mean:")
    for per, row in wk.iterrows():
        print(f"    {per}  mean={row['mean']:.1f}  min={row['min']:.1f}  max={row['max']:.1f}")
    return {"factors_all": [float(v) for v in f_all],
            "factors_first": [float(v) for v in f_first],
            "factors_second": [float(v) for v in f_second]}


def main():
    pl = L.PowerLevel(L.load_power_frame())
    print(f"frame: {len(pl.index)} rows {pl.index[0]} .. {pl.index[-1]}")
    diag = diagnose_regime(pl)

    inventories = PL.dev_run_inventory()
    print("\n=== dev run inventory ===")
    dev_runs: dict[str, PL.RunWindow] = {}
    for name in sorted(inventories):
        for d in inventories[name]:
            print(f"  {name}: {d.name}")
        try:
            dev_runs[name] = PL.load_run(inventories[name][0], name)
        except Exception as exc:  # noqa: BLE001
            print(f"  ({name} load failed: {exc})")
    aug = PL.load_august()
    print(f"  august: {aug.run_dir.name}")

    report = {"regime_diag": diag, "windows": {}}
    for wname, (ts, te, train_end) in list(DEV.items()) + [("august", AUGUST)]:
        is_aug = wname == "august"
        stride = 1 if is_aug else 4
        factors = L.PowerLevel.frozen_weekday_factors(
            pl.power, pl.index, pd.Timestamp("2023-05-14T16:00:00Z"),
            pd.Timestamp(train_end))
        rw = aug if is_aug else dev_runs.get(wname)
        wrep = {"stride": stride, "train_end": train_end,
                "weekday_factors": [float(v) for v in factors]}
        print(f"\n=== {wname}  test {ts} -> {te}  stride={stride*15}min ===")
        for horizon in HORIZONS:
            origins, actual = window_dataset(pl, ts, te, horizon, stride)
            est = estimator_table(pl, factors, horizon, origins)
            errs = level_errors(est, actual)
            wrep[horizon] = {"n_origins": len(origins), "level_mape": errs}
            print(f"  {horizon}: n={len(origins)}  history-only level MAPE%:")
            for k, v in sorted(errs.items(), key=lambda kv: kv[1]):
                print(f"      {k:14s} {v:7.3f}")
            if rw is None:
                print("      (no completed run predictions yet)")
                continue
            pred = rw.array(horizon, "main_equal_weights")
            rw_origins = rw.preds[horizon]["origins"]
            aligned = (len(rw_origins) == len(origins)
                       and np.all(pd.DatetimeIndex(rw_origins) == origins))
            if not aligned:
                print(f"      (origin mismatch run={len(rw_origins)} raw={len(origins)}; "
                      f"skip correction)")
                continue
            pm = np.nanmean(pred, axis=1)
            pm_err = L.level_mape(pm, actual)
            base = rw.mape(horizon, pred)
            wrep[horizon]["pred_mean_main_equal"] = pm_err
            wrep[horizon]["mape_base"] = base
            print(f"      pred_mean(main_equal) level err {pm_err:6.3f}  base MAPE {base:.3f}")
            sweep = {}
            for est_name in est.columns:
                if est_name == "origin":
                    continue
                lh = est[est_name].to_numpy(float)
                sweep[est_name] = {str(lam): apply_sweep(pred, lh, pm, lam, rw, horizon)
                                   for lam in (0.0, 0.25, 0.5, 0.75, 1.0)}
            wrep[horizon]["sweep"] = sweep
            flat = [(v, k, lam) for k, d in sweep.items() for lam, v in d.items()]
            print("      best (est, lam) after rescale:")
            for v, k, lam in sorted(flat)[:6]:
                print(f"        {k:14s} lam={lam:4s} -> {v:7.3f}")
        report["windows"][wname] = wrep

    with open(OUT / "explore_stage1.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False, default=float)
    print(f"\nsaved {OUT / 'explore_stage1.json'}")


if __name__ == "__main__":
    main()
