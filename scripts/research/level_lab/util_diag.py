"""Diagnostics: does causal utilization contain information about future window level?

For each dev/august window x horizon, compare the v3 causal level target L with
  target ratio  A / L          (A = actual window mean; the ideal multiplicative level ratio)
and candidate causal ratios:
  raw_gpu   = mean(last 96 avail slots)/mean(last 672 avail slots)   (ts <= origin-30min)
  raw_all   = same over available utilization fields
  aux_gpu   = mean(aux_gpu predicted util over horizon)/mean(last 96 observed gpu)
  aux_all   = same over available aux fields.
Reports level MAPE for L, L*ratio and corr(ratio, A/L).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(HERE))
import panel_tools as pt  # noqa: E402
import levelcorr as LC  # noqa: E402
import stage5_util as S5  # noqa: E402

DEV = S5.DEV
WINDOWS = S5.WINDOWS
HORIZONS = S5.HORIZONS


def level_base(hist, origin_np, steps, horizon):
    rule = S5.RULES[horizon]
    if rule["kind"] == "window":
        return LC.estimate_level(hist, steps, rule["params"])
    levels, _ = LC.estimate_day_levels(hist, origin_np, steps, rule["params"])
    levels = levels[np.isfinite(levels)]
    return float(np.mean(levels)) if levels.size else np.nan


def main() -> None:
    frame = pt.load_power_frame()
    fields_all = [k for k, v in S5.UTIL_FIELDS.items() if v in frame.columns]
    print(f"{'win':7s} {'h':4s} {'lvlMAPE_L':>9s} {'L*raw_gpu':>9s} {'L*raw_all':>9s} "
          f"{'L*aux_gpu':>10s} {'L*aux_all':>10s} {'corr(raw_r)':>11s} {'corr(aux_r)':>11s} "
          f"{'|r-1|raw':>9s} {'|r-1|aux':>9s} {'aux_utilMAPE':>11s}")
    for window in WINDOWS:
        panel_rows = []
        for horizon in HORIZONS:
            panel = pt.load_panel(window, horizon)
            origins_tz = pd.DatetimeIndex(panel.origins).tz_localize("UTC")
            origin_i8 = origins_tz.values.astype("int64")
            idx = frame.index
            pos = idx.get_indexer(origins_tz, method="ffill")
            power = frame["total_power_kw"].to_numpy(np.float64)
            steps = panel.steps
            O = len(origins_tz)
            Ls = np.full(O, np.nan)
            As = np.full(O, np.nan)
            for i, p in enumerate(pos):
                hist = power[max(0, p - 672):p]
                Ls[i] = level_base(hist, origins_tz[i].to_datetime64(), steps, horizon)
                v = panel.valid[i]
                a = panel.actual[i]
                As[i] = float(np.nanmean(a[v])) if np.any(v) else np.nan
            raw_gpu = S5.raw_ratios(frame, origins_tz, ["gpu"])
            raw_all = S5.raw_ratios(frame, origins_tz, fields_all)
            aux_gpu = S5.aux_ratios(panel, frame, origins_tz, ["gpu"], per_piece=False)
            aux_all = S5.aux_ratios(panel, frame, origins_tz, fields_all, per_piece=False)
            m = np.isfinite(Ls) & np.isfinite(As) & (As > 0)
            A, L = As[m], Ls[m]
            tr = A / L

            def lvl_mape(ratio):
                if ratio is None:
                    return 100.0 * float(np.mean(np.abs(L - A) / A))
                r = np.clip(np.where(np.isfinite(ratio[m]), ratio[m], 1.0), 0.85, 1.20)
                return 100.0 * np.mean(np.abs(L * r - A) / A)

            def corr(ratio):
                if ratio is None:
                    return np.nan
                r = np.where(np.isfinite(ratio[m]), ratio[m], 1.0)
                if np.std(r) < 1e-9:
                    return np.nan
                return float(np.corrcoef(r, tr)[0, 1])

            # aux utilization forecast quality: predicted vs actual mean utilization
            aux_names = [n for n in S5.AUX_FIELDS.values() if n in panel.members]
            umape = np.nan
            if aux_names and "gpu_utilization" in frame.columns:
                f_vals = frame["gpu_utilization"].to_numpy(np.float64)
                pred = panel.member("aux_gpu_utilization")
                tgt_vals = np.full((panel.actual.shape[0], steps), np.nan)
                # build actual utilization for target slots from raw frame
                for i, p in enumerate(pos):
                    tgt_vals[i] = f_vals[p:p + steps] if p + steps <= len(f_vals) else np.nan
                mm = np.isfinite(pred) & np.isfinite(tgt_vals)
                if np.any(mm):
                    umape = 100.0 * np.mean(np.abs(pred[mm] - tgt_vals[mm])
                                            / np.clip(np.abs(tgt_vals[mm]), 1e-6, None))
            print(f"{window:7s} {horizon:4s} {lvl_mape(None):9.2f} {lvl_mape(raw_gpu):9.2f} "
                  f"{lvl_mape(raw_all):9.2f} {lvl_mape(aux_gpu):10.2f} {lvl_mape(aux_all):10.2f} "
                  f"{corr(raw_gpu):11.3f} {corr(aux_gpu):11.3f} "
                  f"{np.nanmean(np.abs(raw_gpu[m]-1)):9.3f} {np.nanmean(np.abs(aux_gpu[m]-1)):9.3f} "
                  f"{umape:11.2f}")
            panel_rows.append((horizon, raw_gpu, aux_gpu, L, A, m))
        # mechanism: is the raw 96/672 ratio basically recent momentum already inside L?
        # corr of ratio with (A/L) vs corr with (A/last7)
        del panel_rows


if __name__ == "__main__":
    main()

