"""Sanity check: how hard are the dev windows with pure-history baselines?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from explore_simple import build_simple_members  # noqa: E402

power, index = C.load_power_series()
for w in ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5", "august"]:
    pan = C.load_panel(w, "24h")
    o = C.panel_origins_positions(index, pan)
    hist = C.histories(power, o)
    fo, ref, _ = C.origin_features(hist)
    H = 96
    leads = np.tile(np.arange(H), (len(o), 1))
    refm = C.mape_arrays(pan.actual, np.repeat(ref[:, None], H, 1), pan.valid)
    pers = C.mape_arrays(pan.actual, np.repeat(hist[:, 0:1], H, 1), pan.valid)
    mem = build_simple_members(hist, np.arange(H), ref, len(o))
    p6 = C.mape_arrays(pan.actual, mem["prof6_blend"], pan.valid)
    print(f"{w}: n={len(o)} main={pan.mape(pan.member('main_equal_weights')):.3f} "
          f"hdsf={pan.mape(pan.member('hdsf')):.3f} ref_flat={refm:.3f} "
          f"pers={pers:.3f} prof6={p6:.3f} local={pan.mape(pan.member('hdsf_local')):.3f}")
