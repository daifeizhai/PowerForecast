"""Generate an offline TimesFM member on the frozen dev/august panels.

The production member set for ``hdsf_equal`` is
``[chronos2, tirex2, hdsf_local]``.  Before changing production structure we
must know whether a fourth foundation member (TimesFM, already registered in
``src/prediction/backends.py`` and cached locally) adds anything, especially on
the long horizons.  This probe replays the exact production origin grid through
``ModelInput``/``ForecastInputs`` so the extra member is directly comparable
with the frozen panel members.

Output (one file per window/horizon)::

    results/research/lead_probe/timesfm/<window>/<horizon>.npz
        predictions (O,H) float32 -- TimesFM point forecast for that panel's origins

Usage:
    .venv\\Scripts\\python.exe scripts/research/lead_probe/timesfm_member.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from panel_tools import HORIZONS, load_panel  # noqa: E402
from src.prediction.backends import FoundationModel  # noqa: E402
from src.standardized.data import load_dataset  # noqa: E402
from src.standardized.model_bridge import model_input  # noqa: E402
from src.utils import load_config  # noqa: E402

WINDOWS = {
    "dev_w1": "configs/research/dev2_w1.yaml",
    "dev_w2": "configs/research/dev2_w2.yaml",
    "dev_w3": "configs/research/dev2_w3.yaml",
    "dev_w4": "configs/research/dev2_w4.yaml",
    "dev_w5": "configs/research/dev2_w5.yaml",
    "august": "configs/experiments/standard_acmetrace_v2.yaml",
}

OUT = ROOT / "results" / "research" / "lead_probe" / "timesfm"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for window, config_path in WINDOWS.items():
        target = OUT / window
        target.mkdir(parents=True, exist_ok=True)
        existing = all((target / f"{name}.npz").is_file() for name in HORIZONS)
        if existing:
            print(f"[{window}] skip (all horizons present)", flush=True)
            continue
        try:
            config = load_config(ROOT / config_path)
            frame, meta, _receipt, _cache = load_dataset(config)
            master = load_panel(window, "15min").origins
            origins = pd.DatetimeIndex(master)
            maximum = int(max(config["horizons"].values()))
            inputs = model_input(frame, meta, origins, config)
            backend = inputs._backend_inputs(maximum)
            model = FoundationModel(
                "timesfm",
                weights_cache=config["main"].get("weights_cache", "models/cache"),
                max_horizon=maximum,
                jobs=4,
                context_points=config["context_points"],
                use_past_covariates=False,
            )
            print(f"[{window}] origins={len(origins)} loading timesfm", flush=True)
            prediction = np.asarray(model.predict(backend), dtype=np.float32)
            print(f"[{window}] predicted {prediction.shape}", flush=True)
            index = pd.Index(origins)
            for horizon in HORIZONS:
                panel = load_panel(window, horizon)
                positions = index.get_indexer(pd.DatetimeIndex(panel.origins))
                if (positions < 0).any():
                    raise RuntimeError(f"{window}/{horizon} origin mismatch")
                steps = int(config["horizons"][horizon])
                values = prediction[positions, :steps]
                np.savez_compressed(target / f"{horizon}.npz", predictions=values)
                print(f"[{window}/{horizon}] saved {values.shape}", flush=True)
        except Exception as error:  # noqa: BLE001 - report and continue
            failures.append(f"{window}: {type(error).__name__}: {error}")
            print(f"[{window}] FAILED {type(error).__name__}: {error}", flush=True)
    if failures:
        print("FAILURES:", *failures, sep="\n  ", flush=True)
        return 1
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
