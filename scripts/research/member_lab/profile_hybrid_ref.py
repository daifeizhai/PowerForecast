"""Reference implementation of the ``profile_hybrid`` member (see REPORT.md §7).

This is the *importable, reproducible* form of the two winning candidates:

  - mode="anchor"      -> short horizons (15min): forecast = last_observed * (1+GBM delta)
                           (structurally anchored at the observed level; no free level)
  - mode="level_blend" -> 24h: profile-shape baseline + GBM residual, then the per-origin
                           window mean is re-anchored to a causal level estimate
                           (level_mode, default 0.5*ref + 0.5*last_observed).

Dependencies: numpy + lightgbm only (no new third-party deps, no node-pool dependency).
It reuses the pure-numpy research helpers in this directory (``common.py``,
``gbm_v2.py``) so that the numbers reproduce the REPORT exactly. For production
integration, port those helpers verbatim into ``src/prediction/backends.py`` next to
``TreeModel``; they have no dependency on member_lab state. ``REPORT.md §7`` gives the
class signature / config keys / bundle state fields / training.py change points.

Smoke test: ``.venv\\Scripts\\python.exe scripts/research/member_lab/smoke_ref.py``

Note: this file is *research-side* (writes nothing, imports only). It never sees test
labels; ``fit_compact`` uses labels strictly before ``cutoff_pos``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import gbm_v2 as G  # noqa: E402

# Reported configurations (REPORT.md §2 / §4); overridable through __init__.
ANCHOR_TREE = {"num_leaves": 15, "min_data_in_leaf": 150, "learning_rate": 0.05}
LEVEL_TREE = {"num_leaves": 15, "min_data_in_leaf": 150, "learning_rate": 0.05}

DEFAULT_LEVEL_MODE = "mix_ref_last1_50"


def level_candidates(hist: np.ndarray, ref: np.ndarray) -> dict[str, np.ndarray]:
    """Causal level estimates available at the origin (same as level_variants.py)."""
    blk = C.level_block(hist)
    lev96 = blk[:, 0]
    lev288 = C._quiet_nan(np.nanmean, blk[:, :3], axis=1)
    lev672 = C._quiet_nan(np.nanmean, blk, axis=1)
    last1 = hist[:, 0]
    return {
        "ref": ref,
        "last1": last1,
        "lev96": lev96,
        "lev288": lev288,
        "lev672": lev672,
        "mix_ref_last1_50": 0.5 * (ref + last1),
        "mix_ref_last1_25": 0.75 * ref + 0.25 * last1,
        "mix_ref_last1_75": 0.25 * ref + 0.75 * last1,
        "mix_ref_last1_lev96": (ref + lev96 + last1) / 3.0,
    }


class ProfileHybridModel:
    """Level-neutral causal member: structural baseline + LightGBM residual.

    kind = "profile_hybrid"

    mode="anchor"      : base = last observed value (15min; 4h tested and rejected)
    mode="level_blend" : base = ref_level * robust daily-profile ratio, GBM residual,
                         then window mean := causal level estimate (24h; 3d tested lite
                         and rejected for production).

    fit uses only history/labels strictly before ``cutoff_pos`` (causal).
    """

    kind = "profile_hybrid"

    def __init__(
        self,
        mode: str = "anchor",                    # "anchor" | "level_blend"
        level_mode: str = DEFAULT_LEVEL_MODE,    # used by mode="level_blend"
        tree_params: dict[str, Any] | None = None,
        seed: int = 20261124,                    # gbm_v2 default (reproduces REPORT)
        threshold_kw: float = 1.0,
        context_points: int = C.CONTEXT,
        max_pairs: int = 280_000,
        rounds: int = 240,
        target_clip: tuple[float, float] = (-0.95, 4.0),
        enriched: bool = True,
    ) -> None:
        if mode not in ("anchor", "level_blend"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.level_mode = level_mode
        self.tree_params = dict(tree_params or
                                (ANCHOR_TREE if mode == "anchor" else LEVEL_TREE))
        self.seed = int(seed)
        self.threshold_kw = float(threshold_kw)
        self.context_points = int(context_points)
        self.max_pairs = int(max_pairs)
        self.rounds = int(rounds)
        self.target_clip = (float(target_clip[0]), float(target_clip[1]))
        self.enriched = bool(enriched)
        self.booster = None
        self.feature_names: list[str] = []
        self.fit_audit: dict[str, Any] = {}

    # -- variant plumbing -------------------------------------------------- #
    def variant(self) -> dict:
        """gbm_v2 variant dict equivalent to this member configuration."""
        if self.mode == "anchor":
            return dict(use_nodes=False, transform="lastobs", weights="mape",
                        recent_tau=None, max_pairs=self.max_pairs,
                        rounds=self.rounds, level_neutral=False,
                        enrich=self.enriched, params=dict(self.tree_params))
        return dict(use_nodes=False, transform="resid", weights="mape",
                    recent_tau=None, max_pairs=self.max_pairs,
                    rounds=self.rounds, level_neutral=True,
                    enrich=self.enriched, params=dict(self.tree_params))

    # -- fit --------------------------------------------------------------- #
    def fit_compact(self, power: np.ndarray, index, cutoff_pos: int,
                    horizon: int) -> "ProfileHybridModel":
        """Fit from a causal power series. ``horizon`` is in points (1/16/96/288)."""
        variant = self.variant()
        x, y, w, names = G.assemble_training(power, index, int(cutoff_pos), int(horizon),
                                             variant, seed=self.seed, verbose=False)
        self.booster = G.fit_v2(x, y, w, names, variant, seed=self.seed)
        self.feature_names = list(names)
        self.fit_audit = {"n_pairs": int(len(y)), "n_features": int(len(names)),
                          "cutoff_pos": int(cutoff_pos), "horizon": int(horizon),
                          "transform": variant["transform"], "mode": self.mode,
                          "level_mode": self.level_mode,
                          "max_pairs": self.max_pairs, "rounds": self.rounds,
                          "trees": int(self.booster.num_trees())}
        return self

    # convenience alias used by the production trainer (see REPORT §7.2)
    def fit_batches(self, power_or_batches, index=None, cutoff_pos=None,
                    horizon=None) -> "ProfileHybridModel":
        if index is None or cutoff_pos is None or horizon is None:
            raise TypeError("fit_batches expects (power, index, cutoff_pos, horizon) "
                            "in this reference wrapper; production wiring is REPORT §7.2")
        return self.fit_compact(power_or_batches, index, cutoff_pos, horizon)

    # -- predict ----------------------------------------------------------- #
    def _origins(self, panel_or_origins, index=None):
        """Return (grid positions, origin timestamps) for a Panel or positions."""
        if hasattr(panel_or_origins, "origins"):
            if index is None:
                raise TypeError("index required when passing a Panel")
            ts = np.asarray(panel_or_origins.origins)
            return C.positions_of(index, ts), ts
        pos = np.asarray(panel_or_origins, dtype=int)
        return pos, (index[pos] if index is not None else pos)

    def predict(self, power: np.ndarray, index, panel_or_origins,
                horizon: int) -> np.ndarray:
        """Return float [n_origins, horizon] forecasts, non-negative, finite."""
        if self.booster is None:
            raise RuntimeError("call fit_compact(...) first")
        positions, origin_ts = self._origins(panel_or_origins, index)
        H = int(horizon)
        adapter = SimpleNamespace(origins=origin_ts,
                                  predictions=np.zeros((len(positions), H)))
        out = G.predict_on_panel(self.booster, power, index, adapter, self.variant())
        # clip to the reported prediction range and re-anchor the level (shape-only part)
        out = np.clip(out, 0.0, None)
        if self.mode == "level_blend":
            hist = C.histories(power, positions)
            ref = C.origin_features(hist)[1]
            levels = level_candidates(hist, ref)
            if self.level_mode not in levels:
                raise ValueError(f"unknown level_mode {self.level_mode!r}; "
                                 f"choose from {sorted(levels)}")
            level = levels[self.level_mode]
            win_mean = np.nanmean(out, axis=1, keepdims=True)
            out = out * (level[:, None] / np.maximum(win_mean, 1e-9))
        return np.maximum(out, 0.0)

    # -- persistence ------------------------------------------------------- #
    def state_dict(self) -> dict[str, Any]:
        if self.booster is None:
            raise RuntimeError("cannot serialize an unfit model")
        return {
            "kind": self.kind,
            "params": {"mode": self.mode, "level_mode": self.level_mode,
                       "tree_params": self.tree_params, "seed": self.seed,
                       "threshold_kw": self.threshold_kw,
                       "context_points": self.context_points,
                       "max_pairs": self.max_pairs, "rounds": self.rounds,
                       "target_clip": list(self.target_clip),
                       "enriched": self.enriched},
            "booster": self.booster.model_to_string(),
            "feature_names": list(self.feature_names),
            "fit_audit": dict(self.fit_audit),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "ProfileHybridModel":
        import lightgbm as lgb

        params = dict(state["params"])
        params["target_clip"] = tuple(params.get("target_clip", (-0.95, 4.0)))
        model = cls(**params)
        model.booster = lgb.Booster(model_str=state["booster"])
        model.feature_names = list(state.get("feature_names", []))
        model.fit_audit = dict(state.get("fit_audit", {}))
        return model

    def risk(self, inputs=None) -> dict[str, float]:
        """Cheap diagnostic used by the HDSF gate; no extra data needed."""
        return {"fallback": 0.0, "history_only": 1.0,
                "threshold_kw": self.threshold_kw}
