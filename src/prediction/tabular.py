"""Small lead-conditioned LightGBM: causal history -> all H future points.

Each origin's features are held fixed across the entire prediction horizon;
only lead and the deterministically known UTC calendar vary. No teacher forcing.
"""
from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.contracts import ContractError, ForecastBatch, ForecastInputs
from src.models.interfaces import ModelStatus


def mape_score(actual: Any, predicted: Any, valid: Any, threshold_kw: float) -> dict:
    y, p, mask = np.asarray(actual, float), np.asarray(predicted, float), np.asarray(valid, bool)
    if y.shape != p.shape or y.shape != mask.shape or not np.isfinite(threshold_kw) or threshold_kw < 0:
        raise ContractError("Invalid MAPE shapes/threshold")
    eligible = mask & np.isfinite(y)
    if not np.isfinite(p[eligible]).all():
        raise ContractError("Nonfinite predictions may not silently remove evaluation points")
    keep = eligible & (np.abs(y) > threshold_kw)
    return {"MAPE": float(100 * np.mean(np.abs(y[keep] - p[keep]) / np.abs(y[keep]))) if keep.any() else None,
            "n_valid": int(eligible.sum()), "mape_n": int(keep.sum()),
            "mape_excluded": int(eligible.sum() - keep.sum()), "mape_threshold_kw": threshold_kw}


def last_observed(inputs: ForecastInputs) -> np.ndarray:
    mask = inputs.past_power_valid & np.isfinite(inputs.past_power_kw)
    if not mask.any(axis=1).all():
        raise ContractError("No available historical power")
    positions = np.where(mask, np.arange(mask.shape[1]), -1).max(axis=1)
    return inputs.past_power_kw[np.arange(len(mask)), positions]


def history_features(inputs: ForecastInputs, selected: Sequence[str], lags: Sequence[int],
                     rolling: Sequence[int]) -> tuple[np.ndarray, list[str]]:
    if max([*lags, *rolling]) > inputs.context_length or min([*lags, *rolling]) < 1:
        raise ContractError("Lag/rolling window outside supplied context")
    blocks, names = [], []
    fields = [("power_kw", np.where(inputs.past_power_valid, inputs.past_power_kw, np.nan))]
    for name in selected:
        if name not in inputs.covariate_names:
            raise ContractError(f"Missing feature {name}")
        j = inputs.covariate_names.index(name)
        fields.append((name, np.where(inputs.past_covariate_mask[:, :, j], inputs.past_covariates[:, :, j], np.nan)))
    for name, values in fields:
        for lag in lags:
            blocks.append(values[:, -lag]); names.append(f"{name}__lag_{lag}")
        for width in rolling:
            window = values[:, -width:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-missing remains NaN
                mean, std = np.nanmean(window, axis=1), np.nanstd(window, axis=1)
            for suffix, array in (("mean", mean), ("std", std),
                                  ("observed_fraction", np.isfinite(window).mean(axis=1))):
                blocks.append(array); names.append(f"{name}__{suffix}_{width}")
        blocks.append(values[:, -2] - values[:, -5]); names.append(f"{name}__delta_3")
    # Power level and staleness are available to A, B and C alike.
    blocks.append(last_observed(inputs)); names.append("power_kw__last_observed")
    observed = inputs.past_power_valid
    positions = np.where(observed, np.arange(inputs.context_length), -1).max(axis=1)
    blocks.append(inputs.context_length - positions); names.append("power_kw__age_slots")
    return np.column_stack(blocks), names


class ResidualTreeRegressor:
    name = "acmetrace_lightgbm"
    requires_fit = True
    status = ModelStatus.IMPLEMENTED
    version = "1.0.0"

    def __init__(self, features: Sequence[str] = (), lags: Sequence[int] = (2, 3, 5, 9, 17, 33, 49, 96),
                 rolling: Sequence[int] = (4, 16, 96), threshold_kw: float = 1.0,
                 seed: int = 20261030, tree_params: dict | None = None) -> None:
        self.params = {"features": list(features), "lags": list(lags), "rolling": list(rolling),
                       "threshold_kw": threshold_kw, "seed": seed, "tree_params": dict(tree_params or {})}
        self.booster = None
        self.feature_names: list[str] = []

    def design(self, inputs: ForecastInputs) -> tuple[np.ndarray, list[str]]:
        base, names = history_features(inputs, self.params["features"], self.params["lags"], self.params["rolling"])
        b, h = inputs.batch_size, inputs.horizon
        targets = pd.DatetimeIndex(inputs.target_timestamps.ravel())
        slots = targets.hour.to_numpy() * 4 + targets.minute.to_numpy() / 15
        weekday = targets.dayofweek.to_numpy()
        lead = np.tile(np.arange(1, h + 1), b)
        known = np.column_stack([lead, np.sin(2*np.pi*slots/96), np.cos(2*np.pi*slots/96),
                                 np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7)])
        return np.column_stack([np.repeat(base, h, axis=0), known]), names + ["lead", "utc_slot_sin", "utc_slot_cos", "utc_week_sin", "utc_week_cos"]

    def fit(self, batch: ForecastBatch) -> "ResidualTreeRegressor":
        import lightgbm as lgb
        if not isinstance(batch, ForecastBatch):
            raise ContractError("Supervised fit requires ForecastBatch")
        x, names = self.design(batch.inputs)
        truth = batch.targets_kw.ravel()
        keep = batch.target_valid_mask.ravel() & np.isfinite(truth) & (np.abs(truth) > self.params["threshold_kw"])
        if keep.sum() < 32:
            raise ContractError("Insufficient valid supervised points")
        reference = np.repeat(last_observed(batch.inputs), batch.inputs.horizon)
        # Weighted absolute loss equals MAPE up to a constant; predict residual kW.
        parameters = {"objective": "regression_l1", "metric": "None", "verbosity": -1,
                      "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 80,
                      "lambda_l2": 10.0, "feature_fraction": 1.0, "num_threads": 4,
                      "deterministic": True, "force_col_wise": True, "seed": self.params["seed"]}
        parameters.update(self.params["tree_params"])
        rounds = int(parameters.pop("num_boost_round", 120))
        weights = 1 / np.abs(truth[keep])
        weights /= weights.mean()
        dataset = lgb.Dataset(x[keep], label=truth[keep]-reference[keep], weight=weights, feature_name=names)
        self.booster = lgb.train(parameters, dataset, num_boost_round=rounds)
        self.feature_names = names
        return self

    def predict(self, inputs: ForecastInputs) -> np.ndarray:
        if not isinstance(inputs, ForecastInputs) or self.booster is None:
            raise ContractError("Prediction requires ForecastInputs and a fitted/frozen booster")
        x, names = self.design(inputs)
        if names != self.feature_names:
            raise ContractError("Frozen feature order mismatch")
        delta = self.booster.predict(x, num_threads=4).reshape(inputs.batch_size, inputs.horizon)
        output = delta + last_observed(inputs)[:, None]
        if not np.isfinite(output).all():
            raise ContractError("Nonfinite LightGBM output")
        return output

    def describe(self) -> dict:
        return {"name": self.name, "status": self.status.value, "version": self.version,
                "requires_fit": True, "params": self.params,
                "strategy": "direct lead-conditioned residual; no future observed covariates",
                "normalization": "none; tree splits, native NaN routing plus observed fractions"}

    def state_dict(self) -> dict:
        if self.booster is None:
            raise ContractError("Cannot freeze an unfitted model")
        return {**self.describe(), "feature_names": self.feature_names, "booster": self.booster.model_to_string()}

    def load_state_dict(self, state: dict) -> None:
        import lightgbm as lgb
        if state["version"] != self.version or state["params"] != self.params:
            raise ContractError("Incompatible model state")
        self.booster = lgb.Booster(model_str=state["booster"])
        self.feature_names = list(state["feature_names"])

    def importance(self) -> pd.DataFrame:
        gain = self.booster.feature_importance(importance_type="gain")
        return pd.DataFrame({"feature": self.feature_names, "gain": gain,
                             "gain_fraction": gain / max(float(gain.sum()), 1e-12)})
