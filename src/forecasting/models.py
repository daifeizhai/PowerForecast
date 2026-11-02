"""Portable CPU models, a learned jump expert, and optional offline foundations."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError, ForecastBatch, ForecastInputs
from src.models.acmetrace_multivariate import AcmeTraceLightGBM, last_observed
from src.models.acmetrace_multivariate import history_features
from src.utils import config_digest

MODEL_REGISTRY = {
    "persistence": "CPU last available power",
    "seasonal": "CPU previous-day same-slot power",
    "lightgbm": "CPU multivariate residual tree model",
    "jump_expert": "CPU learned change gate and change-weighted expert",
    "tcn": "full multivariate sequence; CPU inference, optional NVIDIA training",
    "node_tcn": "shared minute node encoder + cluster TCN; node-power auxiliary supervision",
    "chronos2": "offline Chronos-2 with past-only multivariate covariates",
    "tirex2": "offline TiRex-2; past-only covariates and optional output-head adaptation",
    "timesfm": "offline TimesFM 2.5 historical-power forecaster",
}


def foundation_forecast_identity(model, horizon, context):
    """Cache only genuinely identical weights, fields and frozen horizons."""
    maximum = max(int(horizon), int(model.max_horizon))
    state = model.state_dict()
    state["context_points"] = context
    return maximum, config_digest({"model": state, "forecast_horizon": maximum})


def finite_history(inputs: ForecastInputs) -> np.ndarray:
    """Only information already inside each origin's permitted history is used."""
    rows = []
    for values, mask in zip(inputs.past_power_kw, inputs.past_power_valid):
        x = np.where(mask, values, np.nan).copy()
        valid = np.flatnonzero(np.isfinite(x))
        if not len(valid):
            raise ContractError("No historical power")
        # Leading padding uses the first known in-context observation; no target is read.
        x[:valid[0]] = x[valid[0]]
        for i in range(valid[0]+1, len(x)):
            if not np.isfinite(x[i]): x[i] = x[i-1]
        rows.append(x)
    return np.asarray(rows)


class ProfileModel:
    def __init__(self, kind="persistence"):
        self.kind = kind
    def predict(self, inputs):
        if self.kind == "persistence":
            return np.repeat(last_observed(inputs)[:, None], inputs.horizon, axis=1)
        history = finite_history(inputs)
        # Account for reporting delay: missing last historical bins do not become new truth.
        profile = history[:, -96:]
        return np.tile(profile, (1, int(np.ceil(inputs.horizon/96))))[:, :inputs.horizon]
    def state_dict(self): return {"kind": self.kind}


class TreeModel:
    def __init__(self, features, lags, rolling, tree_params=None, seed=20261030, threshold_kw=1.0,
                 jump=False, ramp_threshold_kw=40.0, jump_mix=1.0, ramp_threshold_fraction=None):
        self.kind = "jump_expert" if jump else "lightgbm"
        self.params = {"features": list(features), "lags": list(lags), "rolling": list(rolling),
                       "tree_params": dict(tree_params or {}), "seed": seed, "threshold_kw": threshold_kw,
                       "jump": jump, "ramp_threshold_kw": float(ramp_threshold_kw), "jump_mix": jump_mix,
                       "ramp_threshold_fraction": ramp_threshold_fraction}
        self.base = AcmeTraceLightGBM(features=features, lags=lags, rolling=rolling,
                                     tree_params=tree_params, seed=seed, threshold_kw=threshold_kw)
        self.expert = None; self.gate = None

    def fit(self, batch: ForecastBatch):
        summary, names = self.summary(batch.inputs)
        return self.fit_compact({"summary": summary.astype("float32"), "names": names,
                                "targets": batch.targets_kw, "valid": batch.target_valid_mask,
                                "timestamps": batch.inputs.target_timestamps, "anchor": last_observed(batch.inputs)})

    def fit_compact(self, data, max_pairs=180000):
        """Use every origin while rotating redundant lead pairs, with bounded RAM.

        All unique training timestamps and lead positions remain eligible; no
        array of [origins * 288 * full-history] is materialized.
        """
        import lightgbm as lgb
        y_all = data["targets"]; n, h = y_all.shape
        k = min(h, max(1, max_pairs//max(n, 1)))
        rng = np.random.default_rng(self.params["seed"])
        lead_ids = np.tile(np.arange(h), (n, 1)) if k == h else np.stack([
            np.sort(np.r_[0, rng.choice(np.arange(1, h), k-1, replace=False)]) for _ in range(n)])
        row_ids = np.repeat(np.arange(n), k); flat_leads = lead_ids.ravel()
        targets_time = pd.DatetimeIndex(data["timestamps"][row_ids, flat_leads])
        slots = targets_time.hour.to_numpy()*4 + targets_time.minute.to_numpy()/15
        weekday = targets_time.dayofweek.to_numpy()
        known = np.column_stack([flat_leads+1, np.sin(2*np.pi*slots/96), np.cos(2*np.pi*slots/96),
                                 np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7)]).astype("float32")
        x = np.column_stack([data["summary"][row_ids], known]).astype("float32", copy=False)
        names = data["names"] + ["lead", "utc_slot_sin", "utc_slot_cos", "utc_week_sin", "utc_week_cos"]
        y = y_all[row_ids, flat_leads]
        keep = data["valid"][row_ids, flat_leads] & np.isfinite(y) & (np.abs(y) > self.params["threshold_kw"])
        anchor = data["anchor"][row_ids]
        delta = (y - anchor)/np.maximum(np.abs(anchor), self.params["threshold_kw"])
        if self.params["ramp_threshold_fraction"] is None:
            self.params["ramp_threshold_fraction"] = self.params["ramp_threshold_kw"]/max(float(np.median(np.abs(anchor))), 1)
        event = (np.abs(delta[keep]) >= self.params["ramp_threshold_fraction"]).astype(float)
        weights = np.abs(anchor[keep])/np.abs(y[keep]); weights /= weights.mean()
        p = dict(self.params["tree_params"])
        rounds = min(int(p.pop("num_boost_round", 100)), 160)
        common = {"verbosity": -1, "num_threads": 4, "learning_rate": 0.05,
                  "deterministic": True, "force_col_wise": True, "seed": self.params["seed"],
                  "num_leaves": 7, "min_data_in_leaf": 80, "lambda_l2": 20.0, **p}
        self.base.booster = lgb.train({**common, "objective": "regression_l1", "metric": "None"},
            lgb.Dataset(x[keep], label=delta[keep], weight=weights, feature_name=names), num_boost_round=rounds)
        self.base.feature_names = names
        self.fit_audit = {"origins": n, "horizon": h, "all_pairs": int(n*h), "used_pairs": int(keep.sum()),
                          "all_origins_retained": True, "lead_sampling": "all" if k == h else "fixed-seed rotated pairs; lead 1 always included"}
        if not self.params["jump"]: return self
        self.expert = lgb.train({**common, "objective": "regression_l1", "metric": "None"},
            lgb.Dataset(x[keep], label=delta[keep], weight=weights*(1+3*event), feature_name=names), num_boost_round=rounds)
        self.gate = lgb.train({**common, "objective": "binary", "metric": "None"},
            lgb.Dataset(x[keep], label=event, feature_name=names), num_boost_round=rounds)
        return self

    def predict(self, inputs):
        x = self.design(inputs)
        anchor = last_observed(inputs)[:, None]
        normal = anchor*(1+self.base.booster.predict(x, num_threads=4).reshape(inputs.batch_size, inputs.horizon))
        if self.gate is None: return normal
        probability = self.gate.predict(x, num_threads=4).reshape(normal.shape)
        expert = anchor*(1+self.expert.predict(x, num_threads=4).reshape(normal.shape))
        return normal + self.params["jump_mix"]*probability*(expert-normal)

    def summary(self, inputs):
        values, names = history_features(inputs, self.params["features"], self.params["lags"], self.params["rolling"])
        reference = np.maximum(np.abs(last_observed(inputs)), self.params["threshold_kw"])
        for j, name in enumerate(names):
            field = name.split("__")[0]
            if (field == "power_kw" or field.endswith("_kw")) and "observed_fraction" not in name and "age_slots" not in name:
                values[:, j] /= reference
        return values.astype("float32"), names

    def design(self, inputs):
        values, names = self.summary(inputs)
        times = pd.DatetimeIndex(inputs.target_timestamps.ravel())
        slots = times.hour.to_numpy()*4 + times.minute.to_numpy()/15
        day = times.dayofweek.to_numpy()
        known = np.column_stack([np.tile(np.arange(1, inputs.horizon+1), inputs.batch_size),
                                 np.sin(2*np.pi*slots/96), np.cos(2*np.pi*slots/96),
                                 np.sin(2*np.pi*day/7), np.cos(2*np.pi*day/7)]).astype("float32")
        return np.column_stack([np.repeat(values, inputs.horizon, axis=0), known])

    def risk(self, inputs):
        if self.gate is None: return np.zeros((inputs.batch_size, inputs.horizon))
        x = self.design(inputs)
        return self.gate.predict(x, num_threads=4).reshape(inputs.batch_size, inputs.horizon)

    def state_dict(self):
        return {"kind": self.kind, "params": self.params, "base": self.base.state_dict(),
                "gate": self.gate.model_to_string() if self.gate else None,
                "expert": self.expert.model_to_string() if self.expert else None,
                "fit_audit": getattr(self, "fit_audit", {})}

    @classmethod
    def from_state(cls, state):
        import lightgbm as lgb
        model = cls(**state["params"]); model.base.load_state_dict(state["base"])
        if state["gate"]:
            model.gate = lgb.Booster(model_str=state["gate"])
            model.expert = lgb.Booster(model_str=state["expert"])
        return model


class FoundationModel:
    """All weights local; frozen max-horizon prefix policy is recorded in bundles."""
    def __init__(self, kind, weights_cache=None, checkpoint=None, features=(), max_horizon=288, jobs=4, context_points=None,
                 use_past_covariates=True, inference_options=None):
        self.kind, self.features, self.max_horizon = kind, tuple(features), int(max_horizon)
        self.jobs = jobs; self.model = None
        self.context_points = context_points
        self.use_past_covariates = bool(use_past_covariates)
        self.inference_options = dict(inference_options or {})
        if checkpoint:
            self.checkpoint = str(Path(checkpoint).resolve())
        else:
            from src.models.foundation.offline import resolve_checkpoint
            ids = {"chronos2": ("amazon/chronos-2", ("config.json", "model.safetensors")),
                   "tirex2": ("NX-AI/TiRex-2", ("model-config.yaml", "model.ckpt")),
                   "timesfm": ("google/timesfm-2.5-200m-pytorch", ("config.json", "model.safetensors"))}
            model_id, files = ids[kind]
            self.checkpoint = resolve_checkpoint(model_id, weights_cache, files, allow_download=False).snapshot_dir

    def load(self):
        if self.model is not None: return
        import torch
        torch.set_num_threads(self.jobs)
        if self.kind == "chronos2":
            from chronos import Chronos2Pipeline
            self.model = Chronos2Pipeline.from_pretrained(str(self.checkpoint), device_map="cpu", dtype=torch.float32, local_files_only=True)
        elif self.kind == "tirex2":
            import tirex2
            self.model = tirex2.load_model(str(self.checkpoint), device="cpu", use_flex_attention=False, compile=False)
        elif self.kind == "timesfm":
            import timesfm
            self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(self.checkpoint), local_files_only=True, torch_compile=False)
            self.model.compile(timesfm.ForecastConfig(max_context=self.context_points or 2048, max_horizon=self.max_horizon,
                               normalize_inputs=True, per_core_batch_size=8, use_continuous_quantile_head=False))

    def predict(self, inputs):
        import torch
        if self.context_points is None: self.context_points = inputs.context_length
        self.load()
        history = finite_history(inputs)
        h = max(inputs.horizon, self.max_horizon)
        with torch.inference_mode():
            if self.kind == "chronos2":
                rows = []
                for i, y in enumerate(history):
                    cov = {n: np.where(inputs.past_covariate_mask[i, :, inputs.covariate_names.index(n)],
                                      inputs.past_covariates[i, :, inputs.covariate_names.index(n)], np.nan).astype(np.float32)
                           for n in self.features if n in inputs.covariate_names}
                    rows.append({"target": y.astype(np.float32), "past_covariates": cov})
                q, _ = self.model.predict_quantiles(rows, prediction_length=h, quantile_levels=[0.5],
                            context_length=inputs.context_length, batch_size=32, cross_learning=False)
                out = np.stack([v.detach().cpu().numpy()[0, :, 0] for v in q])
            elif self.kind == "tirex2":
                from tirex2 import TimeseriesType
                covariates = []
                for i in range(len(history)):
                    names = [n for n in self.features if n in inputs.covariate_names] if self.use_past_covariates else []
                    values = [np.where(inputs.past_covariate_mask[i, :, inputs.covariate_names.index(n)],
                                       inputs.past_covariates[i, :, inputs.covariate_names.index(n)], np.nan) for n in names]
                    covariates.append(torch.tensor(np.asarray(values), dtype=torch.float32) if values else None)
                series = [TimeseriesType(target=torch.tensor(y, dtype=torch.float32).unsqueeze(0),
                                         past_covariates=covariates[i], future_covariates=None) for i, y in enumerate(history)]
                # Windows CPU deployment must not depend on a local C++ compiler.
                with torch.compiler.set_stance("force_eager"):
                    outputs = self.model.forecast(series, prediction_length=h, output_type="numpy", batch_size=8, **self.inference_options)
                levels = np.asarray(self.model.quantiles.detach().cpu(), float)
                median = np.flatnonzero(np.isclose(levels, .5))
                if len(median) != 1: raise ContractError("TiRex checkpoint needs exactly one median quantile")
                out = np.stack([np.asarray(q)[0, int(median[0]), :] for q in outputs])
            else:
                point, _ = self.model.forecast(horizon=h, inputs=[y for y in history])
                out = np.asarray(point)
        out = np.asarray(out[:, :inputs.horizon], float)
        if out.shape != (inputs.batch_size, inputs.horizon) or not np.isfinite(out).all():
            raise ContractError(f"Invalid {self.kind} output {out.shape}")
        return out

    def state_dict(self):
        return {"kind": self.kind, "checkpoint": str(self.checkpoint), "features": list(self.features),
                "max_horizon": self.max_horizon, "jobs": self.jobs,
                "context_points": self.context_points,
                "use_past_covariates": self.use_past_covariates,
                "inference_options": self.inference_options,
                "prediction_policy": "frozen maximum-horizon forecast, return requested prefix"}


def restore_model(state: dict):
    kind = state["kind"]
    if kind in ("persistence", "seasonal"): return ProfileModel(kind)
    if kind in ("lightgbm", "jump_expert"): return TreeModel.from_state(state)
    if kind == "tcn":
        from src.forecasting.sequence import SequenceModel
        return SequenceModel.from_state(state)
    if kind == "node_tcn":
        from src.forecasting.node_sequence import NodeSequenceModel
        return NodeSequenceModel.from_state(state)
    if kind in ("chronos2", "tirex2", "timesfm"):
        return FoundationModel(kind, checkpoint=state["checkpoint"], features=state["features"], max_horizon=state["max_horizon"], jobs=state["jobs"], context_points=state.get("context_points"),
                               use_past_covariates=state.get("use_past_covariates", kind != "tirex2"),
                               inference_options=state.get("inference_options"))
    raise ContractError(f"Unknown model kind: {kind}")
