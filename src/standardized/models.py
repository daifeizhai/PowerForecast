"""Historical-power foundations plus transparent optional-field corrections.

    forecast = (1 - alpha) * main + alpha * weighted_available_auxiliaries

There are at most three auxiliary models and eight missing-field policies.
Every policy is selected using validation MAPE before test access.
"""
from __future__ import annotations


import numpy as np

from src.data.contracts import ContractError
from src.forecasting.models import FoundationModel, ProfileModel, TreeModel
from src.models.acmetrace_multivariate import last_observed, mape_score
from src.standardized.data import FEATURES, inputs_for, truth
from src.prediction.fusion import score, field_quality, policy_key, blend, calibrate, apply_policies


def make_main(kind, config, horizon):
    if kind in ("persistence", "seasonal"):
        return ProfileModel(kind)
    if kind not in ("chronos2", "tirex2", "timesfm"):
        raise ContractError("标准主模型支持chronos2、tirex2；persistence仅供显式基线诊断。")
    settings = config["main"]
    return FoundationModel(kind, checkpoint=settings.get("checkpoints", {}).get(kind),
                           weights_cache=settings.get("weights_cache", "models/cache"),
                           features=(), max_horizon=horizon, context_points=config["context_points"],
                           use_past_covariates=False, jobs=settings.get("cpu_threads", 4))


def predict(model, frame, meta, origins, horizon, config):
    chunks = []
    for offset in range(0, len(origins), int(config.get("batch_size", 8))):
        x = inputs_for(frame, meta, origins[offset:offset + int(config.get("batch_size", 8))],
                       horizon, config["context_points"], config["protocol"].get("latency_minutes", 15))
        p = np.asarray(model.predict(x), float)
        if p.shape != (x.batch_size, horizon) or not np.isfinite(p).all():
            raise ContractError("模型输出形状错误或包含非有限预测。")
        chunks.append(np.maximum(p, 0))
        if offset % 128 == 0 or offset + int(config.get("batch_size", 8)) >= len(origins):
            print(f"[预测进度] {getattr(model, 'kind', 'model')} {min(offset + int(config.get('batch_size', 8)), len(origins))}/{len(origins)}", flush=True)
    return np.concatenate(chunks)


def fit_auxiliary(field, frame, meta, origins, horizon, config):
    context = config["context_points"]
    model = TreeModel([field], [v for v in (2, 3, 5, 9, 17, 33, 49, 96) if v <= context],
                      [v for v in (4, 16, 96) if v <= context],
                      config.get("auxiliary", {}).get("tree", {}), seed=config["seed"],
                      threshold_kw=config["mape_threshold_kw"])
    summaries, targets, masks, times, anchors = [], [], [], [], []
    for offset in range(0, len(origins), 128):
        batch_origins = origins[offset:offset + 128]
        x = inputs_for(frame, meta, batch_origins, horizon, context, config["protocol"].get("latency_minutes", 15))
        summary, names = model.summary(x)
        y, mask, t = truth(frame, batch_origins, horizon)
        summaries.append(summary); targets.append(y); masks.append(mask)
        times.append(t); anchors.append(last_observed(x))
    compact = {"summary": np.concatenate(summaries), "names": names,
               "targets": np.concatenate(targets), "valid": np.concatenate(masks),
               "timestamps": np.concatenate(times), "anchor": np.concatenate(anchors)}
    model.fit_compact(compact, max_pairs=config.get("auxiliary", {}).get("max_training_pairs", 60000))
    return model
