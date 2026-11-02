"""Historical-power foundations plus transparent optional-field corrections.

    forecast = (1 - alpha) * main + alpha * weighted_available_auxiliaries

There are at most three auxiliary models and eight missing-field policies.
Every policy is selected using validation MAPE before test access.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from src.data.contracts import ContractError
from src.forecasting.models import FoundationModel, ProfileModel, TreeModel
from src.models.acmetrace_multivariate import last_observed, mape_score
from src.standardized.data import FEATURES, inputs_for, truth


def score(actual, prediction, mask, threshold):
    result = mape_score(actual, prediction, mask, threshold)
    if result["MAPE"] is None:
        raise ContractError("没有满足MAPE阈值的有效标签，不能进行选型或输出精度。")
    return result


def make_main(kind, config, horizon):
    if kind == "persistence":
        return ProfileModel(kind)
    if kind not in ("chronos2", "tirex2"):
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


def field_quality(inputs, *, recent_points=96, max_age_slots=4):
    """A stale or wholly absent optional field gets exactly zero contribution."""
    qualities = {}
    for j, field in enumerate(inputs.covariate_names):
        mask = inputs.past_covariate_mask[:, -recent_points:, j]
        positions = np.where(mask, np.arange(mask.shape[1]), -1).max(axis=1)
        age = mask.shape[1] - positions
        qualities[field] = np.where((positions >= 0) & (age <= max_age_slots), mask.mean(axis=1), 0.)
    return qualities


def policy_key(fields):
    return "+".join(name for name in FEATURES if name in fields) or "power_only"


def blend(main, auxiliary, qualities, policy):
    effective = {name: float(policy["field_weights"].get(name, 0.)) * qualities[name]
                 for name in auxiliary if name in qualities}
    denominator = sum(effective.values(), np.zeros(len(main)))
    active_alpha = np.where(denominator > 0, float(policy["auxiliary_weight"]), 0.)
    output = main * (1 - active_alpha[:, None])
    weights = {"main": 1 - active_alpha}
    for name, values in auxiliary.items():
        w = np.divide(effective.get(name, np.zeros(len(main))), denominator,
                      out=np.zeros(len(main)), where=denominator > 0) * active_alpha
        output += values * w[:, None]
        weights[name] = w
    return np.maximum(output, 0.), weights


def calibrate(main, auxiliary, qualities, y, valid, config):
    threshold = config["mape_threshold_kw"]
    base_score = score(y, main, valid, threshold)["MAPE"]
    grid = sorted(set(float(v) for v in config.get("auxiliary", {}).get("weight_grid", [0, .1, .25, .5])))
    if not grid or grid[0] != 0 or grid[-1] > .5 or grid[0] < 0:
        raise ContractError("辅助总权重候选必须包含0，且在[0,0.5]内，以保持主功率预测占主导。")
    names = [name for name in FEATURES if name in auxiliary]
    # Rank each field by its actual validation correction, not tree importance.
    gains = {}
    for name in names:
        p, _ = blend(main, {name: auxiliary[name]}, qualities,
                     {"field_weights": {name: 1.}, "auxiliary_weight": .5})
        gains[name] = max(0., base_score - score(y, p, valid, threshold)["MAPE"])
    policies = {}
    for count in range(len(names) + 1):
        for subset in combinations(names, count):
            weights = {name: gains[name] for name in subset}
            total = sum(weights.values())
            weights = {name: value / total for name, value in weights.items()} if total else {}
            best = {"fields": list(subset), "field_weights": weights, "auxiliary_weight": 0., "validation_MAPE": base_score}
            for alpha in grid:
                candidate = {**best, "auxiliary_weight": alpha}
                prediction, _ = blend(main, {name: auxiliary[name] for name in subset}, qualities, candidate)
                result = score(y, prediction, valid, threshold)["MAPE"]
                if result < best["validation_MAPE"] - 1e-12:
                    best = {**candidate, "validation_MAPE": result}
            policies[policy_key(subset)] = best
    return policies


def apply_policies(main, auxiliary, qualities, policies, *, drop=()):
    prediction = np.zeros_like(main)
    effective = {name: np.zeros(len(main)) for name in ("main", *FEATURES)}
    patterns = []
    for row in range(len(main)):
        fields = [name for name in FEATURES if name in auxiliary and name not in drop and qualities[name][row] > 0]
        patterns.append(policy_key(fields))
    for pattern in sorted(set(patterns)):
        ids = np.array([name == pattern for name in patterns])
        policy = policies.get(pattern, policies["power_only"])
        aux = {name: values[ids] for name, values in auxiliary.items() if name in policy["fields"]}
        q = {name: values[ids] for name, values in qualities.items()}
        result, weights = blend(main[ids], aux, q, policy)
        prediction[ids] = result
        for name, weight in weights.items():
            effective[name][ids] = weight
    return prediction, effective
