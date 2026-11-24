"""Private missing-field fusion and validation-only calibration."""
from itertools import combinations
import numpy as np
from src.data.contracts import ContractError
from src.prediction.contracts import FEATURES
from src.prediction.tabular import mape_score

def score(actual, prediction, mask, threshold):
    result = mape_score(actual, prediction, mask, threshold)
    if result["MAPE"] is None:
        raise ContractError("没有满足MAPE阈值的有效标签，不能进行选型或输出精度。")
    return result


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


def fixed_policies(main, auxiliary, qualities, y, valid, config, horizon):
    """Cross-window robust policy: equal weights over available fields, one fixed alpha.

    Validation labels are only read to record the base score, never to pick the
    auxiliary weight or the field ordering; this is the multi-window safe mode.
    """
    threshold = config["mape_threshold_kw"]
    selection = config.get("auxiliary", {}).get("selection") or {}
    mode = selection.get("fields", "all_present_equal")
    if mode != "all_present_equal":
        raise ContractError("固定辅助权重的字段模式只支持all_present_equal。")
    overrides = selection.get("horizon_overrides") or {}
    alpha = float(overrides.get(horizon, selection.get("alpha", .25)))
    if not np.isfinite(alpha) or alpha < 0 or alpha > .5:
        raise ContractError("固定辅助权重必须位于[0,0.5]内，以保持主功率预测占主导。")
    base_score = score(y, main, valid, threshold)["MAPE"]
    names = [name for name in FEATURES if name in auxiliary]
    policies = {}
    for count in range(len(names) + 1):
        for subset in combinations(names, count):
            weights = {name: 1. / len(subset) for name in subset}
            policies[policy_key(subset)] = {"fields": list(subset), "field_weights": weights,
                                            "auxiliary_weight": alpha if subset else 0.,
                                            "validation_MAPE": base_score}
    return policies


def calibrate(main, auxiliary, qualities, y, valid, config):
    threshold = config["mape_threshold_kw"]
    selection = config.get("auxiliary", {}).get("selection") or {}
    if selection.get("mode") == "fixed_alpha":
        return fixed_policies(main, auxiliary, qualities, y, valid, config, config.get("horizon"))
    base_score = score(y, main, valid, threshold)["MAPE"]
    grid = sorted(set(float(v) for v in config.get("auxiliary", {}).get("weight_grid", [0, .1, .25, .5])))
    if not grid or not all(np.isfinite(v) for v in grid) or grid[0] != 0 or grid[-1] > .5 or grid[0] < 0:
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
