"""Chronological A/B/C experiment, immutable state, MAPE-only reporting."""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd

from src.data.acmetrace_multivariate import (
    ALL_FEATURES, FEATURE_GROUPS, STEP, add_labels, build_inputs, load_prepared,
    plan_intraday, target_spec, utc_stamp,
)
from src.data.contracts import ContractError
from src.evaluation.artifacts import RunDirectory, predictions_frame
from src.models.acmetrace_multivariate import AcmeTraceLightGBM, last_observed, mape_score
from src.training.lifecycle import freeze_model, load_frozen
from src.utils import (PROJECT_ROOT, config_digest, dependency_versions, environment_report,
                       read_json, resolve_path, sha256_file, write_json)

EXPERIMENT_TYPE = "acmetrace_multivariate"
DEFAULT_CONFIG = "configs/experiments/acmetrace_multivariate.yaml"


def method_features(config: dict) -> dict[str, tuple[str, ...]]:
    groups = {"A": (), "B": FEATURE_GROUPS["gpu"], "C": ALL_FEATURES}
    for group in config["ablations"]:
        if group not in FEATURE_GROUPS:
            raise ContractError(f"Unknown ablation {group}")
        groups[f"C_no_{group}"] = tuple(n for n in ALL_FEATURES if n not in FEATURE_GROUPS[group])
    return groups


def validate_config(config: dict) -> None:
    p = config["protocol"]
    if not (utc_stamp(p["study_start"]) < utc_stamp(p["train_end"]) <
            utc_stamp(p["validation_end"]) < utc_stamp(p["test_end"])):
        raise ContractError("Require chronological disjoint train/validation/test intervals")
    if p["context_points"] < max([*config["model"]["lags"], *config["model"]["rolling"]]):
        raise ContractError("History shorter than requested feature windows")
    if p["reporting_latency_minutes"] < 0 or p["reporting_latency_minutes"] % 15:
        raise ContractError("Reporting latency must be a nonnegative multiple of 15 minutes")
    if set(config["horizons"]) - {"4h", "24h", "3d"}:
        raise ContractError("This protocol supports 4h/24h/3d")
    expected = {"4h": 16, "24h": 96, "3d": 288}
    if any(expected[k] != v for k, v in config["horizons"].items()):
        raise ContractError("Horizon names must match 15-minute point counts")
    if not config["model"]["candidates"] or config["mape_threshold_kw"] <= 0:
        raise ContractError("Need candidates and a positive prespecified near-zero threshold")
    if config.get("label_boundary_acknowledgement") != "cluster_it_inferred_units_exploratory":
        raise ContractError("Explicit cluster-IT / inferred-unit acknowledgement required")


def code_identity() -> dict[str, str]:
    # Includes uncommitted implementation, not just the parent Git SHA.
    paths = [p for directory in ("src", "scripts") for p in (PROJECT_ROOT / directory).rglob("*.py")]
    return {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in sorted(paths)}


def _origins(frame: pd.DataFrame, config: dict, split: str, h: int) -> pd.DatetimeIndex:
    p = config["protocol"]
    context = p["context_points"]
    if split == "train":
        start, end, stride = utc_stamp(p["study_start"]) + context * STEP, p["train_end"], p["train_stride_points"]
    elif split == "validation":
        start, end, stride = p["train_end"], p["validation_end"], p["evaluation_stride_points"]
    else:
        start, end, stride = p["validation_end"], p["test_end"], p["evaluation_stride_points"]
    return plan_intraday(frame, start, end, horizon=h, context=context, stride=stride,
                         latency_minutes=p["reporting_latency_minutes"], labels_available_by_end=split != "test")


def _inputs(frame: pd.DataFrame, config: dict, origins: pd.DatetimeIndex, h: int, spec):
    p = config["protocol"]
    return build_inputs(frame, origins, h, p["context_points"], p["reporting_latency_minutes"], spec)


def _plan_row(split: str, horizon: str, origins: pd.DatetimeIndex, h: int, config: dict) -> dict:
    p = config["protocol"]
    return {"split": split, "horizon": horizon, "n_origins": len(origins),
            "first_origin": origins[0], "last_origin": origins[-1],
            "last_context_timestamp": origins[-1] - STEP,
            "last_target_interval_end": origins[-1] + h * STEP,
            "last_target_available_at": origins[-1] + h * STEP + pd.Timedelta(minutes=p["reporting_latency_minutes"]),
            "overlapping_forecast_windows": p["evaluation_stride_points"] < h if split != "train" else p["train_stride_points"] < h}


def diagnostic_tables(frame: pd.DataFrame, config: dict, output: Path) -> None:
    p = config["protocol"]
    available = frame.index + STEP + pd.Timedelta(minutes=p["reporting_latency_minutes"])
    train = frame.loc[(frame.index >= utc_stamp(p["study_start"])) & (available <= utc_stamp(p["train_end"]))]
    rows = []
    for name in ("power_kw", *ALL_FEATURES):
        valid = train[name].dropna()
        rows.append({"feature": name, "scope": "training_only", "n": len(train), "observed": len(valid),
                     "missing_fraction": float(train[name].isna().mean()),
                     "first_observed": valid.index.min() if len(valid) else None,
                     "last_observed": valid.index.max() if len(valid) else None,
                     "min": valid.min() if len(valid) else None, "max": valid.max() if len(valid) else None})
    pd.DataFrame(rows).to_csv(output / "feature_quality_train.csv", index=False)
    train[["power_kw", *ALL_FEATURES]].corr().to_csv(output / "feature_correlations_train.csv")
    lag_rows = []
    for name in ALL_FEATURES:
        for lag in config["diagnostics"]["correlation_lags"]:
            pair = pd.concat([train[name].shift(lag), train["power_kw"]], axis=1).dropna()
            diff = pd.concat([train[name].diff().shift(lag), train["power_kw"].diff()], axis=1).dropna()
            lag_rows.append({"feature": name, "lag_points": lag, "n": len(pair),
                             "pearson_level": pair.iloc[:, 0].corr(pair.iloc[:, 1]),
                             "pearson_first_difference": diff.iloc[:, 0].corr(diff.iloc[:, 1]),
                             "interpretation": "feature(t-lag) vs power(t), descriptive train-only"})
    pd.DataFrame(lag_rows).to_csv(output / "lag_correlations_train.csv", index=False)


def fit_and_freeze(run: RunDirectory, frame: pd.DataFrame, meta: dict, audit: dict, config: dict) -> dict:
    spec = target_spec(meta)
    groups = method_features(config)
    max_h = max(config["horizons"].values())
    val_origins = _origins(frame, config, "validation", max_h)
    # Test origin geometry can be frozen without reading test targets.
    # Later origins may see earlier test history at prediction time; no refitting.
    state: dict[str, Any] = {"models": [], "plans": [], "validation_origins": list(val_origins),
                             "threshold_kw": config["mape_threshold_kw"]}
    val_frames, candidate_rows, importance_rows = [], [], []
    diagnostic_tables(frame, config, run.path)
    for horizon, h in config["horizons"].items():
        train_origins = _origins(frame, config, "train", h)
        state["plans"].append(_plan_row("train", horizon, train_origins, h, config))
        state["plans"].append(_plan_row("validation", horizon, val_origins, h, config))
        train = add_labels(frame, _inputs(frame, config, train_origins, h, spec))
        val = add_labels(frame, _inputs(frame, config, val_origins, h, spec))
        train_label_available = train.inputs.target_timestamps.max() + STEP.to_timedelta64() + np.timedelta64(config["protocol"]["reporting_latency_minutes"], "m")
        if train_label_available > utc_stamp(config["protocol"]["train_end"]).to_datetime64():
            raise ContractError("Training labels cross cutoff")
        for group, features in groups.items():
            best = None
            for candidate, tree_params in enumerate(config["model"]["candidates"]):
                model = AcmeTraceLightGBM(features=features, lags=config["model"]["lags"],
                    rolling=config["model"]["rolling"], threshold_kw=config["mape_threshold_kw"],
                    seed=config["seed"], tree_params=tree_params)
                model.fit(train)
                prediction = model.predict(val.inputs)
                score = mape_score(val.targets_kw, prediction, val.target_valid_mask, config["mape_threshold_kw"])
                if score["MAPE"] is None:
                    raise ContractError("No valid validation MAPE samples")
                candidate_rows.append({"horizon": horizon, "group": group, "candidate": candidate, **score})
                if best is None or score["MAPE"] < best[0]:
                    best = (score["MAPE"], model, prediction, candidate)
            _, model, prediction, candidate = best
            child = RunDirectory.create(run.path / "model_runs", run_id=f"{horizon}_{group}")
            freeze_model(model, run_dir=child, config=config, protocol=config["protocol"],
                         dataset=audit["identity"], phase="finalize", seed=config["seed"], horizon=horizon,
                         extra={"synthetic": False, "research_result": False})
            restored = load_frozen(child.path, expected_config=config, expected_protocol=config["protocol"], expected_dataset=audit["identity"])
            recovered = restored.model.predict(val.inputs)
            if not np.array_equal(prediction, recovered):
                raise ContractError("Model restore changed validation predictions")
            state["models"].append({"horizon": horizon, "group": group, "candidate": candidate,
                                    "path": str(child.path.relative_to(run.path)).replace("\\", "/"),
                                    "freeze_sha256": sha256_file(child.path / "frozen_before_test.json")})
            val_frames.append(predictions_frame(val, prediction, run_id=run.run_id, dataset_id="acmetrace_seren_target",
                                               model=group, protocol_id=config["protocol_id"], horizon=horizon))
            imp = model.importance(); imp["horizon"] = horizon; imp["group"] = group
            importance_rows.append(imp)
            print(f"[validation] {horizon:>3} {group:<13} MAPE={best[0]:.4f}% candidate={candidate}", flush=True)
    pd.concat(val_frames, ignore_index=True).to_parquet(run.path / "validation_predictions.parquet", index=False)
    pd.DataFrame(candidate_rows).to_csv(run.path / "validation_candidates.csv", index=False)
    pd.concat(importance_rows, ignore_index=True).to_csv(run.path / "feature_importance.csv", index=False)
    available = frame.index + STEP + pd.Timedelta(minutes=config["protocol"]["reporting_latency_minutes"])
    train = frame.loc[(frame.index >= utc_stamp(config["protocol"]["study_start"])) & (available <= utc_stamp(config["protocol"]["train_end"]))]
    state["strata"] = {"peak_kw": float(train.power_kw.quantile(0.9)), "valley_kw": float(train.power_kw.quantile(0.1)),
                        "ramp_kw": float(train.power_kw.diff().abs().quantile(0.9))}
    state["config"] = config
    state["identity"] = audit["identity"]
    state["code_identity"] = code_identity()
    run.write_json("experiment_state.json", state)
    run.write_frozen({"experiment_type": EXPERIMENT_TYPE, "state_sha256": sha256_file(run.path / "experiment_state.json"),
                      "config_sha256": config_digest(config), "synthetic": False, "research_result": False})
    return read_json(run.path / "experiment_state.json")


def verify_suite(source: Path, config: dict, identity: dict) -> dict:
    frozen = read_json(source / "frozen_before_test.json")
    if sha256_file(source / "experiment_state.json") != frozen["state_sha256"]:
        raise ContractError("Experiment state hash mismatch")
    state = read_json(source / "experiment_state.json")
    if config_digest(config) != frozen["config_sha256"] or state["identity"] != identity:
        raise ContractError("Frozen config/data identity mismatch")
    if state["code_identity"] != code_identity():
        raise ContractError("Implementation changed since freeze; start a new experiment")
    for row in state["models"]:
        child = (source / row["path"]).resolve()
        if source.resolve() not in child.parents:
            raise ContractError("Frozen model path escapes run directory")
        if sha256_file(child / "frozen_before_test.json") != row["freeze_sha256"]:
            raise ContractError("Child freeze hash mismatch")
        load_frozen(child, expected_config=config, expected_protocol=config["protocol"], expected_dataset=identity)
    return state


def metric_table(predictions: pd.DataFrame, threshold: float, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key, sub in predictions.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        score = mape_score(sub.actual, sub.predicted, sub.valid_label, threshold)
        rows.append({**dict(zip(keys, key)), **score, "n_origins": sub.origin_timestamp.nunique(),
                     "unique_label_timestamps": sub.loc[sub.valid_label, "timestamp"].nunique()})
    return pd.DataFrame(rows, columns=[*keys, "MAPE", "n_valid", "mape_n", "mape_excluded",
                                      "mape_threshold_kw", "n_origins", "unique_label_timestamps"])


def verify_fairness(predictions: pd.DataFrame) -> None:
    for _, horizon in predictions.groupby("horizon"):
        reference = None
        for _, group in horizon.groupby("model"):
            table = group.sort_values(["origin_timestamp", "lead"])[["origin_timestamp", "timestamp", "lead", "actual", "valid_label"]].reset_index(drop=True)
            if reference is not None and not reference.equals(table):
                raise ContractError("Feature groups use different origins/labels/masks")
            reference = table


def test_frozen(run: RunDirectory, source: Path, frame: pd.DataFrame, meta: dict, audit: dict, config: dict) -> None:
    state = verify_suite(source, config, audit["identity"])
    if source.resolve() != run.path.resolve():
        # A restored evaluation is a new run with a complete reviewable bundle.
        for name in ("feature_quality_train.csv", "feature_correlations_train.csv", "lag_correlations_train.csv",
                     "feature_importance.csv", "validation_predictions.parquet", "validation_candidates.csv"):
            destination = run.path / name
            if destination.exists():
                raise FileExistsError(f"Refuse to overwrite artifact {destination}")
            shutil.copyfile(source / name, destination)
    spec = target_spec(meta)
    origins = _origins(frame, config, "test", max(config["horizons"].values()))
    outputs, plans, availability = [], list(state["plans"]), []
    for horizon, h in config["horizons"].items():
        inputs = _inputs(frame, config, origins, h, spec)
        # Every prediction for this H is made before this H's test labels are gathered.
        forecasts = {"persistence": np.repeat(last_observed(inputs)[:, None], h, axis=1)}
        for row in state["models"]:
            if row["horizon"] == horizon:
                frozen = load_frozen(source / row["path"], expected_config=config,
                                     expected_protocol=config["protocol"], expected_dataset=audit["identity"])
                forecasts[row["group"]] = frozen.model.predict(inputs)
        batch = add_labels(frame, inputs)
        for name, prediction in forecasts.items():
            outputs.append(predictions_frame(batch, prediction, run_id=run.run_id, dataset_id="acmetrace_seren_target",
                                            model=name, protocol_id=config["protocol_id"], horizon=horizon))
        plans.append(_plan_row("test", horizon, origins, h, config))
        for i, origin in enumerate(origins):
            mask = inputs.past_covariate_mask[i]
            stamps = inputs.past_covariate_available_at[i][mask]
            power_stamps = inputs.past_timestamps[i][inputs.past_power_valid[i]] + STEP.to_timedelta64() + np.timedelta64(config["protocol"]["reporting_latency_minutes"], "m")
            latest = max(stamps.max(), power_stamps.max())
            if latest > origin.to_datetime64():
                raise ContractError("Unavailable input in test window")
            availability.append({"horizon": horizon, "origin": origin, "max_input_available_at": pd.Timestamp(latest),
                                 "last_valid_power_timestamp": pd.Timestamp(inputs.past_timestamps[i][inputs.past_power_valid[i]][-1])})
    predictions = pd.concat(outputs, ignore_index=True)
    verify_fairness(predictions)
    run.write_predictions(predictions)
    disk = pd.read_parquet(run.path / "predictions.parquet")
    metrics = metric_table(disk, state["threshold_kw"], ["horizon", "model"])
    expected = metric_table(predictions, state["threshold_kw"], ["horizon", "model"])
    pd.testing.assert_frame_equal(metrics, expected, check_exact=True)
    metrics.to_csv(run.path / "metrics.csv", index=False)
    run.write_json("metrics.json", metrics.replace({np.nan: None}).to_dict("records"))
    metric_table(disk, state["threshold_kw"], ["horizon", "model", "origin_timestamp"]).to_csv(run.path / "origin_metrics.csv", index=False)
    metric_table(disk, state["threshold_kw"], ["horizon", "model", "lead"]).to_csv(run.path / "lead_metrics.csv", index=False)
    daily = disk.assign(utc_date=disk.timestamp.dt.strftime("%Y-%m-%d"))
    metric_table(daily, state["threshold_kw"], ["horizon", "model", "utc_date"]).to_csv(run.path / "daily_metrics.csv", index=False)
    strata_rows = []
    ramp = frame.power_kw.diff().abs()
    for name, selected in {
        "peak": disk.actual >= state["strata"]["peak_kw"],
        "valley": disk.actual <= state["strata"]["valley_kw"],
        "ramp": ramp.reindex(pd.DatetimeIndex(disk.timestamp)).to_numpy() >= state["strata"]["ramp_kw"],
    }.items():
        table = metric_table(disk.loc[selected], state["threshold_kw"], ["horizon", "model"])
        table = metrics[["horizon", "model"]].merge(table, on=["horizon", "model"], how="left")
        for column in ("n_valid", "mape_n", "mape_excluded", "n_origins", "unique_label_timestamps"):
            table[column] = pd.to_numeric(table[column], errors="coerce").fillna(0).astype(int)
        table["mape_threshold_kw"] = state["threshold_kw"]
        table["stratum"] = name; strata_rows.append(table)
    pd.concat(strata_rows, ignore_index=True).to_csv(run.path / "strata_metrics.csv", index=False)
    baseline = metrics.loc[metrics.model == "A", ["horizon", "MAPE"]].rename(columns={"MAPE": "A_MAPE"})
    comparisons = metrics.merge(baseline, on="horizon")
    comparisons["reduction_vs_A_pct"] = 100 * (comparisons.A_MAPE - comparisons.MAPE) / comparisons.A_MAPE
    comparisons.to_csv(run.path / "comparisons.csv", index=False)
    # Retrained group ablations; positive means the removed group helped C.
    c = metrics.loc[metrics.model == "C", ["horizon", "MAPE"]].rename(columns={"MAPE": "C_MAPE"})
    ablation = metrics.loc[metrics.model.str.startswith("C_no_")].merge(c, on="horizon")
    ablation["MAPE_increase_when_removed_pp"] = ablation.MAPE - ablation.C_MAPE
    ablation.to_csv(run.path / "ablation_metrics.csv", index=False)
    pd.DataFrame(availability).to_csv(run.path / "availability_audit.csv", index=False)
    run.write_split_audit({"plans": plans, "protocol": config["protocol"], "common_origins_across_horizons": True,
                           "overlap_note": "4-hour cadence; 24h/3d errors share targets and are not independent",
                           "no_refit_after_validation": True, "training_cutoff_checked_with_interval_end_and_latency": True})
    plot_results(run, disk, metrics, frame, config)
    write_report(run, comparisons, ablation, state, meta, audit, config, origins)
    run.write_test_report({"model_restore_exact_on_validation": True, "all_freezes_verified_before_test": True,
                           "saved_prediction_metrics_exact": True, "common_origins_labels_masks": True,
                           "predictions_sha256": sha256_file(run.path / "predictions.parquet"),
                           "source_frozen_run": str(source), "threshold_kw": state["threshold_kw"]})


def plot_results(run: RunDirectory, predictions: pd.DataFrame, metrics: pd.DataFrame,
                 frame: pd.DataFrame, config: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter
    order = list(config["horizons"])
    fig, axes = plt.subplots(len(order), 1, figsize=(13, 3.4 * len(order)), squeeze=False)
    for ax, horizon in zip(axes[:, 0], order):
        sub = predictions[predictions.horizon == horizon]
        origin = sub.origin_timestamp.min()  # fixed first origin, never choose by error
        sub = sub[sub.origin_timestamp == origin]
        actual = sub[sub.model == "A"]
        ax.plot(actual.timestamp, actual.actual, color="black", label="Observed", linewidth=2)
        for group in ("A", "B", "C"):
            part = sub[sub.model == group]
            ax.plot(part.timestamp, part.predicted, label=group, alpha=0.85)
        ax.set(title=f"Seren cluster-IT | {horizon} | first fixed test origin {origin} UTC", ylabel="kW (inferred unit)")
        ax.xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M")); ax.grid(alpha=0.2); ax.legend(ncol=4)
    fig.tight_layout(); fig.savefig(run.figures_dir / "forecast_curves.png", dpi=160); plt.close(fig)
    table = metrics[metrics.model.isin(["A", "B", "C"])].pivot(index="horizon", columns="model", values="MAPE").reindex(order)
    ax = table.plot.bar(figsize=(8, 4.5), rot=0)
    ax.set(ylabel="MAPE (%)", xlabel="Forecast horizon", title="Same origins / labels / masks | lower is better")
    ax.grid(axis="y", alpha=0.2); ax.figure.tight_layout(); ax.figure.savefig(run.figures_dir / "mape_by_horizon.png", dpi=160); plt.close(ax.figure)
    lead = metric_table(predictions[predictions.model.isin(["A", "B", "C"])], config["mape_threshold_kw"], ["horizon", "model", "lead"])
    fig, axes = plt.subplots(1, len(order), figsize=(14, 3.6), squeeze=False)
    for ax, horizon in zip(axes[0], order):
        for group in ("A", "B", "C"):
            part = lead[(lead.horizon == horizon) & (lead.model == group)]
            ax.plot(part.lead / 4, part.MAPE, label=group)
        ax.set(title=horizon, xlabel="Lead (hours)", ylabel="MAPE (%)"); ax.grid(alpha=0.2); ax.legend()
    fig.tight_layout(); fig.savefig(run.figures_dir / "mape_by_lead.png", dpi=160); plt.close(fig)


def _markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    lines = [header, "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join((f"{v:.4f}" if np.isfinite(v) else "N/A") if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_report(run: RunDirectory, comparisons: pd.DataFrame, ablation: pd.DataFrame,
                 state: dict, meta: dict, audit: dict, config: dict, origins: pd.DatetimeIndex) -> None:
    table = comparisons[comparisons.model.isin(["A", "B", "C"])][["horizon", "model", "MAPE", "reduction_vs_A_pct", "n_origins", "mape_n"]]
    p = config["protocol"]
    findings = []
    for horizon in config["horizons"]:
        current = comparisons[comparisons.horizon == horizon].set_index("model")
        a, b, c = (float(current.loc[g, "MAPE"]) for g in ("A", "B", "C"))
        findings.append(f"- {horizon}：A/B/C 的 MAPE 分别为 {a:.4f}% / {b:.4f}% / {c:.4f}%；GPU 相对 A {'降低' if b < a else '增加'} {abs(100*(a-b)/a):.2f}% 误差，全部指标相对 A {'降低' if c < a else '增加'} {abs(100*(a-c)/a):.2f}% 误差。")
        persistence = float(current.loc["persistence", "MAPE"])
        findings.append(f"  同跨度 persistence MAPE 为 {persistence:.4f}%，C {'优于' if c < persistence else '未超过'}该简单参照；不能仅凭对 A 的降幅宣称整体最优。")
    strata = pd.read_csv(run.path / "strata_metrics.csv")
    strata = strata[strata.model.isin(["A", "B", "C"])][["stratum", "horizon", "model", "MAPE", "mape_n"]]
    ablation_notes = []
    for horizon in config["horizons"]:
        rows = ablation[ablation.horizon == horizon]
        helped = rows[rows.MAPE_increase_when_removed_pp > 0].model.str.replace("C_no_", "", regex=False).tolist()
        unhelped = rows[rows.MAPE_increase_when_removed_pp <= 0].model.str.replace("C_no_", "", regex=False).tolist()
        ablation_notes.append(f"- {horizon}：删除后误差上升的组为 {', '.join(helped) or '无'}；删除后未变差的组为 {', '.join(unhelped) or '无'}。此结论只描述本轮消融，不据此在测试集上重选或重训模型。")
    ramps = strata[strata.stratum == "ramp"]
    ramp_notes = []
    for horizon in config["horizons"]:
        r = ramps[ramps.horizon == horizon].set_index("model")
        a, c = float(r.loc["A", "MAPE"]), float(r.loc["C", "MAPE"])
        ramp_notes.append(f"- {horizon} 突变点：A={a:.4f}%，C={c:.4f}%；C {'改善' if c < a else '未改善'}该分层的 MAPE。")
    text = f"""# AcmeTrace Seren 多变量功率预测研究报告

## 研究问题与范围

本实验检验：Seren 内部的历史运行指标能否在历史功率基础上进一步降低未来功率 MAPE。
结果属于 cluster-IT 代理任务：标签是上报服务器功率之和，含覆盖变化，不是设施总表或完整集群总量。
原始单位推断为 W 后换算 kW，unit_verified=false；站点时区亦未官方核验。MAPE 对统一单位缩放不变，但这不能验证计量边界。
上游 ready_for_training=false 原样保留，本实验显式声明为探索性研究，不解除设施级准入限制。

## 所作工作、思路与方法

1. 读取当前 README、架构、目标域与运行审计，并复用已有功率及 monitor parquet。resource_encoder、target_mapping、fusion 仍是 planned；本实验实现独立监督多变量模型，不把它称作迁移学习。
2. CPU/内存/网络自 7 月起有覆盖，因此将研究区间固定到 {p['study_start']} 之后，避免较早的历史功率样本让 A 获得额外训练量。训练标签可用截止 {p['train_end']}；验证标签可用截止 {p['validation_end']}；测试标签区间截止 {p['test_end']}（均 UTC，半开区间）。训练样本完整 H 的区间结束与上报延迟均不得越界。
3. 使用 {p['context_points']} 个历史槽；训练起报步长 {p['train_stride_points']} 点，验证/测试步长 {p['evaluation_stride_points']} 点。A/B/C 每个跨度使用完全相同训练起点、验证起点、测试起点、真值和掩码。测试共 {len(origins)} 个起点，{origins[0]} 至 {origins[-1]} UTC；三个跨度也共用起点，较短跨度因此不覆盖测试尾部所有时刻。
4. 将候选特征的滞后、过去窗口均值/标准差/观测比例与历史功率送入轻量 LightGBM，输出相对最后可用功率的多步变化，再还原绝对功率。预测步长和 UTC 日历是已知信息，不输入未来真实运行指标，也不递推追加真实功率。树模型不做归一化；NaN 原样交给缺失路由，并保留 observed_fraction。A 的特征设计完全不读取运行指标，B 仅加 GPU，C 加全部 8 个可用指标。
5. 每组每跨度使用相同候选参数集合，按验证 MAPE 选择。加权绝对损失的权重为 1/abs(y)，仅使用训练标签。验证后不重训。全部模型和配置在测试前冻结、SHA256 核验、重载，验证预测逐点一致后才测试。代码内容哈希覆盖未提交实现。
6. 区间 [t,t+15min) 只能在 t+15min 加 {p['reporting_latency_minutes']} 分钟额外上报延迟后使用，功率和运行指标采用同一规则；延迟是事先声明的假设，没有数据到达日志证明其真实上界。
7. 未使用旧版 float 纳秒作业聚合。仅重新读取约 99 MB 作业事件表，在 run 内重建任意正重叠的半开活动区间，整数纳秒 end-1，零时长不产生活动。缺 end 的已启动作业保持活动，不依据未来完成状态剔除。最终 state/duration/gpu_time 不进入模型。活动事件假定及时可见；公开离线 trace 没有摄取时刻，不能证明在线部署可用性。C_no_jobs 是移除这项假设的对照。相对旧产物改变的 bins：{audit['job_replay']['changed_bins_vs_prepared']}。

## MAPE 口径

仅使用 MAPE 评价精度：100 × mean(abs(y-pred)/abs(y))，有效标签须通过上游掩码和配置 coverage 门槛，且 abs(y) > {config['mape_threshold_kw']} kW。零/近零真值排除，缺失标签不填补，排除数和样本数随表输出。阈值为事先固定绝对值，不依赖测试集尺度或模型预测；无有效点时为 N/A，非有限预测直接报错。聚合按 origin×lead 预测对等权，24h/3d 窗口有重叠，不能把预测对数视作独立样本数，不能据此声称统计显著。

## A/B/C 测试结果

{_markdown_table(table)}

reduction_vs_A_pct 为相对 A 的 MAPE 降幅，正值表示误差降低，负值表示变差；它不是额外精度指标。
本表是固定测试窗口的实际结果，不据测试表现修改模型或候选集合。

{chr(10).join(findings)}

这些结果回答当前窗口及本模型设计下是否有增益，不表示所有运行字段有效，也不表示复杂模型一定更好。

## 分组消融

{_markdown_table(ablation[['horizon','model','MAPE','MAPE_increase_when_removed_pp']])}

MAPE_increase_when_removed_pp = 消融组 MAPE − C MAPE；正值说明删除该组后变差。各消融模型重新训练并独立验证选参，解释的是该建模流程下的边际预测价值，不是物理因果贡献。相关特征可以互相替代，尤其网络收发高度相关。
训练集 gain 重要性见 feature_importance.csv，只解释模型内分裂收益。feature_correlations_train.csv 和 lag_correlations_train.csv 仅使用训练期，后者同时报告水平及一阶差分相关，不能把同期相关当成预测或因果证明。

{chr(10).join(ablation_notes)}

## 突变与峰谷

strata_metrics.csv 按训练期功率 p90/p10 和绝对相邻变化 p90 固定阈值，在测试后对标签分层，仍只报 MAPE。阈值：{state['strata']}。这些分层用于诊断，不参与参数选择；上报节点变化也可能造成标签突变，不能直接解释为真实业务功耗变化。

{_markdown_table(strata)}

{chr(10).join(ramp_notes)}

空分层显示 N/A 和 0 个样本，不能推断该工况的效果。峰/谷分层样本可能很少且因重叠多次计入，必须结合唯一标签时间数阅读。

## 可复现证据与产物

- predictions.parquet：项目标准 16 列逐点预测，scope=it、label_origin=component_sum、synthetic=false。
- metrics.csv、origin_metrics.csv、lead_metrics.csv、daily_metrics.csv、comparisons.csv：统一 MAPE、计数与降幅；落盘预测复算一致。
- validation_candidates.csv、validation_predictions.parquet：验证选择依据；model_runs/、experiment_state.json、frozen_before_test.json：冻结模型和数据/代码哈希。
- feature_quality_train.csv、feature_correlations_train.csv、lag_correlations_train.csv：训练期数据质量、相关和滞后证据。
- availability_audit.csv、split_audit.json、test_report.json：时间可用性、分割、重载及指标复算。
- figures/forecast_curves.png：固定首个测试起点的真实/预测曲线，未按效果挑例；figures/mape_by_horizon.png、mape_by_lead.png：跨度和预测步误差。

## 下一步

先依据本次 A/B/C 和消融判断哪些特征在各跨度有稳定增益，再在事先声明的独立时间窗口复验。当前只有一个集群、一段较短测试期，重叠窗口不支持独立性假设；不得推广为设施功率或跨集群迁移结论。优先核验功率原始单位、固定节点覆盖、作业资源口径与实际上报延迟。随后可以研究多尺度 TCN 或残差门控；新模型仍须保持 A 可独立预测、相同测试窗口、验证冻结、无未来协变量。原 Chronos-2/TiRex-2 路径未改，本次未运行其 Seren 对照，不能比较未运行模型的优劣。

运行命令：`python -m scripts.run_experiment --config {DEFAULT_CONFIG}`；结果查看：`python -m scripts.run_experiment --results {run.path.as_posix()}`。
"""
    (run.path / "research_report.md").write_text(text, encoding="utf-8")


def print_results(path: Path) -> None:
    manifest = read_json(path / "manifest.json")
    if manifest.get("experiment_type") != EXPERIMENT_TYPE or manifest.get("status") != "completed":
        raise ContractError("Expected a completed AcmeTrace multivariate run")
    metrics_path = path / "comparisons.csv"
    if not metrics_path.exists():
        print(f"Frozen only, no test scores: {path}"); return
    table = pd.read_csv(metrics_path)
    print("Seren cluster-IT（单位推断，非设施总功率）| 仅 MAPE，越低越好")
    print(table[["horizon", "model", "MAPE", "reduction_vs_A_pct", "n_origins", "mape_n"]].rename(
        columns={"horizon": "跨度", "model": "实验", "MAPE": "MAPE(%)", "reduction_vs_A_pct": "较A降幅(%)", "n_origins": "起点数", "mape_n": "有效预测对数"}).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Run: {path}")


def resolve_results(value: str, root: str = "results/runs") -> Path:
    if value != "latest":
        return resolve_path(value)
    candidates = []
    for p in resolve_path(root).glob("*/manifest.json"):
        m = read_json(p)
        if m.get("experiment_type") == EXPERIMENT_TYPE and m.get("status") == "completed" and (p.parent / "comparisons.csv").exists():
            candidates.append(p.parent)
    if not candidates:
        raise ContractError("No completed AcmeTrace multivariate result")
    return sorted(candidates)[-1]


def run_suite(config: dict, *, phase: str | None = None, frozen_run: str | None = None) -> Path:
    validate_config(config)
    if phase not in (None, "finalize", "final-test"):
        raise ContractError("AcmeTrace supports combined run, finalize, or final-test")
    if phase == "final-test" and not frozen_run:
        raise ContractError("final-test requires --frozen-run")
    if frozen_run and phase != "final-test":
        raise ContractError("--frozen-run is only valid with --phase final-test")
    frame, meta, audit = load_prepared(config)
    p = config["protocol"]
    if utc_stamp(p["test_end"]) > frame.index[-1] + STEP:
        raise ContractError("Test end exceeds power coverage; never shorten horizon")
    # Coverage gate uses training history only; keep missing bins, do not trim them.
    training = frame.loc[(frame.index >= utc_stamp(p["study_start"])) & (frame.index < utc_stamp(p["train_end"]))]
    if training[list(ALL_FEATURES)].notna().mean().min() < config["data"]["min_training_observed_fraction"]:
        raise ContractError("Training span lacks required runtime coverage; choose an explicit later protocol")
    run = RunDirectory.create(config["output_root"])
    run.write_manifest({"experiment_type": EXPERIMENT_TYPE, "config": config, "synthetic": False,
                        "research_result": False, "exploratory_cluster_it_result": True,
                        "unit_verified": False, "environment": environment_report(seed=config["seed"]),
                        "optional_dependencies": dependency_versions(("lightgbm", "matplotlib", "scikit-learn"))})
    try:
        run.write_data_audit({**audit, "label": meta["label"], "upstream_readiness": meta["readiness"],
                              "timezone": meta["timezone_metadata"], "exploratory_override": config["label_boundary_acknowledgement"]})
        run.write_json("config.json", config)
        source = resolve_path(frozen_run) if phase == "final-test" else run.path
        if phase != "final-test":
            fit_and_freeze(run, frame, meta, audit, config)
        if phase != "finalize":
            test_frozen(run, source, frame, meta, audit, config)
        run.finalize(status="completed")
    except Exception as exc:
        run.finalize(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    print_results(run.path)
    return run.path
