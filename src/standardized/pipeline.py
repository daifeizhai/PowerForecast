"""Standard backend: train auxiliaries, validate, freeze, reload and score MAPE."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.evaluation.artifacts import PREDICTION_COLUMNS, RunDirectory
from src.forecasting.contracts import HORIZONS, STEP, timestamp
from src.forecasting.pipeline import load_bundle_model, save_state
from src.standardized.data import FEATURES, POWER, inputs_for, load_dataset, plan_origins, protect_output, truth
from src.standardized.models import apply_policies, calibrate, field_quality, fit_auxiliary, make_main, predict, score
from src.utils import PROJECT_ROOT, config_digest, environment_report, read_json, resolve_path, sha256_file, write_json

TYPE = "standard_power"


def validate_config(config):
    if config.get("experiment_type") != TYPE or config.get("schema_version") != 1:
        raise ContractError("需要schema_version=1的standard_power配置。")
    if not isinstance(config.get("context_points"), int) or config["context_points"] < 96:
        raise ContractError("context_points必须为至少96的整数，即至少一天历史。")
    p = config["protocol"]
    ends = [timestamp(p[name], explicit=True) for name in ("train_end", "validation_end", "test_end")]
    if not ends[0] < ends[1] < ends[2]:
        raise ContractError("时间顺序必须为训练截止 < 验证截止 < 测试截止。")
    for key in ("train_stride_points", "evaluation_stride_points"):
        if not isinstance(p.get(key, 1), int) or p.get(key, 1) < 1:
            raise ContractError("时间窗口步幅必须为正整数。")
    if not 0 < p.get("min_history_fraction", .8) <= 1:
        raise ContractError("历史最低覆盖率必须在(0,1]内。")
    if not config.get("horizons") or any(HORIZONS.get(name) != count for name, count in config["horizons"].items()):
        raise ContractError("输出跨度只能是15min=1、4h=16、24h=96、3d=288。")
    kinds = config["main"]["models"]
    if not kinds or len(set(kinds)) != len(kinds) or set(kinds) - {"chronos2", "tirex2", "persistence"}:
        raise ContractError("主模型列表非法；默认chronos2和tirex2，persistence仅为显式诊断。")
    if not np.isfinite(config["mape_threshold_kw"]) or config["mape_threshold_kw"] < 0:
        raise ContractError("MAPE近零阈值必须非负且有限。")
    if not isinstance(config.get("batch_size", 8), int) or config.get("batch_size", 8) < 1:
        raise ContractError("batch_size必须为正整数。")


def verify_bundle(path):
    root = resolve_path(path)
    record = read_json(root / "bundle.json")
    if record.get("experiment_type") != TYPE or record.get("schema_version") != 1:
        raise ContractError("需要标准后端的完整deploy，不能直接使用旧GPU中间包。")
    for relative, expected in record["files"].items():
        file = (root / relative).resolve()
        if root not in file.parents or not file.is_file() or sha256_file(file) != expected:
            raise ContractError(f"模型包文件缺失、越界或哈希不一致：{relative}")
    states = list(record["main_states"].values())
    states += [relative for entries in record["auxiliary_states"].values() for relative in entries.values()]
    if any(state not in record["files"] for state in states) or "metadata.json" not in record["files"]:
        raise ContractError("模型包中存在未经哈希保护的模型引用或元数据。")
    return record


def _qualities(frame, meta, origins, horizon, config):
    x = inputs_for(frame, meta, origins, horizon, config["context_points"], config["protocol"].get("latency_minutes", 15))
    return field_quality(x, max_age_slots=config.get("auxiliary", {}).get("max_age_slots", 4))


def predictions_frame(run, meta, origins, horizon_name, horizon, model, prediction, frame):
    y, valid, times = truth(frame, origins, horizon)
    count = len(origins) * horizon
    return pd.DataFrame({"run_id": run.run_id, "dataset_id": meta["dataset_id"], "domain_id": meta["domain_id"],
        "scope": meta["label"]["target_scope"], "label_origin": meta["label"]["label_origin"], "synthetic": False,
        "model": model, "protocol_id": "standard_power_v1", "horizon": horizon_name,
        "origin_timestamp": np.repeat(origins.to_numpy(), horizon), "timestamp": times.ravel(),
        "lead": np.tile(np.arange(1, horizon + 1), len(origins)), "actual": y.ravel(),
        "predicted": prediction.ravel(), "unit": "kW", "valid_label": valid.ravel()})[list(PREDICTION_COLUMNS)]


def metrics_for(predictions, threshold, keys=("horizon", "model")):
    rows = []
    for group, part in predictions.groupby(list(keys), sort=False):
        group = group if isinstance(group, tuple) else (group,)
        rows.append({**dict(zip(keys, group)), **score(part.actual, part.predicted, part.valid_label, threshold),
                     "origins": int(part.origin_timestamp.nunique()),
                     "unique_labels": int(part.loc[part.valid_label, "timestamp"].nunique())})
    return pd.DataFrame(rows)


def run_standard(config):
    validate_config(config)
    frame, meta, identity, cache = load_dataset(config)
    if timestamp(config["protocol"]["test_end"]) > frame.index[-1] + STEP:
        raise ContractError("测试截止超过输入数据末尾；请调整切分或提供更多数据。")
    output = protect_output(config["output_root"], [config["data"]["path"], cache / "frame.parquet"], config["data"].get("raw_root"))
    run = RunDirectory.create(output)
    kinds = config["main"]["models"]
    run.write_manifest({"experiment_type": TYPE, "config": config, "environment": environment_report(seed=config["seed"]),
                        "synthetic": False, "research_result": False, "purpose": "backend_development_replay",
                        "target": meta["label"], "data_cache": str(cache), "main_models": kinds})
    try:
        print(f"标准后端 run={run.run_id}; 主模型={','.join(kinds)}; 固定15分钟; 可选字段={','.join(FEATURES)}", flush=True)
        run.write_data_audit(identity)
        sources = {str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(path)
                   for directory in ("src", "scripts") for path in (PROJECT_ROOT / directory).rglob("*.py")}
        write_json(run.path / "source_hashes.json", sources)
        bundle = run.path / "deploy"
        (bundle / "models").mkdir(parents=True)
        write_json(bundle / "metadata.json", meta)
        maximum = max(config["horizons"].values())
        val_master = plan_origins(frame, config, "validation", 1)
        main_states, main_validation = {}, {}
        for kind in kinds:
            print(f"[主模型验证] {kind}, 起点={len(val_master)}, 最大跨度={maximum}", flush=True)
            model = make_main(kind, config, maximum)
            main_validation[kind] = predict(model, frame, meta, val_master, maximum, config)
            main_states[kind] = save_state(bundle, "main_" + kind, model)
            del model; gc.collect()
        base_validation = np.mean(list(main_validation.values()), axis=0)
        training_end = timestamp(config["protocol"]["train_end"])
        feature_audit = []
        active_fields = []
        for field in FEATURES:
            eligible = frame[field].where(frame[field + "__available_at"] <= training_end)
            observations = int(eligible.notna().sum())
            reason = "" if observations >= 96 and eligible.nunique(dropna=True) > 1 else "训练侧有效观测不足96或为常量"
            if not reason:
                active_fields.append(field)
            feature_audit.append({"field": field, "training_observations": observations, "enabled": not bool(reason), "reason": reason})
        pd.DataFrame(feature_audit).to_csv(run.path / "input_feature_selection.csv", index=False)
        states, policies, weight_rows, plans, validation_rows = {}, {}, [], [], []
        for name, horizon in config["horizons"].items():
            origins = plan_origins(frame, config, "validation", horizon)
            train_origins = plan_origins(frame, config, "train", horizon)
            plans += [{"split": split, "horizon": name, "origins": len(values), "first": str(values[0]), "last": str(values[-1])}
                      for split, values in (("train", train_origins), ("validation", origins))]
            indices = val_master.get_indexer(origins)
            if (indices < 0).any():
                raise ContractError("验证起点未包含在公共主模型窗口中。")
            main = base_validation[indices, :horizon]
            y, mask, _ = truth(frame, origins, horizon)
            auxiliary = {}; states[name] = {}
            for field in active_fields:
                print(f"[辅助训练] {name} {field}, 训练起点={len(train_origins)}", flush=True)
                model = fit_auxiliary(field, frame, meta, train_origins, horizon, config)
                auxiliary[field] = predict(model, frame, meta, origins, horizon, config)
                relative = save_state(bundle, f"aux_{name}_{field}", model)
                restored = load_bundle_model(bundle, relative)
                check = predict(restored, frame, meta, origins[:2], horizon, config)
                np.testing.assert_allclose(check, auxiliary[field][:2], rtol=1e-6, atol=1e-5)
                states[name][field] = relative
                del model, restored
            quality = _qualities(frame, meta, origins, horizon, config)
            policies[name] = calibrate(main, auxiliary, quality, y, mask, config)
            selected, _ = apply_policies(main, auxiliary, quality, policies[name])
            validation_rows += [{"horizon": name, "model": "main_power", **score(y, main, mask, config["mape_threshold_kw"])},
                                {"horizon": name, "model": "standard_power", **score(y, selected, mask, config["mape_threshold_kw"])}]
            for key, policy in policies[name].items():
                weight_rows.append({"horizon": name, "available_fields": key, **policy,
                                    **{"weight_" + field: policy["field_weights"].get(field, 0) for field in FEATURES}})
            print(f"[验证MAPE] {name}: 主功率={validation_rows[-2]['MAPE']:.5f}%, 主功率+辅助={validation_rows[-1]['MAPE']:.5f}%", flush=True)
        pd.DataFrame(weight_rows).to_csv(run.path / "auxiliary_weights.csv", index=False)
        pd.DataFrame(validation_rows).to_csv(run.path / "validation_selection.csv", index=False)
        record = {"schema_version": 1, "experiment_type": TYPE, "model_version": run.run_id,
                  "frequency": "15min", "input_fields": [POWER, *FEATURES], "target": meta["label"],
                  "main_states": main_states, "main_weights": {kind: 1 / len(kinds) for kind in kinds},
                  "auxiliary_states": states, "policies": policies, "config": config,
                  "maximum_forecast_points": maximum,
                  "files": {str(path.relative_to(bundle)).replace("\\", "/"): sha256_file(path) for path in bundle.rglob("*") if path.is_file()}}
        write_json(bundle / "bundle.json", record)
        frozen_hash = sha256_file(bundle / "bundle.json")
        run.write_frozen({"bundle_sha256": frozen_hash, "config_sha256": config_digest(config),
                          "source_sha256": config_digest(sources), "data_identity": identity,
                          "test_used_for_selection": False})
        verify_bundle(bundle)
        # Reload main weights after freezing; no test predictions/targets existed during selection.
        test_master = plan_origins(frame, config, "test", 1)
        test_main = {}
        for kind, relative in main_states.items():
            print(f"[冻结后测试] {kind}, 起点={len(test_master)}", flush=True)
            restored = load_bundle_model(bundle, relative)
            check = predict(restored, frame, meta, val_master[:2], maximum, config)
            np.testing.assert_allclose(check, main_validation[kind][:2], rtol=1e-5, atol=1e-4)
            test_main[kind] = predict(restored, frame, meta, test_master, maximum, config)
            del restored; gc.collect()
        main_test = np.mean(list(test_main.values()), axis=0)
        predictions, effective_rows = [], []
        for name, horizon in config["horizons"].items():
            origins = plan_origins(frame, config, "test", horizon)
            indices = test_master.get_indexer(origins)
            if (indices < 0).any():
                raise ContractError("测试窗口与主模型起点不一致。")
            main = main_test[indices, :horizon]
            auxiliary = {}
            for field, relative in states[name].items():
                model = load_bundle_model(bundle, relative)
                auxiliary[field] = predict(model, frame, meta, origins, horizon, config)
            quality = _qualities(frame, meta, origins, horizon, config)
            final, effective = apply_policies(main, auxiliary, quality, policies[name])
            variants = {kind: values[indices, :horizon] for kind, values in test_main.items()}
            variants["main_power"] = main
            variants.update({"aux_" + field: values for field, values in auxiliary.items()})
            variants["standard_power"] = final
            for field in states[name]:
                variants["without_" + field] = apply_policies(main, auxiliary, quality, policies[name], drop=(field,))[0]
            no_aux, _ = apply_policies(main, auxiliary, quality, policies[name], drop=FEATURES)
            np.testing.assert_array_equal(no_aux, main)
            variants["without_all_auxiliary"] = no_aux
            variants["persistence_baseline"] = np.repeat(last_power(frame, meta, origins, config)[:, None], horizon, axis=1)
            for model, values in variants.items():
                predictions.append(predictions_frame(run, meta, origins, name, horizon, model, values, frame))
            for row, origin in enumerate(origins):
                effective_rows.append({"horizon": name, "origin_timestamp": origin,
                                       **{field: float(values[row]) for field, values in effective.items()}})
            plans.append({"split": "test", "horizon": name, "origins": len(origins), "first": str(origins[0]), "last": str(origins[-1])})
        table = pd.concat(predictions, ignore_index=True)
        run.write_predictions(table)
        disk = pd.read_parquet(run.path / "predictions.parquet")
        metrics = metrics_for(disk, config["mape_threshold_kw"])
        pd.testing.assert_frame_equal(metrics, metrics_for(table, config["mape_threshold_kw"]), check_exact=True)
        metrics.to_csv(run.path / "metrics.csv", index=False)
        metrics_for(disk, config["mape_threshold_kw"], ("horizon", "model", "lead")).to_csv(run.path / "lead_metrics.csv", index=False)
        metrics_for(disk.assign(utc_day=disk.timestamp.dt.strftime("%Y-%m-%d")), config["mape_threshold_kw"],
                    ("horizon", "model", "utc_day")).to_csv(run.path / "daily_metrics.csv", index=False)
        pd.DataFrame(effective_rows).to_parquet(run.path / "effective_weights.parquet", index=False)
        run.write_split_audit({"plans": plans, "same_origins_labels_and_masks_per_horizon": True,
                               "overlapping_errors_are_not_independent": True})
        if sha256_file(bundle / "bundle.json") != frozen_hash:
            raise ContractError("测试期间冻结模型包发生变化。")
        run.write_test_report({"saved_prediction_metrics_exact": True, "restored_before_test": True,
                               "all_missing_aux_equals_main_exactly": True, "test_used_for_selection": False})
        write_report(run.path, meta, metrics, feature_audit, config)
        run.finalize(status="completed")
        print_results(run.path)
        return run.path
    except BaseException as exc:
        run.finalize(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


def last_power(frame, meta, origins, config):
    from src.models.acmetrace_multivariate import last_observed
    return last_observed(inputs_for(frame, meta, origins, 1, config["context_points"], config["protocol"].get("latency_minutes", 15)))


def write_report(path, meta, metrics, feature_audit, config):
    rows = ["# 标准化后端开发回放", "", f"数据：{meta['dataset_id']}；目标来源：{meta['label'].get('source_quantity')}。",
            "", "方法：历史功率主预测 + 可用辅助字段的加权修正。默认主模型Chronos-2/TiRex-2等权；辅助总权重不超过0.5。",
            "辅助模型和缺字段策略只按训练/验证侧确定；全部辅助缺失时严格等于主功率预测。", "",
            "|跨度|方法|MAPE|起报数|有效MAPE点|", "|---|---|---:|---:|---:|"]
    for _, row in metrics.iterrows():
        rows.append(f"|{row.horizon}|{row.model}|{row.MAPE:.5f}%|{row.origins}|{row.mape_n}|")
    rows += ["", "MAPE阈值：abs(actual)>" + str(config["mape_threshold_kw"]) + " kW；被排除数保存在metrics.csv。",
             "缺字段对照为冻结模型的输入移除回放，不是重新训练；有效权重见effective_weights.parquet。",
             "固定字段与可聚合数据接入已验证，不等于跨数据中心预测精度已经验证。已有数据属于开发回放。",
             "原始标签范围和单位核验状态保存在data_audit.json与deploy/metadata.json。"]
    (path / "standard_report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def print_results(path):
    root = resolve_path(path)
    metrics = pd.read_csv(root / "metrics.csv")
    pivot = metrics.pivot(index="model", columns="horizon", values="MAPE")
    order = [name for name in HORIZONS if name in pivot.columns]
    labels = {"chronos2": "Chronos-2", "tirex2": "TiRex-2", "main_power": "纯功率主预测",
              "standard_power": "主功率＋辅助", "persistence_baseline": "最近功率基线",
              "without_all_auxiliary": "去掉全部辅助"}
    for field, label in zip(FEATURES, ("GPU", "CPU", "内存")):
        labels["aux_" + field] = "辅助：" + label
        labels["without_" + field] = "去掉" + label
    table = pivot[order].map(lambda value: f"{value:.5f}%" if pd.notna(value) else "N/A")
    table.index = [labels.get(name, name) for name in table.index]
    table.index.name = "方法"
    table = table.rename(columns={"15min": "15分钟", "4h": "4小时", "24h": "24小时", "3d": "3天"})
    table.columns.name = "预测跨度"
    print("\n标准后端统一比较（MAPE，%，越低越好）")
    with pd.option_context("display.unicode.east_asian_width", True):
        print(table.to_string())
    print("\n起报数：", metrics.groupby("horizon", sort=False).origins.first().to_dict())
    print(f"结果目录：{root}")
