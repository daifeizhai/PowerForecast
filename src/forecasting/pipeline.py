"""Full-history training, validation selection, frozen dense replay and bundles."""
from __future__ import annotations

import gc
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.evaluation.artifacts import PREDICTION_COLUMNS, RunDirectory
from src.forecasting.contracts import STEP, build_inputs, iso, labels, origins_for, timestamp
from src.forecasting.data import prepare_dataset, usage_ledger, select_input_features, validate_output, training_identity, training_power_reference
from src.forecasting.models import FoundationModel, ProfileModel, TreeModel, restore_model, foundation_forecast_identity
from src.models.acmetrace_multivariate import last_observed, mape_score
from src.utils import PROJECT_ROOT, config_digest, environment_report, read_json, resolve_path, sha256_file, write_json

TYPE = "power_engineering"


def window(config, frame, meta, origins, h, context):
    return build_inputs(frame, origins, h, context, list(meta["feature_registry"]), config["protocol"]["latency_minutes"], meta)


def plan(config, frame, split, h, context):
    p = config["protocol"]
    start, end = {"train": (frame.index[0], p["train_end"]),
                  "validation": (p["train_end"], p["validation_end"]),
                  "test": (p["validation_end"], p["test_end"])}[split]
    return origins_for(frame, start, end, h, context,
                       stride=p["train_stride_points"] if split == "train" else p["evaluation_stride_points"],
                       latency_minutes=p["latency_minutes"], label_availability=split != "test",
                       min_history_fraction=p["min_history_fraction"])


def compact_training(model, config, frame, meta, origins, h, context):
    summary, ys, masks, times, anchors = [], [], [], [], []
    names = None
    for offset in range(0, len(origins), 64):
        inputs = window(config, frame, meta, origins[offset:offset+64], h, context)
        b = labels(frame, inputs)
        x, names = model.summary(inputs)
        summary.append(x); ys.append(b.targets_kw); masks.append(b.target_valid_mask)
        times.append(inputs.target_timestamps); anchors.append(last_observed(inputs))
    if not summary: raise ContractError("No training windows")
    return {"summary": np.concatenate(summary), "names": names, "targets": np.concatenate(ys),
            "valid": np.concatenate(masks), "timestamps": np.concatenate(times), "anchor": np.concatenate(anchors)}


def predict_frame(model, config, frame, meta, origins, h, context, chunk=64):
    if model.kind == "node_tcn": chunk = min(chunk, 8)
    outputs = []; started = time.perf_counter()
    for offset in range(0, len(origins), chunk):
        inputs = window(config, frame, meta, origins[offset:offset+chunk], h, context)
        if model.kind == "node_tcn":
            from src.forecasting.node_inputs import attach_panel
            inputs = attach_panel(inputs, meta["node_panel"], config["protocol"]["latency_minutes"], model.params["fast_context"])
        output = np.asarray(model.predict(inputs), float)
        if output.shape != (inputs.batch_size, h) or not np.isfinite(output).all():
            raise ContractError("Invalid deployment candidate output")
        output = np.maximum(output, 0.0)
        outputs.append(output)
    return np.concatenate(outputs), 1000*(time.perf_counter()-started)/max(len(origins), 1)


def actual_matrix(frame, origins, h):
    ts = pd.DatetimeIndex(origins).asi8[:, None] + np.arange(h)[None, :]*STEP.value
    y = frame.power_kw.reindex(pd.DatetimeIndex(ts.ravel())).to_numpy(float).reshape(ts.shape)
    return y, np.isfinite(y), ts.astype("datetime64[ns]")


def save_state(bundle: Path, model_id, model):
    state = model.state_dict()
    if isinstance(model, FoundationModel):
        weights = bundle / "weights" / (model.kind+"_"+config_digest(str(model.checkpoint))[:12])
        if not weights.exists():
            weights.mkdir(parents=True, exist_ok=False)
            for source in Path(model.checkpoint).iterdir():
                if source.is_file() and source.suffix in (".json", ".safetensors", ".yaml", ".ckpt"):
                    shutil.copyfile(source, weights/source.name)
        state["checkpoint"] = str(weights.relative_to(bundle)).replace("\\", "/")
    path = bundle / "models" / (model_id + ".json")
    write_json(path, state)
    return str(path.relative_to(bundle)).replace("\\", "/")


def verify_bundle(path):
    root = resolve_path(path)
    record = read_json(root/"bundle.json")
    if record.get("schema_version") != 1: raise ContractError("Unsupported model bundle")
    for relative, digest in record["files"].items():
        file = (root/relative).resolve()
        if root not in file.parents: raise ContractError("Bundle path escapes its directory")
        if sha256_file(file) != digest: raise ContractError(f"Model bundle hash mismatch: {relative}")
    for group in ("selected", "fallback", "emergency_fallback", "change_risk"):
        for entry in record.get(group, {}).values():
            if entry["state"] not in record["files"]:
                raise ContractError("A referenced model is not protected by the bundle manifest")
    return record


def load_bundle_model(bundle, relative):
    root = resolve_path(bundle)
    path = (root/relative).resolve()
    if root not in path.parents: raise ContractError("Model path escapes bundle")
    state = read_json(path)
    if state["kind"] in ("chronos2", "tirex2", "timesfm"):
        checkpoint = (root/state["checkpoint"]).resolve()
        if root not in checkpoint.parents: raise ContractError("Checkpoint outside portable bundle")
        state["checkpoint"] = str(checkpoint)
    return restore_model(state)


def _predictions(run, frame, meta, origins, h, horizon, model_id, output):
    y, valid, times = actual_matrix(frame, origins, h)
    count = len(origins)*h
    return pd.DataFrame({"run_id": [run.run_id]*count, "dataset_id": [meta["dataset_id"]]*count,
        "domain_id": [meta["domain_id"]]*count, "scope": [meta["label"]["target_scope"]]*count,
        "label_origin": [meta["label"]["label_origin"]]*count, "synthetic": False,
        "model": [model_id]*count, "protocol_id": ["operational_full_history_v1"]*count,
        "horizon": [horizon]*count, "origin_timestamp": np.repeat(origins.to_numpy(), h),
        "timestamp": times.ravel(), "lead": np.tile(np.arange(1, h+1), len(origins)),
        "actual": y.ravel(), "predicted": output.ravel(), "unit": "kW", "valid_label": valid.ravel()})[list(PREDICTION_COLUMNS)]


def score_table(predictions, threshold, keys=("horizon", "model")):
    rows = []
    for key, sub in predictions.groupby(list(keys), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        score = mape_score(sub.actual, sub.predicted, sub.valid_label, threshold)
        rows.append({**dict(zip(keys, key)), **score, "origins": sub.origin_timestamp.nunique(),
                     "unique_labels": sub.loc[sub.valid_label, "timestamp"].nunique()})
    return pd.DataFrame(rows)


def run_engineering(config: dict, *, gpu_bundle=None):
    validate_output(config, config["output_root"], [config["data"][k] for k in ("power", "features", "metadata", "power_nodes", "power_metadata")])
    frame, meta, data_identity, cache = prepare_dataset(config)
    registry = meta["feature_registry"]
    features, feature_selection = select_input_features(frame, meta, config)
    meta = {**meta, "model_features": features}
    gpu = verify_bundle(gpu_bundle) if gpu_bundle else None
    if gpu is not None:
        if gpu.get("cpu_smoke_only"):
            raise ContractError("CPU smoke model cannot be imported as a formally GPU-trained candidate")
        if gpu["training_identity"] != training_identity(data_identity, config["protocol"]):
            raise ContractError("GPU model data/cutoff identity differs from this experiment")
    if timestamp(config["protocol"]["test_end"]) > frame.index[-1]+STEP:
        raise ContractError("Requested test interval exceeds available labels")
    run = RunDirectory.create(config["output_root"])
    source_hashes = {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
                     for folder in ("src", "scripts") for p in (PROJECT_ROOT/folder).rglob("*.py")}
    write_json(run.path/"source_hashes.json", source_hashes)
    run.write_manifest({"experiment_type": TYPE, "config": config, "environment": environment_report(seed=config["seed"]),
                        "synthetic": False, "research_result": False, "purpose": "engineering_backtest_already_inspected_trace",
                        "target": meta["label"], "data_cache": str(cache)})
    try:
        usage_ledger(frame, registry, config, run.path)
        feature_selection.to_csv(run.path/"input_feature_selection.csv", index=False)
        shutil.copyfile(cache/"data_coverage.csv", run.path/"data_coverage.csv")
        shutil.copyfile(cache/"raw_metric_inventory.csv", run.path/"raw_metric_inventory.csv")
        run.write_data_audit(data_identity)
        bundle = run.path/"deploy"; bundle.mkdir()
        (bundle/"models").mkdir(); write_json(bundle/"metadata.json", meta)
        train_values = training_power_reference(frame, config)
        ramp_threshold = float(train_values.diff().abs().quantile(0.9))
        records, plans, selected, fallback, all_predictions, candidates = [], [], {}, {}, [], {}
        foundations = {}; screen_predictions = {}; full_validation = {}
        comparison_contexts = list(config["contexts"])
        if config["foundation"]["enabled"]:
            comparison_contexts.append(config["foundation"].get("context_points", max(comparison_contexts)))
        if gpu is not None: comparison_contexts.extend(e["context"] for e in gpu["selected"].values())
        max_context = max(comparison_contexts)
        max_h = max(config["horizons"].values())
        screen_origins, _ = plan(config, frame, "validation", max_h, max_context)
        screen_origins = screen_origins[np.unique(np.linspace(0, len(screen_origins)-1, min(config["foundation"]["screen_origins"], len(screen_origins))).astype(int))]
        if config["foundation"]["enabled"]:
            for kind in config["foundation"]["models"]:
                try:
                    model = FoundationModel(kind, weights_cache=config["foundation"]["weights_cache"], features=config["foundation"].get("features", features),
                                            max_horizon=max_h, jobs=config["foundation"]["cpu_threads"])
                    prediction, latency = predict_frame(model, config, frame, meta, screen_origins, max_h, max_context, chunk=8)
                    foundations[kind] = model; screen_predictions[kind] = (prediction, latency)
                    print(f"[foundation ready] {kind} screen_origins={len(screen_origins)}", flush=True)
                except Exception as exc:
                    records.append({"model": kind, "horizon": "all", "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"})
                    print(f"[foundation unavailable] {kind}: {exc}", flush=True)
        full_origins = None
        if config["foundation"].get("full_validation", False):
            full_origins, _ = plan(config, frame, "validation", 1, max_context)
            for kind, model in foundations.items():
                print(f"[complete foundation validation] {kind} origins={len(full_origins)} maximum_horizon={max_h}", flush=True)
                full_validation[kind] = predict_frame(model, config, frame, meta, full_origins, max_h, max_context, chunk=8)
        for horizon, h in config["horizons"].items():
            val_origins, val_plan = plan(config, frame, "validation", h, max_context)
            plans.append({"split": "validation", "horizon": horizon, **val_plan})
            val_y, val_mask, _ = actual_matrix(frame, val_origins, h)
            best_tree, best_jump = None, None
            family_candidates = []
            for context in config["contexts"]:
                train_origins, audit = plan(config, frame, "train", h, context)
                plans.append({"split": "train", "horizon": horizon, **audit})
                lags = [v for v in (2, 3, 5, 9, 17, 33, 49, 96, 192, 288, 672) if v <= context]
                rolling = [v for v in (4, 16, 96, 288, 672) if v <= context]
                for variant, parameters in enumerate(config["tree_candidates"]):
                    model = TreeModel(features, lags, rolling, parameters, seed=config["seed"],
                                      threshold_kw=config["mape_threshold_kw"], ramp_threshold_kw=ramp_threshold)
                    compact = compact_training(model, config, frame, meta, train_origins, h, context)
                    model.fit_compact(compact, max_pairs=config.get("max_training_pairs", 180000))
                    pred, latency = predict_frame(model, config, frame, meta, val_origins, h, context)
                    score = mape_score(val_y, pred, val_mask, config["mape_threshold_kw"])["MAPE"]
                    record = {"model": f"lightgbm_ctx{context}_v{variant}", "horizon": horizon,
                              "validation_MAPE": score, "ms_per_origin_batch": latency, "status": "full_validation",
                              **model.fit_audit}
                    records.append(record)
                    if best_tree is None or score < best_tree[0]: best_tree = (score, model, pred, context, parameters)
                    print(f"[validation] {horizon} {record['model']} MAPE={score:.5f}%", flush=True)
                    del compact; gc.collect()
            _, base, _, context, params = best_tree
            train_origins, _ = plan(config, frame, "train", h, context)
            expert = TreeModel(features, base.params["lags"], base.params["rolling"], params,
                seed=config["seed"], threshold_kw=config["mape_threshold_kw"], jump=True, ramp_threshold_kw=ramp_threshold)
            compact = compact_training(expert, config, frame, meta, train_origins, h, context)
            expert.fit_compact(compact, max_pairs=config.get("max_training_pairs", 180000)); del compact
            pred, latency = predict_frame(expert, config, frame, meta, val_origins, h, context)
            score = mape_score(val_y, pred, val_mask, config["mape_threshold_kw"])["MAPE"]
            records.append({"model": "jump_expert", "horizon": horizon, "validation_MAPE": score, "status": "full_validation", "ms_per_origin_batch": latency})
            family_candidates += [("lightgbm", *best_tree[:4]), ("jump_expert", score, expert, pred, context)]
            # CPU-only fallback is trained explicitly for unavailable runtime telemetry.
            power = TreeModel([], [2, 3, 5, 9, 17, 33, 49, 96], [4, 16, 96], params, seed=config["seed"], threshold_kw=config["mape_threshold_kw"])
            origins, _ = plan(config, frame, "train", h, 96)
            compact = compact_training(power, config, frame, meta, origins, h, 96)
            power.fit_compact(compact, max_pairs=config.get("max_training_pairs", 180000)); del compact
            pred_power, _ = predict_frame(power, config, frame, meta, val_origins, h, 96)
            score_power = mape_score(val_y, pred_power, val_mask, config["mape_threshold_kw"])["MAPE"]
            family_candidates.append(("power_fallback", score_power, power, pred_power, 96))
            for kind in ("persistence", "seasonal"):
                model = ProfileModel(kind)
                pred, latency = predict_frame(model, config, frame, meta, val_origins, h, 96)
                score = mape_score(val_y, pred, val_mask, config["mape_threshold_kw"])["MAPE"]
                family_candidates.append((kind, score, model, pred, 96))
            screen_y, screen_mask, _ = actual_matrix(frame, screen_origins, h)
            tree_screen, _ = predict_frame(base, config, frame, meta, screen_origins, h, best_tree[3])
            threshold = mape_score(screen_y, tree_screen, screen_mask, config["mape_threshold_kw"])["MAPE"]*1.05
            for kind, model in foundations.items():
                screen, latency = screen_predictions[kind]
                s = mape_score(screen_y, screen[:, :h], screen_mask, config["mape_threshold_kw"])["MAPE"]
                if kind in full_validation or (s <= threshold and latency <= config["foundation"]["max_inference_ms"]):
                    print(f"[full validation foundation] {horizon} {kind} origins={len(val_origins)} screen_MAPE={s:.5f}%", flush=True)
                    if kind in full_validation:
                        cached, latency = full_validation[kind]
                        pred = cached[full_origins.get_indexer(val_origins), :h]
                    else:
                        pred, latency = predict_frame(model, config, frame, meta, val_origins, h, max_context, chunk=8)
                    score = mape_score(val_y, pred, val_mask, config["mape_threshold_kw"])["MAPE"]
                    family_candidates.append((kind, score, model, pred, max_context))
                    records.append({"model": kind, "horizon": horizon, "validation_MAPE": score, "screen_MAPE": s, "status": "full_validation", "ms_per_origin_batch": latency})
                else:
                    records.append({"model": kind, "horizon": horizon, "screen_MAPE": s, "status": "screened_not_promoted", "ms_per_origin_batch": latency})
            if gpu is not None:
                entry = gpu["selected"].get(horizon)
                if entry:
                    model = load_bundle_model(gpu_bundle, entry["state"])
                    pred, latency = predict_frame(model, config, frame, meta, val_origins, h, entry["context"])
                    score = mape_score(val_y, pred, val_mask, config["mape_threshold_kw"])["MAPE"]
                    label = "gpu_"+model.kind
                    if entry.get("adaptation_status"): label += "_"+entry["adaptation_status"]
                    family_candidates.append((label, score, model, pred, entry["context"]))
            for name, score, model, prediction, ctx in family_candidates:
                model_id = name + "_" + horizon
                relative = save_state(bundle, model_id, model)
                restored = load_bundle_model(bundle, relative)
                # Check exact restored behavior on a deterministic prefix, without test labels.
                check = window(config, frame, meta, val_origins[:2], h, ctx)
                if model.kind == "node_tcn":
                    from src.forecasting.node_inputs import attach_panel
                    check = attach_panel(check, meta["node_panel"], config["protocol"]["latency_minutes"], model.params["fast_context"])
                if not np.allclose(np.maximum(restored.predict(check), 0.0), prediction[:2], rtol=1e-6, atol=1e-5):
                    raise ContractError("Restored model differs from its validation prediction")
                residual = (val_y-prediction)[val_mask & (np.abs(val_y)>config["mape_threshold_kw"])]
                entry = {"model_id": model_id, "kind": model.kind, "state": relative, "context": ctx,
                         "validation_MAPE": score, "residual_q05": float(np.quantile(residual, .05)),
                         "residual_q95": float(np.quantile(residual, .95)), "calibration_n": len(residual)}
                candidates[model_id] = (entry, model)
                records.append({"model": model_id, "horizon": horizon, "validation_MAPE": score, "status": "frozen_candidate"})
                if horizon not in selected or score < selected[horizon]["validation_MAPE"]: selected[horizon] = entry
                if name in ("power_fallback", "persistence") and (horizon not in fallback or score < fallback[horizon]["validation_MAPE"]): fallback[horizon] = entry
            print(f"[selected before test] {horizon} {selected[horizon]['model_id']} validation_MAPE={selected[horizon]['validation_MAPE']:.5f}%", flush=True)
        bundle_record = {"schema_version": 1, "model_version": run.run_id, "horizons": config["horizons"],
            "selected": selected, "fallback": fallback, "feature_registry": registry,
            "emergency_fallback": {h: candidates["persistence_"+h][0] for h in selected},
            "change_risk": {h: candidates["jump_expert_"+h][0] for h in selected},
            "latency_minutes": config["protocol"]["latency_minutes"], "target": meta["label"],
            "mape_threshold_kw": config["mape_threshold_kw"], "config": config,
            "training_identity": training_identity(data_identity, config["protocol"]),
            "training_cutoff": config["protocol"]["train_end"], "selection_cutoff": config["protocol"]["validation_end"],
            "gpu_execution_verified_here": False, "domain_generalization_verified": False,
            "power_training_range": [float(train_values.quantile(.01)), float(train_values.quantile(.99))],
            "files": {str(p.relative_to(bundle)).replace("\\", "/"): sha256_file(p) for p in bundle.rglob("*") if p.is_file()}}
        write_json(bundle/"bundle.json", bundle_record)
        run.write_frozen({"bundle_sha256": sha256_file(bundle/"bundle.json"), "config_sha256": config_digest(config),
                          "source_sha256": config_digest(source_hashes),
                          "data": data_identity, "selected": selected, "test_labels_used_for_selection": False})
        pd.DataFrame(records).to_csv(run.path/"validation_selection.csv", index=False)
        # All candidate choices are frozen before gathering any test targets.
        verify_bundle(bundle)
        candidates = {key: (entry, None) for key, (entry, _) in candidates.items()}
        foundations.clear(); screen_predictions.clear(); full_validation.clear(); gc.collect()
        test_foundations = {}
        all_test_origins, _ = plan(config, frame, "test", 1, max_context)
        for horizon, h in config["horizons"].items():
            origins, audit = plan(config, frame, "test", h, max_context)
            plans.append({"split": "test", "horizon": horizon, **audit})
            for model_id, (entry, _) in candidates.items():
                if not model_id.endswith("_"+horizon): continue
                model = load_bundle_model(bundle, entry["state"])
                if isinstance(model, FoundationModel):
                    forecast_h, key = foundation_forecast_identity(model, h, entry["context"])
                    if key not in test_foundations:
                        print(f"[complete foundation test] {model.kind} origins={len(all_test_origins)}", flush=True)
                        test_foundations[key] = predict_frame(model, config, frame, meta, all_test_origins, forecast_h, entry["context"], chunk=8)
                    cached, latency = test_foundations[key]
                    prediction = cached[all_test_origins.get_indexer(origins), :h]
                else:
                    prediction, latency = predict_frame(model, config, frame, meta, origins, h, entry["context"])
                all_predictions.append(_predictions(run, frame, meta, origins, h, horizon, model_id, prediction))
                del model; gc.collect()
            print(f"[dense test] {horizon} origins={len(origins)}", flush=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        run.write_predictions(predictions)
        disk = pd.read_parquet(run.path/"predictions.parquet")
        metrics = score_table(disk, config["mape_threshold_kw"])
        pd.testing.assert_frame_equal(metrics, score_table(predictions, config["mape_threshold_kw"]), check_exact=True)
        metrics["selected_on_validation"] = [selected[h]["model_id"] == m for h, m in zip(metrics.horizon, metrics.model)]
        metrics.to_csv(run.path/"metrics.csv", index=False)
        score_table(disk, config["mape_threshold_kw"], ("horizon", "model", "lead")).to_csv(run.path/"lead_metrics.csv", index=False)
        score_table(disk.assign(utc_day=disk.timestamp.dt.strftime("%Y-%m-%d")), config["mape_threshold_kw"], ("horizon", "model", "utc_day")).to_csv(run.path/"daily_metrics.csv", index=False)
        ramp = frame.power_kw.diff().abs()
        rows = []
        for (horizon, model_id), group in disk.groupby(["horizon", "model"]):
            is_ramp = ramp.reindex(pd.DatetimeIndex(group.timestamp)).to_numpy() >= ramp_threshold
            score = mape_score(group.actual.to_numpy()[is_ramp], group.predicted.to_numpy()[is_ramp], group.valid_label.to_numpy()[is_ramp], config["mape_threshold_kw"])
            rows.append({"horizon": horizon, "model": model_id, **score, "ramp_threshold_kw": ramp_threshold})
        pd.DataFrame(rows).to_csv(run.path/"ramp_metrics.csv", index=False)
        run.write_split_audit({"plans": plans, "all_horizons_have_their_own_test_tail": True,
                               "all_training_history_used_before_cutoff": True, "overlapping_errors_are_not_independent": True})
        if not config.get("skip_plots", False): plot_replay(run.path, disk, selected)
        write_report(run.path, metrics, selected, config, data_identity)
        run.write_test_report({"saved_prediction_metrics_exact": True, "restored_before_test": True,
                               "bundle_verified": True, "test_used_for_selection": False})
        run.finalize(status="completed"); print_results(run.path)
        return run.path
    except Exception as exc:
        run.finalize(status="failed", error=f"{type(exc).__name__}: {exc}"); raise


def plot_replay(path, data, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(selected), 1, figsize=(13, 3*len(selected)), squeeze=False)
    for ax, (h, entry) in zip(axes[:, 0], selected.items()):
        group = data[(data.horizon == h) & (data.model == entry["model_id"])]
        if h != "15min": group = group[group.origin_timestamp == group.origin_timestamp.min()]
        ax.plot(group.timestamp, group.actual, color="black", label="Observed")
        ax.plot(group.timestamp, group.predicted, label=entry["model_id"], alpha=.85)
        ax.set(title=f"Seren cluster-IT | {h} | selected on validation", ylabel="kW (inferred units)")
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path/"figures"/"rolling_predictions.png", dpi=150); plt.close(fig)


def write_report(path, metrics, selected, config, identity):
    rows = ["|跨度|验证选定模型|验证 MAPE|测试 MAPE|测试起点数|", "|---|---|---:|---:|---:|"]
    for h, entry in selected.items():
        score = metrics[(metrics.horizon == h)&(metrics.model == entry["model_id"])].iloc[0]
        rows.append(f"|{h}|{entry['model_id']}|{entry['validation_MAPE']:.5f}%|{score.MAPE:.5f}%|{score.origins}|")
    (path/"engineering_report.md").write_text("# 滚动功率预测工程运行报告\n\n" + "\n".join(rows) +
        "\n\n本轮是已查看 AcmeTrace 快照上的工程回测，不是新盲测。训练使用截止前全部合法历史，候选只在验证集选型，测试前冻结。"
        "精度评价仅 MAPE；abs(y)<=配置阈值的有效标签被排除，并记录计数。所有同跨度模型使用同一测试起点和标签掩码。"
        "长跨度误差重叠，不是独立样本。\n\n"
        "Seren 标签是上报服务器求和的 cluster-IT，不是设施总表；单位仍由 W 推断换算，unit_verified=false。"
        "同一集群不同时间的回测不证明跨中心泛化。按时刻可见的排队/启动信号帮助预测有先兆的变化，未提前观测到的随机事件不能保证预测。\n\n"
        "部署目录 deploy/ 可独立加载；缺少运行指标时使用显式功率回退并返回质量标记。"
        "CPU 验证不代表 NVIDIA 正式训练；GPU 交接另有一键脚本及无测试标签的数据包。\n\n"
        f"数据缓存身份：{identity['frame_sha256']}。data_usage_by_day.csv、data_coverage.csv、raw_metric_inventory.csv、split_audit.json 记录使用和排除情况。"
        "validation_selection.csv 记录候选筛选和失败原因；screened_not_promoted 表示没有完整验证，不可当作完整测试排名。\n\n"
        "突变分层见 ramp_metrics.csv；它使用训练期功率差分阈值，仍只报告 MAPE，不把总体收益等同于突变收益。\n", encoding="utf-8")


def print_results(path):
    path = resolve_path(path)
    m = read_json(path/"manifest.json")
    if m.get("status") != "completed": raise ContractError("Run is incomplete")
    metrics = pd.read_csv(path/"metrics.csv")
    print("滚动功率预测工程 | MAPE(%) 越低越好 | selected 表示验证集选型")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    selection = pd.read_csv(path/"validation_selection.csv")
    skipped = selection[selection.status.isin(["unavailable", "screened_not_promoted"])].copy()
    if len(skipped):
        skipped["test_MAPE"] = "N/A"
        columns = [c for c in ("horizon", "model", "status", "screen_MAPE", "test_MAPE", "ms_per_origin_batch", "reason") if c in skipped]
        print("基础模型筛选记录（未完整验证的候选没有测试成绩）：")
        print(skipped[columns].fillna("N/A").to_string(index=False))
    print(f"Run: {path}")
