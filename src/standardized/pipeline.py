"""Standard backend: train auxiliaries, validate, freeze, reload and score MAPE."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.evaluation.artifacts import PREDICTION_COLUMNS, RunDirectory
from src.forecasting.contracts import HORIZONS, STEP, timestamp
from src.standardized.data import FEATURES, POWER, inputs_for, load_dataset, plan_origins, protect_output, truth
from src.prediction import PowerForecaster, PowerModelTrainer
from src.standardized.metrics import score
from src.standardized.model_bridge import method_config, model_input, supervised_batch, training_batches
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
    # Model support/options have one owner: the public model configuration.
    method_config(config)
    if not np.isfinite(config["mape_threshold_kw"]) or config["mape_threshold_kw"] < 0:
        raise ContractError("MAPE近零阈值必须非负且有限。")
    if not isinstance(config.get("batch_size", 8), int) or config.get("batch_size", 8) < 1:
        raise ContractError("batch_size必须为正整数。")


def verify_bundle(path):
    root = resolve_path(path)
    record = read_json(root / "bundle.json")
    if record.get("experiment_type") != TYPE or record.get("schema_version") not in (1, 2):
        raise ContractError("需要标准后端的完整deploy，不能直接使用旧GPU中间包。")
    for relative, expected in record["files"].items():
        file = (root / relative).resolve()
        if root not in file.parents or not file.is_file() or sha256_file(file) != expected:
            raise ContractError(f"模型包文件缺失、越界或哈希不一致：{relative}")
    if record['schema_version'] == 1:
        states = list(record['main_states'].values()) + [p for entries in record['auxiliary_states'].values() for p in entries.values()]
        if any(state not in record['files'] for state in states):
            raise ContractError('模型包有未受哈希保护的状态引用。')
    else:
        method_root = (root / record['method_path']).resolve()
        if root not in method_root.parents or (method_root / 'model.json').relative_to(root).as_posix() not in record['files']:
            raise ContractError('独立模型路径越界或未受哈希保护。')
    if 'metadata.json' not in record['files']:
        raise ContractError('元数据未受哈希保护。')
    return record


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
    if timestamp(config['protocol']['test_end']) > frame.index[-1] + STEP:
        raise ContractError('测试截止超过输入数据末尾。')
    output = protect_output(config['output_root'], [config['data']['path'], cache / 'frame.parquet'], config['data'].get('raw_root'))
    from src.standardized.training_pool import TrainingPool
    pool = TrainingPool(config['supplemental_training'], config) if config.get('supplemental_training') else None
    if pool:
        identity = {**identity, 'supplemental_training': pool.identity}
    run = RunDirectory.create(output)
    kinds = config['main']['models']
    run.write_manifest({'experiment_type': TYPE, 'config': config, 'environment': environment_report(seed=config['seed']),
                        'synthetic': False, 'research_result': False, 'purpose': 'backend_development_replay',
                        'target': meta['label'], 'data_cache': str(cache), 'main_models': kinds, 'model_api_version': 1,
                        'issuance': {'mode': 'rolling_backtest', 'stride_minutes': 15 * config['protocol'].get('evaluation_stride_points', 1),
                                     'weights_retrained_per_origin': False}})
    try:
        print(f'封装模型 run={run.run_id}; 主模型={kinds}; 频率固定15分钟', flush=True)
        run.write_data_audit(identity)
        sources = {str(path.relative_to(PROJECT_ROOT)).replace(chr(92), '/'): sha256_file(path)
                   for directory in ('src', 'scripts') for path in (PROJECT_ROOT / directory).rglob('*.py')}
        write_json(run.path / 'source_hashes.json', sources)
        trainer = PowerModelTrainer(method_config(config))
        val_master = plan_origins(frame, config, 'validation', 1)
        validation_inputs = model_input(frame, meta, val_master, config)
        print(f'[主功率验证] {len(val_master)}个起点；通过统一模型API计算', flush=True)
        trainer.prepare_validation(validation_inputs)
        feature_audit, weight_rows, plans, validation_rows, training_reports = [], [], [], [], []
        for name, horizon in config['horizons'].items():
            origins = plan_origins(frame, config, 'validation', horizon)
            train_origins = plan_origins(frame, config, 'train', horizon)
            plans += [{'split': split, 'horizon': name, 'origins': len(values), 'first': str(values[0]), 'last': str(values[-1])}
                      for split, values in (('train', train_origins), ('validation', origins))]
            indices = val_master.get_indexer(origins)
            if (indices < 0).any():
                raise ContractError('验证起点不在公共主预测窗口。')
            print(f'[模型训练/校准] {name}, 训练起点={len(train_origins)}, 验证起点={len(origins)}', flush=True)
            trainer.fit(name, training_batches(frame, meta, train_origins, name, config),
                        additional_batches=pool.batches(name) if pool else None)
            report = trainer.calibrate(supervised_batch(frame, meta, origins, name, config, config['protocol']['validation_end']))
            training_reports.append({key: report[key] for key in ('horizon', 'selected_training_candidate', 'training_candidates', 'hdsf_local_fit')
                                     if key in report})
            feature_audit.extend({'horizon': name, **row} for row in report['features'])
            validation_rows.extend({'horizon': name, 'model': method, **values} for method, values in report['validation'].items())
            selection = config.get('auxiliary', {}).get('selection') or {}
            selection_mode = selection.get('mode', 'in_sample')
            alpha_source = 'fixed' if selection_mode == 'fixed_alpha' else 'validation'
            for key, policy in report['policies'].items():
                weight_rows.append({'horizon': name, 'available_fields': key, **policy,
                                    'selection_mode': selection_mode, 'alpha_source': alpha_source,
                                    **{'weight_' + f: policy['field_weights'].get(f, 0) for f in FEATURES}})
            print(f"[验证MAPE] {name} 主功率={report['validation']['main_power']['MAPE']:.5f}%, 最终={report['validation']['standard_power']['MAPE']:.5f}%", flush=True)
            for candidate in report['training_candidates']:
                print(f"  训练方案={candidate['candidate']}, 验证MAPE={candidate['MAPE']:.5f}%, 选中={candidate['candidate'] == report['selected_training_candidate']}", flush=True)
        write_json(run.path / 'training_data_usage.json', {'primary_model_fine_tuned': False, 'auxiliary_trained': config.get('auxiliary', {}).get('enabled', True),
            'auxiliary_selection': config.get('auxiliary', {}).get('selection'),
            'level_correction': config.get('level_correction'),
            'supplemental_training': pool.identity if pool else None, 'pool_consumption': pool.audit if pool else [],
            'selection_split': 'validation_only', 'candidates': training_reports})
        pd.DataFrame(feature_audit).to_csv(run.path / 'input_feature_selection.csv', index=False)
        pd.DataFrame(weight_rows).to_csv(run.path / 'auxiliary_weights.csv', index=False)
        pd.DataFrame(validation_rows).to_csv(run.path / 'validation_selection.csv', index=False)
        method = trainer.build(model_version=run.run_id)
        probe = validation_inputs.take(slice(0, 2))
        before_restore = method.predict(probe)
        bundle = run.path / 'deploy'
        bundle.mkdir()
        method.save(bundle / 'model')
        description = method.describe()
        method.close(); gc.collect()
        restored = PowerForecaster.load(bundle / 'model')
        restored_probe = restored.predict(probe)
        for name in config['horizons']:
            np.testing.assert_allclose(restored_probe.forecasts[name].total_power_kw, before_restore.forecasts[name].total_power_kw,
                                       rtol=1e-5, atol=1e-4)
        write_json(bundle / 'metadata.json', meta)
        record = {'schema_version': 2, 'experiment_type': TYPE, 'model_version': run.run_id, 'method_path': 'model',
                  'frequency': '15min', 'input_fields': [POWER, *FEATURES], 'target': meta['label'], 'config': config,
                  'main_models': list(description['main_models']), 'main_weights': description['main_weights'],
                  'main_fusion': description['main_fusion'],
                  'files': {p.relative_to(bundle).as_posix(): sha256_file(p) for p in bundle.rglob('*') if p.is_file()}}
        write_json(bundle / 'bundle.json', record)
        frozen_hash = sha256_file(bundle / 'bundle.json')
        run.write_frozen({'bundle_sha256': frozen_hash, 'config_sha256': config_digest(config),
                          'source_sha256': config_digest(sources), 'data_identity': identity, 'test_used_for_selection': False})
        verify_bundle(bundle)
        test_master = plan_origins(frame, config, 'test', 1)
        print(f'[冻结模型测试] {len(test_master)}个起点；评价层仅接收ModelOutput', flush=True)
        result = restored.predict(model_input(frame, meta, test_master, config), diagnostics=True, ablations=True)
        predictions, effective_rows = [], []
        for name, horizon in config['horizons'].items():
            origins = plan_origins(frame, config, 'test', horizon)
            indices = test_master.get_indexer(origins)
            if (indices < 0).any():
                raise ContractError('测试起点与公共窗口不一致。')
            forecast = result.forecasts[name]
            for model, values in forecast.components.items():
                predictions.append(predictions_frame(run, meta, origins, name, horizon, model, values[indices], frame))
            np.testing.assert_array_equal(forecast.components['without_all_auxiliary'], forecast.components['main_power'])
            for row, origin in zip(indices, origins):
                effective_rows.append({'horizon': name, 'origin_timestamp': origin,
                                       **{field: float(values[row]) for field, values in forecast.effective_weights.items()}})
            plans.append({'split': 'test', 'horizon': name, 'origins': len(origins), 'first': str(origins[0]), 'last': str(origins[-1])})
        restored.close()
        table = pd.concat(predictions, ignore_index=True)
        run.write_predictions(table)
        disk = pd.read_parquet(run.path / 'predictions.parquet')
        metrics = metrics_for(disk, config['mape_threshold_kw'])
        pd.testing.assert_frame_equal(metrics, metrics_for(table, config['mape_threshold_kw']), check_exact=True)
        metrics.to_csv(run.path / 'metrics.csv', index=False)
        metrics_for(disk, config['mape_threshold_kw'], ('horizon', 'model', 'lead')).to_csv(run.path / 'lead_metrics.csv', index=False)
        metrics_for(disk.assign(utc_day=disk.timestamp.dt.strftime('%Y-%m-%d')), config['mape_threshold_kw'],
                    ('horizon', 'model', 'utc_day')).to_csv(run.path / 'daily_metrics.csv', index=False)
        pd.DataFrame(effective_rows).to_parquet(run.path / 'effective_weights.parquet', index=False)
        run.write_split_audit({'plans': plans, 'same_origins_labels_and_masks_per_horizon': True, 'overlapping_errors_are_not_independent': True})
        if sha256_file(bundle / 'bundle.json') != frozen_hash:
            raise ContractError('测试期间冻结模型包发生变化。')
        run.write_test_report({'saved_prediction_metrics_exact': True, 'restored_before_test': True,
                               'model_api_shared_with_http': True, 'all_missing_aux_equals_main_exactly': True, 'test_used_for_selection': False})
        write_report(run.path, meta, metrics, feature_audit, config)
        run.finalize(status='completed'); print_results(run.path)
        return run.path
    except BaseException as exc:
        run.finalize(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise


def write_report(path, meta, metrics, feature_audit, config):
    fusion_name = config['main'].get('fusion', 'equal')
    fusion = {'hdsf': 'HDSF分段融合', 'hdsf_equal': '等权成员融合（含本地模型）'}.get(fusion_name, '固定等权')
    rows = ["# 标准化后端开发回放", "", f"数据：{meta['dataset_id']}；目标来源：{meta['label'].get('source_quantity')}。",
            "", f"本次主模型使用{fusion}，基础成员为{', '.join(config['main']['models'])}。辅助分支启用状态为{config.get('auxiliary', {}).get('enabled', True)}。辅助总权重不超过0.5。",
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
    manifest = read_json(root / "manifest.json")
    metrics = pd.read_csv(root / "metrics.csv")
    pivot = metrics.pivot(index="model", columns="horizon", values="MAPE")
    order = [name for name in HORIZONS if name in pivot.columns]
    labels = {"chronos2": "Chronos-2", "tirex2": "TiRex-2", "main_power": "纯功率主预测",
              "standard_power": "主功率＋辅助", "persistence_baseline": "最近功率基线",
              "timesfm": "TimesFM 2.5", "seasonal_baseline": "日周期基线",
              "mean_chronos2_tirex2": "Chronos＋TiRex", "mean_chronos2_timesfm": "Chronos＋TimesFM",
              "mean_tirex2_timesfm": "TiRex＋TimesFM",
              "hdsf": "HDSF", "hdsf_foundation_only": "HDSF仅基础成员",
              "hdsf_with_local": "HDSF含本地成员", "hdsf_local": "HDSF本地功率树",
              "hdsf_global_weights": "HDSF全跨度统一权重", "hdsf_equal_weights": "HDSF全成员等权",
              "main_equal_weights": "基础成员等权",
              "without_all_auxiliary": "去掉全部辅助"}
    if not manifest.get('config', {}).get('auxiliary', {}).get('enabled', True):
        labels['standard_power'] = '最终预测（辅助关闭）'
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
