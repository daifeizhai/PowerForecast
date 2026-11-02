"""Public model contract, architecture ownership and frozen-state regressions."""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import json

import numpy as np
import pytest

from src.data.contracts import ContractError
from src.prediction import (FEATURES, HorizonForecast, ModelConfig, ModelInput, ModelOutput,
                            PowerForecaster, PowerModelTrainer, SupervisedBatch)

STEP = np.timedelta64(15, 'm')


def inputs(batch=128, context=96):
    base = np.datetime64('2024-01-01T00:00:00', 'ns')
    origin = base + (context + np.arange(batch)) * STEP
    times = origin[:, None] - np.arange(context, 0, -1)[None, :] * STEP
    slots = np.arange(batch)[:, None] + np.arange(context)[None, :]
    power = 500 + 40 * np.sin(slots / 11)
    features = {'gpu_utilization': 50 + 20 * np.sin((slots + 1) / 11), 'cpu_utilization': 40 + 10 * np.cos(slots / 13)}
    return ModelInput(power, times, origin, times + STEP, features)


def supervised(x, horizon='15min'):
    count = {'15min': 1, '4h': 16}[horizon]
    y = 500 + 40 * np.sin((np.arange(x.batch_size)[:, None] + x.context_points + np.arange(count)[None, :]) / 11)
    available = x.target_timestamps(count) + 2 * STEP
    return SupervisedBatch(x, horizon, y, np.ones(y.shape, bool), available, available.max())


@pytest.fixture(scope='module')
def fitted():
    cfg = ModelConfig(context_points=96, horizons=('15min',), main_models=('persistence',), batch_size=32,
                      auxiliary={'tree': {'num_leaves': 3, 'num_boost_round': 5, 'min_data_in_leaf': 10},
                                 'max_training_pairs': 3000, 'weight_grid': [0, .25, .5]})
    trainer = PowerModelTrainer(cfg)
    x = inputs()
    trainer.fit('15min', [supervised(x)])
    report = trainer.calibrate(supervised(x.take(slice(0, 32))))
    model = trainer.build(model_version='fixture')
    return x, cfg, trainer, model, report


def test_inputs_are_fixed_immutable_and_have_no_label_slot():
    x = inputs(2)
    assert set(x.past_features) == set(FEATURES)
    assert np.isnan(x.past_features['memory_utilization']).all()
    assert not hasattr(x, 'targets_kw')
    with pytest.raises(TypeError):
        ModelInput(x.past_total_power_kw, x.history_timestamps, x.origin_timestamps, x.power_available_at, targets_kw=np.ones((2, 1)))
    with pytest.raises(FrozenInstanceError):
        x.origin_timestamps = x.origin_timestamps.copy()
    with pytest.raises(ValueError):
        x.past_total_power_kw[0, 0] = 1
    original = np.array(x.past_total_power_kw)
    copied = ModelInput(original, x.history_timestamps, x.origin_timestamps, x.power_available_at)
    original[:] = 9
    assert not (copied.past_total_power_kw == 9).all()


def test_model_rejects_coarse_jittered_or_unavailable_history():
    x = inputs(2)
    with pytest.raises(ContractError, match='连续15分钟'):
        replace(x, history_timestamps=x.history_timestamps + np.timedelta64(1, 's'))
    with pytest.raises(ContractError, match='尚不可用'):
        replace(x, power_available_at=x.power_available_at + 2 * STEP)
    with pytest.raises(ContractError, match='固定GPU'):
        replace(x, past_features={'unexpected': np.ones((2, 96))})
    with pytest.raises(ContractError, match='布尔'):
        replace(x, past_total_power_kw=np.ones((2, 96), bool))


def test_supervised_labels_cannot_cross_declared_cutoff():
    batch = supervised(inputs(2))
    with pytest.raises(ContractError, match='截止前'):
        replace(batch, cutoff=batch.label_available_at.min() - STEP)
    with pytest.raises(ContractError, match='形状'):
        replace(batch, targets_kw=np.ones((2, 16)))


def test_inference_api_has_no_training_entrypoint_and_freezes_choices(fitted):
    x, cfg, trainer, model, _ = fitted
    assert not hasattr(model, 'fit') and not hasattr(model, 'calibrate')
    with pytest.raises(ContractError, match='已冻结'):
        trainer.fit('15min', [supervised(x)])
    with pytest.raises(ContractError):
        trainer.calibrate(supervised(x))
    with pytest.raises(TypeError):
        cfg.auxiliary['tree']['num_leaves'] = 99
    before = model.predict(x.take(slice(0, 2))).forecasts['15min'].total_power_kw.copy()
    description = model.describe()
    description['policies']['15min']['power_only']['auxiliary_weight'] = .5
    np.testing.assert_array_equal(before, model.predict(x.take(slice(0, 2))).forecasts['15min'].total_power_kw)


def test_untrained_and_partial_trainer_cannot_be_silently_used():
    cfg = ModelConfig(context_points=96, horizons=('15min',), main_models=('persistence',))
    trainer = PowerModelTrainer(cfg)
    with pytest.raises(ContractError, match='全部跨度'):
        trainer.build()
    with pytest.raises(ContractError, match='校准'):
        PowerForecaster(cfg).predict(inputs(2))


def test_cache_identity_and_optional_removal(fitted):
    x, _, _, model, _ = fitted
    part = x.take(slice(0, 3))
    cached = model.forecast_main(part)
    result = model.predict(part.without_features()).forecasts['15min']
    np.testing.assert_array_equal(result.total_power_kw, cached.total_power_kw[:, :1])
    assert (result.effective_weights['main'] == 1).all()
    with pytest.raises(TypeError):
        model.predict(replace(part, past_total_power_kw=part.past_total_power_kw + 1), main_cache=cached)
    with pytest.raises(ContractError, match='缓存不匹配'):
        model._check_main(replace(part, past_total_power_kw=part.past_total_power_kw + 1), cached)
    with pytest.raises(TypeError):
        cached.components['persistence'] = np.zeros_like(cached.total_power_kw)


def test_history_fallback_owned_by_model_and_stale_power_rejected(fitted):
    x, _, _, model, _ = fitted
    part = x.take(slice(0, 2))
    missing = np.array(part.past_total_power_kw); missing[:, :90] = np.nan
    sparse = replace(part, past_total_power_kw=missing)
    result = model.predict(sparse).forecasts['15min']
    assert all(v == 'persistence_insufficient_power_history' for v in result.fallback)
    assert (result.effective_weights['main'] == 1).all()
    with pytest.raises(ContractError, match='独立诊断'):
        model.predict(sparse, diagnostics=True)
    stale = np.array(part.past_total_power_kw); stale[:, -9:] = np.nan
    with pytest.raises(ContractError, match='超过2小时'):
        model.predict(replace(part, past_total_power_kw=stale))


def test_result_shapes_units_and_weight_invariants(fitted):
    x, _, _, model, _ = fitted
    result = model.predict(x.take(slice(0, 2)), diagnostics=True, ablations=True)
    assert result.unit == 'kW' and result.frequency == '15min'
    forecast = result.forecasts['15min']
    assert forecast.total_power_kw.shape == (2, 1)
    assert set(forecast.effective_weights) == {'main', *FEATURES}
    np.testing.assert_allclose(sum(forecast.effective_weights.values()), 1)
    with pytest.raises(ContractError, match='单位固定'):
        ModelOutput(result.forecasts, model.model_version, unit='ratio')
    with pytest.raises(ContractError, match='归一'):
        replace(forecast, effective_weights={n: np.full(2, .1) for n in forecast.effective_weights})
    with pytest.raises(ContractError, match='连续15分钟'):
        replace(forecast, target_timestamps=forecast.target_timestamps + np.timedelta64(1, 's'))


def test_model_only_save_reload_and_checksum_without_dataset_files(fitted, tmp_path, monkeypatch):
    x, _, _, model, _ = fitted
    destination = model.save(tmp_path / 'model_only')
    record = json.loads((destination / 'model.json').read_text(encoding='utf-8'))
    assert not {'data', 'protocol', 'output_root', 'target', 'train_end'} & set(record['config'])
    assert not list(destination.rglob('*.parquet')) and not list(destination.rglob('*.csv'))
    import pandas as pd
    monkeypatch.setattr(pd, 'read_parquet', lambda *a, **k: (_ for _ in ()).throw(AssertionError('dataset read inside model')))
    restored = PowerForecaster.load(destination)
    np.testing.assert_array_equal(restored.predict(x).forecasts['15min'].total_power_kw,
                                  model.predict(x).forecasts['15min'].total_power_kw)
    with pytest.raises(FileExistsError):
        model.save(destination)
    (destination / 'model.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ContractError, match='哈希'):
        PowerForecaster.load(destination)


def test_architecture_model_does_not_import_application_layers():
    for path in Path('src/prediction').glob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                name = node.module or ''
                assert not name.startswith(('src.standardized', 'src.evaluation', 'src.training', 'scripts')), (path, name)
                if name.startswith('src.data.'):
                    assert name == 'src.data.contracts', (path, name)
    for name in ('src/standardized/pipeline.py', 'src/standardized/runtime.py', 'src/standardized/model_bridge.py'):
        tree = ast.parse(Path(name).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('src.prediction'):
                assert node.module == 'src.prediction', (name, node.module)
