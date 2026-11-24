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


def test_hdsf_segments_use_only_valid_labels_and_purge_overlapping_targets():
    from src.prediction.hdsf import _purged_folds, fit_hdsf

    x = inputs(batch=12 * 96).take(slice(0, None, 96))
    first = np.full((12, 96), 50.)
    second = np.full_like(first, 100.)
    local = np.full_like(first, 140.)
    truth = np.concatenate((first[:, :48], second[:, 48:]), axis=1)
    valid = np.ones_like(truth, dtype=bool)
    valid[:, 0] = False
    available = x.target_timestamps(96) + STEP
    batch = SupervisedBatch(x, '24h', truth, valid, available, available.max())
    corrupted = replace(batch, targets_kw=np.where(valid, truth, 100000.))
    members = {'persistence': first, 'seasonal': second}
    fitted = fit_hdsf(members, local, batch, 1.)
    assert fitted.as_dict() == fit_hdsf(members, local, corrupted, 1.).as_dict()
    np.testing.assert_allclose(fitted.foundation, np.eye(2))
    prediction, _ = fitted.predict(members, local)
    np.testing.assert_allclose(prediction, truth)

    rolling = inputs(batch=96).origin_timestamps
    for training, held in _purged_folds(rolling, 16):
        assert (abs(rolling[training, None] - rolling[held]) >= 16 * STEP).all()
    with pytest.raises(ContractError, match='独立验证折'):
        fit_hdsf(members, local, replace(batch, inputs=inputs(batch=12),
                 label_available_at=inputs(batch=12).target_timestamps(96) + STEP), 1.)


def test_hdsf_equal_weights_average_members_and_local_without_fitting():
    from src.prediction.hdsf import fit_equal_weights

    x = inputs(batch=12 * 96).take(slice(0, None, 96))
    first = np.full((12, 96), 50.)
    second = np.full_like(first, 100.)
    local = np.full_like(first, 140.)
    truth = np.concatenate((first[:, :48], second[:, 48:]), axis=1)
    valid = np.ones_like(truth, dtype=bool)
    available = x.target_timestamps(96) + STEP
    batch = SupervisedBatch(x, '24h', truth, valid, available, available.max())
    members = {'persistence': first, 'seasonal': second}
    fitted = fit_equal_weights(members, local, batch, 1.)
    assert fitted.mix == 1.
    np.testing.assert_allclose(fitted.foundation, np.full((2, 2), .5))
    np.testing.assert_allclose(fitted.with_local, np.full((2, 3), 1 / 3))
    np.testing.assert_allclose(fitted.global_weights, np.full((1, 3), 1 / 3))
    prediction, details = fitted.predict(members, local, diagnostics=True)
    np.testing.assert_allclose(prediction, (first + second + local) / 3)
    np.testing.assert_allclose(details['hdsf_equal_weights'], prediction)
    np.testing.assert_allclose(details['main_equal_weights'], (first + second) / 2)


def test_hdsf_equal_trainer_freezes_and_predicts_uniform_average():
    cfg = ModelConfig(context_points=96, horizons=('15min', '4h'), main_models=('persistence', 'seasonal'),
                      main_fusion='hdsf_equal', batch_size=24,
                      auxiliary={'enabled': False, 'tree': {'num_boost_round': 5, 'num_leaves': 3, 'min_data_in_leaf': 5}})
    trainer = PowerModelTrainer(cfg)
    x = inputs(batch=64)
    for name, _ in (('15min', 1), ('4h', 16)):
        trainer.fit(name, [supervised(x.take(slice(0, 32)), name)])
        trainer.calibrate(supervised(x.take(slice(56, 64)), name))
    model = trainer.build(model_version='hdsf-equal')
    output = model.predict(x.take(slice(0, 8)), diagnostics=True)
    for name in ('15min', '4h'):
        weights, _ = model._hdsf[name]
        assert weights.mix == 1.
        forecast = output.forecasts[name]
        expected = (forecast.components['persistence'] + forecast.components['seasonal']
                    + forecast.components['hdsf_local']) / 3
        np.testing.assert_allclose(forecast.total_power_kw, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(forecast.total_power_kw, forecast.components['hdsf'], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(forecast.effective_weights['main'], 1.)
    with pytest.raises(ContractError, match='equal、hdsf或hdsf_equal'):
        ModelConfig(context_points=96, horizons=('15min',), main_models=('persistence',), main_fusion='fitted')
    with pytest.raises(ContractError, match='enabled'):
        ModelConfig(context_points=96, horizons=('15min',), main_models=('persistence',),
                    level_correction={'horizons': {'24h': {}}})


def test_fixed_alpha_auxiliary_policy_is_validation_free_and_falls_back_per_row():
    from src.prediction.fusion import apply_policies, calibrate

    main = np.array([[100.], [200.], [300.], [400.]])
    auxiliary = {'gpu_utilization': np.array([[120.], [180.], [330.], [380.]]),
                 'cpu_utilization': np.array([[80.], [220.], [270.], [420.]])}
    qualities = {name: np.ones(4) for name in FEATURES}
    qualities['cpu_utilization'] = np.array([1., 1., 1., 0.])
    y = np.array([[110.], [190.], [290.], [390.]])
    valid = np.ones_like(y, bool)
    settings = {'mape_threshold_kw': 1.0, 'horizon': '15min',
                'auxiliary': {'weight_grid': [0, .25, .5],
                              'selection': {'mode': 'fixed_alpha', 'alpha': .25, 'fields': 'all_present_equal',
                                            'horizon_overrides': {'15min': .25, '3d': .1, '24h': 0.}}}}
    policies = calibrate(main, auxiliary, qualities, y, valid, settings)
    assert set(policies) == {'power_only', 'gpu_utilization', 'cpu_utilization',
                             'gpu_utilization+cpu_utilization'}
    both = (auxiliary['gpu_utilization'] + auxiliary['cpu_utilization']) / 2
    single = auxiliary['gpu_utilization']
    expected = np.concatenate([(main[:3] * .75 + .25 * both[:3]), main[3:] * .75 + .25 * single[3:]])
    prediction, weights = apply_policies(main, auxiliary, qualities, policies)
    np.testing.assert_allclose(prediction, expected)
    np.testing.assert_allclose(weights['main'], np.full(4, .75))
    off = dict(settings, horizon='24h')
    prediction, weights = apply_policies(main, auxiliary, qualities,
                                         calibrate(main, auxiliary, qualities, y, valid, off))
    np.testing.assert_allclose(prediction, main)
    np.testing.assert_allclose(weights['main'], 1.)
    with pytest.raises(ContractError, match='all_present_equal'):
        calibrate(main, auxiliary, qualities, y, valid,
                  {'mape_threshold_kw': 1., 'horizon': '15min',
                   'auxiliary': {'selection': {'mode': 'fixed_alpha', 'fields': 'gains'}}})


def test_level_module_reads_same_clock_last_week_and_rescales_pieces():
    from src.prediction.level import apply_levels, day_piece_levels, resolve_params

    context = 672
    history = (100. + np.arange(context))[None, :]
    origin = np.datetime64('2024-01-08T00:00:00', 'ns')
    targets = origin + (np.arange(96) + 1) * STEP
    params = resolve_params({'kind': 'day', 'method': 'day_lw', 'gamma': 1.})
    levels = day_piece_levels(history, context, targets[None, :], params)
    # target lead i reads history slot i (one week earlier at the same clock time).
    # leads 0..94 (01-08 00:15..23:45) -> slots 0..94 -> mean(100+arange(0,95)) = 147
    np.testing.assert_allclose(levels[0, :95], 147.)
    np.testing.assert_allclose(levels[0, 95], 195.)
    prediction = np.full((1, 96), 500.)
    corrected = apply_levels(prediction, levels, 1., targets[None, :])
    np.testing.assert_allclose(corrected[0, :95], 147.)
    np.testing.assert_allclose(corrected[0, 95], 195.)
    # gamma=0 is a pure pass-through; NaN levels leave the piece untouched.
    np.testing.assert_allclose(apply_levels(prediction, levels, 0., targets[None, :]), prediction)
    untouched = apply_levels(prediction, np.full((1, 96), np.nan), 1., targets[None, :])
    np.testing.assert_allclose(untouched, prediction)
    with pytest.raises(ContractError, match='gamma'):
        from src.prediction.level import resolve_config
        resolve_config({'enabled': True, 'horizons': {'24h': {'kind': 'window', 'est': 'blend'}}}, ('24h',))


def test_level_correction_applies_after_fusion_and_keeps_unleveled_horizons():
    from src.prediction.level import day_piece_levels, resolve_params

    context = 672
    origin = np.datetime64('2024-01-08T00:00:00', 'ns')
    times = origin - np.arange(context, 0, -1) * STEP
    power = (300. + np.arange(context))[None, :]
    x = ModelInput(power, times[None, :], np.array([origin]), times[None, :] + STEP)
    cfg = ModelConfig(context_points=context, horizons=('15min', '24h'), main_models=('persistence',),
                      main_fusion='equal',
                      level_correction={'enabled': True,
                                        'horizons': {'24h': {'kind': 'day', 'method': 'day_lw', 'gamma': 1.}}})
    policy = {'fields': [], 'field_weights': {}, 'auxiliary_weight': 0., 'validation_MAPE': 1.}
    forecaster = PowerForecaster(cfg, policies={name: {'power_only': policy} for name in ('15min', '24h')})
    assert forecaster.describe()['level_correction']['24h']['gamma'] == 1.
    output = forecaster.predict(x, diagnostics=True)
    params = resolve_params({'kind': 'day', 'method': 'day_lw', 'gamma': 1.})
    levels = day_piece_levels(x.past_total_power_kw, context, x.target_timestamps(96), params)
    np.testing.assert_allclose(output.forecasts['24h'].total_power_kw, levels)
    np.testing.assert_allclose(levels, np.full((1, 96), 347.5))
    np.testing.assert_allclose(output.forecasts['15min'].total_power_kw, np.full((1, 1), power[0, -1]))
    diagnostics = output.forecasts['24h'].components
    np.testing.assert_allclose(diagnostics['main_power_no_level'], np.full((1, 96), power[0, -1]))
    with pytest.raises(ContractError, match='至少672'):
        PowerForecaster(ModelConfig(context_points=96, horizons=('24h',), main_models=('persistence',),
                                    level_correction={'enabled': True,
                                                      'horizons': {'24h': {'kind': 'day', 'method': 'day_lw',
                                                                           'gamma': 1.}}}))


def test_hdsf_rejects_validation_origins_inside_training_cutoff():
    trainer = PowerModelTrainer(ModelConfig(context_points=96, horizons=('15min',), main_models=('persistence',),
        main_fusion='hdsf', auxiliary={'enabled': False, 'tree': {'num_boost_round': 2}}))
    training = supervised(inputs(batch=40))
    trainer.fit('15min', [training])
    with pytest.raises(ContractError, match='训练截止'):
        trainer.calibrate(training)
