"""More training data must preserve the numerical boundary and temporal cutoffs."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.contracts import ContractError
from src.prediction import ModelConfig, PowerModelTrainer
from src.standardized.data import POWER, normalize_frame, plan_origins
from src.standardized.node_adapter import import_node_pool
from src.standardized.training_pool import TrainingPool, pool_origins
from src.utils import read_json, write_json
from test_prediction_api import inputs, supervised


def make_pool(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    power = np.full((200, 3), 3, dtype='float32')
    power[:, 2] = np.nan
    np.save(source / 'power.npy', power)
    minute = np.ones((3000, 3, 1), dtype='float32') * 50
    minute[:4, 0, 0] = np.nan  # 11/15 is below 80% coverage.
    np.save(source / 'cpu.npy', minute)
    start = pd.Timestamp('2024-01-01').value
    write_json(source / 'panel.json', {'nodes': ['a', 'b', 'unlabelled'], 'start_ns': start, 'power_file': 'power.npy',
        'metrics': [{'name': 'NODE_CPU_UTILIZATION', 'channels': ['mean'], 'file': 'cpu.npy'}]})
    cutoff = pd.Timestamp(start) + 151 * pd.Timedelta(minutes=15)
    manifest = import_node_pool(tmp_path / 'pool', source / 'panel.json', cutoff.isoformat() + 'Z')
    return source, manifest, cutoff


def test_node_adapter_excludes_future_and_unlabelled_nodes_and_never_upsamples(tmp_path):
    source, manifest, cutoff = make_pool(tmp_path)
    record = read_json(manifest)
    assert len(record['series']) == 2 and record['intervals_per_series'] == 150
    before = pd.read_parquet(manifest.parent / 'series_000.parquet')
    assert len(before) == 150 and pd.isna(before.cpu_utilization.iloc[0])
    assert before.timestamp.iloc[-1] + pd.Timedelta(minutes=30) == cutoff
    p = np.load(source / 'power.npy'); p[150:] = 1000000; np.save(source / 'power.npy', p)
    m = np.load(source / 'cpu.npy'); m[150 * 15:] = -123; np.save(source / 'cpu.npy', m)
    second = import_node_pool(tmp_path / 'poisoned', source / 'panel.json', cutoff.isoformat() + 'Z')
    pd.testing.assert_frame_equal(before, pd.read_parquet(second.parent / 'series_000.parquet'), check_exact=True)
    with pytest.raises(FileExistsError):
        import_node_pool(manifest.parent, source / 'panel.json', cutoff.isoformat() + 'Z')


def test_pool_planner_matches_standard_causal_planner_and_refuses_late_rows():
    time = pd.date_range('2024-01-01', periods=250, freq='15min')
    raw = pd.DataFrame({'timestamp': time, POWER: 3.})
    raw.loc[105:114, POWER] = np.nan
    raw.loc[184:188, POWER] = np.nan
    frame, _ = normalize_frame(raw, {'interval': '15min', 'timezone': 'UTC'}, latency_minutes=15)
    cutoff = time[-1] + pd.Timedelta(minutes=30)
    cfg = {'context_points': 96, 'protocol': {'train_end': cutoff, 'validation_end': cutoff + pd.Timedelta(days=1),
        'test_end': cutoff + pd.Timedelta(days=2), 'latency_minutes': 15, 'train_stride_points': 3, 'min_history_fraction': .8}}
    for h in (1, 16, 96):
        expected = plan_origins(frame, cfg, 'train', h)
        targets = expected.to_numpy()[:, None] + np.arange(h) * np.timedelta64(15, 'm')
        labelled = frame[POWER].reindex(pd.DatetimeIndex(targets.ravel())).notna().to_numpy().reshape(len(expected), h).any(axis=1)
        pd.testing.assert_index_equal(pool_origins(frame, cfg, h, 3), expected[labelled], check_names=False)
    cfg['protocol']['train_end'] = cutoff - pd.Timedelta(minutes=15)
    with pytest.raises(ContractError, match='截止后'):
        pool_origins(frame, cfg, 1, 3)


def test_generic_pool_validates_cutoff_and_content_hash(tmp_path):
    _, manifest, cutoff = make_pool(tmp_path)
    cfg = {'context_points': 96, 'horizons': {'15min': 1}, 'protocol': {'train_end': cutoff.isoformat() + 'Z', 'latency_minutes': 15}}
    pool = TrainingPool({'manifest': str(manifest), 'stride_points': 1}, cfg)
    batches = list(pool.batches('15min'))
    assert batches and pool.audit[0]['series_consumed'] == 2
    assert all((b.label_available_at[b.valid_mask] <= cutoff.to_datetime64()).all() for b in batches)
    with pytest.raises(ContractError, match='截止'):
        TrainingPool({'manifest': str(manifest)}, {**cfg, 'protocol': {**cfg['protocol'], 'train_end': cutoff + pd.Timedelta(days=1)}})
    (manifest.parent / 'series_000.parquet').write_bytes(b'corruption')
    with pytest.raises(ContractError, match='哈希'):
        list(pool.batches('15min'))


def test_training_candidates_choose_on_validation_and_freeze_only_winner():
    x = inputs(128)
    cfg = ModelConfig(context_points=96, horizons=('15min',), main_models=('persistence',), batch_size=32,
        auxiliary={'tree': {'num_leaves': 3, 'num_boost_round': 5, 'min_data_in_leaf': 10},
                   'max_training_pairs': 3000, 'pooled_max_training_pairs': 10000, 'weight_grid': [0, .25, .5]})
    trainer = PowerModelTrainer(cfg)
    train = supervised(x)
    extra = replace(train, targets_kw=train.targets_kw * 3)
    trainer.fit('15min', [train], additional_batches=[extra])
    report = trainer.calibrate(supervised(x.take(slice(0, 32))))
    candidates = report['training_candidates']
    assert [c['candidate'] for c in candidates] == ['primary_only', 'pooled']
    assert min(candidates, key=lambda c: c['MAPE'])['candidate'] == report['selected_training_candidate']
    assert candidates[0]['fits']['cpu_utilization']['origins'] == 128
    assert candidates[1]['fits']['cpu_utilization']['origins'] == 256
    assert not trainer._candidates
    predictor = trainer.build()
    assert not hasattr(predictor, 'fit')
