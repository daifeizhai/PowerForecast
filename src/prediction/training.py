"""Offline trainer consumes numerical batches; never reads a dataset or scores test."""
from __future__ import annotations

import numpy as np

from src.data.contracts import ContractError
from src.prediction.backends import TreeModel
from src.prediction.contracts import FEATURES, HORIZONS, ModelConfig, SupervisedBatch
from src.prediction.fusion import apply_policies, calibrate, field_quality, score
from src.prediction.method import PowerForecaster
from src.prediction.tabular import last_observed


class PowerModelTrainer:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._method = PowerForecaster(config)
        self._fitted, self._calibrated = set(), set()
        self._built = False
        self._feature_audits = {}
        self._validation_cache = None
        self._candidates = {}

    def forecast_main(self, inputs):
        return self._method.forecast_main(inputs)

    def prepare_validation(self, inputs):
        if self._built:
            raise ContractError('冻结后不能重新准备验证缓存。')
        self._validation_cache = self.forecast_main(inputs)

    def fit(self, horizon, batches, *, additional_batches=None):
        if self._built or horizon in self._fitted or horizon not in self.config.horizons:
            raise ContractError('训练阶段重复、已冻结或跨度非法；请创建新Trainer。')
        cfg = self.config
        self._method._auxiliary[horizon] = {}
        if not cfg.auxiliary.get('enabled', True):
            self._feature_audits[horizon] = [{'field': n, 'enabled': False, 'training_observations': 0, 'reason': 'explicitly_disabled'} for n in FEATURES]
            self._fitted.add(horizon)
            return
        primary, rows = self._summarize(horizon, batches)
        candidates = {'primary_only': self._fit_compact(primary, rows)}
        self._feature_audits[horizon] = rows
        if additional_batches is not None:
            extra, extra_rows = self._summarize(horizon, additional_batches)
            combined = {k: np.concatenate([primary[k], extra[k]]) for k in ('targets', 'valid', 'timestamps', 'anchor')}
            combined['summaries'] = {f: np.concatenate([primary['summaries'][f], extra['summaries'][f]]) for f in FEATURES}
            combined['names'] = primary['names']
            enabled_rows = [{**row, 'enabled': row['enabled'] or other['enabled']} for row, other in zip(rows, extra_rows)]
            candidates['pooled'] = self._fit_compact(combined, enabled_rows,
                max_pairs=cfg.auxiliary.get('pooled_max_training_pairs', 1200000))
            self._feature_audits[horizon].extend({**row, 'source': 'additional'} for row in extra_rows)
        self._candidates[horizon] = candidates
        self._method._auxiliary[horizon] = candidates['primary_only']
        self._fitted.add(horizon)

    def _new_models(self):
        cfg = self.config
        return {f: TreeModel([f], [v for v in (2, 3, 5, 9, 17, 33, 49, 96) if v <= cfg.context_points],
                            [v for v in (4, 16, 96) if v <= cfg.context_points], cfg.auxiliary.get('tree', {}),
                            seed=cfg.seed, threshold_kw=cfg.mape_threshold_kw) for f in FEATURES}

    def _summarize(self, horizon, batches):
        cfg = self.config
        models = self._new_models()
        summaries = {f: [] for f in FEATURES}
        unique_times, distinct = {f: set() for f in FEATURES}, {f: set() for f in FEATURES}
        targets, masks, times, anchors = [], [], [], []
        names = {}
        for batch in batches:
            if not isinstance(batch, SupervisedBatch) or batch.horizon != horizon:
                raise ContractError('fit仅接受同一跨度的SupervisedBatch，不接受表格或路径。')
            self._method._validate(batch.inputs)
            x = batch.inputs._backend_inputs(HORIZONS[horizon])
            for f, model in models.items():
                summary, names[f] = model.summary(x)
                summaries[f].append(summary)
                valid = np.isfinite(batch.inputs.past_features[f])
                unique_times[f].update(np.unique(batch.inputs.history_timestamps[valid].astype('int64')).tolist())
                distinct[f].update(np.unique(batch.inputs.past_features[f][valid]).tolist())
            targets.append(batch.targets_kw); masks.append(batch.valid_mask)
            times.append(batch.inputs.target_timestamps(HORIZONS[horizon])); anchors.append(last_observed(x))
        if not targets:
            raise ContractError('没有合法监督训练批次。')
        shared = {'targets': np.concatenate(targets), 'valid': np.concatenate(masks),
                  'timestamps': np.concatenate(times), 'anchor': np.concatenate(anchors)}
        rows = []
        for f in models:
            enabled = len(unique_times[f]) >= 96 and len(distinct[f]) > 1
            rows.append({'field': f, 'training_observations': len(unique_times[f]), 'enabled': enabled,
                         'reason': '' if enabled else '训练窗口内独立观测不足96或为常量'})
        return {**shared, 'summaries': {f: np.concatenate(v) for f, v in summaries.items()}, 'names': names}, rows

    def _fit_compact(self, data, rows, max_pairs=None):
        fitted = {}
        for row in rows:
            if row['enabled']:
                f = row['field']
                model = self._new_models()[f]
                model.fit_compact({**data, 'summary': data['summaries'][f], 'names': data['names'][f]},
                                  max_pairs=max_pairs or self.config.auxiliary.get('max_training_pairs', 60000))
                fitted[f] = model
        return fitted

    def calibrate(self, batch: SupervisedBatch):
        h = batch.horizon
        if self._built or h not in self._fitted or h in self._calibrated:
            raise ContractError('校准必须在对应训练之后、冻结之前且只执行一次。')
        inputs = batch.inputs
        main = None
        if self._validation_cache is not None:
            index = {signature: i for i, signature in enumerate(self._validation_cache.power_signatures)}
            signatures = inputs.power_signatures()
            if all(signature in index for signature in signatures):
                main = self._method._check_main(inputs, self._validation_cache.take([index[s] for s in signatures]))
        if main is None:
            main = self.forecast_main(inputs)
        quality = field_quality(inputs._backend_inputs(1), max_age_slots=self.config.auxiliary.get('max_age_slots', 4))
        settings = {'mape_threshold_kw': self.config.mape_threshold_kw, 'auxiliary': dict(self.config.auxiliary)}
        candidate_rows, selected_candidate, best_mape = [], None, float('inf')
        for name, models in self._candidates.get(h, {'primary_only': self._method._auxiliary[h]}).items():
            auxiliary = {f: self._method._run(m, inputs, HORIZONS[h]) for f, m in models.items()}
            policy = calibrate(main.total_power_kw[:, :HORIZONS[h]], auxiliary, quality, batch.targets_kw, batch.valid_mask, settings)
            prediction = apply_policies(main.total_power_kw[:, :HORIZONS[h]], auxiliary, quality, policy)[0]
            metric = score(batch.targets_kw, prediction, batch.valid_mask, self.config.mape_threshold_kw)
            candidate_rows.append({'candidate': name, **metric, 'fits': {f: m.fit_audit for f, m in models.items()}})
            if metric['MAPE'] is not None and metric['MAPE'] < best_mape:
                selected_candidate, best_mape = name, metric['MAPE']
                selected_models, policies, selected = models, policy, prediction
        if selected_candidate is None:
            raise ContractError('验证集没有可计算MAPE的有效功率标签。')
        self._method._auxiliary[h] = selected_models
        self._method._policies[h] = policies
        self._candidates.pop(h, None)
        self._calibrated.add(h)
        validation = {name: score(batch.targets_kw, values[:, :HORIZONS[h]], batch.valid_mask, self.config.mape_threshold_kw)
                      for name, values in main.components.items()}
        validation.update(main_power=score(batch.targets_kw, main.total_power_kw[:, :HORIZONS[h]], batch.valid_mask, self.config.mape_threshold_kw),
                          standard_power=score(batch.targets_kw, selected, batch.valid_mask, self.config.mape_threshold_kw))
        return {'horizon': h, 'features': self._feature_audits[h], 'policies': policies, 'validation': validation,
                'selected_training_candidate': selected_candidate, 'training_candidates': candidate_rows}

    def build(self, *, model_version='development') -> PowerForecaster:
        if self._built or self._calibrated != set(self.config.horizons):
            raise ContractError('全部跨度完成训练和验证后才能生成冻结预测器。')
        self._built = True
        self._method.model_version = model_version
        return self._method
