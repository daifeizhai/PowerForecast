"""One inference facade for backbones, optional corrections and fallback."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import copy
from pathlib import Path
from threading import RLock
import logging

import numpy as np

from src.data.contracts import ContractError
from src.prediction.backends import FoundationModel, ProfileModel
from src.prediction.contracts import (FEATURES, HORIZONS, STEP_NS, HorizonForecast, ModelConfig, ModelInput, ModelOutput, readonly, freeze, thaw)
from src.prediction.fusion import apply_policies, field_quality
from src.prediction.hdsf import HDSFWeights
from src.prediction.level import correct as correct_levels, resolve_config as resolve_level_config
from src.prediction.persistence import load_backend, save_backend, verify_files
from src.prediction.tabular import last_observed
from src.utils import config_digest, read_json, sha256_file, write_json

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class MainPrediction:
    """Checked intermediate cache; not an alternative route for supplying labels."""
    total_power_kw: np.ndarray
    components: dict
    model_signature: str
    power_signatures: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'total_power_kw', readonly(self.total_power_kw, float, 2, 'main prediction'))
        object.__setattr__(self, 'components', freeze({n: readonly(v, float, 2, n) for n, v in self.components.items()}))

    def take(self, indices):
        ids = np.atleast_1d(np.arange(len(self.total_power_kw))[indices])
        return MainPrediction(self.total_power_kw[ids], {n: v[ids] for n, v in self.components.items()},
                              self.model_signature, tuple(self.power_signatures[i] for i in ids))


def create_backbone(kind, config):
    if kind in ('persistence', 'seasonal'):
        return ProfileModel(kind)
    if kind in ('functional_wave','multiscale_wave'):
        raise ContractError('函数波形模型需要加载已训练的部署包。')
    return FoundationModel(kind, checkpoint=config.checkpoints.get(kind), weights_cache=config.weights_cache,
                           features=(), max_horizon=config.maximum_horizon, context_points=config.context_points,
                           use_past_covariates=False, jobs=config.cpu_threads)


class PowerForecaster:
    """Public inference API: ModelInput -> ModelOutput; immutable fitted choices.

    Training lives in PowerModelTrainer. Dataset preparation, labels, scoring,
    run directories, HTTP and JSON serialization are application concerns.
    """

    def __init__(self, config: ModelConfig, *, main_models=None, auxiliaries=None, policies=None,
                 main_weights=None, hdsf_states=None, model_version='development'):
        if not isinstance(config, ModelConfig):
            raise ContractError('预测器仅接受ModelConfig，不接受数据集/HTTP/实验配置。')
        self.config = config
        self._main = dict(main_models) if main_models is not None else {n: create_backbone(n, config) for n in config.main_models}
        if set(self._main) != set(config.main_models):
            raise ContractError('模型状态成员与ModelConfig不一致。')
        self._auxiliary = {h: dict(v) for h, v in (auxiliaries or {}).items()}
        self._policies = dict(policies or {})
        self._hdsf = dict(hdsf_states or {})
        if hdsf_states is not None:
            expected = set(config.horizons) if config.main_fusion != 'equal' else set()
            if set(self._hdsf) != expected or any(
                tuple(weights.members) != config.main_models or weights.horizon != HORIZONS[h]
                or local.kind != 'lightgbm' or local.params['features']
                for h, (weights, local) in self._hdsf.items()
            ):
                raise ContractError('冻结的HDSF状态、成员或本地模型与约定不一致。')
        self._main_weights = dict(main_weights or {n: 1 / len(config.main_models) for n in config.main_models})
        if set(self._main_weights) != set(self._main) or any(not np.isfinite(v) or v < 0 for v in self._main_weights.values()) or not np.isclose(sum(self._main_weights.values()), 1):
            raise ContractError('主模型权重必须匹配模型、非负并归一。')
        self.model_version = model_version
        self._level = resolve_level_config(config.level_correction, config.horizons, config.context_points)
        self._lock = RLock()
        identities = {}
        for name, model in self._main.items():
            state = model.state_dict()
            if isinstance(model, FoundationModel):
                state['checkpoint'] = {p.name: sha256_file(p) for p in Path(model.checkpoint).iterdir()
                                       if p.is_file() and p.suffix in ('.json', '.safetensors', '.yaml', '.ckpt')}
            identities[name] = state
        self._signature = config_digest({'models': identities, 'member_order': list(self._main),
                                         'context': config.context_points, 'maximum_horizon': config.maximum_horizon,
                                         'weights': self._main_weights, 'fusion': config.main_fusion,
                                         'level_correction': thaw(config.level_correction)})

    def _validate(self, inputs):
        if not isinstance(inputs, ModelInput) or inputs.context_points != self.config.context_points:
            raise ContractError('predict需要与冻结历史长度一致的ModelInput。')
        mask = np.isfinite(inputs.past_total_power_kw)
        last = np.where(mask, np.arange(inputs.context_points), -1).max(axis=1)
        age = inputs.origin_timestamps.astype('int64') - inputs.history_timestamps[np.arange(inputs.batch_size), last].astype('int64')
        if (age > 8 * STEP_NS).any():
            raise ContractError('最近可用功率超过2小时，拒绝预测。')

    def _run(self, model, inputs, horizon):
        chunks = []
        for offset in range(0, inputs.batch_size, self.config.batch_size):
            part = inputs.take(slice(offset, offset + self.config.batch_size))
            value = np.asarray(model.predict(part._backend_inputs(horizon)), float)
            if value.shape != (part.batch_size, horizon) or not np.isfinite(value).all():
                raise ContractError('模型后端返回错误形状或非有限功率。')
            chunks.append(np.maximum(value, 0.))
            if offset % 128 == 0:
                LOG.info('模型%s预测进度 %s/%s', model.kind, min(offset + self.config.batch_size, inputs.batch_size), inputs.batch_size)
        return np.concatenate(chunks)

    def _forecast_members(self, inputs):
        self._validate(inputs)
        if (inputs.history_valid_fraction < self.config.min_history_fraction).any():
            raise ContractError('主模型诊断需要足够功率覆盖；普通predict会显式回退。')
        components = {name: self._run(self._main[name], inputs, self.config.maximum_horizon) for name in self.config.main_models}
        main = sum(components[n] * weight for n, weight in self._main_weights.items())
        return MainPrediction(main, components, self._signature, inputs.power_signatures())

    def _predict_hdsf(self, horizon, inputs, members, diagnostics=False):
        if horizon not in self._hdsf:
            raise ContractError('HDSF必须先完成该跨度的验证校准。')
        weights, model = self._hdsf[horizon]
        local = self._run(model, inputs, HORIZONS[horizon])
        return weights.predict(members.components, local, diagnostics=diagnostics)

    def _level_primary(self, horizon, inputs, primary):
        """Causal level correction (frozen rule); falls back to the input when disabled."""
        params = self._level.get(horizon)
        if params is None:
            return primary
        targets = inputs.target_timestamps(HORIZONS[horizon])
        return correct_levels(inputs.past_total_power_kw, inputs.context_points, targets, primary, params)

    def forecast_main(self, inputs: ModelInput) -> MainPrediction:
        with self._lock:
            members = self._forecast_members(inputs)
            if self.config.main_fusion == 'equal':
                return members
            horizon = max(self.config.horizons, key=HORIZONS.__getitem__)
            main, _ = self._predict_hdsf(horizon, inputs, members)
            return MainPrediction(main, members.components, self._signature, members.power_signatures)

    def _check_main(self, inputs, cached):
        if not isinstance(cached, MainPrediction) or cached.model_signature != self._signature or cached.power_signatures != inputs.power_signatures():
            raise ContractError('主预测缓存不匹配权重、起报或历史功率；不能复用。')
        if cached.total_power_kw.shape != (inputs.batch_size, self.config.maximum_horizon):
            raise ContractError('主预测缓存的冻结跨度不一致。')
        return cached

    def predict(self, inputs: ModelInput, *, horizons=None, diagnostics=False, ablations=False) -> ModelOutput:
        with self._lock:
            self._validate(inputs)
            requested = tuple(horizons) if horizons is not None else self.config.horizons
            if not requested or len(set(requested)) != len(requested) or set(requested) - set(self.config.horizons):
                raise ContractError('预测跨度为空、重复或不在冻结模型支持范围。')
            if any(n not in self._policies for n in requested):
                raise ContractError('模型尚未完成验证校准；请用PowerModelTrainer或加载冻结模型。')
            insufficient = inputs.history_valid_fraction < self.config.min_history_fraction
            if diagnostics and insufficient.any():
                raise ContractError('缺历史回退不能冒充各基础模型的独立诊断结果。')
            good = ~insufficient
            fallback = tuple('persistence_insufficient_power_history' if v else None for v in insufficient)
            main = np.repeat(last_observed(inputs._backend_inputs(1))[:, None], self.config.maximum_horizon, axis=1)
            cached = None
            good_inputs = inputs
            if good.all():
                cached = self._forecast_members(inputs)
                main = cached.total_power_kw
            elif good.any():
                good_inputs = inputs.take(good)
                cached = self._forecast_members(good_inputs)
                main[good] = cached.total_power_kw
            quality = field_quality(inputs._backend_inputs(1), max_age_slots=self.config.auxiliary.get('max_age_slots', 4))
            for field in FEATURES:
                quality[field] = np.where(good, quality[field], 0.)
            answers = {}
            multiscale = self._main.get("multiscale_wave") if self.config.main_models==("multiscale_wave",) else None
            for name in requested:
                h = HORIZONS[name]
                primary = main[:, :h]
                refined = None
                if cached is not None and multiscale is not None and h in multiscale.short_heads:
                    refined = self._run(multiscale, good_inputs, h)
                    primary = primary.copy()
                    primary[good] = refined
                fusion_details = {}
                if self.config.main_fusion != 'equal' and cached is not None:
                    fused, fusion_details = self._predict_hdsf(name, good_inputs, cached, diagnostics)
                    primary = primary.copy()
                    primary[good] = fused
                pre_level = primary
                leveled = self._level_primary(name, inputs, primary)
                if leveled is not primary:
                    primary = np.where(good[:, None], leveled, primary)
                auxiliary = {}
                for field, model in self._auxiliary.get(name, {}).items():
                    if (quality[field] > 0).any():
                        auxiliary[field] = self._run(model, inputs, h)
                prediction, weights = apply_policies(primary, auxiliary, quality, self._policies[name])
                components = {}
                if diagnostics:
                    components = {n: v[:, :h] for n, v in cached.components.items()}
                    if len(cached.components) > 2:
                        for pair in combinations(cached.components, 2):
                            components['mean_' + '_'.join(pair)] = (cached.components[pair[0]][:, :h] + cached.components[pair[1]][:, :h]) / 2
                    if refined is not None:
                        components["multiscale_wave"] = refined
                    components.update(fusion_details)
                    components['main_power'] = primary
                    if name in self._level:
                        components['main_power_no_level'] = pre_level
                    components.update({'aux_' + f: v for f, v in auxiliary.items()})
                    components['standard_power'] = prediction
                    if ablations:
                        for field in auxiliary:
                            components['without_' + field] = apply_policies(primary, auxiliary, quality, self._policies[name], drop=(field,))[0]
                        components['without_all_auxiliary'] = apply_policies(primary, auxiliary, quality, self._policies[name], drop=FEATURES)[0]
                    for kind in ('persistence', 'seasonal'):
                        components[kind + '_baseline'] = self._run(ProfileModel(kind), inputs, h)
                available = tuple(tuple(f for f in FEATURES if f in auxiliary and quality[f][i] > 0) for i in range(inputs.batch_size))
                answers[name] = HorizonForecast(prediction, inputs.target_timestamps(h), weights, available,
                                                inputs.history_valid_fraction, fallback, components)
            return ModelOutput(answers, self.model_version)

    def describe(self):
        return {'contract_version': 1, 'unit': 'kW', 'frequency': '15min', 'required_field': 'total_power_kw',
                'optional_fields': list(FEATURES), 'context_points': self.config.context_points,
                'horizons': {n: HORIZONS[n] for n in self.config.horizons}, 'main_models': list(self._main),
                'main_fusion': self.config.main_fusion,
                'main_weights': dict(self._main_weights) if self.config.main_fusion == 'equal' else None,
                'level_correction': {h: dict(p) for h, p in self._level.items()},
                'hdsf_calibration': {h: weights.as_dict() for h, (weights, _) in self._hdsf.items()},
                'auxiliary_fields': {h: list(v) for h, v in self._auxiliary.items()},
                'policies': copy.deepcopy(self._policies), 'postprocess': 'nonnegative clipping', 'model_version': self.model_version,
                'runtime_requirements': self.runtime_requirements()}

    def runtime_requirements(self):
        requirements = ['numpy>=2,<3', 'pandas>=2.2,<3', 'PyYAML>=6,<7']
        if any(self._auxiliary.values()) or self.config.main_fusion != 'equal':
            requirements.append('lightgbm>=4.5,<5')
        if set(self._main) & {'chronos2', 'tirex2', 'timesfm'}:
            requirements.append('torch>=2.8,<3')
        if 'chronos2' in self._main:
            requirements += ['chronos-forecasting>=2.3,<2.4', 'transformers>=4.57,<5', 'accelerate>=1,<2']
        if 'tirex2' in self._main:
            requirements.append('tirex-2==0.3.0')
        if 'timesfm' in self._main:
            requirements.append('timesfm>=3,<4')
        return requirements

    def close(self):
        with self._lock:
            for model in self._main.values():
                if isinstance(model, FoundationModel):
                    model.model = None

    def save(self, directory):
        if set(self._policies) != set(self.config.horizons) or (
            self.config.main_fusion != 'equal' and set(self._hdsf) != set(self.config.horizons)
        ):
            raise ContractError('所有跨度完成验证校准后才允许冻结模型。')
        root = Path(directory).resolve()
        if root.exists():
            raise FileExistsError('模型目录不能覆盖；请保存到新目录。')
        parts = [p.lower() for p in root.parts]
        if any(a == 'data' and b == 'raw' for a, b in zip(parts, parts[1:])):
            raise ContractError('不能将模型状态写入原始数据目录。')
        for model in self._main.values():
            if isinstance(model, FoundationModel):
                source = Path(model.checkpoint).resolve()
                if source == root or source in root.parents or root in source.parents:
                    raise ContractError('模型输出目录不能与输入权重目录重叠。')
        (root / 'models').mkdir(parents=True, exist_ok=False)
        main = {n: save_backend(root, 'main_' + n, m) for n, m in self._main.items()}
        aux = {h: {f: save_backend(root, 'aux_' + h + '_' + f, m) for f, m in fields.items()} for h, fields in self._auxiliary.items()}
        config = self.config.as_dict()
        config.update(weights_cache='models/cache', checkpoints={})
        write_json(root / 'contract.json', {n: v for n, v in self.describe().items() if n != 'policies'})
        (root / 'requirements-model.txt').write_text('\n'.join(self.runtime_requirements()) + '\n', encoding='utf-8')
        record = {'schema_version': 1, 'kind': 'power_forecaster', 'config': config, 'model_version': self.model_version,
                  'main_states': main, 'main_weights': self._main_weights, 'auxiliary_states': aux, 'policies': self._policies}
        if self._hdsf:
            record['hdsf_states'] = {h: {'calibration': weights.as_dict(), 'local': save_backend(root, 'hdsf_local_' + h, model)}
                                     for h, (weights, model) in self._hdsf.items()}
        record['files'] = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob('*') if p.is_file()}
        write_json(root / 'model.json', record)
        write_json(root / 'sealed.json', {'model_sha256': sha256_file(root / 'model.json'), 'contract_version': 1})
        return root

    @classmethod
    def load(cls, directory):
        root = Path(directory).resolve()
        if (root / 'model.json').is_file():
            if read_json(root / 'sealed.json')['model_sha256'] != sha256_file(root / 'model.json'):
                raise ContractError('模型定义/融合策略哈希不一致，不能加载。')
            record = read_json(root / 'model.json')
            if record.get('schema_version') != 1 or record.get('kind') != 'power_forecaster':
                raise ContractError('不支持的独立模型格式。')
            config = ModelConfig(**record['config'])
        else:
            # Read-only compatibility: old standard deploys remain replayable.
            record = read_json(root / 'bundle.json')
            if record.get('schema_version') != 1 or record.get('experiment_type') != 'standard_power':
                raise ContractError('需要独立模型目录或旧标准后端deploy目录。')
            app = record['config']
            config = ModelConfig(context_points=app['context_points'], horizons=tuple(app['horizons']),
                main_models=tuple(record['main_states']), batch_size=app.get('batch_size', 8),
                cpu_threads=app['main'].get('cpu_threads', 4), seed=app['seed'], mape_threshold_kw=app['mape_threshold_kw'],
                min_history_fraction=app['protocol'].get('min_history_fraction', .8), auxiliary=app.get('auxiliary', {}))
        verify_files(root, record)
        hdsf_record = record.get('hdsf_states', {})
        references = [*record['main_states'].values(),
                      *(p for entries in record['auxiliary_states'].values() for p in entries.values()),
                      *(entry['local'] for entry in hdsf_record.values())]
        if any(p not in record['files'] for p in references):
            raise ContractError('模型中存在未受哈希保护的状态引用。')
        main = {n: load_backend(root, p) for n, p in record['main_states'].items()}
        auxiliary = {h: {f: load_backend(root, p) for f, p in entries.items()} for h, entries in record['auxiliary_states'].items()}
        hdsf = {h: (HDSFWeights(**entry['calibration']), load_backend(root, entry['local'])) for h, entry in hdsf_record.items()}
        return cls(config, main_models=main, auxiliaries=auxiliary, policies=record['policies'],
                   main_weights=record['main_weights'], hdsf_states=hdsf, model_version=record['model_version'])
