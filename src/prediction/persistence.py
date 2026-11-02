"""Model-only state/weight persistence; no application data or HTTP imports."""
from pathlib import Path
import shutil

from src.data.contracts import ContractError
from src.prediction.backends import FoundationModel, restore_model
from src.utils import config_digest, read_json, sha256_file, write_json


def save_backend(root, model_id, model):
    state = model.state_dict()
    if isinstance(model, FoundationModel):
        weights = root / 'weights' / (model.kind + '_' + config_digest(str(model.checkpoint))[:12])
        weights.mkdir(parents=True, exist_ok=False)
        for source in Path(model.checkpoint).iterdir():
            if source.is_file() and source.suffix in ('.json', '.safetensors', '.yaml', '.ckpt'):
                shutil.copyfile(source, weights / source.name)
        state['checkpoint'] = weights.relative_to(root).as_posix()
    relative = 'models/' + model_id + '.json'
    write_json(root / relative, state)
    return relative


def load_backend(root, relative):
    file = (root / relative).resolve()
    if root not in file.parents:
        raise ContractError('模型状态路径越界。')
    state = read_json(file)
    if state['kind'] in ('chronos2', 'tirex2', 'timesfm'):
        checkpoint = (root / state['checkpoint']).resolve()
        if root not in checkpoint.parents:
            raise ContractError('冻结模型权重必须在模型目录内部。')
        state['checkpoint'] = str(checkpoint)
    return restore_model(state)


def verify_files(root, record):
    for relative, expected in record['files'].items():
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file() or sha256_file(path) != expected:
            raise ContractError(f'模型状态/权重缺失、越界或哈希不一致：{relative}')
