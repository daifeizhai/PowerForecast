"""Application evaluation, independent of the model's calibration internals."""
import numpy as np
from src.data.contracts import ContractError


def score(actual, predicted, valid, threshold):
    y, p, mask = np.asarray(actual, float), np.asarray(predicted, float), np.asarray(valid, bool)
    if y.shape != p.shape or y.shape != mask.shape:
        raise ContractError('评分输入形状不一致。')
    eligible = mask & np.isfinite(y)
    if not np.isfinite(p[eligible]).all():
        raise ContractError('预测非有限值不能被静默排除。')
    keep = eligible & (abs(y) > threshold)
    if not keep.any():
        raise ContractError('没有满足MAPE阈值的有效评价标签。')
    return {'MAPE': float(100 * np.mean(abs(y[keep] - p[keep]) / abs(y[keep]))), 'n_valid': int(eligible.sum()),
            'mape_n': int(keep.sum()), 'mape_excluded': int(eligible.sum() - keep.sum()), 'mape_threshold_kw': threshold}
