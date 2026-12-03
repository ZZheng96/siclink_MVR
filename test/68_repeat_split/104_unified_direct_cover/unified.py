"""实验104：三个固定余弦原型的单一 row-z 等价表示。"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

# 按路径加载，避免同名的其他实验 core 被 Python 模块缓存命中。
_spec = spec_from_file_location(
    "exp103_core", Path(__file__).resolve().parents[1] / "103_full_data_direct_cover/core.py"
)
core = module_from_spec(_spec)
_spec.loader.exec_module(core)

BRANCHES = ((10, "sqrt"), (25, "rate"), (25, "binary"))


def _transform(block, branch):
    bin_ms, transform = branch
    return core.transform_counts(core.bin_counts(block, bin_ms), transform)


def _normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def _fit_branch(counts, blocks, branch):
    # 仅对拟合块分箱；逐块累计方差，避免额外分配整个 float64 支持张量。
    support = [_transform(counts[i], branch) for i in blocks]
    n = len(blocks) * counts.shape[1]
    center64 = sum(x.sum(axis=0, dtype=np.float64) for x in support) / n
    mean = center64.astype(np.float32)
    variance = sum(np.square(x - center64).sum(axis=0) for x in support) / n
    scale = np.maximum(np.sqrt(variance).astype(np.float32), 1e-6)
    centroids = np.zeros_like(support[0], dtype=np.float64)
    for x in support:
        x -= mean
        x /= scale
        centroids += x
    C = _normalize((centroids / len(blocks)).astype(np.float32))
    if not np.isfinite(C).all():
        raise ValueError("Non-finite fitted prototype")
    return mean, scale, C


def fit(counts, blocks):
    """仅从指定块拟合标准化参数和固定码本；返回纯 NumPy 状态。"""
    blocks = np.asarray(tuple(blocks))
    if (blocks.ndim != 1 or not blocks.size or blocks.dtype.kind not in 'iu'
            or np.unique(blocks).size != blocks.size or blocks.min() < 0
            or blocks.max() >= counts.shape[0]):
        raise ValueError("Expected distinct, in-range integer block indices")
    if counts.ndim != 3 or counts.shape[1] == 0:
        raise ValueError("Expected counts with shape (blocks, glyphs, bins)")
    state = {"fit_blocks": blocks.astype(np.int64)}
    centered = []
    for i, branch in enumerate(BRANCHES):
        mean, scale, C = _fit_branch(counts, blocks, branch)
        state[f"mean{i}"], state[f"scale{i}"], state[f"C{i}"] = mean, scale, C
        centered.append(C - C.mean(axis=0, dtype=np.float64).astype(np.float32))
    state["D"] = np.concatenate(centered, axis=1)
    return state


def features(block, state):
    """对单个 repeat 独立提取二维 F；最终分数为 F @ state['D'].T。"""
    if block.ndim != 2:
        raise ValueError("Expected a single block with shape (glyphs, bins)")
    parts = []
    for i, branch in enumerate(BRANCHES):
        x = _transform(block, branch)
        q = _normalize((x - state[f"mean{i}"]) / state[f"scale{i}"])
        tau = (q @ state[f"C{i}"].T).std(axis=1, keepdims=True) + 1e-6
        parts.append(q / (len(BRANCHES) * tau))
    return np.concatenate(parts, axis=1)


def save_state(path, state):
    np.savez(path, **state)


def load_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)
