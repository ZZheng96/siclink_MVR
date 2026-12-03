"""实验108 数据层：m1/m2 的 5ms 计数、三分支特征与标准化统计。

与实验104/106 的 global_z 分支逐值同构；session_z 只是把 mean/scale 的
估计范围从 16 块改为同一 session 的 4 块。码本拟合与评测均在 16 块上，
属于样本内诊断。
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BRANCHES = ((10, "sqrt"), (25, "rate"), (25, "binary"))
K = 2748
N_BLOCKS = 16
SESSIONS = 4
BLOCKS_PER_SESSION = 4


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_mouse(mouse):
    """返回 (counts, module)；counts 形状 (16, 2748, units*50)，每块行按 target 升序。"""
    if mouse == "mice1":
        core = _module(
            ROOT / "test/68_repeat_split/101_open_feature_cover/core.py", "exp108_core101"
        )
        return np.asarray(core.load_counts()), core
    if mouse == "mice2":
        data = _module(
            ROOT / "test/68_repeat_split/106_m2_all_sessions_identity/data.py", "exp108_data106"
        )
        return np.asarray(data.load_counts()), data
    raise ValueError(f"Unknown mouse: {mouse}")


def _normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def branch_arrays(counts, module, bin_ms, transform, blocks):
    return [
        module.transform_counts(module.bin_counts(counts[b], bin_ms), transform)
        for b in blocks
    ]


def fit_stats(items):
    """逐特征 mean/scale，float64 累计，与实验104的 _fit_branch 同构。"""
    n = len(items) * items[0].shape[0]
    center = sum(x.sum(axis=0, dtype=np.float64) for x in items) / n
    mean = center.astype(np.float32)
    variance = sum(np.square(x - center).sum(axis=0) for x in items) / n
    scale = np.maximum(np.sqrt(variance).astype(np.float32), 1e-6)
    return mean, scale


def centroid(normalized):
    """归一化后类质心：先跨块平均，再做行 L2 归一化。"""
    acc = np.zeros(normalized[0].shape, dtype=np.float64)
    for x in normalized:
        acc += x
    return _normalize((acc / len(normalized)).astype(np.float32))


def build(counts, module, mode):
    """返回 (features, state)；features[b] 为第 b 块的 (2748, d) 特征。"""
    if mode not in ("global_z", "session_z"):
        raise ValueError(mode)
    blocks = list(range(N_BLOCKS))
    state = {"fit_blocks": np.arange(N_BLOCKS, dtype=np.int64)}
    per_branch = []
    for i, (bin_ms, transform) in enumerate(BRANCHES):
        raw = branch_arrays(counts, module, bin_ms, transform, blocks)
        if mode == "global_z":
            mean, scale = fit_stats(raw)
            state[f"mean{i}"], state[f"scale{i}"] = mean, scale
            normalized = [((x - mean) / scale).astype(np.float32) for x in raw]
        else:
            normalized = [None] * N_BLOCKS
            for session in range(SESSIONS):
                start = session * BLOCKS_PER_SESSION
                mean, scale = fit_stats(raw[start:start + BLOCKS_PER_SESSION])
                state[f"mean{i}_s{session}"] = mean
                state[f"scale{i}_s{session}"] = scale
                for b in range(start, start + BLOCKS_PER_SESSION):
                    normalized[b] = ((raw[b] - mean) / scale).astype(np.float32)
        C = centroid(normalized)
        state[f"C{i}"] = C
        parts = []
        for b in range(N_BLOCKS):
            q = _normalize(normalized[b])
            tau = (q @ C.T).std(axis=1, keepdims=True) + 1e-6
            parts.append(q / (len(BRANCHES) * tau))
        per_branch.append(parts)
        del raw, normalized
    features = [
        np.concatenate([per_branch[i][b] for i in range(len(BRANCHES))], axis=1)
        for b in range(N_BLOCKS)
    ]
    return features, state


def prototype_D(state):
    cs = [state[f"C{i}"] for i in range(len(BRANCHES))]
    return np.concatenate(
        [C - C.mean(axis=0, dtype=np.float64).astype(np.float32) for C in cs], axis=1
    )
