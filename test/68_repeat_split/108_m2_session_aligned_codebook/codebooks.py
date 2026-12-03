"""实验108 固定码本：prototype 余弦、收缩 LDA、ridge one-hot。

三种码本都只产生一个固定的得分矩阵；推理时对每个 repeat 独立 argmax。
"""

import numpy as np

import common

K = common.K


def _class_signature(features):
    """跨块累计一阶矩与二阶矩，避免同时物化所有 float64 块。"""
    d = features[0].shape[1]
    total = np.zeros((features[0].shape[0], d), dtype=np.float64)
    scatter = np.zeros((d, d), dtype=np.float64)
    for f in features:
        x = f.astype(np.float64)
        total += x
        scatter += x.T @ x
    n_blocks = len(features)
    return total / n_blocks, scatter, n_blocks * features[0].shape[0]


def fit_proto(features, state):
    return {"kind": "proto", "W": common.prototype_D(state)}


def fit_lda(features, lam):
    mean, scatter, n = _class_signature(features)
    d = mean.shape[1]
    within = (scatter - len(features) * (mean.T @ mean)) / n
    trace = np.trace(within) / d
    shrunk = (1.0 - lam) * within + lam * trace * np.eye(d)
    W = np.linalg.solve(shrunk, mean.T)
    bias = -0.5 * np.einsum("ij,ji->i", mean, W)
    return {"kind": "lda", "W": W.astype(np.float32), "bias": bias.astype(np.float32)}


def fit_ridge(features, lam):
    mean, scatter, n = _class_signature(features)
    d = mean.shape[1]
    W = np.linalg.solve(scatter + lam * np.eye(d), len(features) * mean.T)
    return {"kind": "ridge", "W": W.astype(np.float32)}


def scores(feature, model):
    if model["kind"] == "proto":
        return feature @ model["W"].T
    out = feature.astype(np.float64) @ model["W"].astype(np.float64)
    if "bias" in model:
        out += model["bias"].astype(np.float64)
    return out


def codes(features, model):
    return np.stack([scores(f, model).argmax(axis=1) for f in features]).astype(np.int64)
