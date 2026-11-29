"""固定融合规则：多尺度 ICC 得分等权相加，规则在查看结果前写定。"""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr

ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'
K, U = 100, 134


def load(rep):
    with np.load(ROOT / f'session1_repeat{rep}.npz') as f:
        target, ptr, t, u = (f[k] for k in ('target', 'trial_ptr', 'spike_samples', 'unit_index'))
        rows = np.argsort(target)[:K]
        out = np.zeros((K, 50, U), np.float32)
        for i, row in enumerate(rows):
            sl = slice(ptr[row], ptr[row + 1])
            out[i] = np.bincount(t[sl] // 150 * U + u[sl], minlength=50 * U).reshape(50, U)
    return out


def scores(x, gamma, ncomp):
    train = x[:3].reshape(3 * K, -1)
    grand = train.mean(0)
    glyph = train.reshape(3, K, -1).mean(0) - grand
    resid = train - grand - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-9 * np.trace(sw) / len(sw)) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - ncomp, len(sw) - 1))
    return (x.reshape(-1, x.shape[-1]) - grand) @ (q @ vec)


def z(s):
    s = s.reshape(4, K, -1)
    s = s - s.mean(1, keepdims=True)
    return s / np.maximum(s.std(1, keepdims=True), 1e-9)


def count(zs):
    return int(np.all(zs > 0, axis=0).sum() + np.all(zs < 0, axis=0).sum())


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for gamma in (0.3, 1., 3.):
        for ncomp in (1, 2, 3):
            stack = []
            for width in (1, 2, 5, 10, 50):
                base = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
                base = base / (base.mean(-2, keepdims=True) + 1e-3)
                stack.append(z(scores(base.reshape(4, K, -1).astype(np.float64), gamma, ncomp)))
            for n in (1, ncomp):
                ens = np.mean([s[:, :, :n].mean(2) for s in stack], axis=0)
                print(f'gamma={gamma} 用前{n}个分量 融合5尺度 {count(ens):3d}/100', flush=True)
