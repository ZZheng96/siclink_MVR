"""四折交叉拟合：每个重复只用另外三次拟合方向，逐次独立输出一个比特。"""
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


def icc_dir(x, gamma):
    m = x.mean(0)
    glyph = x.reshape(3, K, -1).mean(0) - m
    resid = x - m - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-10) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - 1, len(sw) - 1))
    return q @ vec[:, -1], m


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    feats = {}
    for width in (1, 2, 5, 10):
        b = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        feats[width] = (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4, K, -1).astype(np.float64)
    bits = np.zeros((4, K), bool)
    for r in range(4):
        held = r
        others = [i for i in range(4) if i != held]
        acc = np.zeros((K,))
        for width, x in feats.items():
            train = x[others].reshape(3 * K, -1)
            for gamma in (0.3, 1., 3.):
                w, m = icc_dir(train, gamma)
                s = (x[held] - m) @ w
                z = (s - s.mean()) / max(s.std(), 1e-9)
                acc += z
        bits[held] = acc > np.median(acc)
    same = int(np.all(bits == bits[:1], axis=0).sum())
    print(f'四折交叉拟合 4/4 = {same}/100', flush=True)
