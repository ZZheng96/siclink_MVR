"""上限检验：强正则交叉拟合，以及用其余三次均值作预测器的理论上限。"""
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


def direction(x, gamma):
    m = x.mean(0)
    glyph = x.reshape(3, K, -1).mean(0) - m
    resid = x - m - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-9) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - 1, len(sw) - 1))
    return q @ vec[:, -1], m


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    b = np.sqrt(counts.reshape(4, K, 10, 5, U).sum(3) + 0.375)
    x = (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4, K, -1).astype(np.float64)
    for gamma in (1., 10., 100., 1000., 1e4):
        bits = np.zeros((4, K), bool)
        for r in range(4):
            others = [i for i in range(4) if i != r]
            w, m = direction(x[others].reshape(3 * K, -1), gamma)
            s = (x[r] - m) @ w
            bits[r] = s > np.median(s)
        print(f'交叉拟合 gamma={gamma:<8g} 4/4={int(np.all(bits == bits[:1], axis=0).sum()):3d}/100',
              flush=True)
    w, m = direction(x[:3].reshape(3 * K, -1), 1.)
    s = (x - m) @ w
    bit = s > np.median(s, axis=1, keepdims=True)
    smooth = np.stack([(np.delete(s, r, 0).mean(0)) > np.median(np.delete(s, r, 0).mean(0))
                       for r in range(4)])
    oracle = int(np.all(bit == smooth, axis=0).sum())
    print(f'用其余三次均值当预测器的上限 {oracle}/100')
    print(f'单次与自身均值方向一致的比例 {np.mean(bit == smooth):.3f}')
