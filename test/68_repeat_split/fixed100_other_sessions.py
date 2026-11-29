"""用同一 100 字图的其他场次学方向，m1s1 四次全部样本外。"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'
K, U = 100, 134


def load(sess, rep):
    with np.load(ROOT / f'session{sess}_repeat{rep}.npz') as f:
        target, ptr, t, u = (f[k] for k in ('target', 'trial_ptr', 'spike_samples', 'unit_index'))
        rows = np.argsort(target)[:K]
        out = np.zeros((K, 50, U), np.float32)
        for i, row in enumerate(rows):
            sl = slice(ptr[row], ptr[row + 1])
            out[i] = np.bincount(t[sl] // 150 * U + u[sl], minlength=50 * U).reshape(50, U)
    return out


def feat(counts, width=5):
    b = np.sqrt(counts.reshape(-1, K, 50 // width, width, U).sum(2) + 0.375)
    return (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(-1, K, 50 // width * U).astype(np.float64)


def icc_multi(x, gamma):
    blocks = x.shape[0]
    m = x.mean((0, 1))
    g = x.mean(0) - m
    r = (x - m - g[None]).reshape(blocks * K, -1)
    q, _ = np.linalg.qr(np.vstack([g, r]).T)
    gm, rm = g @ q, r @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-9) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - 1, len(sw) - 1))
    return q @ vec[:, -1], m


if __name__ == '__main__':
    target = feat(np.concatenate([load(1, r) for r in range(1, 5)]))
    for train_sess in ([2], [3], [4], [2, 3], [2, 3, 4]):
        tr = feat(np.concatenate([load(s, r) for s in train_sess for r in range(1, 5)]))
        for gamma in (1., 10., 100.):
            w, m = icc_multi(tr, gamma)
            s = (target - m) @ w
            b = s > np.median(s, axis=1, keepdims=True)
            print(f'训练场次 {train_sess} gamma={gamma:<5g} 4/4={int(np.all(b == b[:1], axis=0).sum()):3d}/100',
                  flush=True)
