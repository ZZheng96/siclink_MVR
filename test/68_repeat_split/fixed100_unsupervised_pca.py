"""无标签 PCA 投影：不使用字图配对信息，只在整批 400 次试次上做主成分方向。"""
from pathlib import Path

import numpy as np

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


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for width, tag in ((1, '5ms'), (5, '25ms'), (10, '50ms')):
        b = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        x = (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4 * K, -1)
        x = x - x.mean(0)
        _, sv, vt = np.linalg.svd(x, full_matrices=False)
        for c in range(5):
            s = (x @ vt[c]).reshape(4, K)
            bit = s > np.median(s, axis=1, keepdims=True)
            frac = bit.mean(1)
            n = int(np.all(bit == bit[:1], axis=0).sum())
            print(f'{tag} PC{c + 1} 4/4={n:3d}/100 档={[int(v) for v in bit.sum(1)]}', flush=True)
