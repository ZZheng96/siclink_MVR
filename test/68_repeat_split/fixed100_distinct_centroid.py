"""100 类最近质心的四折交叉版本：方向与质心都在另外三次上估计。"""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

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


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    spaces = {}
    for width in (1, 2, 5, 10):
        b = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        spaces[f'{width * 5}ms'] = (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4, K, -1).astype(np.float64)
    spaces['多尺度'] = np.concatenate([norm(v.reshape(4 * K, -1)).reshape(4, K, -1) for v in spaces.values()], 2)

    for name, x in spaces.items():
        for dim in (0, 10, 20, 50):
            pred = np.zeros((4, K), int)
            for r in range(4):
                others = [i for i in range(4) if i != r]
                tr = x[others].reshape(3 * K, -1)
                mu = tr.mean(0)
                trc = tr - mu
                if dim:
                    _, _, vt = np.linalg.svd(trc, full_matrices=False)
                    b = vt[:dim].T
                    trc = trc @ b
                    te = (x[r] - mu) @ b
                else:
                    te = x[r] - mu
                cents = norm(trc.reshape(3, K, -1).mean(0))
                pred[r] = np.argmax(norm(te) @ cents.T, 1)
            agree = np.all(pred == pred[:1], 0)
            vals, cnts = np.unique(pred[0], return_counts=True)
            both = agree & np.isin(pred[0], vals[cnts == 1])
            print(f'{name:6s} pca={dim:<3d} 4/4={int(agree.sum()):3d} 互不重复={int(both.sum()):3d}', flush=True)
