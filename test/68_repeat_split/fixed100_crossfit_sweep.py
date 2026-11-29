"""交叉拟合下的降维与正则扫描：方向只用另外三次估计，第四次独立出比特。"""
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


def icc(x, gamma):
    m = x.mean(0)
    glyph = x.reshape(3, K, -1).mean(0) - m
    resid = x - m - np.repeat(glyph, 3, axis=0)
    # 在 300 个训练样本张成的空间里求解，避免维度灾难。
    q, _ = np.linalg.qr(np.vstack([glyph, resid]).T)
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-9) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - 1, len(sw) - 1))
    return q @ vec[:, -1]


def pca_basis(x, k):
    xc = x - x.mean(0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return vt[:k].T


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    spaces = {}
    b5 = np.sqrt(counts.reshape(4, K, 10, 5, U).sum(3) + 0.375)
    spaces['5ms'] = b5.reshape(4, K, -1).astype(np.float64)
    b25 = np.sqrt(counts.reshape(4, K, 2, 25, U).sum(3) + 0.375)
    spaces['25ms'] = b25.reshape(4, K, -1).astype(np.float64)
    spaces['total'] = np.sqrt(counts.sum(2) + 0.375).astype(np.float64)
    rows = []
    for name, x in spaces.items():
        dims = [0] + [d for d in (3, 5, 10, 20, 50) if d < x.shape[2]]
        for dim in dims:
            for gamma in (1., 10., 100.):
                bits = np.zeros((4, K), bool)
                for r in range(4):
                    others = [i for i in range(4) if i != r]
                    tr = x[others].reshape(3 * K, -1)
                    if dim:
                        b = pca_basis(tr, dim)
                        tr = tr @ b
                        te = (x[r] - x[others].reshape(3 * K, -1).mean(0)) @ b
                    else:
                        te = x[r] - tr.mean(0)
                        tr = tr - tr.mean(0)
                    w = icc(tr, gamma)
                    s = te @ w
                    bits[r] = s > np.median(s)
                rows.append((int(np.all(bits == bits[:1], axis=0).sum()), name, dim, gamma))
    rows.sort(reverse=True)
    for n, name, dim, gamma in rows[:20]:
        print(f'{n:3d}/100 {name:6s} pca={dim:<3d} gamma={gamma:<6g}', flush=True)
