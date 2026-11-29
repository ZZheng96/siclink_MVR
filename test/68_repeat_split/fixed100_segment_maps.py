"""相邻重复的共享变换：估计 r1->r2、r2->r3、r3->r4 三段的线性算子并比较。"""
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


def ridge_map(a, b, lam):
    # 向单位阵收缩的最小二乘：B ≈ A W
    d = a.shape[1]
    w = np.linalg.solve(a.T @ a + lam * np.eye(d), a.T @ b + lam * np.eye(d))
    return w


def cos(u, v):
    return float(u.ravel() @ v.ravel() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for width, tag in ((50, '250ms'), (5, '25ms')):
        b = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        x = b.reshape(4, K, -1).astype(np.float64)
        x = x / (x.std(axis=(0, 1), keepdims=True) + 1e-9)
        for lam in (1., 10., 100.):
            maps = [ridge_map(x[i], x[i + 1], lam) for i in range(3)]
            print(f'{tag} λ={lam:<4g} 段间余弦 '
                  f'r12·r23={cos(maps[0], maps[1]):.3f} r23·r34={cos(maps[1], maps[2]):.3f} '
                  f'r12·r34={cos(maps[0], maps[2]):.3f} '
                  f'离单位阵距离={[round(float(np.linalg.norm(m - np.eye(len(m)))), 2) for m in maps]}',
                  flush=True)
