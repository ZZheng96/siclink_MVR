"""检验共享变换是否真实：跨段迁移、随机配对对照、以及对齐后的一致性。"""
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


def ridge(a, b, lam):
    d = a.shape[1]
    g = a.T @ a
    g += (lam * np.trace(g) / d + 1e-9) * np.eye(d)
    return np.linalg.solve(g, a.T @ b + lam * np.trace(a.T @ a) / d * np.eye(d))


def rowwise_corr(p, q):
    p = p - p.mean(1, keepdims=True)
    q = q - q.mean(1, keepdims=True)
    return (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    x = np.sqrt(counts.sum(2) + 0.375).astype(np.float64)
    x = x / (x.std(axis=(0, 1), keepdims=True) + 1e-9)
    rng = np.random.default_rng(0)

    print('段 | 直接相关 | 本段拟合后 | 另两段平均算子 | 随机配对算子')
    for i in range(3):
        base = rowwise_corr(x[i], x[i + 1]).mean()
        w_self = ridge(x[i], x[i + 1], 100.)
        self_pred = rowwise_corr(x[i] @ w_self, x[i + 1]).mean()
        others = [j for j in range(3) if j != i]
        w_other = np.mean([ridge(x[j], x[j + 1], 100.) for j in others], axis=0)
        other_pred = rowwise_corr(x[i] @ w_other, x[i + 1]).mean()
        perm = ridge(x[i], x[i + 1][rng.permutation(K)], 100.)
        perm_pred = rowwise_corr(x[i] @ perm, x[i + 1]).mean()
        print(f'r{i + 1}->r{i + 2} | {base:.4f} | {self_pred:.4f} | {other_pred:.4f} | {perm_pred:.4f}',
              flush=True)

    # 用共享算子把各次重复拉回 r1 的空间，看百类一致性是否变化。
    w = np.mean([ridge(x[i], x[i + 1], 100.) for i in range(3)], axis=0)
    inv = np.linalg.inv(w)
    aligned = np.stack([x[0]] + [x[r] @ np.linalg.matrix_power(inv, r) for r in (1, 2, 3)])
    for name, z in (('原始', x), ('对齐', aligned)):
        tr = z[:3].reshape(3 * K, -1)
        mu = tr.mean(0)
        cents = (tr.reshape(3, K, -1).mean(0) - mu)
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-9)
        te = (z.reshape(4 * K, -1) - mu)
        te /= np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9)
        pred = (te @ cents.T).argmax(1).reshape(4, K)
        agree = np.all(pred == pred[:1], 0)
        vals, cnt = np.unique(pred[0], return_counts=True)
        print(f'{name}: 4/4={int(agree.sum())} 一致且互不重复={int((agree & np.isin(pred[0], vals[cnt == 1])).sum())}')
