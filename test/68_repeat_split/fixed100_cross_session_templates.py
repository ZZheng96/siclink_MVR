"""把同一 100 字图在其他场次的模板并入，帮助 m1s1 的百类判别。"""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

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


def feat(c):
    blocks = c.shape[0] // K
    b = np.sqrt(c.reshape(blocks, K, 2, 25, U).sum(3) + 0.375)
    return (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(blocks, K, -1).astype(np.float64)


def zn(x):
    # 每场次内按神经元标准化，消除跨天增益差
    mu = x.reshape(-1, x.shape[2]).mean(0)
    sd = x.reshape(-1, x.shape[2]).std(0) + 1e-9
    return (x - mu) / sd


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def assign(m):
    pred = np.zeros((4, 100), int)
    for r in range(4):
        row, col = linear_sum_assignment(-m[r])
        pred[r, row] = col
    return int(np.all(pred == pred[:1], axis=0).sum())


def scores(train, test):
    # train: (n*K, D)；test: (4*K, D)，返回 (4, K, K) 的逐类归一化相似度
    d = train.shape[1]
    cents = train.reshape(-1, K, d).mean(0)
    cents = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
    te = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-9)
    return np.stack([per_class(te[r * K:(r + 1) * K] @ cents.T) for r in range(4)])


if __name__ == '__main__':
    s1 = zn(feat(np.concatenate([load(1, r) for r in range(1, 5)])))
    print('仅 s1 R1-R3 训练 4/4 =', assign(scores(s1[:3].reshape(-1, s1.shape[2]),
                                                 s1.reshape(-1, s1.shape[2]))))
    for extra in ([2], [3], [4], [2, 3], [2, 3, 4]):
        other = zn(feat(np.concatenate([load(s, r) for s in extra for r in range(1, 5)])))
        for name, tr in (('加入后', np.concatenate([s1[:3], other])), ('仅其他场次', other)):
            a = assign(scores(tr.reshape(-1, tr.shape[2]), s1.reshape(-1, s1.shape[2])))
            print(f'{name} {extra}: 4/4={a}', flush=True)
