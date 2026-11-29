"""把原始特征最近质心分数并入读出融合，并做跨重复协方差对齐。"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
from fixed100_unit_presence import load  # noqa: E402

CACHE = Path(tempfile.gettempdir()) / 'siclink_fixed100_scores.npz'
K, U = 100, 134


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def assign(m):
    pred = np.zeros((4, 100), int)
    for r in range(4):
        row, col = linear_sum_assignment(-m[r])
        pred[r, row] = col
    return int(np.all(pred == pred[:1], axis=0).sum())


def coral(a, ref):
    x = a - a.mean(0, keepdims=True)
    w, v = np.linalg.eigh(np.cov(x, rowvar=False) + 1e-3 * np.eye(x.shape[1]))
    wh = v @ np.diag(1 / np.sqrt(w)) @ v.T
    r, rv = np.linalg.eigh(ref)
    col = rv @ np.diag(np.sqrt(np.maximum(r, 1e-9))) @ rv.T
    return x @ wh @ col


def main():
    z = np.load(CACHE, allow_pickle=True)
    arr, names = z['arr'], list(z['names'])
    idx = {n: i for i, n in enumerate(names)}
    base = np.stack([per_class(arr[r, idx['csls']]) for r in range(4)])
    counts = np.stack([load(r) for r in range(1, 5)])
    b = np.sqrt(counts.reshape(4, K, 2, 25, U).sum(3) + 0.375)
    x = (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4, K, -1)
    mu = x[:3].reshape(3 * K, -1).mean(0)
    cents = (x[:3].reshape(3, K, -1).mean(0) - mu)
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
    nc = np.stack([per_class(((x[r] - mu) / (np.linalg.norm(x[r] - mu, axis=1, keepdims=True) + 1e-9))
                            @ cents.T) for r in range(4)])

    print('csls 单独', assign(base))
    print('原始最近质心 单独', assign(nc))
    for w in (0.2, 0.4, 0.6):
        print(f'csls + {w:.1f}×原始质心', assign((1 - w) * base + w * nc), flush=True)

    ref = np.mean([np.cov(base[i], rowvar=False) for i in range(3)], axis=0)
    al = np.stack([coral(base[r], ref) for r in range(4)])
    print('csls 协方差对齐', assign(al))
    print('csls 对齐 + 原始质心 0.3', assign(0.7 * al + 0.3 * nc))


if __name__ == '__main__':
    main()
