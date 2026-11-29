"""把 6 配置 logits 与 csls 分数堆叠成特征，训练正则化 100 类线性分类器。"""
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TC = Path(tempfile.gettempdir())
z = np.load(TC / 'siclink_fixed100_scores.npz', allow_pickle=True)
arr, names = z['arr'], list(z['names'])
L = np.load(TC / 'siclink_logits_ensemble.npz')['mats']


def pc(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def asg(m):
    pred = np.zeros((4, 100), int)
    for r in range(4):
        row, col = linear_sum_assignment(-pc(m[r]))
        pred[r, row] = col
    return int(np.all(pred == pred[:1], axis=0).sum())


X = np.zeros((4, 100, 700))
for r in range(4):
    X[r] = np.concatenate([pc(L[k, r]) for k in range(6)] + [pc(arr[r, names.index('csls')])], 1)

tr = X[:3].reshape(300, -1)
Y = np.eye(100)[np.tile(np.arange(100), 3)]
for lam in (1, 10, 30, 100, 300, 1000, 3000):
    W = np.linalg.solve(tr.T @ tr + lam * np.trace(tr.T @ tr) / tr.shape[1] * np.eye(tr.shape[1]),
                        tr.T @ Y)
    print('lam', lam, '->', asg(np.stack([X[r] @ W for r in range(4)])), flush=True)
