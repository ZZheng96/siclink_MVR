"""分配先验下的读出聚合方式比较（均值/中位/最大）。"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

CACHE = Path(tempfile.gettempdir()) / 'siclink_fixed100_scores.npz'


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


if __name__ == '__main__':
    z = np.load(CACHE, allow_pickle=True)
    arr, names = z['arr'], list(z['names'])
    idx = {n: i for i, n in enumerate(names)}
    sets = {
        'csls': ['csls'],
        '四路': ['csls', 'column', 'mlp50', 'mlp25'],
        '六路': ['csls', 'column', 'mlp50', 'mlp25', 'mlp10', 'bins50'],
    }
    for label, keys in sets.items():
        for agg in ('mean', 'median', 'max'):
            pred = np.zeros((4, 100), int)
            for r in range(4):
                blk = np.stack([per_class(arr[r, idx[k]]) for k in keys])
                m = {'mean': blk.mean(0), 'median': np.median(blk, 0), 'max': blk.max(0)}[agg]
                rows, cols = linear_sum_assignment(-m)
                pred[r, rows] = cols
            print(f'{label:6s} {agg:7s} 4/4={int(np.all(pred == pred[:1], axis=0).sum()):3d}', flush=True)
