"""一对一分配先验：每次重复的 100 次试次恰好是 100 个不同字的排列，用匈牙利算法求解。"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')

CACHE = Path(tempfile.gettempdir()) / 'siclink_fixed100_scores.npz'


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def per_trial(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


if __name__ == '__main__':
    z = np.load(CACHE, allow_pickle=True)
    arr, names = z['arr'], list(z['names'])
    idx = {n: i for i, n in enumerate(names)}
    sets = {
        'csls': ['csls'],
        'csls+column': ['csls', 'column'],
        '四路': ['csls', 'column', 'mlp50', 'mlp25'],
        '六路': ['csls', 'column', 'mlp50', 'mlp25', 'mlp10', 'bins50'],
    }
    for label, keys in sets.items():
        for mode in ('逐类z', '逐类z+逐试次z'):
            pred = np.zeros((4, 100), int)
            for r in range(4):
                blk = [per_class(arr[r, idx[k]]) for k in keys]
                m = np.mean(blk, axis=0)
                if '逐试次' in mode:
                    m = per_trial(m)
                rows, cols = linear_sum_assignment(-m)
                pred[r, rows] = cols
            agree = np.all(pred == pred[:1], axis=0)
            vals, cnt = np.unique(pred[0], return_counts=True)
            print(f'{label:10s} {mode:14s} 4/4={int(agree.sum()):3d} '
                  f'互不重复={int((agree & np.isin(pred[0], vals[cnt == 1])).sum()):3d}', flush=True)
