"""一对一分配 + 字图相似度先验 + 批次自训练。"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

B = R.B
CACHE = Path(tempfile.gettempdir()) / 'siclink_fixed100_scores.npz'


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def main():
    z = np.load(CACHE, allow_pickle=True)
    arr, names = z['arr'], list(z['names'])
    idx = {n: i for i, n in enumerate(names)}
    img = B.IMAGES[:100].reshape(100, -1).astype(np.float64)
    img -= img.mean(1, keepdims=True)
    img /= np.linalg.norm(img, axis=1, keepdims=True) + 1e-9
    sim = np.maximum(img @ img.T, 0)
    for label, keys in (('csls', ['csls']), ('csls+column', ['csls', 'column'])):
        for beta in (0., 0.3, 1., 3.):
            pred = np.zeros((4, 100), int)
            for r in range(4):
                m = np.mean([per_class(arr[r, idx[k]]) for k in keys], axis=0)
                m = m + beta * (m @ sim) / 100
                rows, cols = linear_sum_assignment(-m)
                pred[r, rows] = cols
            agree = np.all(pred == pred[:1], axis=0)
            print(f'{label:12s} 相似度β={beta:<4g} 4/4={int(agree.sum()):3d}', flush=True)


if __name__ == '__main__':
    main()
