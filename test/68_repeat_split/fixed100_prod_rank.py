"""缓存 21 路读出的 100 候选分数，并测试秩融合等组合方式。"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)
CACHE = Path(tempfile.gettempdir()) / 'siclink_fixed100_scores.npz'


def build():
    banks = E.build_banks()
    wg, norm, fits, wave = R.prepare(B.OUT, 4, banks, M)
    arr = np.zeros((4, len(R.NAMES), 100, 100), np.float32)
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        for k, name in enumerate(R.NAMES):
            arr[r - 1, k] = scores[name][np.ix_(idx, GLYPHS)]
        del scores
        print(f'  repeat {r} done', flush=True)
    np.savez(CACHE, arr=arr, names=np.array(R.NAMES))
    return arr, R.NAMES


def tally(pred):
    agree = np.all(pred == pred[:1], axis=0)
    vals, cnt = np.unique(pred[0], return_counts=True)
    return int(agree.sum()), int((agree & np.isin(pred[0], vals[cnt == 1])).sum())


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def rank_norm(a):
    order = a.argsort(1)
    r = np.empty_like(order, dtype=np.float32)
    np.put_along_axis(r, order, np.tile(np.arange(100, dtype=np.float32), (100, 1)), 1)
    return r


if __name__ == '__main__':
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        arr, names = z['arr'], list(z['names'])
    else:
        arr, names = build()
    idx = {n: i for i, n in enumerate(names)}
    sets = {
        'csls': ['csls'],
        'csls+column': ['csls', 'column'],
        '四路': ['csls', 'column', 'mlp50', 'mlp25'],
        '六路': ['csls', 'column', 'mlp50', 'mlp25', 'mlp10', 'bins50'],
        '全部': names,
    }
    for label, keys in sets.items():
        for mode in ('逐类z', '秩'):
            mats = []
            for r in range(4):
                blk = [arr[r, idx[k]] for k in keys]
                blk = [per_class(b) if mode == '逐类z' else rank_norm(b) for b in blk]
                mats.append(np.mean(blk, axis=0))
            pred = np.stack([m.argmax(1) for m in mats])
            a, b = tally(pred)
            print(f'{label:10s} {mode:5s} 4/4={a:3d} 互不重复={b:3d}', flush=True)
