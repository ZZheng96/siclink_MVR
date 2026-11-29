"""群体同步/稀疏/时间形状类标量特征，每次重复内中位数分档，统计四次一致字数。"""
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


def scalars(c):
    # c: (4*K, 50, 134)
    total = c.sum((1, 2))
    active = (c.sum(1) > 0).sum(1)
    peak = c.sum(2)
    top = np.sort(c.sum(1), axis=1)
    share = top[:, -10:].sum(1) / np.maximum(total, 1)
    p = np.maximum(c, 0) / np.maximum(total[:, None, None], 1)
    ent_u = -(p.sum(1) * np.log(p.sum(1) + 1e-9)).sum(1)
    q = p.sum(2)
    ent_t = -(q * np.log(q + 1e-9)).sum(1)
    grid = np.arange(q.shape[1])
    com = (q * grid).sum(1) / np.maximum(q.sum(1), 1e-9)
    peak_bin = q.argmax(1).astype(float) * (50 / q.shape[1])
    sync = (np.count_nonzero(c, axis=2) >= 20).mean(1)
    pairwise = (c.sum(2) * (c.sum(2) - 1) / 2).sum(1) / np.maximum(active * (active - 1) / 2, 1)
    burst = (c.sum(2) >= np.maximum(active[:, None] * 0.5, 1)).sum(1)
    early = c[:, :10].sum((1, 2)) / np.maximum(total, 1)
    return dict(total=total, active=active, share10=share, ent_unit=ent_u, ent_time=ent_t,
                com=com, peak_bin=peak_bin.astype(float), sync=sync, pairwise=pairwise,
                burst=burst.astype(float), early_frac=early,
                peak_height=peak.max(1).astype(float), peak_time_of_max=peak.argmax(1).astype(float))


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for width, tag in ((1, '5ms'), (5, '25ms'), (10, '50ms')):
        c = counts.reshape(4 * K, 50 // width, width, U).sum(2).reshape(4 * K, 50 // width, U)
        for name, v in scalars(c).items():
            v = v.reshape(4, K)
            bit = v > np.median(v, axis=1, keepdims=True)
            same = int(np.all(bit == bit[:1], axis=0).sum())
            print(f'{tag:5s} {name:14s} {same:3d}/100', flush=True)
