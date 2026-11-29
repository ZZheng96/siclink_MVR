"""群体同步率扫描：每个时间箱中同时放电的神经元数超过阈值所占比例。"""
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


def bit_count(v):
    v = v.reshape(4, K)
    b = v > np.median(v, axis=1, keepdims=True)
    frac = b.mean(1)
    if not np.all((frac >= 0.3) & (frac <= 0.7)):
        return -1
    return int(np.all(b == b[:1], axis=0).sum())


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    rows = []
    for width in (1, 2, 5, 10):
        c = counts.reshape(4 * K, 50 // width, width, U).sum(2).reshape(4 * K, 50 // width, U)
        act = np.count_nonzero(c, axis=2)
        for thr in (3, 5, 8, 10, 15, 20, 25, 30, 40, 50):
            v = (act >= thr).mean(1)
            rows.append((bit_count(v), f'{width * 5}ms 同箱>= {thr} 个神经元', v.std()))
        rel = act / np.maximum(np.count_nonzero(c.sum(1) > 0, axis=1)[:, None], 1)
        for thr in (0.1, 0.2, 0.3, 0.4, 0.5):
            v = (rel >= thr).mean(1)
            rows.append((bit_count(v), f'{width * 5}ms 同箱>= {thr:.0%} 活跃神经元', v.std()))
    rows.sort(reverse=True)
    for n, tag, sd in rows[:20]:
        print(f'{n:3d}/100 {tag}  sd={sd:.4f}', flush=True)
