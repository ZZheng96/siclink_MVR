"""单神经元"是否放电"比特的 4/4，与打乱字图对应后的对照。"""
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


def stats(bit, rng=None):
    if rng is not None:
        bit = np.stack([bit[r][rng.permutation(K)] for r in range(4)])
    n3 = int((np.maximum(bit.sum(0), 4 - bit.sum(0)) >= 3).sum())
    n4 = int(np.all(bit == bit[:1], axis=0).sum())
    return n3, n4


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    c = counts.sum(2)
    rng = np.random.default_rng(0)
    rows = []
    for u in range(U):
        bit = c[:, :, u] > 0
        frac = bit.mean()
        n3, n4 = stats(bit)
        null = np.array([stats(bit, rng)[1] for _ in range(50)])
        rows.append((n4, n3, u, frac, null.mean(), np.percentile(null, 95)))
    rows.sort(reverse=True)
    print('unit 4/4 3/4 放电试次占比 打乱对照均值 打乱95分位')
    for n4, n3, u, frac, mu, q in rows[:12]:
        print(f'{u:3d} {n4:3d} {n3:3d} {frac:.2f} {mu:6.1f} {q:6.1f}')
    print(f'全部 134 个单元的 4/4：均值 {np.mean([r[0] for r in rows]):.1f} '
          f'中位 {np.median([r[0] for r in rows]):.0f} 最大 {rows[0][0]}')
    print('打乱对照 4/4 均值', round(float(np.mean([r[4] for r in rows])), 1))
