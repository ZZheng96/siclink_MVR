"""3/4 一致性：同一字的四次单比特输出中至少三次相同。基准 62.5/100。"""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixed100_population_scalars import scalars  # noqa: E402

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


def score(bit):
    n3 = int((np.maximum(bit.sum(0), 4 - bit.sum(0)) >= 3).sum())
    n4 = int(np.all(bit == bit[:1], axis=0).sum())
    return n3, n4


def median_bit(v):
    return v > np.median(v, axis=1, keepdims=True)


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    c = counts.sum(2)
    z = np.sqrt(c + 0.375)
    z = (z - z[:3].reshape(3 * K, U).mean(0)) / (z[:3].reshape(3 * K, U).std(0) + 1e-9)

    print('--- 单神经元 ---')
    scored = [(score(median_bit(z[:, :, i]))[0], i) for i in range(U)]
    scored.sort(reverse=True)
    for n3, i in scored[:3]:
        print(f'unit{i}: 3/4={n3}/100 4/4={score(median_bit(z[:, :, i]))[1]}/100')

    print('--- 成对差分（按前三次 3/3 选对）---')
    rows = []
    for i in range(U):
        d = z - z[:, :, [i]]
        for j in range(U):
            if i != j:
                b = d[:, :, j] > 0
                if np.all((b.mean(1) >= 0.25) & (b.mean(1) <= 0.75)):
                    rows.append((int(np.all(b[:3] == b[:1], axis=0).sum()), (i, j), b))
    rows.sort(key=lambda r: -r[0])
    for n3sel, key, b in rows[:3]:
        s3, s4 = score(b)
        print(f'{key} 训练3/3={n3sel} 3/4={s3}/100 4/4={s4}/100')

    print('--- 共激活集合 ---')
    ens = (98, 109, 71, 94, 129, 48, 92, 76)
    b = (c[:, :, list(ens)] >= 1).mean(2) > 0.5
    print(f'集合 3/4={score(b)[0]}/100 4/4={score(b)[1]}/100')

    print('--- 群体同步率 10ms>=25 ---')
    for width in (2,):
        cc = counts.reshape(4 * K, 50 // width, width, U).sum(2).reshape(4 * K, 50 // width, U)
        act = np.count_nonzero(cc, axis=2).reshape(4, K, 50 // width)
        v = (act >= 25).mean(2)
        print(f'同步率 3/4={score(median_bit(v))[0]}/100 4/4={score(median_bit(v))[1]}/100')

    print('--- 随机方向零分布 ---')
    rng = np.random.default_rng(0)
    x = z.reshape(4, K, U)
    n3s, n4s = [], []
    for _ in range(300):
        s = x @ rng.standard_normal(U)
        b = median_bit(s)
        a, d = score(b)
        n3s.append(a)
        n4s.append(d)
    print(f'随机方向 3/4 均值 {np.mean(n3s):.1f} 95分位 {np.percentile(n3s, 95):.0f} 最大 {max(n3s)}')
