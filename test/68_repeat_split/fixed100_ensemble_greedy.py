"""神经元集合共激活编码：集合内同时放电的比例，贪心按前三次稳定度挑选。"""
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


def count(n3, n4, frac_ok):
    return n3 if frac_ok else -1


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    c = counts.sum(2)          # 每试次每神经元 250ms 放电数
    ceil3 = None
    best = (0, None)
    for seed in range(U):
        sel = [seed]
        for step in range(7):
            cand = []
            for j in range(U):
                if j in sel:
                    continue
                s = (c[:, :, sel + [j]] >= 1).mean(2)
                b = s > 0.5
                if not np.all((b.mean(1) >= 0.3) & (b.mean(1) <= 0.7)):
                    continue
                n3 = int(np.all(b[:3] == b[:1], axis=0).sum())
                n4 = int(np.all(b == b[:1], axis=0).sum())
                cand.append((n3, n4, j))
            if not cand:
                break
            n3, n4, j = max(cand)
            sel.append(j)
            if n3 > best[0]:
                best = (n3, (tuple(sel), n4))
    print('贪心集合结果：', best[1][0], f'3/3={best[0]} 4/4={best[1][1]}')
