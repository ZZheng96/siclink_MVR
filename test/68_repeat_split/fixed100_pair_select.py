"""按前三次 3/3 稳定挑选神经元对，再看四次一致，检验是否能外推。"""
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


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    z = np.sqrt(counts.sum(2) + 0.375).astype(np.float64)
    mean = z[:3].reshape(3 * K, U).mean(0)
    sd = z[:3].reshape(3 * K, U).std(0) + 1e-9
    z = (z - mean) / sd

    scores = {}
    for i in range(U):
        diff = z - z[:, :, [i]]
        for j in range(U):
            if i != j:
                scores[(i, j)] = diff[:, :, j]
    rows = []
    for key, s in scores.items():
        b = s > 0
        frac = b.mean(1)
        if not np.all((frac >= 0.25) & (frac <= 0.75)):
            continue
        n3 = int(np.all(b[:3] == b[:1], axis=0).sum())
        n4 = int(np.all(b == b[:1], axis=0).sum())
        rows.append((n3, n4, key))
    rows.sort(reverse=True)
    top = rows[:20]
    print('按前三次排序的前 20 个神经对：')
    for n3, n4, key in top:
        print(f'3/3={n3:3d} 4/4={n4:3d} {key}')
    print(f'前 20 个的 4/4 中位数 {np.median([t[1] for t in top]):.0f}，'
          f'随机 20 个的 4/4 中位数 {np.median([t[1] for t in rows[len(rows)//2:len(rows)//2+20]]):.0f}')
