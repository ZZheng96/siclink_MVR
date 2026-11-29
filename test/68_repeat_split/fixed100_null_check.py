"""零分布与可靠性上限：随机方向的四次一致字数分布，以及同字跨重复相关。"""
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
    base = np.sqrt(counts.reshape(4, K, 10, 5, U).sum(3) + 0.375)
    x = base.reshape(4, K, -1).astype(np.float64)
    x = x - x.mean(2, keepdims=True)
    x = x / np.maximum(x.std(2, keepdims=True), 1e-9)

    rng = np.random.default_rng(0)
    out = []
    for _ in range(300):
        w = rng.standard_normal(x.shape[2])
        s = x @ w
        s = s - s.mean(1, keepdims=True)
        out.append(int(np.all(s > 0, axis=0).sum() + np.all(s < 0, axis=0).sum()))
    out = np.array(out)
    print(f'随机方向 4/4 分布：均值 {out.mean():.1f} 标准差 {out.std():.1f} '
          f'95分位 {np.percentile(out, 95):.0f} 最大 {out.max()}')

    flat = x.reshape(4 * K, -1)
    flat = flat - flat.mean(1, keepdims=True)
    flat = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9)
    corr = flat @ flat.T
    same, diff = [], []
    for a in range(4):
        for b in range(a + 1, 4):
            block = corr[a * K:(a + 1) * K, b * K:(b + 1) * K]
            same.append(np.diag(block))
            diff.append(block[~np.eye(K, dtype=bool)])
    print(f'同字跨重复相关 均值 {np.mean(same):.4f} 中位 {np.median(same):.4f}')
    print(f'异字跨重复相关 均值 {np.mean(diff):.4f} 95分位 {np.percentile(diff, 95):.4f}')
