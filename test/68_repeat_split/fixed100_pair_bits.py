"""单神经元与成对差分响应的比特一致性：选择只用前三次，第四次独立计分。"""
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


def count4(v):
    b = v > 0
    frac = b.mean(1)
    if not np.all((frac >= 0.25) & (frac <= 0.75)):
        return -1
    return int(np.all(b == b[:1], axis=0).sum())


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for width in (1, 5, 50):
        b = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375).sum(2)
        z = (b - b[:3].reshape(3 * K, U).mean(0)) / (b[:3].reshape(3 * K, U).std(0) + 1e-9)
        single = [(count4(z[:, :, i]), ('unit', i)) for i in range(U)]
        pair = []
        for i in range(U):
            diff = z - z[:, :, [i]]
            for j in range(U):
                if i != j:
                    pair.append((count4(diff[:, :, j]), (i, j)))
        single.sort(reverse=True)
        pair.sort(reverse=True)
        print(f'{width * 5}ms 单神经元最好 {single[:5]}', flush=True)
        print(f'{width * 5}ms 成对差分最好 {pair[:5]}', flush=True)
