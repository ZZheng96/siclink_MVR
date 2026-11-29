"""稳定度最大化：阈值按前三次 3/3 稳定字数选，第四次只做独立验证。"""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr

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


def directions(x, gammas, ncomp=5):
    train = x[:3].reshape(3 * K, -1)
    grand = train.mean(0)
    glyph = train.reshape(3, K, -1).mean(0) - grand
    resid = train - grand - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    base = np.eye(len(sw))
    for g in gammas:
        _, vec = eigh(gm.T @ gm, sw + g * np.trace(sw) / len(sw) * base,
                      subset_by_index=(len(sw) - ncomp, len(sw) - 1))
        yield g, q @ vec


def best_threshold(s, reps=3, lo=0.3, hi=0.7):
    # 选让前三次 3/3 稳定的字最多的阈值，只允许两档比例都在 30%–70%，避免退化成常数。
    cand = np.unique(s[:reps * K])
    best = (-1, 0.)
    for i in range(len(cand) - 1):
        t = (cand[i] + cand[i + 1]) / 2
        bit = (s[:reps * K] > t).reshape(reps, K)
        frac = bit.mean()
        if not lo <= frac <= hi:
            continue
        n = int(np.all(bit == bit[:1], axis=0).sum())
        if n > best[0]:
            best = (n, t)
    return best


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for width, tag in ((1, '5ms'), (2, '10ms'), (5, '25ms'), (10, '50ms')):
        base = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        total = base.sum((2, 3), keepdims=True)
        variants = {
            'raw': base,
            'div_unit': base / (base.mean(-2, keepdims=True) + 1e-3),
            'div_trial': base / (base.mean((2, 3), keepdims=True) + 1e-3),
            'div_total': base / (total + 1e-3),
            'div_both': base / (base.mean(-2, keepdims=True) * (total / base.size * 10) + 1e-3),
        }
        for vname, x in variants.items():
            x = x.reshape(4, K, -1).astype(np.float64)
            for g, w in directions(x, (0.1, 1., 10., 100.)):
                for c in range(w.shape[1]):
                    s = (x.reshape(-1, x.shape[-1]) - x[:3].reshape(3 * K, -1).mean(0)) @ w[:, c]
                    n3, t = best_threshold(s)
                    if n3 < 0:
                        continue
                    bit = (s > t).reshape(4, K)
                    same = int(np.all(bit == bit[:1], axis=0).sum())
                    print(f'{tag:5s} {vname:9s} g={g:<5} comp={c} 3/3={n3:3d} 4/4={same:3d} '
                          f'档={[int(v) for v in bit.sum(1)]}', flush=True)

