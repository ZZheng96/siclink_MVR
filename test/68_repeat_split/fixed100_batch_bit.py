"""批次内标准化后的重复一致性：每次重复各自无标签中心化，两档各半，杜绝靠整体漂移凑一致。"""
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


def directions(x, gammas, ncomp):
    train = x[:3].reshape(3 * K, -1)
    grand = train.mean(0)
    glyph = train.reshape(3, K, -1).mean(0) - grand
    resid = train - grand - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    scale = np.trace(sw) / len(sw)
    if scale <= 0:
        return
    for g in gammas:
        _, vec = eigh(gm.T @ gm, sw + (g * scale + 1e-9 * scale + 1e-12) * np.eye(len(sw)),
                      subset_by_index=(len(sw) - ncomp, len(sw) - 1))
        yield g, q @ vec


def batch_bit(s):
    z = s.reshape(4, K) - np.median(s.reshape(4, K), axis=1, keepdims=True)
    return z > 0


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    rows = []
    for width, tag in ((1, '5ms'), (2, '10ms'), (5, '25ms'), (10, '50ms'), (50, '250ms')):
        base = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        total = base.sum((2, 3), keepdims=True)
        variants = {
            'raw': base,
            'div_unit': base / (base.mean(-2, keepdims=True) + 1e-3),
            'div_trial': base / (total / base.size * 10 + 1e-3),
            'sub_time': base - base.mean(-2, keepdims=True),
        }
        for vname, x in variants.items():
            x = x.reshape(4, K, -1).astype(np.float64)
            grand = x[:3].reshape(3 * K, -1).mean(0)
            for g, w in directions(x, (0.03, 0.1, 0.3, 1., 3., 10., 30.), 3):
                for c in range(w.shape[1]):
                    s = (x.reshape(-1, x.shape[-1]) - grand) @ w[:, c]
                    bit = batch_bit(s)
                    same = int(np.all(bit == bit[:1], axis=0).sum())
                    rows.append((same, tag, vname, g, c))
    rows.sort(reverse=True)
    for r in rows[:25]:
        print(f'4/4={r[0]:3d} {r[1]:5s} {r[2]:9s} g={r[3]:<5} comp={r[4]}', flush=True)
