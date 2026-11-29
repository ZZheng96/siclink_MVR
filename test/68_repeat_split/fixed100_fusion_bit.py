"""多尺度/多正则的重复稳定性得分融合，批次内标准化后分档。"""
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


def icc_scores(x, gammas, ncomp=3):
    train = x[:3].reshape(3 * K, -1)
    grand = train.mean(0)
    glyph = train.reshape(3, K, -1).mean(0) - grand
    resid = train - grand - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    scale = np.trace(sw) / len(sw)
    vals, out = None, []
    for g in gammas:
        val, vec = eigh(gm.T @ gm, sw + (g * scale + 1e-9 * scale) * np.eye(len(sw)),
                        subset_by_index=(len(sw) - ncomp, len(sw) - 1))
        w = q @ vec
        s = (x.reshape(-1, x.shape[-1]) - grand) @ w
        out.append((val, s))
    return out


def zscore_batch(s):
    s = s.reshape(4, K)
    s = s - s.mean(1, keepdims=True)
    return s / np.maximum(s.std(1, keepdims=True), 1e-9)


def count(z):
    return int(np.all(z > 0, axis=0).sum() + np.all(z < 0, axis=0).sum())


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    pieces = {}
    for width, tag in ((1, '5'), (2, '10'), (5, '25'), (10, '50')):
        base = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        for vname, x in {'raw': base, 'div': base / (base.mean(-2, keepdims=True) + 1e-3)}.items():
            x = x.reshape(4, K, -1).astype(np.float64)
            for g, (val, s) in zip((0.1, 0.3, 1., 3., 10., 30.), icc_scores(x, (0.1, 0.3, 1., 3., 10., 30.))):
                for c in range(3):
                    z = zscore_batch(s[:, c])
                    pieces[(tag, vname, g, c)] = z
                    print(f'{tag:3s} {vname:4s} g={g:<4} c={c} {count(z):3d}/100', flush=True)
    keys = list(pieces)
    combos = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i][2:] == keys[j][2:]:
                continue
            combos.append(((keys[i], keys[j]), count(pieces[keys[i]] + pieces[keys[j]])))
    combos.sort(key=lambda t: -t[1])
    print('--- 双特征融合前 15 ---')
    for (a, b), n in combos[:15]:
        print(f'{n:3d}/100 {a} + {b}', flush=True)
