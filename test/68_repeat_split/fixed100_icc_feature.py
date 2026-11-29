"""固定 100 字的重复稳定性判别投影。

在 R1–R3 内学习一个方向：让不同字图之间的平均差异尽量大、同一字图跨重复的波动尽量小，
再把每次试次的投影值按中位数二值化。输出是每次试次独立算出的一个比特。
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr

ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'
K, U = 100, 134


def load(rep):
    with np.load(ROOT / f'session1_repeat{rep}.npz') as f:
        target, ptr, t, u = (f[k] for k in ('target', 'trial_ptr', 'spike_samples', 'unit_index'))
        rows = np.argsort(target)[:K]
        assert np.array_equal(target[rows], np.arange(K))
        out = np.zeros((K, 50, U), np.float32)
        for i, row in enumerate(rows):
            sl = slice(ptr[row], ptr[row + 1])
            out[i] = np.bincount(t[sl] // 150 * U + u[sl], minlength=50 * U).reshape(50, U)
    return out


def feats(counts, width, center_glyph):
    c = counts.reshape(4, K, 50 // width, width, U).sum(3)
    x = np.sqrt(c + 0.375).reshape(4, K, -1)
    train = x[:3].reshape(3 * K, -1)
    if center_glyph:
        x = x - train.mean(0)
    return x


def icc_dirs(x, gamma, ncomp=4):
    train = x[:3].reshape(3 * K, -1)
    grand = train.mean(0)
    glyph = train.reshape(3, K, -1).mean(0) - grand
    resid = train - grand - np.repeat(glyph, 3, axis=0)
    q, _ = qr(np.vstack([glyph, resid]).T, mode='economic')
    gm, rm = glyph @ q, resid @ q
    sw = rm.T @ rm
    sw += gamma * np.trace(sw) / len(sw) * np.eye(len(sw))
    val, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - ncomp, len(sw) - 1))
    return q @ vec, glyph, grand


def report(name, code):
    # code: (4, K, bits)
    glyph_same = np.all(code == code[:1], axis=(0, 2))
    print(f'{name:42s} {int(glyph_same.sum()):3d}/100  '
          f'1s={int(glyph_same[0])} 分档={[int(v) for v in code[:, :, 0].sum(1)]}', flush=True)


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    # 试次内部先去掉整体放电水平，再学重复稳定性方向。
    for width, tag in ((1, '5ms'), (2, '10ms'), (5, '25ms'), (10, '50ms')):
        base = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        variants = {
            'raw': base,
            'sub_mean': base - base.mean(-2, keepdims=True),
            'div_mean': base / (base.mean(-2, keepdims=True) + 1e-3),
            'z_trial': (base - base.mean(-2, keepdims=True)) / (base.std(-2, keepdims=True) + 1e-3),
        }
        for vname, x in variants.items():
            x = x.reshape(4, K, -1).astype(np.float64)
            for gamma in (1e-2, 1e-1, 1.0):
                w, glyph, grand = icc_dirs(x, gamma)
                score = ((x.reshape(-1, x.shape[-1]) - grand) @ w).reshape(4, K, -1)
                thr = np.median(glyph @ w, axis=0)
                code = (score > thr)[:, :, :1]
                report(f'{tag} {vname} gamma={gamma} bits=1', code)

