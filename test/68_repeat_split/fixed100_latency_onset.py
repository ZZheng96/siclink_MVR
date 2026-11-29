"""潜伏期顺序编码与按自身起点对齐的时序编码，交叉拟合四折评 4/4。"""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata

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


def icc(x, gamma):
    m = x.mean(0)
    g = x.reshape(3, K, -1).mean(0) - m
    r = x - m - np.repeat(g, 3, axis=0)
    q, _ = np.linalg.qr(np.vstack([g, r]).T)
    gm, rm = g @ q, r @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-9) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - 1, len(sw) - 1))
    return q @ vec[:, -1]


def cross_fit(dir_fn, score_fn):
    bits = np.zeros((4, K), bool)
    for r in range(4):
        w = dir_fn(r)
        s = score_fn(r, w)
        bits[r] = s > np.median(s)
    return int(np.all(bits == bits[:1], axis=0).sum())


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    c = counts

    # 潜伏期编码：单位首次放电时间，按训练集平均潜伏期排序的相关。
    first = np.where(c > 0, np.arange(50)[None, None, :, None], 50).min(2).reshape(4, K, U).astype(float)
    rk = np.apply_along_axis(rankdata, 2, first)

    def lat_dir(r):
        train = rk[[i for i in range(4) if i != r]].reshape(3 * K, U)
        return train.mean(0)

    def lat_score(r, w):
        a = rk[r] - rk[r].mean(1, keepdims=True)
        b = rankdata(w) - rankdata(w).mean()
        return (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-9)

    print(f'潜伏期顺序 交叉拟合 4/4 = {cross_fit(lat_dir, lat_score)}/100', flush=True)

    # 起点对齐：每条试次按自身群体反应起始箱平移，再取各神经元时序形状。
    pop = c.sum(2)
    for thr in (10, 20, 30, 40):
        hit = pop >= thr
        onset = np.where(hit.any(2), np.argmax(hit, axis=2), 0)
        aligned = np.zeros_like(c)
        for r in range(4):
            for g in range(K):
                aligned[r, g] = np.roll(c[r, g], 5 - onset[r, g], axis=0)
        b = np.sqrt(aligned.reshape(4, K, 10, 5, U).sum(3) + 0.375)
        feat = (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4, K, -1).astype(np.float64)
        for gamma in (1., 10., 100.):
            enc = (lambda r, w: (feat[r] - feat[[i for i in range(4) if i != r]].reshape(3 * K, -1).mean(0)) @ w)
            print(f'起点对齐 thr={thr:2d} gamma={gamma:<4g} 4/4 = '
                  f'{cross_fit(lambda r: icc(feat[[i for i in range(4) if i != r]].reshape(3 * K, -1), gamma), enc)}/100',
                  flush=True)
