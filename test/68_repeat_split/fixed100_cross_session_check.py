"""跨场次方向在 m1s1 上的可靠性与融合稳定性。"""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'
K, U = 100, 134


def load(sess, rep):
    with np.load(ROOT / f'session{sess}_repeat{rep}.npz') as f:
        target, ptr, t, u = (f[k] for k in ('target', 'trial_ptr', 'spike_samples', 'unit_index'))
        rows = np.argsort(target)[:K]
        out = np.zeros((K, 50, U), np.float32)
        for i, row in enumerate(rows):
            sl = slice(ptr[row], ptr[row + 1])
            out[i] = np.bincount(t[sl] // 150 * U + u[sl], minlength=50 * U).reshape(50, U)
    return out


def feat(c, width=5):
    b = np.sqrt(c.reshape(-1, K, 50 // width, width, U).sum(3) + 0.375)
    return (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(-1, K, 50 // width * U).astype(np.float64)


def icc(x, gamma):
    m = x.mean((0, 1))
    g = x.mean(0) - m
    r = (x - m - g[None]).reshape(-1, x.shape[2])
    q, _ = np.linalg.qr(np.vstack([g, r]).T)
    gm, rm = g @ q, r @ q
    sw = rm.T @ rm
    sw += (gamma * np.trace(sw) / len(sw) + 1e-9) * np.eye(len(sw))
    _, vec = eigh(gm.T @ gm, sw, subset_by_index=(len(sw) - 1, len(sw) - 1))
    return q @ vec[:, -1], m


def bits_of(s):
    return s > np.median(s, axis=1, keepdims=True)


if __name__ == '__main__':
    target = feat(np.concatenate([load(1, r) for r in range(1, 5)]))
    dirs = {}
    for s in (2, 3, 4):
        w, m = icc(feat(np.concatenate([load(s, r) for r in range(1, 5)])), 1.)
        dirs[s] = (w, m)
        sc = (target - m) @ w
        b = bits_of(sc)
        pairs = [np.corrcoef(sc[a], sc[c])[0, 1] for a in range(4) for c in range(a + 1, 4)]
        print(f'训练 s{s}: 4/4={int(np.all(b == b[:1], axis=0).sum()):3d}/100  '
              f'同字跨重复得分相关={np.mean(pairs):.3f}', flush=True)
    w3, m3 = dirs[3]
    s1mean = target.mean(0)
    s3mean = feat(np.concatenate([load(3, r) for r in range(1, 5)])).mean(0)
    print('跨天字均值得分相关 =',
          np.corrcoef((s1mean - m3) @ w3, (s3mean - m3) @ w3)[0, 1].round(3), flush=True)

    ws = np.stack([dirs[s][0] / np.linalg.norm(dirs[s][0]) for s in (2, 3, 4)])
    for name, w in (('平均方向', ws.mean(0)), ('多数票', None)):
        if w is not None:
            sc = (target - dirs[2][1]) @ w
            b = bits_of(sc)
        else:
            vb = np.stack([bits_of((target - dirs[s][1]) @ dirs[s][0]) for s in (2, 3, 4)])
            b = vb.sum(0) >= 2
        print(f'{name}: 4/4={int(np.all(b == b[:1], axis=0).sum()):3d}/100', flush=True)
