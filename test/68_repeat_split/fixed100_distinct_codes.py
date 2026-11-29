"""4/4 一致且 100 个字互不重复：同一字的四次输出相同，且该编码不被其他字占用。"""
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


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def evaluate(name, feat):
    tr = feat[:3].reshape(3 * K, -1)
    mu = tr.mean(0)
    cents = np.stack([(tr.reshape(3, K, -1)[:, g].mean(0) - mu) for g in range(K)])
    pred = np.argmax(norm(feat.reshape(4 * K, -1) - mu) @ norm(cents).T, 1).reshape(4, K)
    agree = np.all(pred == pred[:1], axis=0)
    code = pred[0]
    vals, counts = np.unique(code, return_counts=True)
    unique = np.isin(code, vals[counts == 1])
    both = agree & unique
    correct = (code == np.arange(K)) & both
    print(f'{name:24s} 4/4={int(agree.sum()):3d} 互不重复且4/4={int(both.sum()):3d} '
          f'其中正确={int(correct.sum()):3d} 用到的不同编码={len(vals)}', flush=True)
    return both


if __name__ == '__main__':
    counts = np.stack([load(r) for r in range(1, 5)])
    for width, tag in ((1, '5ms'), (2, '10ms'), (5, '25ms'), (10, '50ms')):
        b = np.sqrt(counts.reshape(4, K, 50 // width, width, U).sum(3) + 0.375)
        evaluate(f'{tag} 计数', (b / (b.mean(-2, keepdims=True) + 1e-3)).reshape(4, K, -1).astype(np.float64))
    fire = (counts.sum(2) >= 1).astype(np.float64)
    evaluate('单神经元是否放电', fire)
    ens = (98, 109, 71, 94, 129, 48, 92, 76)
    evaluate('共激活集合', fire[:, :, list(ens)])
    act = np.count_nonzero(counts.reshape(4 * K, 10, 5, U).sum(2).reshape(4 * K, 10, U), axis=2)
    evaluate('群体同步向量', act.reshape(4, K, -1).astype(np.float64))
