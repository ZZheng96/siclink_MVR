from pathlib import Path

import numpy as np
from scipy.linalg import solve


ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'


def load(rep):
    with np.load(ROOT / f'session1_repeat{rep}.npz') as f:
        target, ptr, t, u = (f[k] for k in ('target', 'trial_ptr', 'spike_samples', 'unit_index'))
        rows = np.argsort(target)[:100]
        assert np.array_equal(target[rows], np.arange(100)) and np.all(f['repeat_index'][rows] == rep)
        result = []
        for row in rows:
            sl = slice(ptr[row], ptr[row + 1])
            result.append(np.bincount(t[sl] // 150 * 134 + u[sl], minlength=50 * 134).reshape(50, 134))
        return np.array(result)


def kernel(counts, width, start, stop):
    x = counts[:, start:stop].reshape(400, -1, width, 134).sum(2)
    x = np.sqrt(x + 0.375).reshape(400, -1)
    x -= x[:300].mean(0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x @ x[:300].T


def repeat_axis(counts):
    # 从训练字图的平均放电中取第一主轴，中位数把100个训练字图分成两组。
    for width in (2, 5, 10, 50):
        x = np.sqrt(counts.reshape(400, -1, width, 134).sum(2) + 0.375).reshape(400, -1)
        x -= x[:300].mean(0)
        templates = x[:300].reshape(3, 100, -1).mean(0)
        _, vectors = np.linalg.eigh(templates @ templates.T)
        axis = vectors[:, -1]
        groups = np.where(axis > np.median(axis), 1., -1.)
        gram = kernel(counts, width, 0, 50)
        weights = solve(gram[:300] + 0.1 * np.eye(300), np.tile(groups, 3), assume_a='pos')
        pred = ((gram @ weights) > 0).reshape(4, 100)
        same = np.all(pred == pred[0], axis=0)
        # 固定前三次输出，只打乱第四次字图对应，检查训练内一致带来的背景值。
        agree3 = np.all(pred[:3] == pred[0], axis=0)
        p4 = pred[3].mean()
        null = np.where(pred[0], p4, 1 - p4)[agree3].sum()
        print('axis', width * 5, same.sum(), '同档打乱对照', round(null, 2), '分档', pred.sum(1))


def evaluate(name, gram):
    target = np.tile(np.eye(100), (3, 1))
    for reg in (0.1, 1.):
        weights = solve(gram[:300] + reg * np.eye(300), target, assume_a='pos')
        pred = (gram @ weights).argmax(1).reshape(4, 100)
        print(name, reg, np.all(pred == pred[0], axis=0).sum(), flush=True)


if __name__ == '__main__':
    counts = np.concatenate([load(r) for r in range(1, 5)])
    repeat_axis(counts)
    # 对同一标量做等频量化，阈值只从前三次获得。
    for label, values in [('total', counts.sum((1, 2))), ('late', counts[:, 25:].sum((1, 2))),
                          ('active_units', (counts.sum(1) > 0).sum(1)),
                          ('early_fraction', counts[:, :25].sum((1, 2)) / np.maximum(1, counts.sum((1, 2))))]:
        for levels in (2, 4):
            cuts = np.quantile(values[:300], np.arange(1, levels) / levels)
            pred = np.searchsorted(cuts, values).reshape(4, 100)
            print('scalar', label, levels, np.all(pred == pred[0], axis=0).sum(), np.bincount(pred.ravel()))
    grams = []
    for width, start, stop in [(2, 0, 50), (5, 0, 50), (10, 0, 50), (5, 5, 30), (5, 10, 40), (5, 10, 50), (5, 15, 50)]:
        g = kernel(counts, width, start, stop)
        grams.append(g)
        evaluate((width * 5, start * 5, stop * 5), g)
    evaluate('multiscale', np.mean(grams, axis=0))
    # 平移分箱起点后平均相似度，减少峰值落在分箱边界的影响。
    for width in (2, 4, 6, 10):
        length = (50 - width + 1) // width * width
        shifted = [kernel(counts, width, k, k + length) for k in range(width)]
        evaluate(('shift_average', width * 5), np.mean(shifted, axis=0))
    # 分离各神经元的平均活动与活动随时间的改变。
    for width in (1, 2, 5, 10):
        x = np.sqrt(counts.reshape(400, -1, width, 134).sum(2) + 0.375)
        for mode in ('change', 'shape'):
            z = np.diff(x, axis=1) if mode == 'change' else x - x.mean(1, keepdims=True)
            z = z.reshape(400, -1)
            z -= z[:300].mean(0)
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
            evaluate((mode, width * 5), z @ z[:300].T)
