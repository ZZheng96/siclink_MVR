from pathlib import Path

import numpy as np
from scipy.linalg import eigh


ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'
K, UNITS = 2748, 134


def load(rep):
    with np.load(ROOT / f'session1_repeat{rep}.npz') as f:
        t, u, ptr, labels = (f[k] for k in ('spike_samples', 'unit_index', 'trial_ptr', 'target'))
        assert np.all(f['repeat_index'] == rep) and np.array_equal(np.sort(labels), np.arange(K))
        trial = np.repeat(np.arange(K), np.diff(ptr))
        index = (trial * 10 + t // 750) * UNITS + u
        counts = np.bincount(index, minlength=K * 10 * UNITS).reshape(K, 10, UNITS)
        return counts.astype(np.float32), labels


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def scores(counts, labels, bins):
    x = np.sqrt(counts.reshape(4, K, bins, 10 // bins, UNITS).sum(3) + 0.375).reshape(4, K, -1)
    train = np.stack([x[r, np.argsort(labels[r])] for r in range(3)])
    center = train.mean(axis=(0, 1))
    train -= center
    template = train.mean(0)
    residual = (train - template).reshape(3 * K, -1)
    noise = residual.T @ residual / (2 * K)
    noise *= 0.8
    noise.flat[::len(noise) + 1] += 0.2 * np.diag(noise).mean()
    val, vec = eigh(noise)
    whiten = vec / np.sqrt(np.maximum(val, 1e-6))
    # 标签仅用于取出同一批待报告试次，投影与匹配对每行独立。
    query = np.stack([x[r, np.argsort(labels[r])[:100]] for r in range(4)]) - center
    tw, qw = template @ whiten, query @ whiten
    _, axes = eigh(tw.T @ tw, subset_by_index=(tw.shape[1] - 64, tw.shape[1] - 1))
    result = [unit_rows(q) @ unit_rows(t).T for q, t in ((query, template), (qw, tw), (qw @ axes, tw @ axes))]
    projected = unit_rows(qw @ axes)
    exemplars = unit_rows(train @ whiten @ axes)
    nearest = np.maximum.reduce([projected @ e.T for e in exemplars])
    result.append((nearest + result[2]) / 2)
    return result


def report(name, score):
    pred = score.argmax(-1)
    print(name, int((pred == pred[0]).all(0).sum()), '/100', flush=True)


if __name__ == '__main__':
    counts, labels = zip(*(load(r) for r in range(1, 5)))
    groups = []
    for bins in (1, 5, 10):
        block = scores(np.stack(counts), labels, bins)
        for name, score in zip(('centroid', 'noise_whitened', 'stable64', 'stable64_exemplar'), block):
            report(f'{250 // bins}ms_{name}', score)
        groups.append(block)
    for i, name in enumerate(('centroid', 'noise_whitened', 'stable64', 'stable64_exemplar')):
        report('multiscale_' + name, sum(block[i] for block in groups))
