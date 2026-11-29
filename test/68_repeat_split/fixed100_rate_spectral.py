"""把放电重建成 1 ms 群体发放率，做低通滤波、降采样与频带能量特征。"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'data/derived/repeat_split_v1/mice1'
K, U = 100, 134


def load_ms(rep):
    with np.load(ROOT / f'session1_repeat{rep}.npz') as f:
        target, ptr, t, u = (f[k] for k in ('target', 'trial_ptr', 'spike_samples', 'unit_index'))
        rows = np.argsort(target)[:K]
        out = np.zeros((K, 250, U), np.float32)
        for i, row in enumerate(rows):
            sl = slice(ptr[row], ptr[row + 1])
            out[i] = np.bincount(t[sl] // 30 * U + u[sl], minlength=250 * U).reshape(250, U)
    return out


def smooth(x, sigma):
    # 高斯低通，沿时间轴
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((0, 0), (r, r), (0, 0)), mode='constant')
    out = np.zeros_like(x)
    for i, w in enumerate(k):
        out += w * pad[:, i:i + x.shape[1]]
    return out


def tally(pred):
    agree = np.all(pred == pred[:1], axis=0)
    vals, cnt = np.unique(pred[0], return_counts=True)
    return int(agree.sum()), int((agree & np.isin(pred[0], vals[cnt == 1])).sum())


def predict(feat, per_class=True):
    tr = feat[:3].reshape(3 * K, -1).astype(np.float64)
    mu = tr.mean(0)
    pred = np.zeros((4, K), int)
    for r in range(4):
        te = feat[r].astype(np.float64) - mu
        trc = tr - mu
        if per_class:
            te = (te - te.mean(0)) / (te.std(0) + 1e-9)
            trc = (trc - trc.mean(0)) / (trc.std(0) + 1e-9)
        cents = trc.reshape(3, K, -1).mean(0)
        cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
        te = te / (np.linalg.norm(te, axis=1, keepdims=True) + 1e-9)
        pred[r] = (te @ cents.T).argmax(1)
    return tally(pred)


if __name__ == '__main__':
    raw = np.stack([load_ms(r) for r in range(1, 5)])
    pop = raw.sum(3)                      # 群体发放率（按 1 ms 求和）
    unit = raw
    print('特征 | 4/4 | 互不重复')
    for sigma in (3., 8., 15., 30., 50.):
        p = smooth(pop, sigma)
        for step in (1, 5, 10, 25):
            f = p[:, :, ::step]
            a, b = predict(f)
            print(f'群体率 σ={sigma:<4g}ms 降采样 {step}ms | {a:3d} | {b:3d}', flush=True)
    for sigma in (5., 15., 30.):
        u = smooth(unit.reshape(4 * K, 250, U), sigma).reshape(4, K, 250, U)
        f = u[:, :, ::10].reshape(4, K, -1)
        a, b = predict(f)
        print(f'逐神经元率 σ={sigma:<4g}ms 10ms | {a:3d} | {b:3d}', flush=True)
        # 频带能量：对 1 ms 群体率做 FFT，取几个粗频带
        spec = np.abs(np.fft.rfft(pop - pop.mean(2, keepdims=True), axis=2)) ** 2
        freqs = np.fft.rfftfreq(250, 1e-3)
        bands = [(0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 125)]
        bf = np.stack([spec[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in bands], 2)
        a, b = predict(np.log(bf + 1e-6))
        print(f'群体率频带能量（6 带） | {a:3d} | {b:3d}', flush=True)
        spec_u = np.abs(np.fft.rfft(unit - unit.mean(2, keepdims=True), axis=2)) ** 2
        bfu = np.stack([np.log(spec_u[:, :, (freqs >= lo) & (freqs < hi), :].mean(2) + 1e-6)
                        for lo, hi in bands[:4]], 2).reshape(4, K, -1)
        a, b = predict(bfu)
        print(f'逐神经元频带能量（4 带） | {a:3d} | {b:3d}', flush=True)
