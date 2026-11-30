"""Population-level features on fixed glyphs 0-99, m1s1, 4 repeats.

Individual units are too sparse, so this family pools them:
  pop5 / pop10 : population spike-count profile in 5 / 10 ms bins
  stats        : mean/var/skew/kurtosis/entropy/top-share/active-fraction/Gini of the
                 per-unit counts
  latency      : mean/median/min/max spike latency + 5-bin latency histogram
  burst        : max 10 ms count, number of 10 ms bins with >=2 spikes, max 25 ms count
  coupling     : per-unit correlation of its 5 ms profile with the population profile
  coincide     : co-occurrence of the 20 most active units in 5 ms bins (190 pairs)
  popent       : entropy of the spike distribution across units
Quantisation is leave-one-repeat nearest centroid over 100 classes (chance 1%).
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, UNITS, NG = 'mice1', 1, B.UNITS['mice1'], 100
ROOT = B.SPLIT / M


def entropy(p):
    p = p / max(p.sum(), 1e-9)
    return float(-(p * np.log(np.maximum(p, 1e-12))).sum())


def trial_feats(times, units, top):
    c5 = np.zeros((UNITS, 50))
    np.add.at(c5, (units, np.minimum(times // 150, 49)), 1)
    c10 = c5.reshape(UNITS, 25, 2).sum(2)
    pop5 = c5.sum(0)
    pop10 = c10.sum(0)
    c = c5.sum(1)
    mu, sd = c.mean(), c.std() + 1e-9
    skew = float((((c - mu) / sd) ** 3).mean())
    kurt = float((((c - mu) / sd) ** 4).mean() - 3)
    share = c.max() / max(c.sum(), 1e-9)
    gini = float(np.abs(c[:, None] - c[None, :]).mean() / max(2 * c.mean(), 1e-9))
    stats = np.array([mu, sd, skew, kurt, entropy(c), share, float((c > 0).mean()), gini])
    lat = times / 30.0
    if len(lat):
        hist = np.histogram(lat, bins=[0, 50, 100, 150, 200, 250])[0].astype(float)
        latf = np.array([lat.mean(), np.median(lat), lat.min(), lat.max()])
    else:
        hist, latf = np.zeros(5), np.zeros(4)
    burst = np.array([c10.sum(0).max(), float((c10.sum(0) >= 2).sum()), c5.reshape(UNITS, 10, 5).sum(2).sum(0).max()])
    pr = pop5 / max(pop5.sum(), 1e-9)
    if c5.sum() > 1:
        cp = np.array([np.corrcoef(c5[u], pop5)[0, 1] if c5[u].std() > 0 else 0.0
                       for u in range(UNITS)])
    else:
        cp = np.zeros(UNITS)
    cp = np.nan_to_num(cp)
    b5 = (c5[top] > 0).astype(float)
    iu = np.triu_indices(len(top), 1)
    coin = (b5[:, None, :] * b5[None, :, :]).sum(2)[iu]
    return (pop5, pop10, stats, np.concatenate([latf, hist]), burst, cp,
            coin, np.array([entropy(c)]))


def load():
    feats = {'pop5': [], 'pop10': [], 'stats': [], 'latency': [], 'burst': [],
             'coupling': [], 'coincide': [], 'popent': []}
    ys, reps = [], []
    top = None
    for r in (1, 2, 3, 4):
        with np.load(ROOT / f'session{S}_repeat{r}.npz') as z:
            ptr, sp, u, y = z['trial_ptr'], z['spike_samples'], z['unit_index'], z['target']
            rows = [int(np.where(y == g)[0][0]) for g in range(NG)]
            if top is None:
                allc = np.zeros(UNITS)
                for i in rows:
                    allc += np.bincount(u[ptr[i]:ptr[i + 1]], minlength=UNITS)
                top = np.argsort(-allc)[:20]
            for i in rows:
                f = trial_feats(sp[ptr[i]:ptr[i + 1]], u[ptr[i]:ptr[i + 1]], top)
                for k, v in zip(feats, f):
                    feats[k].append(v)
                ys.append(int(y[i]))
                reps.append(r)
    return {k: np.stack(v).astype(np.float64) for k, v in feats.items()}, np.array(ys), np.array(reps)


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def evaluate(X, y, rep, pca=0):
    classes = np.unique(y)
    okc = np.zeros(len(y), dtype=bool)
    for r in range(1, 5):
        tr, te = rep != r, rep == r
        mu, sd = X[tr].mean(0), np.maximum(X[tr].std(0), 1e-6)
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        if pca:
            _, sv, Vt = np.linalg.svd(Xtr, full_matrices=False)
            d = min(pca, len(sv))
            Bp = Vt[:d].T / np.sqrt(np.maximum(sv[:d], 1e-8))
            Xtr, Xte = Xtr @ Bp, Xte @ Bp
        Xtr, Xte = Xtr - Xtr.mean(1, keepdims=True), Xte - Xte.mean(1, keepdims=True)
        cents = norm(np.stack([Xtr[y[tr] == c].mean(0) for c in classes]))
        pred = np.argmax(norm(Xte) @ cents.T, 1)
        okc[te] = pred == np.searchsorted(classes, y[te])
    Zn = norm(X - X.mean(1, keepdims=True))
    sc = Zn @ Zn.T
    np.fill_diagonal(sc, -2)
    nn = sc.argmax(1)
    full_ce = sum(np.all(okc[np.where(y == c)[0]]) for c in classes)
    full_nn = sum(np.all(np.isin(nn[np.where(y == c)[0]], np.where(y == c)[0])) for c in classes)
    return float(okc.mean()), int(full_ce), int(full_nn), float(np.mean(y[nn] == y))


def main():
    Fd, y, rep = load()
    print('feature | dim | trial acc | 4/4 centroid | 4/4 NN | NN R@1')
    for k in ('pop5', 'pop10', 'stats', 'latency', 'burst', 'coupling', 'coincide', 'popent'):
        acc, fc, fn, r1 = evaluate(Fd[k], y, rep, pca=50 if k in ('pop5', 'coupling', 'coincide') else 0)
        print(f'{k:8s} | {Fd[k].shape[1]:3d} | {acc:.3f} | {fc}/100 | {fn}/100 | {r1:.3f}')
    combos = {
        'pop5+stats+burst': np.concatenate([Fd['pop5'], Fd['stats'], Fd['burst']], 1),
        'all-pop': np.concatenate([Fd['pop5'], Fd['stats'], Fd['latency'], Fd['burst'],
                                   Fd['coupling'], Fd['popent']], 1),
    }
    for k, Z in combos.items():
        acc, fc, fn, r1 = evaluate(Z, y, rep, pca=80)
        print(f'{k:18s} | {Z.shape[1]:3d} | {acc:.3f} | {fc}/100 | {fn}/100 | {r1:.3f}')
    raw = []
    for r in (1, 2, 3, 4):
        x = F.counts(M, S, r, 250)
        yy = F.labels(M, S, r)
        raw.append(np.stack([x[int(np.where(yy == g)[0][0])] for g in range(NG)]))
    acc, fc, fn, r1 = evaluate(np.concatenate(raw).astype(np.float64), y, rep)
    print(f'{"250ms totals":18s} | 134 | {acc:.3f} | {fc}/100 | {fn}/100 | {r1:.3f}')


if __name__ == '__main__':
    main()
