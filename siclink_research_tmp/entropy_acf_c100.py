"""Per-unit entropy / correlation features on fixed glyphs 0-99, m1s1, 4 repeats.

Per trial, per unit:
  H5    : entropy of the 50-bin (5 ms) count distribution
  H25   : entropy of the 10-bin (25 ms) count distribution
  Hisi  : entropy of the ISI distribution (log bins, Laplace smoothed)
  CV    : coefficient of variation of ISI
  ACFk  : conditional rate ratio at lag k x 5 ms (k=1..5), minus 1
Quantisation: leave-one-repeat class centroid (100 classes).  Reports trial accuracy and
how many glyphs have all 4 repeats correct / all 4 mutually nearest.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, UNITS, NG = 'mice1', 1, B.UNITS['mice1'], 100
ROOT = B.SPLIT / M


def entropy(counts, axis=-1):
    tot = counts.sum(axis, keepdims=True)
    p = counts / np.maximum(tot, 1e-9)
    return -(p * np.log(np.maximum(p, 1e-12))).sum(axis)


def trial_feats(times, units):
    """times in 30 kHz samples, units int; returns (9, UNITS)."""
    c5 = np.zeros((UNITS, 50))
    np.add.at(c5, (units, np.minimum(times // 150, 49)), 1)
    c25 = c5.reshape(UNITS, 10, 5).sum(2)
    h5 = entropy(c5)
    h25 = entropy(c25)
    isi_h = np.zeros(UNITS)
    cv = np.zeros(UNITS)
    acf = np.zeros((5, UNITS))
    edges = np.logspace(0, np.log10(300), 9)
    for u in range(UNITS):
        t = np.sort(times[units == u])
        if len(t) > 1:
            d = np.diff(t) / 30.0                     # ISI in ms
            hist = np.histogram(d, bins=edges)[0].astype(float)
            hist += 0.5
            p = hist / hist.sum()
            isi_h[u] = -(p * np.log(p)).sum()
            cv[u] = d.std() / max(d.mean(), 1e-6)
        x = (c5[u] > 0).astype(float)
        m = x.mean()
        if m > 0:
            for k in range(1, 6):
                acf[k - 1, u] = (x[:-k] * x[k:]).mean() / m - m
    return np.concatenate([h5, h25, isi_h, cv, acf.reshape(-1)], axis=0)   # (9*UNITS,)


def load():
    feats, ys, reps = [], [], []
    for r in (1, 2, 3, 4):
        with np.load(ROOT / f'session{S}_repeat{r}.npz') as z:
            ptr, sp, u, y = z['trial_ptr'], z['spike_samples'], z['unit_index'], z['target']
            rows = [int(np.where(y == g)[0][0]) for g in range(NG)]
            for i in rows:
                a, b = ptr[i], ptr[i + 1]
                feats.append(trial_feats(sp[a:b], u[a:b]))
                ys.append(int(y[i]))
                reps.append(r)
    return np.stack(feats), np.array(ys), np.array(reps)


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def evaluate(X, y, rep):
    classes = np.unique(y)
    okc = np.zeros(len(y), dtype=bool)
    for r in range(1, 5):
        tr, te = rep != r, rep == r
        mu, sd = X[tr].mean(0), np.maximum(X[tr].std(0), 1e-6)
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Xtr, Xte = Xtr - Xtr.mean(1, keepdims=True), Xte - Xte.mean(1, keepdims=True)
        cents = norm(np.stack([Xtr[y[tr] == c].mean(0) for c in classes]))
        pred = np.argmax(norm(Xte) @ cents.T, 1)
        okc[te] = pred == np.searchsorted(classes, y[te])
    Zn = norm(X - X.mean(1, keepdims=True))
    sc = Zn @ Zn.T
    np.fill_diagonal(sc, -2)
    nn = sc.argmax(1)
    okn = y[nn] == y
    full_nn = sum(np.all(np.isin(nn[np.where(y == c)[0]], np.where(y == c)[0])) for c in classes)
    full_ce = sum(np.all(okc[np.where(y == c)[0]]) for c in classes)
    return float(okc.mean()), int(full_ce), int(full_nn), float(okn.mean())


def main():
    X, y, rep = load()
    U = UNITS
    blocks = {
        'count-entropy 5ms': X[:, :U],
        'count-entropy 25ms': X[:, U:2 * U],
        'ISI entropy': X[:, 2 * U:3 * U],
        'ISI CV': X[:, 3 * U:4 * U],
        'ACF lag1-5 (5ms)': X[:, 4 * U:9 * U],
        'entropy+ACF': X,
    }
    print('feature set | trial acc | glyph 4/4 centroid | 4/4 NN | NN R@1')
    for name, Z in blocks.items():
        acc, fc, fn, r1 = evaluate(Z.astype(np.float64), y, rep)
        print(f'{name:22s} | {acc:.3f} | {fc}/100 | {fn}/100 | {r1:.3f}')
    # raw 250 ms totals baseline
    raw = []
    for r in (1, 2, 3, 4):
        x = F.counts(M, S, r, 250)
        yy = F.labels(M, S, r)
        raw.append(np.stack([x[int(np.where(yy == g)[0][0])] for g in range(NG)]))
    Rz = np.concatenate(raw).astype(np.float64)
    acc, fc, fn, r1 = evaluate(Rz, y, rep)
    print(f'{"250ms totals (baseline)":22s} | {acc:.3f} | {fc}/100 | {fn}/100 | {r1:.3f}')


if __name__ == '__main__':
    main()
