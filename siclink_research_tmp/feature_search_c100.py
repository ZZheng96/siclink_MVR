"""Feature search on 100 glyphs x m1s1 x 4 repeats.

Stage 1 screens pointwise transforms / normalisations with a leave-one-repeat nearest
centroid (100 classes, chance 1%).  Stage 2 applies PCA projection or whitening to the
best few and sweeps the dimension.  Stage 3 re-checks the winners on two other glyph
subsets so the choice is not tied to one random 100.

No model is trained; every transform that needs statistics (unit means, PCA) is fitted
on the three training repeats only.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, NG = 'mice1', 1, 100
WIDTHS = (10, 25, 50, 125, 250)
UNITS = B.UNITS[M]


def load(width, seed):
    xs, ys = [], []
    for r in (1, 2, 3, 4):
        xs.append(F.counts(M, S, r, width))
        ys.append(F.labels(M, S, r))
    X, y = np.concatenate(xs), np.concatenate(ys)
    keep = np.random.default_rng(seed).choice(B.K, NG, replace=False)
    sel = np.isin(y, keep)
    X, y = X[sel], y[sel]
    order = np.argsort(y, kind='stable')
    return X[order].astype(np.float64), y[order], np.arange(len(y)) % 4


def value(X, how):
    if how == 'raw':
        return X
    if how == 'log':
        return np.log1p(np.maximum(X, 0))
    return np.sqrt(np.maximum(X, 0))


def unit_norm(Xtr, Xte, how, bins):
    if how == 'none':
        return Xtr, Xte
    u = UNITS

    def total(A):
        return A.reshape(len(A), u, bins).sum(2)

    ttr, tte = total(Xtr), total(Xte)
    if how == 'unitmean':
        mu = np.maximum(ttr.mean(0), 1e-6)
        return Xtr / mu.repeat(bins), Xte / mu.repeat(bins)
    mu = ttr.mean(0)
    sd = np.maximum(ttr.std(0), 1e-6)
    rep = lambda a: np.repeat(a, bins)
    return (Xtr - rep(mu)) / rep(sd), (Xte - rep(mu)) / rep(sd)


def trial_norm(X, how):
    if how == 'none':
        return X
    if how == 'l2':
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    if how == 'l1':
        return X / np.maximum(X.sum(1, keepdims=True), 1e-9)
    return (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-6)


def evaluate(X, y, rep, bins, val, trial, unit, pca=0, whiten=False, row_center=True):
    accs = []
    classes = np.unique(y)
    for r in range(4):
        tr, te = rep != r, rep == r
        Xtr = trial_norm(value(X[tr], val), trial)
        Xte = trial_norm(value(X[te], val), trial)
        Xtr, Xte = unit_norm(Xtr, Xte, unit, bins)
        mu = Xtr.mean(0)
        Xtr, Xte = Xtr - mu, Xte - mu
        if pca:
            _, sv, Vt = np.linalg.svd(Xtr, full_matrices=False)
            d = min(pca, len(sv))
            Bp = Vt[:d].T
            if whiten:
                Bp = Bp / np.sqrt(np.maximum(sv[:d], 1e-8))
            Xtr, Xte = Xtr @ Bp, Xte @ Bp
        if row_center:
            Xtr = Xtr - Xtr.mean(1, keepdims=True)
            Xte = Xte - Xte.mean(1, keepdims=True)
        norm = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        cents = norm(np.stack([Xtr[y[tr] == c].mean(0) for c in classes]))
        pred = np.argmax(norm(Xte) @ cents.T, 1)
        accs.append(float(np.mean(pred == np.searchsorted(classes, y[te]))))
    return float(np.mean(accs))


def main():
    results = []
    for w in WIDTHS:
        X, y, rep = load(w, 0)
        bins = round(250 / w)
        for val in ('raw', 'log', 'sqrt'):
            for trial in ('none', 'l2', 'l1', 'z'):
                for unit in ('none', 'unitmean', 'unitz'):
                    acc = evaluate(X, y, rep, bins, val, trial, unit)
                    results.append((acc, w, val, trial, unit))
        print(f'width {w} binned screening done', flush=True)
    results.sort(reverse=True)
    print('\ntop 15 (screen, seed 0, 100 glyphs)')
    print('acc | width | value | trial-norm | unit-norm')
    for acc, w, val, t, u in results[:15]:
        print(f'{acc:.3f} | {w:3d} | {val:4s} | {t:4s} | {u:8s}')
    print('\nPCA/whitening sweep on top-5 configs')
    for acc, w, val, t, u in results[:5]:
        X, y, rep = load(w, 0)
        bins = round(250 / w)
        line = []
        for p in (10, 20, 50, 100, 200):
            for wh in (False, True):
                a = evaluate(X, y, rep, bins, val, t, u, pca=p, whiten=wh)
                line.append((a, p, wh))
        line.sort(reverse=True)
        print(f'w{w} {val} {t} {u}: ' + ', '.join(
            f'pca{p}{"W" if wh else ""}={a:.3f}' for a, p, wh in line[:3]), flush=True)
    print('\nre-check best 3 on other glyph subsets')
    for seed in (1, 2):
        for acc, w, val, t, u in results[:3]:
            X, y, rep = load(w, seed)
            a = evaluate(X, y, rep, round(250 / w), val, t, u)
            print(f'seed{seed} w{w} {val} {t} {u}: {a:.3f}', flush=True)


if __name__ == '__main__':
    main()
