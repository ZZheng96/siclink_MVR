"""Second-round feature search around 250 ms total counts (134-d per trial).

Sweeps value transform, trial normalisation, unit normalisation, PCA whitening and
cosine/Euclidean centroid, averaged over five random 100-glyph subsets.  Also tests
supervised unit selection (top-k by between/within variance on training repeats) and a
temporal-shape feature (5 x 50 ms profile divided by the trial total).
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, UNITS = 'mice1', 1, B.UNITS['mice1']
SEEDS = (0, 1, 2, 3, 4)


def load(width, seed):
    xs, ys = [], []
    for r in (1, 2, 3, 4):
        xs.append(F.counts(M, S, r, width))
        ys.append(F.labels(M, S, r))
    X, y = np.concatenate(xs), np.concatenate(ys)
    keep = np.random.default_rng(seed).choice(B.K, 100, replace=False)
    sel = np.isin(y, keep)
    X, y = X[sel], y[sel]
    o = np.argsort(y, kind='stable')
    return X[o].astype(np.float64), y[o], np.arange(len(y)) % 4


def point(X, val):
    return np.log1p(np.maximum(X, 0)) if val == 'log' else (
        np.sqrt(np.maximum(X, 0)) if val == 'sqrt' else X)


def trial_norm(X, how):
    if how == 'l1':
        return X / np.maximum(X.sum(1, keepdims=True), 1e-9)
    if how == 'l2':
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    if how == 'z':
        return (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-6)
    return X


def unit_norm(Xtr, Xte, how):
    if how == 'none':
        return Xtr, Xte
    mu = np.maximum(Xtr.mean(0), 1e-6)
    if how == 'mean':
        return Xtr / mu, Xte / mu
    sd = np.maximum(Xtr.std(0), 1e-6)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def eval_cfg(X, y, rep, val, trial, unit, pca, whiten, metric, select=0):
    classes = np.unique(y)
    accs = []
    for r in range(4):
        tr, te = rep != r, rep == r
        Xtr = trial_norm(point(X[tr], val), trial)
        Xte = trial_norm(point(X[te], val), trial)
        Xtr, Xte = unit_norm(Xtr, Xte, unit)
        if select:
            mu = Xtr.mean(0)
            z = Xtr - mu
            sb = np.zeros(Xtr.shape[1])
            sw = np.zeros(Xtr.shape[1])
            for c in classes:
                xc = z[y[tr] == c]
                sb += len(xc) * xc.mean(0) ** 2
                sw += ((xc - xc.mean(0)) ** 2).sum(0)
            score = sb / np.maximum(sw, 1e-9)
            idx = np.argsort(score)[::-1][:select]
            Xtr, Xte = Xtr[:, idx], Xte[:, idx]
        mu = Xtr.mean(0)
        Xtr, Xte = Xtr - mu, Xte - mu
        if pca:
            _, sv, Vt = np.linalg.svd(Xtr, full_matrices=False)
            d = min(pca, len(sv))
            Bp = Vt[:d].T
            if whiten:
                Bp = Bp / np.sqrt(np.maximum(sv[:d], 1e-8))
            Xtr, Xte = Xtr @ Bp, Xte @ Bp
        nz = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        cents = np.stack([Xtr[y[tr] == c].mean(0) for c in classes])
        if metric == 'cos':
            pred = np.argmax(nz(Xte) @ nz(cents).T, 1)
        else:
            pred = np.argmin(((Xte[:, None, :] - cents[None]) ** 2).sum(2), 1)
        accs.append(float(np.mean(pred == np.searchsorted(classes, y[te]))))
    return float(np.mean(accs))


def main():
    cache = {seed: load(250, seed) for seed in SEEDS}
    rows = []
    for val in ('raw', 'sqrt', 'log'):
        for trial in ('none', 'l1', 'l2', 'z'):
            for unit in ('none', 'mean', 'z'):
                for pca, wh in ((0, False), (20, True), (50, True), (100, True), (134, True)):
                    for metric in ('cos', 'euc'):
                        accs = [eval_cfg(X, y, rep, val, trial, unit, pca, wh, metric)
                                for X, y, rep in cache.values()]
                        rows.append((float(np.mean(accs)), float(np.std(accs)),
                                     val, trial, unit, pca, wh, metric))
    rows.sort(reverse=True)
    print('top 20 (mean over 5 glyph subsets)')
    print('acc +- sd | val | trial | unit | pca | whiten | metric')
    for a, sd, val, t, u, pca, wh, mt in rows[:20]:
        print(f'{a:.3f} +-{sd:.3f} | {val:4s} | {t:4s} | {u:4s} | {pca:3d} | {wh} | {mt}')
    print('\nunit selection (top-k by between/within variance), best family')
    for k in (20, 40, 70, 100, 134):
        accs = [eval_cfg(X, y, rep, 'raw', 'none', 'none', 0, False, 'cos', select=k)
                for X, y, rep in cache.values()]
        print(f'k={k:3d}: {np.mean(accs):.3f} +-{np.std(accs):.3f}')
    # temporal-shape feature: 5 x 50 ms profile / trial total, plus log total
    print('\ntemporal-shape feature (5 bins / total + log total)')
    accs = []
    for seed in SEEDS:
        X, y, rep = load(50, seed)
        bins = 5
        Xr = X.reshape(len(X), UNITS, bins)
        with np.errstate(invalid='ignore', divide='ignore'):
            shape = Xr / np.maximum(Xr.sum(2, keepdims=True), 1e-9)
        shape = shape.reshape(len(X), -1)
        tot = np.log1p(Xr.sum(2))
        Z = np.concatenate([shape, tot], axis=1)
        accs.append(eval_cfg(Z, y, rep, 'raw', 'none', 'none', 0, False, 'cos'))
    print(f'shape+total: {np.mean(accs):.3f} +-{np.std(accs):.3f}')


if __name__ == '__main__':
    main()
