"""Can the four repeats overlap in a linear subspace?  Leave-one-repeat centroid test.

For each repeat r, build one centroid per glyph from the other three repeats, then assign
the held-out repeat's 100 trials to the nearest centroid (chance 1%).  Sweeps PCA
projection and PCA whitening dimensions (PCA fitted on the 400 trials; transductive but
only used as a diagnostic).
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, NG, SEED = 'mice1', 1, 100, 0


def load():
    xs, ys = [], []
    for r in (1, 2, 3, 4):
        xs.append(np.log1p(np.maximum(F.counts(M, S, r, 50), 0)))
        ys.append(F.labels(M, S, r))
    X, y = np.concatenate(xs), np.concatenate(ys)
    keep = np.random.default_rng(SEED).choice(B.K, NG, replace=False)
    sel = np.isin(y, keep)
    X, y = X[sel], y[sel]
    order = np.argsort(y, kind='stable')
    X, y = X[order], y[order]
    return X, y, np.arange(len(y)) % 4


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def centroid_acc(Z, y, rep):
    accs = []
    classes = np.unique(y)
    for r in range(4):
        tr, te = rep != r, rep == r
        cents = np.stack([Z[tr & (y == c)].mean(0) for c in classes])
        cents = norm(cents)
        pred = np.argmax(norm(Z[te]) @ cents.T, 1)
        truth = np.searchsorted(classes, y[te])
        accs.append(float(np.mean(pred == truth)))
    return float(np.mean(accs)), accs


def main():
    X, y, rep = load()
    n = len(y)
    Xc = X - X.mean(0)
    U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    print('mode | dim | centroid acc (chance 0.01) | R@1 | 4/4')
    for mode in ('project', 'whiten'):
        for d in (5, 10, 20, 50, 100, 200, 400):
            Z = Xc @ Vt[:d].T
            if mode == 'whiten':
                Z = Z / np.sqrt(np.maximum(sv[:d], 1e-8))
            Z = norm(Z - Z.mean(1, keepdims=True))
            acc, per = centroid_acc(Z, y, rep)
            sc = Z @ Z.T
            np.fill_diagonal(sc, -2)
            nn = sc.argmax(1)
            r1 = float(np.mean(y[nn] == y))
            full = sum(np.all(np.isin(nn[np.where(y == c)[0]], np.where(y == c)[0]))
                       for c in np.unique(y))
            print(f'{mode:7s} | {d:3d} | {acc:.3f} {np.round(per, 3).tolist()} | {r1:.3f} | {full}',
                  flush=True)


if __name__ == '__main__':
    main()
