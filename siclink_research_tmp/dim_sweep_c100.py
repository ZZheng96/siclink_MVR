"""Dimension sweep on c(100) x m1 x s1 x 4 repeats.

Goal: find a feature dimension where the four repeats of a glyph overlap and different
glyphs separate.  Two families:
  * PCA of the 670-d 50 ms log-count vectors (dimension reduction);
  * RBF random Fourier features of the same vectors (dimension expansion).
Metrics: within-glyph mean cosine, between-glyph mean cosine, margin, nearest-neighbour
same-glyph rate (R@1), strict 4/4 glyph count.  Only 400 trials, so high dimensions are
expected to overfit; the sweep shows where that starts.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S = 'mice1', 1
NG = 100
SEED = 0


def load():
    xs, ys = [], []
    reps = []
    for r in (1, 2, 3, 4):
        raw = F.counts(M, S, r, 50)
        y = F.labels(M, S, r)
        xs.append(np.log1p(np.maximum(raw, 0)))
        ys.append(y)
        reps.append(np.full(len(y), r))
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    keep = np.random.default_rng(SEED).choice(B.K, NG, replace=False)
    sel = np.isin(y, keep)
    X, y = X[sel], y[sel]
    order = np.argsort(y, kind='stable')
    return X[order], y[order]


def prep(Z):
    Z = Z - Z.mean(1, keepdims=True)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)


def metrics(Zn, y):
    n = len(Zn)
    g = np.unique(y)
    within, between = [], []
    for c in g:
        sel = np.where(y == c)[0]
        sub = Zn[sel] @ Zn[sel].T
        within.append(sub[np.triu_indices(4, 1)].mean())
    rng = np.random.default_rng(1)
    pa, pb = rng.integers(0, n, 60000), rng.integers(0, n, 60000)
    ok = y[pa] != y[pb]
    between = float(np.mean(np.einsum('ij,ij->i', Zn[pa[ok]], Zn[pb[ok]])))
    within = float(np.mean(within))
    sc = Zn @ Zn.T
    np.fill_diagonal(sc, -2)
    nn = sc.argmax(1)
    r1 = float(np.mean(y[nn] == y))
    full = 0
    for c in g:
        sel = np.where(y == c)[0]
        if np.all(np.isin(nn[sel], sel)):
            full += 1
    return within, between, within - between, r1, full


def main():
    X, y = load()
    print(f'trials {X.shape}, glyphs {len(np.unique(y))}', flush=True)
    Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    print('\nPCA sweep (row-centred 670-d log counts)')
    print('d | within between margin | R@1 4/4')
    Xc = X - X.mean(1, keepdims=True)
    U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    for d in (2, 5, 10, 20, 50, 100, 200, 400, 670):
        Z = prep(Xc @ Vt[:d].T)
        w, b, m, r1, full = metrics(Z, y)
        print(f'{d:3d} | {w:+.3f} {b:+.3f} {m:+.3f} | {r1:.3f} {full:3d}', flush=True)
    print('\nRBF random-feature sweep (standardised 670-d log counts)')
    print('D | within between margin | R@1 4/4')
    rng = np.random.default_rng(SEED)
    d2 = np.einsum('ij,ij->i', Xs, Xs)[:, None] + np.einsum('ij,ij->i', Xs, Xs)[None, :] - 2 * Xs @ Xs.T
    sigma = float(np.sqrt(np.median(d2[d2 > 0])))
    print(f'sigma {sigma:.2f}')
    for D in (100, 300, 670, 1000, 2000, 5000, 10000):
        W = rng.normal(0, 1 / sigma, (D, Xs.shape[1]))
        b = rng.uniform(0, 2 * np.pi, D)
        Z = np.cos(Xs @ W.T + b) / np.sqrt(D)
        w, bb, m, r1, full = metrics(prep(Z), y)
        print(f'{D:5d} | {w:+.3f} {bb:+.3f} {m:+.3f} | {r1:.3f} {full:3d}', flush=True)


if __name__ == '__main__':
    main()
