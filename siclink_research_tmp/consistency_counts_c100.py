"""Glyph-level consistency counts on the 100-glyph m1s1 probe.

Feature: 250 ms total spike counts (134-d), two variants:
  raw   : row-centre + L2;
  white : trial-z, PCA whitened to 134 (fitted on the 400 trials, descriptive only),
          row-centre + L2.
Two consistency definitions:
  NN  : each trial's nearest neighbour among the 400 is a repeat of the same glyph;
  CENT: leave-one-repeat class centroid (train on 3 repeats, test the 4th).
Reports how many of the 100 glyphs reach 4/4, 3/4, 2/4 ... consistent repeats.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, NG = 'mice1', 1, 100


def load(seed):
    xs, ys = [], []
    for r in (1, 2, 3, 4):
        xs.append(F.counts(M, S, r, 250))
        ys.append(F.labels(M, S, r))
    X, y = np.concatenate(xs), np.concatenate(ys)
    keep = np.random.default_rng(seed).choice(B.K, NG, replace=False)
    sel = np.isin(y, keep)
    X, y = X[sel], y[sel]
    o = np.argsort(y, kind='stable')
    return X[o].astype(np.float64), y[o], np.arange(len(y)) % 4


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def prep(X, mode):
    if mode == 'raw':
        Z = X
    else:
        Z = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-6)
        _, sv, Vt = np.linalg.svd(Z, full_matrices=False)
        Z = Z @ (Vt.T / np.sqrt(np.maximum(sv, 1e-8)))
    return norm(Z - Z.mean(1, keepdims=True))


def glyph_dist(ok, y):
    out = np.zeros(5, dtype=int)
    for c in np.unique(y):
        out[int(ok[y == c].sum())] += 1
    return out


def main():
    for mode in ('raw', 'white'):
        nn_d = np.zeros(5, dtype=int)
        ce_d = np.zeros(5, dtype=int)
        r1s, accs = [], []
        for seed in (0, 1, 2):
            X, y, rep = load(seed)
            Zn = prep(X, mode)
            sc = Zn @ Zn.T
            np.fill_diagonal(sc, -2)
            nn = sc.argmax(1)
            ok = y[nn] == y
            r1s.append(float(ok.mean()))
            nn_d += glyph_dist(ok, y)
            classes = np.unique(y)
            okc = np.zeros(len(y), dtype=bool)
            for r in range(4):
                tr, te = rep != r, rep == r
                cents = norm(np.stack([Zn[tr & (y == c)].mean(0) for c in classes]))
                pred = np.argmax(Zn[te] @ cents.T, 1)
                okc[te] = pred == np.searchsorted(classes, y[te])
            accs.append(float(okc.mean()))
            ce_d += glyph_dist(okc, y)
        print(f'--- {mode} ---')
        print(f'NN R@1 mean {np.mean(r1s):.3f}  centroid acc mean {np.mean(accs):.3f} '
              f'(3 subsets x 100 glyphs)')
        print('NN   glyph counts 4/4..0/4:', nn_d.tolist(), 'of', 3 * NG)
        print('CENT glyph counts 4/4..0/4:', ce_d.tolist(), 'of', 3 * NG)


if __name__ == '__main__':
    main()
