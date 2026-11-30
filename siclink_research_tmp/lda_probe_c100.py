"""Supervised upper bound: LDA on 100 glyphs x m1s1, leave-one-repeat-out.

PCA(100) is fitted on the three training repeats; LDA is then fitted on the same three
repeats with shrinkage and swept over the number of discriminant components.  The held
out repeat is assigned to the nearest class mean in LDA space.  Chance = 1%.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
from scipy.linalg import eigh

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
    return X[order], y[order], np.arange(len(y)) % 4


def fit_lda(Xtr, ytr, lam):
    classes = np.unique(ytr)
    d = Xtr.shape[1]
    mu = Xtr.mean(0)
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    means = []
    for c in classes:
        xc = Xtr[ytr == c]
        mc = xc.mean(0)
        means.append(mc)
        z = xc - mc
        Sw += z.T @ z
        Sb += len(xc) * np.outer(mc - mu, mc - mu)
    Sw /= max(len(Xtr) - len(classes), 1)
    Sb /= len(Xtr)
    Sw = (1 - lam) * Sw + lam * np.trace(Sw) / d * np.eye(d)
    vals, vecs = eigh(Sb, Sw)
    order = np.argsort(vals)[::-1]
    return vecs[:, order], np.stack(means)


def main():
    X, y, rep = load()
    classes = np.unique(y)
    n = len(y)
    for lam in (0.05, 0.2, 0.5):
        print(f'--- shrinkage {lam} ---')
        curve = {k: [] for k in (5, 10, 20, 50, 99)}
        for r in range(4):
            tr, te = rep != r, rep == r
            Xtr, ytr = X[tr], y[tr]
            mu = Xtr.mean(0)
            Xc = Xtr - mu
            U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
            D = min(100, len(ytr) - 1)
            Bp = Vt[:D].T
            Ztr = Xc @ Bp
            Zte = (X[te] - mu) @ Bp
            W, means = fit_lda(Ztr, ytr, lam)
            for k in curve:
                Wk = W[:, :k]
                cent = means @ Wk
                pred = np.argmax(
                    (Zte @ Wk) @ cent.T
                    - 0.5 * (cent ** 2).sum(1)[None, :], 1)
                truth = np.searchsorted(classes, y[te])
                curve[k].append(float(np.mean(pred == truth)))
        for k, v in curve.items():
            print(f'k={k:3d} acc {np.mean(v):.3f} per-fold {np.round(v, 3).tolist()}')


if __name__ == '__main__':
    main()
