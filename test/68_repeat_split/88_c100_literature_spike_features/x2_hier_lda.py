"""X2: hierarchical (shrinkage) class-mean readout in the production hidden space.

Mechanism
---------
For the held block's R4 probe we have two noisy descriptions of each class mean:
  * `session` mean: the held session's R1-R3 (3 trials, geometry-matched, high noise)
  * `pooled`  mean: every other labelled repeat of the same class (12-15 trials,
                  lower noise, but cross-session geometry mismatch)
A hierarchical / empirical-Bayes centre  m_c(a) = a*session + (1-a)*pooled  is the
standard shrinkage estimator for few-shot prototypes.  The metric is the pooled
within-class covariance (regularised discriminant analysis, Friedman 1989) with
Ledoit-Wolf style shrinkage lambda, i.e. a learned Mahalanobis metric instead of
the identity metric used by ridge-on-one-hot heads.

Outputs score matrices for every (mouse, session) block.  Dev = m1 s2-s4 R4
(+ m2 s1-s4 R4 as transfer sanity); target = m1 s1 R4, scored once.
"""
import json

import numpy as np

import c100_core as C

K = 100
SESS = (0, 1, 2, 3)
DEV = (1, 2, 3)
TGT = 0
LAMS = (0.5, 0.7, 0.85, 0.95)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def bank_block(F, b, h, lam):
    """Return whitened session means, pooled means and probe for bank b / block h."""
    ci, si = divmod(b, 3)
    feats = {s: {r: F[ci, si, s, r].astype(np.float64) for r in range(4)} for s in SESS}
    xs, ys = [], []
    for s in SESS:
        for r in range(4):
            if s == h and r == 3:
                continue
            xs.append(feats[s][r])
            ys.append(np.arange(K))
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    pooled = np.stack([Xn[y == c].mean(0) for c in range(K)])
    sess_stack = np.stack([feats[h][r] for r in range(3)])  # (3,K,D)
    sess_m = ((sess_stack - mu) / sd).mean(0)
    probe = (feats[h][3] - mu) / sd
    resid = Xn - pooled[y]
    W = resid.T @ resid / max(len(Xn) - K, 1)
    tr = np.trace(W) / W.shape[0]
    Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
    evals, evecs = np.linalg.eigh(Ws)
    evals = np.clip(evals, 1e-8, None)
    Wh = (evecs / np.sqrt(evals)) @ evecs.T
    return sess_m @ Wh, pooled @ Wh, probe @ Wh


def bank_scores(cache_bank, alpha):
    sess_m, pooled, probe = cache_bank
    centre = alpha * sess_m + (1 - alpha) * pooled
    return -((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)


def combine(caches, alpha, weights=None):
    mats = [z0(bank_scores(c, alpha)) for c in caches]
    if weights is None:
        return np.mean(mats, 0)
    w = np.asarray(weights)[:, None, None]
    return (np.stack(mats) * w).sum(0) / w.sum()


def main():
    report = {}
    for mouse in ("m1", "m2"):
        F, _ = C.hidden(mouse)
        caches = {}
        for lam in LAMS:
            for h in SESS:
                caches[(lam, h)] = [bank_block(F, b, h, lam) for b in range(18)]
        for lam in LAMS:
            for alpha in ALPHAS:
                row = {}
                for h in SESS:
                    s = combine(caches[(lam, h)], alpha)
                    row[h] = C.acc_exact(s)
                report[f"{mouse}_lam{lam}_a{alpha}"] = row
                print(mouse, lam, alpha, row, flush=True)
    (C.ROOT / "siclink_research_tmp/x2_hier_lda.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
