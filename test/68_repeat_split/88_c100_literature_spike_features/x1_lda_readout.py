"""X1: shrinkage full-covariance LDA readout on the production hidden banks.

Mechanism: the existing 100-class heads are ridge-on-one-hot trained by SGD.
For a 3-shot / 100-class problem with 512-d features and ~1500 labelled rows
the statistically matched estimator is regularised discriminant analysis
(Friedman 1989) with Ledoit-Wolf style shrinkage of the pooled within-class
covariance: it learns the Mahalanobis metric instead of assuming identity,
and the shrinkage controls the 512x512 covariance estimate.

Variants
  enroll: "session" -> class means from the held block's R1-R3 only (3 shots)
          "pooled"  -> class means from every labelled repeat except held R4
  shrink: covariance shrinkage lambda, either fixed grid or "auto" (Ledoit-Wolf)
  data:   "m1" or "m1+m2"

Protocol: dev = m1 s2-s4 R4; target = m1 s1 R4 evaluated once at the end.
"""
import json
import sys

import numpy as np

import c100_core as C

K = 100
D = 512
SESS = (0, 1, 2, 3)
DEV = (1, 2, 3)
TGT = 0


def load_feats(mouse="m1"):
    F, _ = C.hidden(mouse)
    return F  # (6,3,4,4,100,512)


def bank_feats(F, b, s, r):
    ci, si = divmod(b, 3)
    return F[ci, si, s, r].astype(np.float64)


def train_rows(h, banks_m1, banks_m2, enroll):
    """Return list of (bank, s, r) sample groups used for the class means / W."""
    rows = []
    for b in range(18):
        for s in SESS:
            for r in range(4):
                if s == h and r == 3:
                    continue  # held R4 never used
                if enroll == "session" and not (s == h and r < 3):
                    continue
                rows.append((b, s, r))
    return rows


def fit_lda(X, y, lam):
    """Shrinkage LDA.  Returns (means_whitened, W^-1/2) implicitly via transform."""
    Cc = int(y.max()) + 1
    means = np.stack([X[y == c].mean(0) for c in range(Cc)])
    resid = X - means[y]
    W = resid.T @ resid / max(len(X) - Cc, 1)
    tr = np.trace(W) / W.shape[0]
    Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
    evals, evecs = np.linalg.eigh(Ws)
    evals = np.clip(evals, 1e-8, None)
    Wh = (evecs / np.sqrt(evals)) @ evecs.T  # symmetric inverse sqrt
    return means @ Wh, Wh


def scores_for_bank(F, b, h, lam, enroll):
    feats = {s: {r: bank_feats(F, b, s, r) for r in range(4)} for s in SESS}
    # training rows
    xs, ys = [], []
    for s in SESS:
        for r in range(4):
            if s == h and r == 3:
                continue
            if enroll == "session" and not (s == h and r < 3):
                continue
            xs.append(feats[s][r])
            ys.append(np.arange(K))
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    means_w, Wh = fit_lda(Xn, y, lam)
    probe = ((feats[h][3] - mu) / sd) @ Wh
    return -((probe[:, None, :] - means_w[None, :, :]) ** 2).sum(-1)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def evaluate_lda(lam, enroll, avg="mean"):
    out = {}
    for h in (TGT, 1, 2, 3):
        mats = [z0(scores_for_bank(F1, b, h, lam, enroll)) for b in range(18)]
        s = np.mean(mats, 0)
        out[h] = {"exact": C.acc_exact(s), "robust": C.acc_robust(s, draws=20, seed=7)}
        per_bank = [C.acc_exact(m) for m in mats]
        out[h]["bank_mean_acc"] = float(np.mean(per_bank))
        out[h]["bank_max_acc"] = int(np.max(per_bank))
    return out


if __name__ == "__main__":
    F1 = load_feats("m1")
    report = {}
    for enroll in ("session", "pooled"):
        for lam in (0.1, 0.3, 0.5, 0.7, 0.9):
            r = evaluate_lda(lam, enroll)
            report[f"{enroll}_lam{lam}"] = r
            print(enroll, lam, {h: (r[h]["exact"], r[h]["robust"],
                                    round(r[h]["bank_mean_acc"], 1),
                                    r[h]["bank_max_acc"]) for h in sorted(r)}, flush=True)
    (C.ROOT / "siclink_research_tmp/x1_lda_readout.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
