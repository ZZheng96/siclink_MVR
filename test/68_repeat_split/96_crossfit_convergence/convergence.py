"""Experiment 96: does the 4-repeat invariance measurement converge when *all*
repeats are used for training?

Context.  Exp 94 measured 4/4 by training one head per held-out repeat
(train on the other 15 labelled blocks).  Its per-repeat identity was
100/96/97/17, i.e. the head rots when R4 is the held block, so 16 and 23 are
not comparable numbers and neither is a clean bound.

This script measures the *distance to exact output equality* as a function of
training-seed count, for the production recipe trained on everything except the
evaluated block.  If the 12-seed estimate equals the 3-seed estimate, seed
ensembling has converged and 16 is the real number rather than an artefact.

No optimisation against the target block: seeds are a fixed grid, nothing is
selected on m1s1 R4.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "test/68_repeat_split/panel_v2"))

K = 100
SESS = (0, 1, 2, 3)
LAMS = (0.7, 0.85, 0.95)
ALPHAS = (0.0, 0.25)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def held_scores(bank, held_session, held_repeat, n_banks):
    """n-bank shrinkage-LDA soup."""
    banks = []
    feats_all = bank  # (n_banks, n_sess, n_rep, K, D)
    for b in range(n_banks):
        feats = {(s, r): feats_all[b, s, r].astype(np.float64) for s in SESS for r in range(4)}
        train = [feats[s, r] for s in SESS for r in range(4)
                 if not (s == held_session and r == held_repeat)]
        X = np.concatenate(train)
        y = np.tile(np.arange(K), len(train))  # each block has one row per class
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xn = (X - mu) / sd
        pooled = np.stack([Xn[y == c].mean(0) for c in range(K)])
        others = [feats[held_session, r] for r in range(4) if r != held_repeat]
        sess_m = ((np.stack(others) - mu) / sd).mean(0)
        probe = (feats[held_session, held_repeat] - mu) / sd
        resid = Xn - pooled[y]
        W = resid.T @ resid / max(len(Xn) - K, 1)
        tr = np.trace(W) / W.shape[0]
        per_lam = []
        for lam in LAMS:
            Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
            ev, evec = np.linalg.eigh(Ws)
            ev = np.clip(ev, 1e-8, None)
            Wh = (evec / np.sqrt(ev)) @ evec.T
            sm, pl, pr = sess_m @ Wh, pooled @ Wh, probe @ Wh
            for alpha in ALPHAS:
                centre = alpha * sm + (1 - alpha) * pl
                per_lam.append(z0(-((pr[:, None, :] - centre[None, :, :]) ** 2).sum(-1)))
        banks.append(np.mean(per_lam, 0))
    return z0(np.mean(banks, 0))


def exact_hungarian(score):
    """Linear-sum assignment via the same LAP routine the suite uses."""
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    pred = np.empty(len(score), dtype=np.int64)
    pred[rows] = cols
    return pred


def tally(preds):
    preds = np.stack(preds)
    agree = np.all(preds == preds[0:1], axis=0)
    vals, counts = np.unique(preds[0], return_counts=True)
    unique = np.isin(preds[0], vals[counts == 1])
    return {
        "same_code_all_four": int(agree.sum()),
        "same_and_mutually_unique": int((agree & unique).sum()),
        "per_repeat_identity": [int((p == np.arange(K)).sum()) for p in preds],
    }


def main():
    z = np.load(ROOT / "siclink_research_tmp/panel_c0c99_mice1.npz")
    F = z["F"]  # (6 config, 3 seed, 4 session, 4 repeat, 100, 512)
    out = {}
    for label, seeds in (("seeds_3", (0, 1, 2)), ("seeds_0_1", (0, 1)), ("seeds_1", (0,))):
        preds = []
        bank = F[:, list(seeds)].reshape(-1, 4, 4, K, 512)
        for r in range(4):
            score = held_scores(bank, 0, r, bank.shape[0])
            preds.append(exact_hungarian(score))
        out[label] = tally(preds)
        print(label, json.dumps(out[label]), flush=True)
    (ROOT / "siclink_research_tmp/convergence_96.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
