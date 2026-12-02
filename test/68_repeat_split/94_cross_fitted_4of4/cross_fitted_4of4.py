"""Cross-fitted 4/4: does the SAME extractor really give the same code for the
four repeats of one character?

In the frozen c100 protocol the heads are trained on R1-R3, so their outputs on
R1-R3 are in-sample identity and 4/4 collapses to R4 accuracy.  To test the
user's reading of the paradigm ("input the four repeats, the outputs should be
equal") we cross-fit: for every repeat r of m1s1 we train on all the other
labelled repeats only (never on repeat r), predict repeat r, and then ask how
many characters get the SAME assigned code in all four repeats.

Reported alongside: the in-sample protocol number (23 for c0-c99 canonical).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "test/68_repeat_split/panel_v2"))

import c100_core as C  # noqa: E402

K = 100
SESS = (0, 1, 2, 3)
LAMS = (0.7, 0.85, 0.95)
ALPHAS = (0.0, 0.25)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def held_scores(F, held_session, held_repeat):
    """18-bank shrinkage-LDA soup for the held (session, repeat)."""
    banks = []
    for b in range(18):
        ci, si = divmod(b, 3)
        feats = {(s, r): F[ci, si, s, r].astype(np.float64) for s in SESS for r in range(4)}
        train = [feats[s, r] for s in SESS for r in range(4)
                 if not (s == held_session and r == held_repeat)]
        X = np.concatenate(train)
        y = np.tile(np.arange(K), len(train))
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


def tally(preds):
    preds = np.stack(preds)  # (4, K)
    agree = np.all(preds == preds[0:1], axis=0)
    vals, counts = np.unique(preds[0], return_counts=True)
    unique = np.isin(preds[0], vals[counts == 1])
    return {
        "same_code_all_four": int(agree.sum()),
        "same_and_mutually_unique": int((agree & unique).sum()),
        "ids": [int(i) for i in np.where(agree & unique)[0]],
        "per_repeat_identity": [int((p == np.arange(K)).sum()) for p in preds],
    }


def main():
    z = np.load(ROOT / "siclink_research_tmp/panel_c0c99_mice1.npz")
    F = z["F"]  # (6,3,4,4,100,512)
    preds = []
    for r in range(4):
        score = held_scores(F, 0, r)
        preds.append(C.hungarian(score))
        print("repeat", r, "done", flush=True)
    out = tally(preds)
    out["note"] = ("each repeat r is predicted by a head trained on the other 15 labelled "
                   "blocks of mice1 (never on repeat r of session1), 18-bank x "
                   "lam{0.7,0.85,0.95} x alpha{0,0.25} soup")
    out["in_sample_protocol_reference"] = 23
    print(json.dumps(out, indent=1), flush=True)
    (ROOT / "siclink_research_tmp/cross_fitted_4of4.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
