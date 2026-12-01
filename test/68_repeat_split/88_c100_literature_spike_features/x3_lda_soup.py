"""X3: shrinkage-LDA readout soup, and whether it adds to the canonical score.

Readout family from X2: per bank, per (lambda, alpha) shrinkage-LDA scores on the
production hidden features.  Here we build a soup over banks x (lambda, alpha),
then fuse with the frozen experiment-86 canonical score using a weight selected
only on the clean m1 dev blocks (maximin), and score the target once.

m2 has no canonical soup; there the reference is base = z(csls)+z(column).
"""
import json

import numpy as np

import c100_core as C

K = 100
SESS = (0, 1, 2, 3)
DEV = (1, 2, 3)
TGT = 0
LAMS = (0.7, 0.85, 0.95)
ALPHAS = (0.0, 0.25)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def bank_blocks(F, b, h, lam):
    ci, si = divmod(b, 3)
    feats = {s: {r: F[ci, si, s, r].astype(np.float64) for r in range(4)} for s in SESS}
    extra = sys_extra if False else None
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
    sess_m = ((np.stack([feats[h][r] for r in range(3)]) - mu) / sd).mean(0)
    probe = (feats[h][3] - mu) / sd
    resid = Xn - pooled[y]
    W = resid.T @ resid / max(len(Xn) - K, 1)
    tr = np.trace(W) / W.shape[0]
    Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
    evals, evecs = np.linalg.eigh(Ws)
    evals = np.clip(evals, 1e-8, None)
    Wh = (evecs / np.sqrt(evals)) @ evecs.T
    return sess_m @ Wh, pooled @ Wh, probe @ Wh


def lda_soup(mouse):
    F, _ = C.hidden(mouse)
    out = {}
    for h in SESS:
        mats = []
        for lam in LAMS:
            caches = [bank_blocks(F, b, h, lam) for b in range(18)]
            for alpha in ALPHAS:
                per_bank = []
                for sess_m, pooled, probe in caches:
                    centre = alpha * sess_m + (1 - alpha) * pooled
                    per_bank.append(z0(-((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)))
                mats.append(np.mean(per_bank, 0))
        out[h] = z0(np.mean(mats, 0))
        print(mouse, "block", h, "done", flush=True)
    return out


def m2_base(session, repeat=3):
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        return C.zscore(z["csls"][session, repeat]) + C.zscore(z["column"][session, repeat])


def main():
    res = {}
    canon = {h: z0(C.canonical_block_score(h, 3)) for h in SESS}
    lda1 = lda_soup("m1")
    lda2 = lda_soup("m2")
    res["standalone"] = {
        "m1_dev": [C.acc_exact(lda1[h]) for h in DEV],
        "m1_target": C.acc_exact(lda1[TGT]),
        "m1_dev_mean": float(np.mean([C.acc_exact(lda1[h]) for h in DEV])),
        "m1_canonical_dev": [C.acc_exact(canon[h]) for h in DEV],
        "m1_canonical_target": C.acc_exact(canon[TGT]),
        "m2_dev": [C.acc_exact(lda2[h]) for h in SESS],
        "m2_base_dev": [C.acc_exact(m2_base(h)) for h in SESS],
    }
    # fusion with canonical on m1, weight from dev maximin
    grid = np.arange(0.0, 2.01, 0.125)
    table = []
    for b in grid:
        acc = [C.acc_exact(canon[h] + b * lda1[h]) for h in DEV]
        table.append({"beta": float(b), "dev": acc, "mean": float(np.mean(acc)), "min": int(min(acc))})
    best = max(table, key=lambda r: (r["min"], r["mean"], -abs(r["beta"])))
    res["fuse_m1"] = {
        "table": table,
        "selected": best,
        "_comment": "dev first, then mean, then smaller |beta|",
    }
    # fusion on m2 with base as reference, same beta grid
    tab2 = []
    for b in grid:
        acc = [C.acc_exact(m2_base(h) + b * lda2[h]) for h in SESS]
        tab2.append({"beta": float(b), "dev": acc, "mean": float(np.mean(acc)), "min": int(min(acc))})
    best2 = max(tab2, key=lambda r: (r["min"], r["mean"], -abs(r["beta"])))
    res["fuse_m2"] = {"table": tab2, "selected": best2}
    (C.ROOT / "siclink_research_tmp/x3_lda_soup.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "fuse_m1"}, indent=1)[:2000])
    print("fuse_m1 selected", best)
    print("fuse_m2 selected", best2)


if __name__ == "__main__":
    main()
