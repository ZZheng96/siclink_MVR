"""Probe: scale-free post-processing / calibration schemes on the canonical c100 score.

Nothing here adds new information; it only re-normalises the 100x100 score matrix
before the Hungarian assignment, plus a PT-MAP-style balanced transductive
refinement.  Reported on the 3 clean m1 dev blocks and (diagnostically) the
target, with the frozen canonical score as baseline.
"""
import json

import numpy as np
from scipy.stats import rankdata

import c100_core as C

K = 100


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def csls(a, k):
    k = min(k, a.shape[0] - 1)
    row = np.partition(a, -k, axis=1)[:, -k:].mean(1, keepdims=True)
    col = np.partition(a, -k, axis=0)[-k:, :].mean(0, keepdims=True)
    return 2.0 * a - row - col


def mp(a):
    """Mutual-proximity rank normalisation (Schnitzer et al. 2012)."""
    rc = rankdata(-a, axis=0) / (a.shape[0] + 1.0)   # rank of row i in column j
    rr = rankdata(-a, axis=1) / (a.shape[1] + 1.0)   # rank of col j in row i
    return -(rc + rr)


def borda(a):
    rc = rankdata(a, axis=0) / a.shape[0]
    rr = rankdata(a, axis=1) / a.shape[1]
    return rc + rr


def sinkhorn_balance(p, iters=30, col_target=None):
    m = np.asarray(p, dtype=np.float64)
    m = m / m.sum(0, keepdims=True)
    target = (col_target if col_target is not None
              else np.full(m.shape[1], m.shape[0] / m.shape[1]))
    for _ in range(iters):
        m = m / m.sum(1, keepdims=True)
        m = m / m.sum(0, keepdims=True) * target
    return m


def softmax(a, t):
    b = (a - a.max(1, keepdims=True)) / t
    e = np.exp(b)
    return e / e.sum(1, keepdims=True)


def ptmap(s, alpha, temp, iters=6):
    p = sinkhorn_balance(softmax(s, temp))
    for _ in range(iters):
        s2 = s + alpha * np.log(p + 1e-12)
        p = sinkhorn_balance(softmax(s2, temp))
    return s + alpha * np.log(p + 1e-12)


SCHEMES = {
    "raw": lambda s: s,
    "csls5": lambda s: csls(s, 5),
    "csls10": lambda s: csls(s, 10),
    "csls20": lambda s: csls(s, 20),
    "csls50": lambda s: csls(s, 50),
    "mp": mp,
    "borda": borda,
    "sinkhorn_prior": lambda s: s + np.log(sinkhorn_balance(softmax(s, 0.05)) + 1e-12),
    "pow0.5": lambda s: np.sign(s) * np.abs(s) ** 0.5,
    "pow2": lambda s: np.sign(s) * np.abs(s) ** 2,
    "ptmap_a0.5_t2": lambda s: ptmap(s, 0.5, 2.0),
    "ptmap_a1_t2": lambda s: ptmap(s, 1.0, 2.0),
    "ptmap_a1_t5": lambda s: ptmap(s, 1.0, 5.0),
    "ptmap_a2_t5": lambda s: ptmap(s, 2.0, 5.0),
    "mp_then_csls20": lambda s: csls(mp(s), 20),
}


def main():
    base = {s: C.canonical_block_score(s, 3) for s in (0, 1, 2, 3)}
    out = {}
    for name, fn in SCHEMES.items():
        sc = {s: fn(base[s]) for s in base}
        r = C.evaluate(sc, draws=20, tag=name)
        out[name] = {
            "dev": [d["robust"] for d in r["dev"]],
            "dev_mean": r["dev_mean"],
            "dev_min": r["dev_min"],
            "target": r["target"]["robust"],
        }
        print(name, out[name], flush=True)
    (C.ROOT / "siclink_research_tmp/postproc_probe.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
