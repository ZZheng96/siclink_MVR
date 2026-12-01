"""X10: how high could the 100-way accuracy go with *perfect* class templates?

The observed c100 accuracy (~23-28) is limited by two things: single-trial noise
and class-template estimation error (only 15 labelled repeats per class).  This
script isolates the first: it estimates the class-mean structure, disattenuates
it for template estimation noise, and then simulates the Bayes-optimal 100-way
one-to-one decoder with *known* templates and the empirical single-trial noise.

The result is an estimate (not a hard bound) of the perfect-template ceiling in
each feature space.  If the ceiling is below 40, no template estimator can reach
the stage line in that space.
"""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

import c100_core as C

K = 100
SESS = (0, 1, 2, 3)


def hung_acc(score):
    r, c = linear_sum_assignment(-score)
    p = np.empty(len(r), np.int64)
    p[r] = c
    return int((p == np.arange(len(p))).sum())


def ceiling(F, n_draws=200, seed=0):
    """F: (18,4,4,100,512) hidden features -> dict with per-bank and bank-mean ceilings."""
    banks = F.reshape(18, 16, K, -1)  # 16 = 4 sessions x 4 repeats
    P = banks.mean(1)                              # (18,K,D) pooled class means
    resid = banks - P[:, None]                     # (18,16,K,D)
    sigma2 = (resid ** 2).mean((1, 2))             # (18,D) single-trial noise per dim
    varP = P.var(1)                                # (18,D) variance across classes
    sig2 = np.clip(varP - sigma2 / 16.0, 1e-12, None)
    att = np.sqrt(sig2 / np.clip(varP, 1e-12, None))   # disattenuation factor
    truth_all = (P - P.mean(1, keepdims=True)) * att[:, None, :]
    rng = np.random.default_rng(seed)
    out = {}
    # per-bank ceiling (average over banks)
    accs = []
    for b in range(0, 18, 6):  # 3 banks is enough for the per-bank estimate
        tr, s2 = truth_all[b], sigma2[b]
        sd = np.sqrt(s2)
        hit = 0
        for _ in range(n_draws):
            x = tr + sd * rng.standard_normal(tr.shape)
            sc = -(((x[:, None, :] - tr[None, :, :]) / sd[None, None, :]) ** 2).sum(-1)
            hit += hung_acc(sc)
        accs.append(hit / n_draws)
    out["per_bank_mean_ceiling"] = float(np.mean(accs))
    out["per_bank_ceilings"] = [float(a) for a in accs]
    # fused feature = average over banks (noise across banks is only partly independent)
    Pf = P.mean(0)
    residf = banks.mean(0) - Pf[None]
    s2f = np.clip(Pf.var(0) - (residf ** 2).mean((0, 1)) / 16.0, 1e-12, None)
    attf = np.sqrt(s2f / np.clip(Pf.var(0), 1e-12, None))
    tr = (Pf - Pf.mean(0)) * attf[None, :]
    sd = np.sqrt((residf ** 2).mean((0, 1)))
    hit = 0
    for _ in range(n_draws):
        x = tr + sd * rng.standard_normal(tr.shape)
        sc = -(((x[:, None, :] - tr[None, :, :]) / sd[None, None, :]) ** 2).sum(-1)
        hit += hung_acc(sc)
    out["bank_mean_ceiling"] = hit / n_draws
    out["single_trial_reliability_icc"] = float((sig2 / sigma2).mean())
    out["n_dims"] = int(banks.shape[-1])
    return out


def main():
    res = {}
    for mouse in ("m1", "m2"):
        F, _ = C.hidden(mouse)
        res[mouse] = ceiling(F)
        print(mouse, res[mouse]["per_bank_mean_ceiling"],
              res[mouse]["bank_mean_ceiling"],
              "icc=%.4f" % res[mouse]["single_trial_reliability_icc"], flush=True)
    res["interpretation"] = (
        "Bayes accuracy of a 100-way one-to-one decoder with perfect class templates "
        "and empirical single-trial noise, in the production hidden space. "
        "Compare with the deployable 23-25."
    )
    (C.ROOT / "siclink_research_tmp/x10_perfect_template_ceiling.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1)[:1500])


if __name__ == "__main__":
    main()
