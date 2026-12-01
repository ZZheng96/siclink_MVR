"""X7: 7-block gate for the multi-family soup (canonical/base + LDA + latency).

Weights are shared across both mice and selected on the 7 clean dev blocks only
(m1 s2-s4, m2 s1-s4); the target block is not touched here.  This is the last
gate check for the literature batch.
"""
import itertools
import json

import numpy as np

import c100_core as C
import x3_lda_soup as X3
import x5_latency_fusion as X5

K = 100
SESS = (0, 1, 2, 3)
DEV1 = (1, 2, 3)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def main():
    lda1 = X3.lda_soup("m1")
    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        base2 = {h: C.zscore(z["csls"][h, 3]) + C.zscore(z["column"][h, 3]) for h in SESS}
    fine, first = X5.extract("m2", 25)
    latfeat2 = {s: {r: X5.latency_features(first[s, r], fine[s, r], 25) for r in range(4)}
                for s in SESS}
    lat2 = {h: X5.block_readout(latfeat2, h) for h in SESS}
    lda2 = X3.lda_soup("m2")
    fine1, first1 = X5.extract("m1", 25)
    latfeat1 = {s: {r: X5.latency_features(first1[s, r], fine1[s, r], 25) for r in range(4)}
                for s in SESS}
    lat1 = {h: X5.block_readout(latfeat1, h) for h in SESS}

    rows = []
    for b1, b2 in itertools.product(np.arange(0, 1.01, 0.25), repeat=2):
        m1 = [C.acc_exact(z0(canon[h]) + b1 * z0(lda1[h]) + b2 * z0(lat1[h]))
              for h in DEV1]
        m2 = [C.acc_exact(z0(base2[h]) + b1 * z0(lda2[h]) + b2 * z0(lat2[h]))
              for h in SESS]
        rows.append({
            "b_lda": float(b1), "b_lat": float(b2),
            "m1": m1, "m2": m2,
            "m1_mean": float(np.mean(m1)), "m2_mean": float(np.mean(m2)),
            "mean7": float(np.mean(m1 + m2)), "min7": int(min(m1 + m2)),
            "n_pos_blocks_vs_ref": int(sum(d > 0 for d in np.diff([0]))) if False else None,
        })
        del rows[-1]["n_pos_blocks_vs_ref"]
        print(rows[-1], flush=True)
    best = max(rows, key=lambda r: (r["min7"], r["mean7"], -abs(r["b_lda"]) - abs(r["b_lat"])))
    print("selected", best)
    (C.ROOT / "siclink_research_tmp/x7_soup_gate.json").write_text(
        json.dumps({"rows": rows, "selected": best}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
