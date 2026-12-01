"""X6: oracle-union ceiling over all readout families built in this batch.

For one trial, any method that must pick one class per trial can only be right
if some readout already ranks the true class first.  The union of per-readout
argmax hits is therefore a (loose) upper bound for oracle readout selection and
an informative ceiling for this protocol.  Diagnostic only.
"""
import json

import numpy as np

import c100_core as C
import x3_lda_soup as X3

K = 100
SESS = (0, 1, 2, 3)


def union_stats(mats):
    true = np.arange(K)
    hit1 = np.zeros(K, bool)
    hit3 = np.zeros(K, bool)
    for s in mats:
        order = np.argsort(-np.asarray(s, dtype=np.float64), axis=1)
        hit1 |= order[:, 0] == true
        hit3 |= (order[:, :3] == true[:, None]).any(1)
    return {"union_top1": int(hit1.sum()), "union_top3": int(hit3.sum())}


def main():
    _, F = C.hidden("m1")
    lda = X3.lda_soup("m1")
    out = {}
    for h in SESS:
        banks = [F[b // 3, b % 3, h, 3].astype(np.float64) for b in range(18)]
        canon = C.canonical_block_score(h, 3)
        row = {
            "banks18": union_stats(banks),
            "lda_soup": union_stats([lda[h]]),
            "canonical": union_stats([canon]),
            "all": union_stats(banks + [lda[h], canon]),
        }
        out[h] = row
        print(h, {k: (v["union_top1"], v["union_top3"]) for k, v in row.items()}, flush=True)
    (C.ROOT / "siclink_research_tmp/x6_union_ceiling.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
