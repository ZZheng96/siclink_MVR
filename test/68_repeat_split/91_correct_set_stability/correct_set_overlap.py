"""Which 100-class trials are the ones that come out correct, and are they the same set?

Computes the per-trial correct sets on the held block (m1s1 R4, c0-c99) for
several readouts and reports pairwise overlap, so we know whether "the 24-25
correct characters" are a stable subset or a model-specific accident.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "test/68_repeat_split/panel_v2"))

import c100_core as C  # noqa: E402
import panel_suite as P  # noqa: E402

K = 100


def correct_set(score):
    r, c = linear_sum_assignment(-np.asarray(score, dtype=np.float64))
    pred = np.empty(K, np.int64)
    pred[r] = c
    return set(np.where(pred == np.arange(K))[0].tolist())


def jac(a, b):
    return len(a & b) / max(len(a | b), 1)


def main():
    a = np.load(ROOT / "siclink_research_tmp/panel_base_a_r4.npz")["a"]
    sets = {}
    sets["base_csls_column"] = correct_set(P.panel_score(a[0], list(range(100))))
    _, L = C.hidden("m1")
    banks = L.reshape(18, 4, 4, K, K)
    for b in range(18):
        sets[f"bank{b:02d}"] = correct_set(banks[b, 0, 3])
    pred = np.load(ROOT / "test/68_repeat_split/86_transfer_head_soup/predictions.npz")["pred"]
    sets["canonical86"] = set(np.where(pred[3] == np.arange(K))[0].tolist())
    sets["base86"] = set(np.where(pred[3] * 0 == 0, 0).nonzero()[0].tolist()) if False else set()
    preds2 = np.load(ROOT / "test/68_repeat_split/86_transfer_head_soup/predictions.npz")["baseline_pred"]
    sets["base86"] = set(np.where(preds2[3] == np.arange(K))[0].tolist())

    names = list(sets)
    union = set().union(*[sets[n] for n in names])
    inter = set.intersection(*[sets[n] for n in names])
    pairs = []
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            pairs.append((n1, n2, len(sets[n1] & sets[n2]), round(jac(sets[n1], sets[n2]), 3)))
    pairs.sort(key=lambda t: -t[2])
    out = {
        "sizes": {n: len(sets[n]) for n in names},
        "union_all": len(union),
        "intersection_all": len(inter),
        "top_pairs": pairs[:12],
        "canonical_vs_base_overlap": len(sets["canonical86"] & sets["base_csls_column"]),
        "canonical_vs_bank_mean": float(np.mean([len(sets["canonical86"] & sets[f"bank{b:02d}"])
                                                 for b in range(18)])),
        "note": "block 0 = mice1/session1/repeat4, c0-c99, Hungarian assignment per readout",
    }
    print(json.dumps(out, indent=1), flush=True)
    (ROOT / "siclink_research_tmp/correct_set_overlap.json").write_text(
        json.dumps({**out, "sets": {k: sorted(v) for k, v in sets.items()}}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
