"""Elimination ("消去法") assignment.

Plain Hungarian solves the whole 100x100 matrix at once.  Here we peel off the
most confident matches, remove them from the candidate pool, and re-normalise the
remaining submatrix (class-z + column blend) before solving again.  The idea is
that hard/ambiguous candidates distort the normalisation of everything else.

Variants: lock top-k by row margin each round, optionally requiring mutual
consistency (the class's best row is that row).  Tested on the base readout for
all 8 blocks (c0-c99); dev = m1 s2-s4, target = m1 s1 R4.
"""
import itertools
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
BASE_A = ROOT / "siclink_research_tmp/panel_base_a_r4.npz"


def renorm(s):
    return P.class_z(s) + P.class_z(P.column_blend(s))


def plain(score):
    r, c = linear_sum_assignment(-score)
    pred = np.empty(len(r), np.int64)
    pred[r] = c
    return pred


def eliminate(score, k, mutual, rounds=40):
    rows = list(range(score.shape[0]))
    cols = list(range(score.shape[1]))
    pred = {}
    for _ in range(rounds):
        if not rows:
            break
        norm = renorm(score[np.ix_(rows, cols)])
        r, c = linear_sum_assignment(-norm)
        cand = []
        for ri, ci in zip(r, c):
            order = np.argsort(-norm[ri])
            margin = norm[ri, order[0]] - norm[ri, order[1]] if len(order) > 1 else 1e6
            if mutual and order[0] != ci:
                continue
            cand.append((margin, ri, ci))
        if not cand:
            break
        cand.sort(reverse=True)
        take = cand[:k] if k > 0 else cand
        for _, ri, ci in take:
            pred[rows[ri]] = cols[ci]
        taken_r = {rows[ri] for _, ri, _ in take}
        taken_c = {cols[ci] for _, _, ci in take}
        rows = [x for x in rows if x not in taken_r]
        cols = [x for x in cols if x not in taken_c]
    if rows:
        sub = score[np.ix_(rows, cols)]
        r, c = linear_sum_assignment(-sub)
        for ri, ci in zip(r, c):
            pred[rows[ri]] = cols[ci]
    return np.array([pred[i] for i in range(score.shape[0])])


def acc(pred):
    return int((pred == np.arange(len(pred))).sum())


def main():
    a = np.load(BASE_A)["a"]
    scores = {b: P.panel_score(a[b], list(range(100))) for b in range(8)}
    res = {"plain": {b: acc(plain(scores[b])) for b in range(8)}, "variants": {}}
    for k, mutual in itertools.product((1, 2, 5, 10), (False, True)):
        row = {b: acc(eliminate(scores[b], k, mutual)) for b in range(8)}
        res["variants"][f"k{k}_mutual{int(mutual)}"] = row
        print(k, mutual, row, flush=True)
    print("plain", res["plain"], flush=True)
    (ROOT / "siclink_research_tmp/elimination_probe.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
