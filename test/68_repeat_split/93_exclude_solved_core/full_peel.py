"""Elimination peeling at the FULL 2748-class scale.

The 100-class version (experiment 91) was noise.  At 2748 candidates the pool is
large, so peeling confidently-decoded trials and re-normalising the reduced
gallery could plausibly change the column/hubness statistics in a way that helps.
This tests it on the clean blocks (dev) and reports the held block (c0-c99 rows)
separately at the end.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "test/68_repeat_split/panel_v2"))

import c100_core as C  # noqa: E402
import panel_suite as P  # noqa: E402

K = 2748
BASE_A = ROOT / "siclink_research_tmp/panel_base_a_r4.npz"


def peel(mat, frac, max_rounds=30):
    rows = np.arange(K)
    cols = np.arange(K)
    pred = -np.ones(K, np.int64)
    for _ in range(max_rounds):
        if len(rows) == 0:
            break
        sub = mat[np.ix_(rows, cols)]
        norm = P.class_z(sub) + P.class_z(P.column_blend(sub))
        r, c = linear_sum_assignment_wrap(norm)
        margins = np.empty(len(r))
        for i, (ri, ci) in enumerate(zip(r, c)):
            row = norm[ri]
            if len(row) > 1:
                top2 = np.partition(row, -2)[-2:]
                margins[i] = top2.max() - top2.min()
            else:
                margins[i] = 1e6
        k = max(1, int(round(frac * len(rows))))
        order = np.argsort(-margins)[:k]
        for i in order:
            pred[rows[r[i]]] = cols[c[i]]
        keep_r = np.ones(len(rows), bool)
        keep_c = np.ones(len(cols), bool)
        keep_r[r[order]] = False
        keep_c[c[order]] = False
        rows, cols = rows[keep_r], cols[keep_c]
    if len(rows):
        sub = mat[np.ix_(rows, cols)]
        r, c = linear_sum_assignment_wrap(P.class_z(sub))
        pred[rows[r]] = cols[c]
    return pred


def linear_sum_assignment_wrap(m):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(-np.asarray(m, dtype=np.float64))


def acc(pred):
    return int((pred == np.arange(len(pred))).sum())


def main():
    a = np.load(BASE_A)["a"]
    res = {}
    for b in (1, 2, 3):
        mat = a[b].astype(np.float64)
        plain = acc(C.hungarian(P.panel_score(a[b], list(range(K)))))
        row = {"plain": plain}
        for frac in (0.05, 0.1, 0.2):
            row[f"peel{frac}"] = acc(peel(mat, frac))
            print(b, frac, row[f"peel{frac}"], flush=True)
        res[b] = row
        print("block", b, row, flush=True)
    (ROOT / "siclink_research_tmp/full_peel.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
