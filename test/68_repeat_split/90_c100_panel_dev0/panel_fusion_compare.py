"""Consistent base+LDA fusion on two panels: c0-c99 vs dev0.

base  = panel_suite panel_score (CSLS100 + column + class z) from the full-gallery
        Task3 ensemble scores (base_a) restricted to the panel;
head  = shrinkage-LDA soup on the freshly extracted production hidden banks;
fused = z(base) + beta * z(head), Hungarian per block.

Both panels go through identical code, so the numbers are directly comparable.
"""
import json
import sys

import numpy as np

import c100_core as C
import x2_hier_lda as X2
import panel_compare as PC

sys.path.insert(0, str(C.ROOT / "test/68_repeat_split/panel_v2"))
import panel_suite as P  # noqa: E402

K = 100
SESS = (0, 1, 2, 3)
BASE_A = C.ROOT / "siclink_research_tmp/panel_base_a_r4.npz"
BLOCKS = {"m1s1": 0, "m1s2": 1, "m1s3": 2, "m1s4": 3}
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def base_matrix(a, block, classes):
    return P.panel_score(a[block], sorted(classes))


def main():
    a = np.load(BASE_A)["a"]
    dev0 = [int(v) for v in
            (C.ROOT / "siclink_research_tmp/dev0_classes.txt").read_text().split(",")]
    res = {}
    for name, classes in (("c0c99", list(range(100))), ("dev0", dev0)):
        F = np.load(C.ROOT / f"siclink_research_tmp/panel_{name}_mice1.npz")["F"]
        heads = PC.lda_soup(F)
        row = {}
        for beta in BETAS:
            acc = {}
            for tag, b in BLOCKS.items():
                s = z0(base_matrix(a, b, classes)) + beta * z0(heads[b])
                acc[tag] = C.acc_exact(s)
            row[f"beta{beta}"] = acc
        res[name] = row
        print(name, json.dumps(row), flush=True)
    (C.ROOT / "siclink_research_tmp/panel_fusion_compare.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
