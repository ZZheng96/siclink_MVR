"""Same shrinkage-LDA readout on different c100 panels (apples-to-apples).

Reads an extracted panel feature file (panel_<name>_<mouse>.npz with F (6,3,4,4,100,512))
and the full-gallery base scores, then reports
  * base readout (CSLS100 + column, panel-internal) on block 0 and on the three
    clean m1 R4 blocks,
  * shrinkage-LDA soup on the hidden banks (lambda in {0.7,0.85,0.95}, alpha in {0,0.25})
    on the same blocks.
Both groups go through exactly the same code, so the numbers are comparable.
"""
import json
import sys

import numpy as np

import c100_core as C
import x2_hier_lda as X2

sys.path.insert(0, str(C.ROOT / "test/68_repeat_split/panel_v2"))
import panel_suite as P  # noqa: E402

K = 100
SESS = (0, 1, 2, 3)
BASE_A = C.ROOT / "siclink_research_tmp/panel_base_a_r4.npz"
BLOCKS = {"m1s1": 0, "m1s2": 1, "m1s3": 2, "m1s4": 3, "m2s1": 4, "m2s2": 5, "m2s3": 6, "m2s4": 7}


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def lda_soup(F):
    out = {}
    for h in SESS:
        mats = []
        for lam in (0.7, 0.85, 0.95):
            caches = [X2.bank_block(F, b, h, lam) for b in range(18)]
            for alpha in (0.0, 0.25):
                per_bank = []
                for sess_m, pooled, probe in caches:
                    centre = alpha * sess_m + (1 - alpha) * pooled
                    per_bank.append(z0(-((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)))
                mats.append(np.mean(per_bank, 0))
        out[h] = z0(np.mean(mats, 0))
    return out


def base_readout(a, block, classes):
    return P.score_unit_hits(a, sorted(classes), "u", block, 20, 11)["robust_correct"]


def main():
    a = np.load(BASE_A)["a"]
    res = {}
    for name, path, classes in (
        ("c0c99", "panel_c0c99", list(range(100))),
        ("dev0", "panel_dev0", None),
    ):
        if classes is None:
            classes = [int(v) for v in
                       (C.ROOT / "siclink_research_tmp/dev0_classes.txt").read_text().split(",")]
        row = {"base": {k: base_readout(a, b, classes) for k, b in BLOCKS.items()}}
        for mouse, tag, blocks in (("mice1", "m1", ("m1s1", "m1s2", "m1s3", "m1s4")),
                                   ("mice2", "m2", ("m2s1", "m2s2", "m2s3", "m2s4"))):
            F = np.load(C.ROOT / f"siclink_research_tmp/{path}_{mouse}.npz")["F"]
            soup = lda_soup(F)
            row[f"lda_{tag}"] = {k: C.acc_exact(soup[BLOCKS[k] - (0 if tag == "m1" else 4)])
                                 for k in blocks}
        res[name] = row
        print(name, json.dumps(row, indent=1), flush=True)
    (C.ROOT / "siclink_research_tmp/panel_compare.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
