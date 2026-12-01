"""X15: does normalising the score matrix on the full 2748-class gallery beat
normalising inside the 100-candidate panel?

The current c100 readout recomputes CSLS100 and the column blend *inside* the
100-candidate panel.  At test time the full 2748-class score matrix is available
(unlabelled), so row/column statistics can be estimated on 2748 candidates and
then restricted.  Better cohort statistics for hubness/score normalisation are a
standard trick in retrieval (CSLS / s-norm).

Variants are selected on the 24 frozen panels x 7 clean blocks (dev only) and
then checked once on the c0-c99 target block.
"""
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtri
from scipy.stats import rankdata

import c100_core as C

sys.path.insert(0, str(C.ROOT / "test/68_repeat_split/panel_v2"))
import panel_suite as P  # noqa: E402

BASE_A = C.ROOT / "siclink_research_tmp/panel_base_a_r4.npz"
K = 2748


def class_z(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(0, keepdims=True)) / np.maximum(a.std(0, keepdims=True), 1e-9)


def row_z(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-9)


def hung_acc(score):
    r, c = linear_sum_assignment(-np.asarray(score, dtype=np.float64))
    return int((c == np.arange(len(r))).sum())


def score_variant(m, classes, mode):
    """m: full (2748,2748) block matrix.  Returns the panel score matrix."""
    idx = np.asarray(classes, dtype=np.int64)
    if mode == "panel":
        return P.panel_score(m, classes)
    if mode == "full_csls":
        k = 100
        row = np.partition(m, -k, axis=1)[:, -k:].mean(1, keepdims=True)
        col = np.partition(m, -k, axis=0)[-k:, :].mean(0, keepdims=True)
        s = (2.0 * m - row - col)[np.ix_(idx, idx)]
        return class_z(s) + class_z(row_z(s))
    if mode == "full_csls_panel_column":
        k = 100
        row = np.partition(m, -k, axis=1)[:, -k:].mean(1, keepdims=True)
        col = np.partition(m, -k, axis=0)[-k:, :].mean(0, keepdims=True)
        s_full = 2.0 * m - row - col
        sub = s_full[np.ix_(idx, idx)]
        return class_z(sub) + class_z(P.column_blend(sub))
    if mode == "full_both":
        k = 100
        row = np.partition(m, -k, axis=1)[:, -k:].mean(1, keepdims=True)
        col = np.partition(m, -k, axis=0)[-k:, :].mean(0, keepdims=True)
        s_full = 2.0 * m - row - col
        # full-gallery column blend (rank across all 2748 rows), then restrict
        ranks = rankdata(s_full, axis=0, method="average")
        g = ndtri((ranks - 0.5) / len(s_full))
        blend_full = 0.5 * row_z(s_full) + 0.5 * row_z(g)
        sub = s_full[np.ix_(idx, idx)]
        return class_z(sub) + class_z(blend_full[np.ix_(idx, idx)])
    raise ValueError(mode)


def main():
    panels = json.loads((C.ROOT / "test/68_repeat_split/panel_v2/panels_v1.json").read_text())
    a = np.load(BASE_A)["a"].astype(np.float32)
    modes = ("panel", "full_csls", "full_csls_panel_column", "full_both")
    res = {m: {} for m in modes}
    for mode in modes:
        dev = []
        for key in ("dev_panels", "confirm_panels"):
            for cls in panels[key]:
                acc = [hung_acc(score_variant(a[b], sorted(cls), mode)) for b in range(1, 8)]
                dev.append(float(np.mean(acc)))
        res[mode]["dev_panel_mean"] = float(np.mean(dev))
        res[mode]["dev_panel_std"] = float(np.std(dev))
        res[mode]["target_c0_c99"] = hung_acc(score_variant(a[0], list(range(100)), mode))
        print(mode, res[mode], flush=True)
    (C.ROOT / "siclink_research_tmp/x15_full_gallery_norm.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
