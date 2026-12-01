"""Is the fixed c0-c99 panel unusually hard?  Scan the 24 frozen c100 panels.

For every frozen panel in panel_v2/panels_v1.json we compute the same
CSLS100 + column + class-z + Hungarian readout used by panel_suite, on
  * block 0 = mice1/session1/repeat4  (the fixed-c100 target block), and
  * the seven clean blocks (m1 s2-s4, m2 s1-s4).
Then we compare the c0-c99 panel (the current KPI) with the 24-panel
distribution.  Diagnostic only: nothing is selected on block 0.
"""
import json
import sys

import numpy as np

import c100_core as C

sys.path.insert(0, str(C.ROOT / "test/68_repeat_split/panel_v2"))
import panel_suite as P  # noqa: E402

PANELS = C.ROOT / "test/68_repeat_split/panel_v2/panels_v1.json"
BASE_A = C.ROOT / "siclink_research_tmp/panel_base_a_r4.npz"
DRAWS = 20


def panel_hits(a, classes, block, draws=DRAWS, seed=0):
    n = len(classes)
    score = P.panel_score(a[block], classes)
    exact = P.score_unit_hits(a, classes, "u", block, draws, seed)
    return exact["exact_correct"], exact["robust_correct"], n


def main():
    panels = json.loads(PANELS.read_text(encoding="utf-8"))
    a = np.load(BASE_A)["a"]
    rows = []
    for pool, key in (("dev", "dev_panels"), ("confirm", "confirm_panels")):
        for i, cls in enumerate(panels[key]):
            tgt = panel_hits(a, sorted(cls), 0)
            clean = [panel_hits(a, sorted(cls), b) for b in range(1, 8)]
            rows.append({
                "pool": pool, "panel": i, "n": len(cls),
                "target_block_exact": tgt[0], "target_block_robust": tgt[1],
                "clean_mean": float(np.mean([c[1] for c in clean])),
                "clean_blocks": [c[1] for c in clean],
            })
    # c0-c99 reference on block 0 (target panel) and its clean-block mean
    ref_classes = list(range(100))
    ref_tgt = panel_hits(a, ref_classes, 0)
    ref_clean = [panel_hits(a, ref_classes, b) for b in range(1, 8)]
    rows_c = sorted(rows, key=lambda r: r["target_block_robust"])
    print(f"c0-c99 : block0 exact/robust = {ref_tgt[0]}/{ref_tgt[1]}, clean mean = "
          f"{np.mean([c[1] for c in ref_clean]):.2f}", flush=True)
    for r in rows_c:
        print(f"{r['pool']}{r['panel']:>2} block0={r['target_block_exact']:>3}/"
              f"{r['target_block_robust']:>3} clean={r['clean_mean']:.2f}", flush=True)
    tb = np.array([r["target_block_robust"] for r in rows])
    cb = np.array([r["clean_mean"] for r in rows])
    print(json.dumps({
        "c0_c99_block0": {"exact": ref_tgt[0], "robust": ref_tgt[1]},
        "c0_c99_clean_mean": float(np.mean([c[1] for c in ref_clean])),
        "panels_block0": {"mean": float(tb.mean()), "min": int(tb.min()), "max": int(tb.max()),
                          "p25": float(np.percentile(tb, 25)), "p75": float(np.percentile(tb, 75))},
        "panels_clean_mean": {"mean": float(cb.mean()), "min": float(cb.min()), "max": float(cb.max())},
        "c0_rank_among_25": int((tb <= ref_tgt[1]).sum()) + 1,
        "corr_block0_vs_clean": float(np.corrcoef(tb, cb)[0, 1]),
    }, indent=1), flush=True)
    (C.ROOT / "siclink_research_tmp/panel_target_scan.json").write_text(
        json.dumps({"panels": rows, "reference_c0_c99": {
            "target_block": ref_tgt, "clean_blocks": [c[1] for c in ref_clean]}}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
