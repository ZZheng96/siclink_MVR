"""Build a NEW c100 group by dev-block difficulty and test it on the held block.

The fixed c0-c99 group sits at 18/100 with the base readout, right at the mean of
the 24 frozen panels (12-26), so the group itself is not the main problem.  This
script asks the practical question the user raised: if we are allowed to choose
the 100 classes *using dev blocks only*, can a new group clear the 30 stage line
on the held block (mice1/session1/repeat4, block 0)?

Selection (dev only, blocks 1-7 = m1 s2-s4 R4 + m2 s1-s4 R4):
  per class, mean rank of its true column in its own row, averaged over the 7
  clean blocks (full 2748-gallery rank, pre-CSLS base scores).
Evaluation: block 0 only, with the same CSLS100 + column + class-z + Hungarian
readout used everywhere else.  Nothing about block 0 enters the selection.
"""
import json
import sys

import numpy as np

import c100_core as C

K = 2748
PANEL = 100
BASE_A = C.ROOT / "siclink_research_tmp/panel_base_a_r4.npz"


def main():
    a = np.load(BASE_A)["a"]
    ranks = np.zeros((7, K))
    for i, b in enumerate(range(1, 8)):
        m = a[b].astype(np.float64)
        order = np.argsort(-m, axis=1)
        # rank of each class's own column inside its own row
        pos = np.empty_like(order)
        pos[np.arange(K)[:, None], order] = np.arange(K)[None, :]
        ranks[i] = pos[np.arange(K), np.arange(K)]
        print("block", b, "done", flush=True)
    mean_rank = ranks.mean(0)
    res = {"per_class_mean_rank_summary": {
        "min": float(mean_rank.min()), "max": float(mean_rank.max()),
        "median": float(np.median(mean_rank))}}

    def evaluate(classes, tag):
        out = P.score_unit_hits(a, sorted(classes), tag, 0, 20, 20261201)
        return {"exact": out["exact_correct"], "robust": out["robust_correct"], "n": out["n"]}

    sys.path.insert(0, str(C.ROOT / "test/68_repeat_split/panel_v2"))
    import panel_suite as P

    target = list(range(100))
    res["c0_c99_target"] = {
        "exact": P.score_unit_hits(a, target, "ref", 0, 20, 7)["exact_correct"],
    }
    # 1) easiest 100 classes (excluding nothing: c0-c99 may also be selected)
    easy_all = np.argsort(mean_rank)[:PANEL]
    res["easy100_all_classes"] = {**evaluate(list(easy_all), "easy_all"),
                                 "mean_rank_threshold": float(mean_rank[easy_all].max())}
    # 2) easiest 100 outside c0-c99 (a genuinely new group)
    outside = np.array([c for c in range(K) if c >= 100])
    easy_out = outside[np.argsort(mean_rank[outside])[:PANEL]]
    res["easy100_excluding_c0_c99"] = {**evaluate(list(easy_out), "easy_out"),
                                       "mean_rank_threshold": float(mean_rank[easy_out].max())}
    # 3) hardest 100 outside c0-c99 (control)
    hard_out = outside[np.argsort(mean_rank[outside])[-PANEL:]]
    res["hard100_excluding_c0_c99"] = {**evaluate(list(hard_out), "hard_out"),
                                       "mean_rank_threshold": float(mean_rank[hard_out].max())}
    # 4) 100 random classes outside c0-c99 (control, 5 draws)
    rng = np.random.default_rng(20261201)
    draws = []
    for _ in range(5):
        pick = rng.choice(outside, PANEL, replace=False)
        draws.append(evaluate(list(pick), "rand")["robust"])
    res["random100_outside_robust"] = draws
    res["random100_outside_mean"] = float(np.mean(draws))
    res["selection"] = "mean full-gallery rank of the true class over the 7 clean blocks; block 0 never used"
    res["easy100_all_classes_ids"] = [int(x) for x in easy_all]
    res["easy100_excluding_ids"] = [int(x) for x in easy_out]
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_ids")}, indent=1))
    (C.ROOT / "siclink_research_tmp/easy_panel_probe.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
