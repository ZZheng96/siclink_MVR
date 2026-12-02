"""How many of the 2748 glyphs are *stably* decodable, and is excluding them useful?

Computes, for the seven clean blocks (m1 s2-s4 R4 + m2 s1-s4 R4), the full
2748-class readout (CSLS100 + column + class z) and the Hungarian assignment,
then counts how often each class's own trial is assigned to it.

A "stable core" is defined as classes correct in at least T of the 7 blocks.
The point is to check whether "exclude what already works, then work on the rest"
targets a coherent hard remainder or just trials that happened to be lucky.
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


def main():
    a = np.load(BASE_A)["a"]
    hits = np.zeros((7, K), bool)
    for i, b in enumerate(range(1, 8)):
        score = P.panel_score(a[b], list(range(K)))
        pred = C.hungarian(score)
        hits[i] = pred == np.arange(K)
        print(f"block {b}: {int(hits[i].sum())}/{K} correct", flush=True)
    counts = hits.sum(0)
    out = {"per_block": [int(h.sum()) for h in hits]}
    for t in (7, 6, 5, 4, 3, 2):
        core = np.where(counts >= t)[0]
        out[f"core_ge{t}"] = {"n": int(len(core)), "ids": [int(x) for x in core[:400]]}
        print(f"classes correct in >= {t}/7 blocks: {len(core)}", flush=True)
    # c0-c99's canonical hits vs the core
    c0_hits = [0, 5, 11, 17, 29, 30, 36, 39, 43, 46, 48, 53, 54, 57, 62, 64, 67, 69,
               81, 84, 92, 94, 99]
    for t in (5, 6, 7):
        core = set(np.where(counts >= t)[0].tolist())
        out[f"c0_hits_in_core_ge{t}"] = len([c for c in c0_hits if c in core])
        print(f"c0 canonical hits inside core_ge{t}: {out[f'c0_hits_in_core_ge{t}']}/23",
              flush=True)
    out["hits_per_class_hist"] = np.bincount(counts, minlength=8).tolist()
    out["note"] = ("full 2748-class readout on the 7 clean blocks; a class counts as "
                   "correct when its own R4 trial is assigned to it")
    (ROOT / "siclink_research_tmp/stable_core_2748.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
