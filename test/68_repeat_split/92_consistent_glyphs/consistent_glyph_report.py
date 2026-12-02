"""Report the glyphs that achieve feature consistency (4/4) in the c100 protocol.

Outputs
  * RESULTS.json : consistent target IDs (+ the full 4/4 / mutually-unique accounting)
    for the fixed c0-c99 group and for the pre-registered dev0 group;
  * a contact sheet PNG per group with the consistent glyph images.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:/WORK/siclink")
SHEET = ROOT / "test/68_repeat_split/92_consistent_glyphs"
GALLERY = (ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/"
           "siclink_chinese_character_decoding_dataset/train/pictures.npz")
K = 100


def images():
    with np.load(GALLERY) as z:
        return z["images"]


def sheet(ids, title, out_path, cols=6, scale=6):
    img = images()
    n = len(ids)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.75, rows * 2.0))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, cid in zip(axes.ravel(), ids):
        ax.imshow(1.0 - img[cid] / 255.0, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title(f"id {cid}", fontsize=7)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    SHEET.mkdir(parents=True, exist_ok=True)
    # --- fixed c0-c99 group: canonical 86 predictions -----------------------
    pred = np.load(ROOT / "test/68_repeat_split/86_transfer_head_soup/predictions.npz")["pred"]
    r4 = pred[3]
    agree = np.all(pred == pred[0:1], axis=0)
    uniq = np.isin(pred[0], np.unique(pred[0], return_counts=True)[0][
        np.unique(pred[0], return_counts=True)[1] == 1])
    hits = [i for i in range(K) if r4[i] == i]
    both = [i for i in range(K) if agree[i] and uniq[i]]
    c0 = {
        "n_consistent": len(hits),
        "ids": hits,
        "same_code_all_four": int(agree.sum()),
        "same_and_mutually_unique": int(np.sum(agree & uniq)),
        "r4_correct": len(hits),
        "note": ("fixed c0-c99 protocol: R1-R3 codes are in-sample identity, so "
                 "4/4 == R4 100-class Hungarian accuracy"),
    }
    # --- pre-registered dev0 group ------------------------------------------
    dev0_classes = [int(v) for v in
                    (ROOT / "siclink_research_tmp/dev0_classes.txt").read_text().split(",")]
    canon = json.loads((ROOT / "siclink_research_tmp/panel_dev0_canonical.json").read_text())
    preds = np.asarray(canon["pred"]["0"])
    hits0_local = [i for i in range(K) if preds[i] == i]
    dev0 = {
        "n_consistent": len(hits0_local),
        "block": "m1s1 R4 (held block 0)",
        "ids_in_group": hits0_local,
        "target_ids": [dev0_classes[i] for i in hits0_local],
        "canonical_dev": canon["dev"],
        "canonical_target": canon["target"],
    }
    sheet(hits, f"c0-c99: {len(hits)}/100 consistent glyphs (canonical, m1s1 R4)",
          SHEET / "c0c99_consistent.png")
    sheet([dev0_classes[i] for i in hits0_local],
          f"dev0: {len(hits0_local)}/100 consistent glyphs (canonical, m1s1 R4)",
          SHEET / "dev0_consistent.png")
    out = {
        "c0_c99": c0,
        "dev0": dev0,
        "note_glyph_identity": ("the dataset ships glyph images only (train/pictures.npz, "
                                "2748 x 64 x 64); catalog.json has no unicode/text mapping, "
                                "so characters are identified by target id and by the rendered image"),
    }
    (SHEET / "RESULTS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1400])
    print("c0c99 ids:", hits)
    print("dev0 ids (global):", dev0["target_ids"])


if __name__ == "__main__":
    main()
