"""What distinguishes the glyphs that come out consistent?

For each group (c0-c99, dev0) compare glyph-level statistics of the consistent
vs non-consistent sets: ink fraction, connected components, edge density, and the
visual distance to the nearest other glyph in the same 100-class group (crowding).
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(r"D:/WORK/siclink")
GALLERY = (ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/"
           "siclink_chinese_character_decoding_dataset/train/pictures.npz")
SHEET = ROOT / "test/68_repeat_split/92_consistent_glyphs"


def stats(img):
    x = img.astype(np.float64) / 255.0
    ink = float(x.mean())
    comps = int(ndimage.label(x > 0.5)[1])
    gx = ndimage.sobel(x, axis=1)
    gy = ndimage.sobel(x, axis=0)
    edge = float(np.hypot(gx, gy).mean())
    return ink, comps, edge


def crowding(x, ids):
    """Mean cosine distance to the nearest other glyph inside the group."""
    v = x[ids].reshape(len(ids), -1)
    v = v - v.mean(1, keepdims=True)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    sim = v @ v.T
    np.fill_diagonal(sim, -2)
    return 1.0 - sim.max(1)


def main():
    with np.load(GALLERY) as z:
        imgs = z["images"]
    hits_c0 = [0, 5, 11, 17, 29, 30, 36, 39, 43, 46, 48, 53, 54, 57, 62, 64, 67, 69,
               81, 84, 92, 94, 99]
    dev0_classes = [int(v) for v in
                    (ROOT / "siclink_research_tmp/dev0_classes.txt").read_text().split(",")]
    hits_dev0 = [301, 305, 401, 412, 503, 1125, 1394, 1453, 1476, 1718, 1827, 1852,
                 1889, 1911, 2038, 2183, 2214, 2301, 2307, 2346]
    out = {}
    for name, group, hits in (("c0_c99", list(range(100)), hits_c0),
                              ("dev0", dev0_classes, hits_dev0)):
        X = np.stack([stats(imgs[i]) for i in group])
        crowd = crowding(imgs.astype(np.float64) / 255.0, group)
        idx = np.array([group.index(h) for h in hits])
        mask = np.zeros(len(group), bool)
        mask[idx] = True
        row = {}
        for j, key in enumerate(("ink_fraction", "components", "edge_density")):
            row[key] = {"hit_mean": float(X[mask, j].mean()),
                        "miss_mean": float(X[~mask, j].mean()),
                        "hit_minus_miss": float(X[mask, j].mean() - X[~mask, j].mean())}
        row["crowding"] = {"hit_mean": float(crowd[mask].mean()),
                           "miss_mean": float(crowd[~mask].mean()),
                           "hit_minus_miss": float(crowd[mask].mean() - crowd[~mask].mean())}
        # naive z on ink/components/edge for a compact effect summary
        z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        z = np.concatenate([z, ((crowd - crowd.mean()) / (crowd.std() + 1e-9))[:, None]], 1)
        row["mean_abs_z_of_hits"] = float(np.abs(z[mask]).mean())
        row["mean_abs_z_of_misses"] = float(np.abs(z[~mask]).mean())
        out[name] = row
        print(name, json.dumps(row, indent=1), flush=True)
    (SHEET / "GLYPH_STATS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
