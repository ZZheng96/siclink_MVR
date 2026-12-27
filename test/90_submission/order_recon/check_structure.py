import numpy as np
from pathlib import Path

DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
for m in ("mice1", "mice2"):
    print("=== ", m)
    print("train files:", sorted(p.name for p in (DATA / "train" / m).glob("*.npz")))
    for s in range(1, 8):
        p = DATA / "train" / m / f"session{s}.npz"
        if p.exists():
            z = np.load(p)
            tg = z["target"]
            bc = np.bincount(tg, minlength=2748)
            print(f"train s{s}: N={len(tg)}, keys={list(z.keys())}, bincount uniq={np.unique(bc, return_counts=True)}, sample_ids[:3]={z['sample_ids'][:3] if 'sample_ids' in z else None}")
    for task in ("task1", "task2", "task3", "task4"):
        tdir = DATA / "test" / task / m
        if not tdir.exists():
            continue
        for p in sorted(tdir.glob("*.npz")):
            z = np.load(p)
            gp = z["group_ptr"]
            tp = z["trial_ptr"]
            print(f"{task} {p.name}: N_sids={len(z['sample_ids'])}, group_ptr[:5]={gp[:5]}, len(gp)={len(gp)}, trial_ptr diffs uniq={np.unique(np.diff(tp), return_counts=True)}, sids[:2]={z['sample_ids'][:2]}, sids[-2:]={z['sample_ids'][-2:]}")
