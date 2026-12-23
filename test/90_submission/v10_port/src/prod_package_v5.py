"""Stage 5 Production v5 Packager, 14-Point Preflight Verifier, & v4-vs-v5 Diff Audit.

Reads verified predictions from `/data/siclink/work/prod_v5/` (keeping `prod_v1/` & v4 archive untouched!),
packages via unmodified official `convert_to_kaggle.py`, executes all 14 strict preflight checks,
and logs exact pixel-agreement diff vs v4 (`prod_v1/preds_task*.npz`)!
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np

from prod_common import PROD_DIR
from stn_v5 import PROD_V5_DIR
from submission_verifier import package_and_verify_submission

SUB_DIR = Path("/data/siclink/submissions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="siclink_v5_1_zca_cleanw_microgaze_20261217")
    ap.add_argument("--preds-dir", type=str, default=str(PROD_V5_DIR))
    args = ap.parse_args()
    preds_dir = Path(args.preds_dir)

    t1 = np.load(preds_dir / "preds_task1.npz", allow_pickle=False)["images"]
    t2 = np.load(preds_dir / "preds_task2.npz", allow_pickle=False)["images"]
    t3 = np.load(preds_dir / "preds_task3.npz", allow_pickle=False)["images"]
    assert t1.shape == (2720, 64, 64)
    assert t2.shape == (5496, 64, 64)
    assert t3.shape == (21984, 64, 64)

    # Compare pixel-exact agreement vs v4 (prod_v1) and vs v5 (prod_v5, if packaging v5.1 from a subdir)
    for name, arr in [("task1", t1), ("task2", t2), ("task3", t3)]:
        v4_p = PROD_DIR / f"preds_{name}.npz"
        if v4_p.exists():
            v4 = np.load(v4_p, allow_pickle=False)["images"]
            agree = float(np.all(arr == v4, axis=(1, 2)).mean() * 100.0)
            print(f"  [v4 vs {args.tag} Diff] {name}: exact PNG match = {agree:.2f}% ({int(np.all(arr==v4,axis=(1,2)).sum())}/{len(arr)})", flush=True)
        if preds_dir.resolve() != PROD_V5_DIR.resolve():
            v5_p = PROD_V5_DIR / f"preds_{name}.npz"
            if v5_p.exists():
                v5 = np.load(v5_p, allow_pickle=False)["images"]
                agree5 = float(np.all(arr == v5, axis=(1, 2)).mean() * 100.0)
                print(f"  [v5 vs {args.tag} Diff] {name}: exact PNG match = {agree5:.2f}% ({int(np.all(arr==v5,axis=(1,2)).sum())}/{len(arr)})", flush=True)

    task_images = {
        "task1": {f"test_task1_pic{i}": t1[i] for i in range(2720)},
        "task2": {f"test_task2_pic{i}": t2[i] for i in range(5496)},
        "task3": {f"test_task3_pic{i}": t3[i] for i in range(21984)},
    }
    kaggle_zip = package_and_verify_submission(task_images, SUB_DIR, tag=args.tag)
    file_sha = hashlib.sha256(kaggle_zip.read_bytes()).hexdigest()
    print(f"  File SHA-256: {file_sha[:16]}... ({file_sha})", flush=True)
    print(f"\n>>> READY FOR KAGGLE SUBMISSION: {kaggle_zip} <<<", flush=True)


if __name__ == "__main__":
    main()
