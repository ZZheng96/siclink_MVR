"""Stage 5 Production Packager & 14-Point Verifier.

Reads verified predictions (preds_task1.npz, preds_task2.npz, preds_task3.npz) from
/data/siclink/work/prod_v1/, packages them via the unmodified official
convert_to_kaggle.py, and runs all 14 strict preflight verification checks!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from prod_common import PROD_DIR
from submission_verifier import package_and_verify_submission

SUB_DIR = Path("/data/siclink/submissions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="siclink_v1pro_3fam_emv2b")
    ap.add_argument("--t2-file", default="preds_task2.npz")
    ap.add_argument("--t3-file", default="preds_task3.npz")
    args = ap.parse_args()

    t1 = np.load(PROD_DIR / "preds_task1.npz", allow_pickle=False)["images"]
    t2 = np.load(PROD_DIR / args.t2_file, allow_pickle=False)["images"]
    t3 = np.load(PROD_DIR / args.t3_file, allow_pickle=False)["images"]
    assert t1.shape == (2720, 64, 64), f"Bad t1 shape: {t1.shape}"
    assert t2.shape == (5496, 64, 64), f"Bad t2 shape: {t2.shape}"
    assert t3.shape == (21984, 64, 64), f"Bad t3 shape: {t3.shape}"

    task_images = {
        "task1": {f"test_task1_pic{i}": t1[i] for i in range(2720)},
        "task2": {f"test_task2_pic{i}": t2[i] for i in range(5496)},
        "task3": {f"test_task3_pic{i}": t3[i] for i in range(21984)},
    }

    kaggle_zip = package_and_verify_submission(task_images, SUB_DIR, tag=args.tag)
    print(f"\n>>> READY FOR KAGGLE SUBMISSION: {kaggle_zip} <<<", flush=True)


if __name__ == "__main__":
    main()
