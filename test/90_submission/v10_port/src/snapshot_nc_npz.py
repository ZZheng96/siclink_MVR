"""Create a verified, immutable snapshot directory of NC T2/T3 LL npz files for fusion (--nc-dir).

Copies via temp file + os.replace and fully reads every array from the copied npz to verify integrity.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np

SRC = Path(r"D:\data\siclink\work\nc_clean")


def needed_rels() -> list[Path]:
    rels = []
    for fam in ("anscombe", "pow75"):
        for m in ("mice1", "mice2"):
            base = Path(fam) / m
            rels.append(base / "blind_T2_nc.npz")
            for s in (3, 4):
                rels.append(base / f"oof_T2_s{s}_nc.npz")
            for s in (1, 2, 3, 4):
                rels.append(base / f"oof_T3_s{s}_nc.npz")
                rels.append(base / f"blind_T3_s{s}_nc.npz")
    return rels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rels = needed_rels()
    for attempt in range(5):
        try:
            for r in rels:
                s = SRC / r
                d = out_root / r
                d.parent.mkdir(parents=True, exist_ok=True)
                tmp = d.with_suffix(".copying.npz")
                shutil.copyfile(s, tmp)
                os.replace(tmp, d)
            # Verify all copied arrays readable
            for r in rels:
                with np.load(out_root / r) as z:
                    for k in z.files:
                        _ = z[k].shape
            print(f"Snapshot verified: {len(rels)} npz files copied & readable at {out_root}", flush=True)
            return
        except Exception as e:
            print(f"Snapshot attempt {attempt + 1} failed: {e}; retrying in 5s...", flush=True)
            time.sleep(5)
    raise RuntimeError("Failed to produce verified NC snapshot")


if __name__ == "__main__":
    main()
