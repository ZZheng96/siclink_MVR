"""Build 100% Exact Symmetric 2,748 x 2,748 Official OCF Matrix (`ocf_exact_2748.npy`) for Exact MBR Decoding.

Eliminates the far-tail proxy error of `ocf_hybrid_2748.npy` (where 95.4% of entries had r=0.627, MAE=2.70),
which proved +0.312 OCF (+0.096 dSG) even on a 320-char subset of Task 3 low-confidence posteriors.

Computes exact unmodified official `src.ocf.score.score` on all 3,774,378 unordered pairs (u < v),
using polite GPU batch_size=1024 (~1.5 GB VRAM) with automatic checkpoint/resume every 262,144 pairs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "D:/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score

RAW = Path("/data/siclink/raw_data/siclink_chinese_character_decoding_dataset")
CACHE = Path("/data/siclink/work/cache")
OUT_PATH = CACHE / "ocf_exact_2748.npy"
CKPT_PATH = CACHE / "ocf_exact_2748_ckpt.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=65536)
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        O = np.load(OUT_PATH)
        print(f"[SKIP] {OUT_PATH} already exists: shape={O.shape}, mean={O.mean():.3f}", flush=True)
        return

    pics = np.load(RAW / "train/pictures.npz", allow_pickle=False)["images"]
    N = len(pics)
    bin_pics = (pics >= 128).astype(np.float32)
    u_idx, v_idx = np.triu_indices(N, k=1)
    u_idx = u_idx.astype(np.int32)
    v_idx = v_idx.astype(np.int32)
    n_pairs = len(u_idx)

    vals = np.zeros(n_pairs, dtype=np.float32)
    start_pos = 0
    if CKPT_PATH.exists():
        with np.load(CKPT_PATH, allow_pickle=False) as z:
            start_pos = int(z["done"])
            vals[:start_pos] = z["vals"][:start_pos]
        print(f"Resuming from checkpoint at {start_pos:,}/{n_pairs:,} pairs...", flush=True)
    else:
        print(f"Computing 100% EXACT official OCF for all {n_pairs:,} unordered pairs (N={N}, bs={args.batch_size})...", flush=True)

    t_loop = time.time()
    done_since = 0
    for st in range(start_pos, n_pairs, args.chunk_size):
        en = min(n_pairs, st + args.chunk_size)
        vals[st:en] = score(
            bin_pics[u_idx[st:en]],
            bin_pics[v_idx[st:en]],
            device="cuda:0",
            batch_size=args.batch_size,
        ).astype(np.float32)
        done_since += (en - st)
        el = time.time() - t_loop
        rate = done_since / max(el, 1e-6)
        eta = (n_pairs - en) / max(rate, 1e-6)
        if ((en // args.chunk_size) % 4 == 0) or en == n_pairs:
            vram_mb = torch.cuda.max_memory_allocated() / 1e6
            print(f"  {en:8,d}/{n_pairs:8,d} ({100.0*en/n_pairs:5.1f}%) | {rate:6.0f} pairs/s | ETA {eta/60.0:4.1f}m | VRAM={vram_mb:.0f} MB", flush=True)
            np.savez(CKPT_PATH, done=np.array(en, dtype=np.int64), vals=vals)

    O = np.eye(N, dtype=np.float32) * 100.0
    O[u_idx, v_idx] = vals
    O[v_idx, u_idx] = vals
    np.save(OUT_PATH, O)
    if CKPT_PATH.exists():
        CKPT_PATH.unlink()
    print(f"\nDONE in {(time.time()-t0)/60.0:.2f}m! Saved {OUT_PATH}: shape={O.shape}, mean={O.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
