"""Build 100% Exact Directed 2,748 x 2,748 Official OCF Matrix (`ocf_exact_dir_2748.npy`).

Convention (matching `siclink_core.mbr_select(P, O_mat)` = argmax_j (P @ O_mat.T)[:, j]):
    O_dir[j, i] = official_ocf_score(pred=bin_pics[j], target=bin_pics[i])

Reuses the already-computed upper triangle (`j < i`) from `cache/ocf_exact_2748.npy`
(verified explicitly against live `src.ocf.score.score`), computes ONLY the missing lower
triangle (`j > i`: 3,774,378 ordered pairs), verifies 128 random ordered pairs end-to-end
(<1e-4 max abs diff), and saves `cache/ocf_exact_dir_2748.npy` (leaving `ocf_exact_2748.npy` untouched!).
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
SYM_PATH = CACHE / "ocf_exact_2748.npy"
OUT_PATH = CACHE / "ocf_exact_dir_2748.npy"
CKPT_PATH = CACHE / "ocf_exact_dir_2748_ckpt.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=65536)
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        O = np.load(OUT_PATH)
        print(f"[SKIP] {OUT_PATH} already exists: shape={O.shape}, mean={O.mean():.4f}, asym_mean_abs={np.abs(O - O.T).mean():.4f}", flush=True)
        return

    assert SYM_PATH.exists(), f"Missing {SYM_PATH}"
    O_sym = np.load(SYM_PATH)
    pics = np.load(RAW / "train/pictures.npz", allow_pickle=False)["images"]
    N = len(pics)
    assert O_sym.shape == (N, N)
    bin_pics = (pics >= 128).astype(np.float32)

    # Sanity-verify upper triangle of ocf_exact_2748.npy IS score(pred=u, target=v) for u < v!
    rng = np.random.default_rng(42)
    chk_u = rng.integers(0, N - 1, size=64)
    chk_v = rng.integers(chk_u + 1, N, size=64)
    chk_live = score(bin_pics[chk_u], bin_pics[chk_v], device="cuda:0", batch_size=64).astype(np.float32)
    chk_err = float(np.abs(O_sym[chk_u, chk_v] - chk_live).max())
    print(f"[Upper-Tri Verification] max abs diff(O_sym[u,v], score(u,v)) on 64 pairs = {chk_err:.2e}", flush=True)
    assert chk_err < 1e-4, f"Upper triangle mismatch: {chk_err}"

    u_idx, v_idx = np.triu_indices(N, k=1)  # u < v -> lower triangle pairs are (pred=v, target=u)
    u_idx = u_idx.astype(np.int32)
    v_idx = v_idx.astype(np.int32)
    n_pairs = len(u_idx)

    vals_low = np.zeros(n_pairs, dtype=np.float32)
    start_pos = 0
    if CKPT_PATH.exists():
        with np.load(CKPT_PATH, allow_pickle=False) as z:
            start_pos = int(z["done"])
            vals_low[:start_pos] = z["vals"][:start_pos]
        print(f"Resuming lower triangle from checkpoint at {start_pos:,}/{n_pairs:,} pairs...", flush=True)
    else:
        print(f"Computing EXACT lower triangle score(pred=v, target=u) for {n_pairs:,} pairs (bs={args.batch_size})...", flush=True)

    t_loop = time.time()
    done_since = 0
    for st in range(start_pos, n_pairs, args.chunk_size):
        en = min(n_pairs, st + args.chunk_size)
        vals_low[st:en] = score(
            bin_pics[v_idx[st:en]],
            bin_pics[u_idx[st:en]],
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
            np.savez(CKPT_PATH, done=np.array(en, dtype=np.int64), vals=vals_low)

    O_dir = O_sym.astype(np.float32).copy()
    O_dir[v_idx, u_idx] = vals_low
    np.fill_diagonal(O_dir, 100.0)

    # Full orientation verification on 128 random (pred=j, target=i) pairs (both upper and lower)!
    j_chk = rng.integers(0, N, size=128)
    i_chk = rng.integers(0, N, size=128)
    live_chk = score(bin_pics[j_chk], bin_pics[i_chk], device="cuda:0", batch_size=128).astype(np.float32)
    err_all = float(np.abs(O_dir[j_chk, i_chk] - live_chk).max())
    asym = float(np.abs(O_dir - O_dir.T).mean())
    print(f"[Final Directed Verification] 128 random (j,i) max_err={err_all:.2e} | mean|O_dir - O_dir.T|={asym:.4f} | mean={O_dir.mean():.4f}", flush=True)
    assert err_all < 1e-4, f"Directed OCF verification failed: {err_all}"

    np.save(OUT_PATH, O_dir)
    if CKPT_PATH.exists():
        CKPT_PATH.unlink()
    print(f"\nDONE in {(time.time()-t0)/60.0:.2f}m! Saved {OUT_PATH}: shape={O_dir.shape}", flush=True)


if __name__ == "__main__":
    main()
