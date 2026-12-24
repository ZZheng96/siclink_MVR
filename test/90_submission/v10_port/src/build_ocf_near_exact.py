"""Build O_dir similarity matrix for internal EOCF/MBR regularization on a 3080 Laptop budget.

Contents (honestly named ocf_near_exact_2748.npy, NEVER named as full-exact):
- Unregistered directional+ink visual proxy calibrated by quadratic ridge to official src.ocf.score
  on ~4096 random glyph pairs (public train/pictures.npz templates only, zero test labels).
- Union of top-K=64 visual neighbors per glyph (all ~60k unordered pairs) overwritten with
  100% official exact src.ocf.score.
Run before launching concurrent CNN training jobs so it gets dedicated GPU bandwidth.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "D:/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.ocf_cuda import blur, directional_fields, sum_directions
from src.ocf.score import score

RAW = Path("/data/siclink/raw_data/siclink_chinese_character_decoding_dataset")
CACHE = Path("/data/siclink/work/cache")
CACHE.mkdir(parents=True, exist_ok=True)
OUT_PATH = CACHE / "ocf_near_exact_2748.npy"


def main():
    device = torch.device("cuda:0")
    pics = np.load(RAW / "train/pictures.npz", allow_pickle=False)["images"]
    N = len(pics)
    bin_pics = (pics >= 128).astype(np.float32)
    t0 = time.time()

    with torch.inference_mode():
        P_all = F.pad(torch.as_tensor(bin_pics, device=device), (32,) * 4)
        sl = slice(16, 112)
        sigs_d = []
        for sig in (1, 2, 4):
            Ds = []
            for s in range(0, N, 256):
                d = directional_fields(P_all[s:s + 256], sig)
                Ds.append(F.avg_pool2d(d[:, :, sl, sl], 2).half().cpu())
            sigs_d.append(torch.cat(Ds, dim=0).float().flatten(1))

        ink_blur = F.avg_pool2d(blur(P_all, 3)[:, None, sl, sl], 2)[:, 0].flatten(1).float()
        ink_blur = F.normalize(ink_blur, dim=1)
        sim_ink = (ink_blur @ ink_blur.T).cpu().numpy()

        Xd = F.normalize(torch.cat(sigs_d, dim=1).to(device), dim=1)
        sim_dir = (Xd @ Xd.T).clamp_min_(0).cpu().numpy()
        del Xd

        sim_comb = 0.65 * sim_dir + 0.35 * sim_ink
        np.fill_diagonal(sim_comb, 2.0)
    print(f"Fast visual proxy built in {time.time() - t0:.2f}s", flush=True)

    rng = np.random.default_rng(42)
    ra = rng.integers(0, N, 4096)
    rb = rng.integers(0, N, 4096)
    mask = ra != rb
    ra, rb = ra[mask], rb[mask]
    exact_rand = score(bin_pics[ra], bin_pics[rb], device="cuda:0", batch_size=1024)
    sd_r, si_r = sim_dir[ra, rb], sim_ink[ra, rb]
    X_cal = np.column_stack([np.ones_like(sd_r), sd_r, si_r, sd_r ** 2, si_r ** 2, sd_r * si_r])
    w_cal = np.linalg.lstsq(X_cal, exact_rand, rcond=None)[0]
    pred_rand = np.clip(X_cal @ w_cal, 0.0, 100.0)
    print(f"Tail calibration: corr={np.corrcoef(pred_rand, exact_rand)[0, 1]:.4f}, MAE={np.abs(pred_rand - exact_rand).mean():.3f}", flush=True)

    sd_f, si_f = sim_dir.astype(np.float32), sim_ink.astype(np.float32)
    O = np.clip(w_cal[0] + w_cal[1] * sd_f + w_cal[2] * si_f + w_cal[3] * sd_f ** 2 + w_cal[4] * si_f ** 2 + w_cal[5] * sd_f * si_f, 0.0, 100.0).astype(np.float32)

    K_TOP = 64
    top_idx = np.argpartition(-sim_comb, K_TOP + 1, axis=1)[:, :K_TOP + 1]
    pairs_u, pairs_v = [], []
    for i in range(N):
        js = top_idx[i]
        js = js[js != i]
        pairs_u.append(np.minimum(i, js))
        pairs_v.append(np.maximum(i, js))
    u_all = np.concatenate(pairs_u)
    v_all = np.concatenate(pairs_v)
    codes = u_all.astype(np.int64) * N + v_all.astype(np.int64)
    uniq_codes = np.unique(codes)
    u_uniq = (uniq_codes // N).astype(np.int32)
    v_uniq = (uniq_codes % N).astype(np.int32)
    print(f"Evaluating exact official OCF on {len(u_uniq):,} top-{K_TOP} pairs...", flush=True)

    t1 = time.time()
    CHUNK = 8192
    exact_vals = np.empty(len(u_uniq), dtype=np.float32)
    for start in range(0, len(u_uniq), CHUNK):
        end = min(len(u_uniq), start + CHUNK)
        exact_vals[start:end] = score(
            bin_pics[u_uniq[start:end]], bin_pics[v_uniq[start:end]],
            device="cuda:0", batch_size=1024,
        )
        el = time.time() - t1
        rate = end / max(el, 1e-6)
        eta = (len(u_uniq) - end) / max(rate, 1e-6)
        print(f"  {end:6d}/{len(u_uniq)} ({100 * end / len(u_uniq):5.1f}%) | {rate:.0f} pairs/s | ETA {eta:.0f}s", flush=True)

    O[u_uniq, v_uniq] = exact_vals
    O[v_uniq, u_uniq] = exact_vals
    np.fill_diagonal(O, 100.0)
    np.save(OUT_PATH, O)
    print(f"Saved {OUT_PATH} in {time.time() - t0:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
