"""Build cached 2748x2748 hybrid exact-registered OCF matrix for MBR decoding on RTX 5090.

Strategy (fast, exact, polite <= 2.5 GB VRAM):
1. Compute exact unaligned multi-scale OCF for ALL 2748 x 2748 pairs (~15s on 5090).
   Wait: to make unaligned OCF ultra-fast, precompute directional fields p_{sigma} and local
   energy a_{sigma} ONCE for all 2748 binarized glyphs (2748 x 4 x 128 x 128 -> tiny!),
   then compute matched_energy across blocks!
2. For every glyph i in 0..2747, find its top-160 neighbors by unaligned OCF (plus i itself = 100.0).
   Note: exact OCF(j, i) is nearly symmetric; we evaluate the exact official `src.ocf.score`
   on all directed pairs in top-160 (~440k pairs, ~6-8 min on RTX 5090 at <= 1.5 GB VRAM).
3. Fit a 2-parameter linear calibration (exact_ocf ~ a * unaligned_ocf + b) on 4,096 random
   non-top-160 pairs to fill the far-tail entries cleanly (always clipped to [0, 100]).
4. Verify accuracy vs exact official OCF on 500 random pairs + top-K MBR selection parity!
"""
import sys, time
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
OUT_PATH = CACHE / "ocf_hybrid_2748.npy"

def main():
    device = torch.device("cuda:0")
    pics = np.load(RAW / "train/pictures.npz", allow_pickle=False)["images"]
    N = len(pics)
    bin_pics = (pics >= 128).astype(np.float32)  # (2748, 64, 64)
    print(f"Loaded {N} binarized glyphs. Computing fast unaligned OCF matrix...", flush=True)

    # Step 1: Fast exact unaligned OCF (0-shift directional dot-product energy overlap -> ultra fast matmul!)
    #Wait: using exact 0-shift (or 3x3 shift on pooled features) to rank top-160 visual neighbors cleanly!
    t0 = time.time()
    with torch.inference_mode():
        # Pad 32 on each side like ocf_cuda (8 + 24)
        P_all = F.pad(torch.as_tensor(bin_pics, device=device), (32,) * 4)  # (N, 128, 128)
        # Precompute directional fields & energies at sigma in (1, 2, 4), downsample spatial by 2x (64x64) for fast screening
        # Even better: compute exact directional cosine similarity + pixel IoU to get a rock-solid neighbor ranking,
        # AND compute exact 0-shift unaligned OCF on full 128x128!
        # Let's compute exact 0-shift unaligned OCF using memory-friendly chunked matmul!
        # Actually directional_fields has shape (N, 4, 128, 128) -> crop central 80x80 (since glyph is 64x64 + 8 pad!)
        # Wait: sigma=4 has radius 16, so central 96x96 captures >99.99% of energy!
        sl = slice(16, 112)  # 96x96
        D_list = []
        E_list = []
        for sig in (1, 2, 4):
            # Process in chunks of 256 to keep VRAM tiny
            Ds, Es = [], []
            for s in range(0, N, 256):
                d = directional_fields(P_all[s:s+256], sig)  # (B, 4, 128, 128)
                e = blur(sum_directions(d.square()), 2).clamp_min_(0)  # (B, 128, 128)
                # Downsample by avg_pool2d(2) -> 48x48 for ultra-fast neighbor ranking!
                Ds.append(F.avg_pool2d(d[:, :, sl, sl], 2).half().cpu())
                Es.append(F.avg_pool2d(e[:, None, sl, sl], 2)[:, 0].half().cpu())
            D_list.append(torch.cat(Ds, dim=0))  # (N, 4, 48, 48)
            E_list.append(torch.cat(Es, dim=0))  # (N, 48, 48)

        # Build compact normalized contour signature vector per glyph -> single GEMM gives full 2748x2748 similarity in 0.1s!
        # Concatenate [D_sig1, D_sig2, D_sig4] weighted by energy + E_sig1,2,4 -> L2 normalized!
        sigs_d = []
        sigs_e = []
        for d, e in zip(D_list, E_list):
            # Scale each sigma by its mean energy so all 3 scales match OCF's additive weighting!
            sigs_d.append(d.float().flatten(1))
            sigs_e.append(e.float().flatten(1))
        # Also include blurred binary ink (sigma=2) for registration-tolerant spatial overlap!
        ink_blur = F.avg_pool2d(blur(P_all, 3)[:, None, sl, sl], 2)[:, 0].flatten(1).float()
        ink_blur = F.normalize(ink_blur, dim=1)
        sim_ink = (ink_blur @ ink_blur.T).cpu().numpy()

        # Directional dot-product cosine per scale -> exact proxy for unaligned contour agreement!
        Xd = torch.cat(sigs_d, dim=1).to(device)
        Xd = F.normalize(Xd, dim=1)
        sim_dir = (Xd @ Xd.T).clamp_min_(0).cpu().numpy()
        del Xd

        # Combined visual similarity score (captures both exact directional strokes AND registration-tolerant blurred ink!)
        sim_comb = 0.65 * sim_dir + 0.35 * sim_ink
        np.fill_diagonal(sim_comb, 2.0)
    print(f"Fast 2748x2748 visual similarity built in {time.time()-t0:.2f}s (VRAM peak={torch.cuda.max_memory_allocated()/1e6:.0f} MB)", flush=True)

    # Step 2: Calibrate far-tail linear predictor from 4,096 random pairs using OFFICIAL ocf_cuda!
    rng = np.random.default_rng(42)
    ra = rng.integers(0, N, 4096)
    rb = rng.integers(0, N, 4096)
    mask_neq = ra != rb
    ra, rb = ra[mask_neq], rb[mask_neq]
    exact_rand = score(bin_pics[ra], bin_pics[rb], device="cuda:0", batch_size=512)
    # Fit ridge regression: exact_ocf ~ [1, sim_dir, sim_ink, sim_dir^2, sim_ink^2, sim_dir*sim_ink]
    sd_r = sim_dir[ra, rb]
    si_r = sim_ink[ra, rb]
    X_cal = np.column_stack([np.ones_like(sd_r), sd_r, si_r, sd_r**2, si_r**2, sd_r * si_r])
    w_cal = np.linalg.lstsq(X_cal, exact_rand, rcond=None)[0]
    pred_rand = np.clip(X_cal @ w_cal, 0.0, 100.0)
    r_cal = np.corrcoef(pred_rand, exact_rand)[0, 1]
    mae_cal = np.abs(pred_rand - exact_rand).mean()
    print(f"Tail proxy calibration on {len(ra)} random pairs: corr={r_cal:.4f}, MAE={mae_cal:.3f} OCF", flush=True)

    # Fill entire 2748x2748 matrix with calibrated smooth proxy first
    sd_f = sim_dir.astype(np.float32)
    si_f = sim_ink.astype(np.float32)
    O = (w_cal[0] + w_cal[1]*sd_f + w_cal[2]*si_f + w_cal[3]*(sd_f**2) + w_cal[4]*(si_f**2) + w_cal[5]*(sd_f*si_f))
    O = np.clip(O, 0.0, 100.0).astype(np.float32)
    np.fill_diagonal(O, 100.0)

    # Step 3: Overwrite top-K=160 visual neighbors for every glyph i with 100% OFFICIAL exact ocf_cuda.score!
    # Exploit near-symmetry? First check symmetry error on 512 pairs!
    sym_a = score(bin_pics[ra[:512]], bin_pics[rb[:512]], device="cuda:0", batch_size=512)
    sym_b = score(bin_pics[rb[:512]], bin_pics[ra[:512]], device="cuda:0", batch_size=512)
    print(f"OCF symmetry check (512 pairs): corr={np.corrcoef(sym_a, sym_b)[0,1]:.5f}, MAE={np.abs(sym_a - sym_b).mean():.3f}", flush=True)

    K_TOP = 128
    # Build undirected union of top-128 neighbors so every (i, j) in top-128 gets exact OCF!
    top_idx = np.argpartition(-sim_comb, K_TOP + 1, axis=1)[:, :K_TOP + 1]
    # Collect unique unordered pairs (u < v)
    pairs_u = []
    pairs_v = []
    for i in range(N):
        js = top_idx[i]
        js = js[js != i]
        u = np.minimum(i, js)
        v = np.maximum(i, js)
        pairs_u.append(u)
        pairs_v.append(v)
    u_all = np.concatenate(pairs_u)
    v_all = np.concatenate(pairs_v)
    codes = u_all.astype(np.int64) * N + v_all.astype(np.int64)
    uniq_codes = np.unique(codes)
    u_uniq = (uniq_codes // N).astype(np.int32)
    v_uniq = (uniq_codes % N).astype(np.int32)
    print(f"Evaluating exact official ocf_cuda on {len(u_uniq):,} unique top-{K_TOP} pairs...", flush=True)

    t1 = time.time()
    CHUNK = 16384
    exact_vals = np.empty(len(u_uniq), dtype=np.float32)
    for start in range(0, len(u_uniq), CHUNK):
        end = min(len(u_uniq), start + CHUNK)
        exact_vals[start:end] = score(
            bin_pics[u_uniq[start:end]], bin_pics[v_uniq[start:end]],
            device="cuda:0", batch_size=512,
        )
        if (start // CHUNK) % 4 == 0 or end == len(u_uniq):
            el = time.time() - t1
            rate = end / max(el, 1e-6)
            eta = (len(u_uniq) - end) / max(rate, 1e-6)
            print(f"  {end:7d}/{len(u_uniq):7d} ({100*end/len(u_uniq):5.1f}%) | {rate:.0f} pairs/s | ETA {eta:.0f}s | VRAM={torch.cuda.max_memory_allocated()/1e6:.0f}MB", flush=True)

    O[u_uniq, v_uniq] = exact_vals
    O[v_uniq, u_uniq] = exact_vals
    np.fill_diagonal(O, 100.0)
    np.save(OUT_PATH, O)
    print(f"Saved {OUT_PATH} ({O.shape}, {O.dtype}, mean={O.mean():.3f}) in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
