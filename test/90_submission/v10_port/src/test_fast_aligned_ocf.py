"""Fast Exact Rigid-Aligned Expected-OCF Continuous Optimizer + SwapGuard Audit on V1_Pro 3-Paradigm OOF.

Key breakthroughs over slow/broken unaligned ocf_optimizer.py:
  1. Uses EXACT top-K posterior candidates (plus tail samples) weighted by exact posterior mass P[r, c]
     instead of noisy 16-sample MC at every step!
  2. Refreshes exact rigid+smooth registration (`exact_align_targets`) only 3 times (steps 0, 10, 20)
     -> ~10x faster than every-step alignment (~0.025s/row -> 22k Task 3 rows in ~9 min)!
  3. Compares warm-starts:
       - 'mbr': discrete binary MBR glyph
       - 'pmean': contrast-normalized posterior-weighted mean image (escapes single-char local basin!)
       - 'blend': 0.5 * mbr + 0.5 * pmean_norm
  4. Tests FULL official `ocf_cuda.score` on real vs SwapGuard-permuted rows (N=256) on ACTUAL
     V1_Pro 3-paradigm OOF posteriors (T3 mice1 s4, T3 mice2 s3, T2 mice2 s3, T2 mice1 s4)!
"""
from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from siclink_core import (
    N_CHARS_TRAIN,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from ocf_optimizer import exact_align_targets, fast_directional_fields, fast_sep_conv2d
from src.ocf.ocf_cuda import kernel_spectrum
from prod_common import CNN_VIEWS, PROD_DIR, fit_global_temp_nll, fuse_calibrated_lls

OOF_DIR = Path("/data/siclink/work/oof_ll")


@torch.no_grad()
def precompute_aligned_target_contours(aligned_targets: torch.Tensor) -> dict:
    """Precompute directional fields (t, b, wide_t, wide_b) for aligned targets ONCE per alignment refresh!"""
    feats = {}
    for sigma in (1, 2, 4):
        t = fast_directional_fields(aligned_targets, sigma)
        b = fast_sep_conv2d(t.square().sum(dim=1), 2.0).clamp_min_(0)
        wide_t = F.pad(t, (1,) * 4)
        wide_b = F.pad(b, (1,) * 4)
        feats[sigma] = (b, wide_t, wide_b)
    return feats


def diff_ocf_cached_aligned(
    preds_64: torch.Tensor,
    target_feats: dict,
    row_repeat: int,
    pad_total: int = 24,
) -> torch.Tensor:
    """Exact differentiable OCF against precomputed aligned target contour fields (super fast!)."""
    P_pad = F.pad(preds_64, (pad_total,) * 4)
    B_r = P_pad.shape[0]
    H, W = P_pad.shape[-2:]
    total_shared = 0.0
    total_union = 0.0
    for sigma in (1, 2, 4):
        p_small = fast_directional_fields(P_pad, sigma)
        a_small = fast_sep_conv2d(p_small.square().sum(dim=1), 2.0).clamp_min(1e-12)
        p = p_small[:, None].expand(B_r, row_repeat, 4, H, W).reshape(B_r * row_repeat, 4, H, W)
        a = a_small[:, None].expand(B_r, row_repeat, H, W).reshape(B_r * row_repeat, H, W)
        b, wide_t, wide_b = target_feats[sigma]
        dots, s_bs = [], []
        for dy, dx in product((-1, 0, 1), repeat=2):
            y, x = 1 - dy, 1 - dx
            dots.append((p * wide_t[..., y:y + H, x:x + W]).sum(dim=1))
            s_bs.append(wide_b[..., y:y + H, x:x + W])
        dots_9 = torch.stack(dots, dim=1)
        sb_9 = torch.stack(s_bs, dim=1)
        cross_9 = fast_sep_conv2d(dots_9, 2.0).clamp_min(0.0)
        den_9 = a[:, None] * sb_9
        cos2_9 = torch.where(den_9 > 1e-12, (cross_9 * cross_9) / den_9.clamp_min(1e-12), torch.zeros_like(cross_9))
        agreement = cos2_9.amax(dim=1).clamp_max(1.0)
        shared = torch.minimum(a, b) * agreement
        union = a + b - shared
        total_shared = total_shared + shared.sum(dim=(-2, -1))
        total_union = total_union + union.sum(dim=(-2, -1))
    return (100.0 * total_shared / total_union.clamp_min(1e-12)).reshape(B_r, row_repeat)


def optimize_expected_ocf_fast_aligned(
    P_post: np.ndarray,
    mbr_indices: np.ndarray,
    bin_pics_cand: np.ndarray,
    maxp_thresh: float = 0.85,
    top_k: int = 16,
    tail_k: int = 16,
    n_steps: int = 24,
    align_every: int = 12,
    lr: float = 0.12,
    init_mode: str = "pmean",
    eval_k: int = 64,
    accept_margin: float = 0.08,
    batch_rows: int = 16,
    device: str = "cuda:0",
    seed: int = 42,
):
    """Fast Stratified Top-K + Tail Exact Rigid-Aligned Expected-OCF Optimizer.

    Stratified importance sampling:
      - Top `top_k` posterior modes with EXACT weights w_top = P[r, top_k]
      - `tail_k` fresh samples drawn from the remaining posterior tail with total weight w_tail = 1 - sum(w_top)
    Zero bias on the full 2,748-character posterior AND zero high-variance noise on dominant modes!
    Aligns targets via official `rigid_candidates + smooth_reference` only every `align_every` steps!
    """
    N, M = P_post.shape
    out_u8 = (bin_pics_cand[mbr_indices] * 255.0).round().astype(np.uint8)
    maxp = P_post.max(axis=1)
    opt_rows = np.where(maxp < maxp_thresh)[0]
    if len(opt_rows) == 0:
        return out_u8, {"n_opt": 0, "n_accepted": 0, "accept_rate": 0.0, "elapsed_s": 0.0}

    t0 = time.time()
    pad_extra = 16  # 8 + 16 = 24 total pad (closer to official 32, negligible clipping)
    pad_total = 8 + pad_extra
    K_tot = top_k + tail_k
    kernel_spectrum.cache_clear()
    bin_cand_t = torch.as_tensor(bin_pics_cand, dtype=torch.float32, device=device)
    P_t_all = torch.as_tensor(P_post, dtype=torch.float32, device=device).clamp_min(1e-12)
    P_t_all = P_t_all / P_t_all.sum(dim=1, keepdim=True)
    gen = torch.Generator(device=device).manual_seed(seed)

    n_accepted = 0
    for b_start in range(0, len(opt_rows), batch_rows):
        rows_b = opt_rows[b_start:b_start + batch_rows]
        B_r = len(rows_b)
        P_b = P_t_all[rows_b]  # (B_r, M)
        init_bin = bin_cand_t[mbr_indices[rows_b]]  # (B_r, 64, 64)

        # Stratified top-K + tail importance weights!
        with torch.no_grad():
            top_w, top_idx = torch.topk(P_b, k=top_k, dim=1)  # (B_r, top_k)
            if tail_k > 0:
                P_tail = P_b.clone()
                P_tail.scatter_(1, top_idx, 0.0)
                tail_mass = P_tail.sum(dim=1, keepdim=True)  # (B_r, 1)
                # Guard rows where tail_mass ~ 0
                safe_tail = torch.where(tail_mass > 1e-6, P_tail / tail_mass.clamp_min(1e-6), P_b)
                tail_idx = torch.multinomial(safe_tail, num_samples=tail_k, replacement=True, generator=gen)
                tail_w = tail_mass.expand(B_r, tail_k) / float(tail_k)
                cand_idx = torch.cat([top_idx, tail_idx], dim=1)  # (B_r, K_tot)
                cand_w = torch.cat([top_w, tail_w], dim=1)
                cand_w = cand_w / cand_w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            else:
                cand_idx = top_idx
                cand_w = top_w / top_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

            # Initialize P_var
            if init_mode == "pmean":
                pm = torch.einsum("bm,mhw->bhw", P_b, bin_cand_t)
                # Contrast stretch so peak strokes start near 1.0 (preserves contour energy scale a ~ b!)
                pm_max = pm.amax(dim=(1, 2), keepdim=True).clamp_min(0.15)
                init_p = (pm / pm_max).clamp(0.0, 1.0)
            elif init_mode == "blend":
                pm = torch.einsum("bm,mhw->bhw", P_b, bin_cand_t)
                pm_max = pm.amax(dim=(1, 2), keepdim=True).clamp_min(0.15)
                init_p = (0.5 * init_bin + 0.5 * (pm / pm_max)).clamp(0.0, 1.0)
            else:
                init_p = init_bin

        P_var = init_p.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([P_var], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)

        target_feats = None
        for st in range(n_steps):
            if st % align_every == 0:
                with torch.no_grad():
                    # Re-draw tail samples on alignment refresh for zero tail overfit!
                    if tail_k > 0 and st > 0:
                        tail_idx = torch.multinomial(safe_tail, num_samples=tail_k, replacement=True, generator=gen)
                        cand_idx = torch.cat([top_idx, tail_idx], dim=1)
                    P_rep = P_var.detach()[:, None].expand(B_r, K_tot, 64, 64).reshape(B_r * K_tot, 64, 64)
                    T_rep = bin_cand_t[cand_idx.reshape(-1)]
                    al = exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                    target_feats = precompute_aligned_target_contours(al)
                    del al, P_rep, T_rep
            opt.zero_grad(set_to_none=True)
            ocf_rk = diff_ocf_cached_aligned(P_var, target_feats, K_tot, pad_total=pad_total)
            loss = -(ocf_rk * cand_w).sum(dim=1).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                P_var.clamp_(0.0, 1.0)
            sched.step()
        del target_feats

        # Independent official-OCF gate on fresh posterior samples!
        with torch.no_grad():
            eval_samp = torch.multinomial(P_b, num_samples=eval_k, replacement=True, generator=gen)
            P_u8 = (P_var.detach().clamp(0, 1) * 255.0).round().to(torch.uint8)
            P_f = P_u8.float() / 255.0
            P_fin_rep = P_f[:, None].expand(B_r, eval_k, 64, 64).reshape(B_r * eval_k, 64, 64).cpu().numpy()
            P_mbr_rep = init_bin[:, None].expand(B_r, eval_k, 64, 64).reshape(B_r * eval_k, 64, 64).cpu().numpy()
            T_np = bin_cand_t[eval_samp.reshape(-1)].cpu().numpy()

        s_opt = official_ocf_score(P_fin_rep, T_np, device=device, batch_size=512).reshape(B_r, eval_k).mean(axis=1)
        s_mbr = official_ocf_score(P_mbr_rep, T_np, device=device, batch_size=512).reshape(B_r, eval_k).mean(axis=1)
        kernel_spectrum.cache_clear()

        P_np = P_u8.cpu().numpy()
        for i, r in enumerate(rows_b):
            if s_opt[i] > s_mbr[i] + accept_margin:
                out_u8[r] = P_np[i]
                n_accepted += 1

    torch.cuda.empty_cache()
    return out_u8, {
        "n_opt": int(len(opt_rows)),
        "n_accepted": int(n_accepted),
        "accept_rate": float(n_accepted / max(len(opt_rows), 1)),
        "elapsed_s": float(time.time() - t0),
    }


def load_v1pro_oof_fused(device: str = "cuda:0"):
    all_chars = np.arange(N_CHARS_TRAIN)
    w_map = {
        "A1_v1pro_rc12_ansc": 0.27, "A2_v1pro_rc12_raw": 0.27,
        "A3_v1pro_rc12ns_ansc": 0.17, "A4_v1pro_bin5_ansc": 0.11,
        "KRR": 0.06, "C_contrastive_fine24": 0.12,
    }
    fused, t_map = {}, {}
    for task_id in ("T2", "T3"):
        for mouse in ("mice1", "mice2"):
            oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
            oof_c = OOF_DIR / "F3_contrastive_fine24"
            for val_s, cal_s in [("s3", "s4"), ("s4", "s3")]:
                cal_lls, cal_ws, cal_ts = [], [], []
                val_lls, val_ws, val_ts = [], [], []
                for vcfg in CNN_VIEWS:
                    vdir = PROD_DIR / mouse / vcfg["name"]
                    ll_c = np.load(vdir / f"oof_{task_id}_{cal_s}.npy")
                    ll_v = np.load(vdir / f"oof_{task_id}_{val_s}.npy")
                    tc = fit_global_temp_nll(ll_c, all_chars, device=device)
                    cal_lls.append(ll_c); cal_ws.append(w_map[vcfg["name"]]); cal_ts.append(tc)
                    val_lls.append(ll_v); val_ws.append(w_map[vcfg["name"]]); val_ts.append(tc)
                for lbl, fc, fv in [
                    ("KRR", oof_k / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_k / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                    ("C_contrastive_fine24", oof_c / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_c / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                ]:
                    ll_c, ll_v = np.load(fc), np.load(fv)
                    tc = fit_global_temp_nll(ll_c, all_chars, device=device)
                    cal_lls.append(ll_c); cal_ws.append(w_map[lbl]); cal_ts.append(tc)
                    val_lls.append(ll_v); val_ws.append(w_map[lbl]); val_ts.append(tc)
                ll_cf = fuse_calibrated_lls(cal_lls, cal_ws, cal_ts)
                ll_vf = fuse_calibrated_lls(val_lls, val_ws, val_ts)
                fused[(task_id, mouse, val_s)] = ll_vf
                t_map[(task_id, mouse, val_s)] = fit_global_temp_nll(ll_cf, all_chars, device=device)
    return fused, t_map


def main():
    device = "cuda:0"
    _, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    fused, t_map = load_v1pro_oof_fused(device=device)

    rng = np.random.default_rng(77)
    sl = np.sort(rng.choice(N_CHARS_TRAIN, size=256, replace=False))
    gt = bin_pics[sl]
    perm = rng.permutation(N_CHARS_TRAIN)[sl]

    print("=" * 96)
    print("FAST STRATIFIED RIGID-ALIGNED EXPECTED-OCF + SWAPGUARD BENCHMARK (V1_Pro 3-FAM OOF, N=256)")
    print("=" * 96, flush=True)

    for key in [("T3", "mice1", "s4"), ("T3", "mice2", "s3"), ("T2", "mice2", "s3"), ("T2", "mice1", "s4")]:
        ll = fused[key]
        t_post = t_map[key]
        mult_mbr = 0.80 if key[0] == "T2" else 0.90
        P_mbr = sinkhorn_log(ll, temp=t_post * mult_mbr, device=device)
        mbr = mbr_select(P_mbr, O_mat, device=device)
        o_m = float(official_ocf_score(bin_pics[mbr[sl]], gt, device=device, batch_size=64).mean())
        o_ms = float(official_ocf_score(bin_pics[mbr[perm]], gt, device=device, batch_size=64).mean())
        print(f"\n[{key}] Binary MBR: real={o_m:.2f} | swap={o_ms:.2f} | dSG={o_m-o_ms:+.2f}", flush=True)

        # Also check raw unoptimized contrast-stretched pmean baseline!
        P_cal = sinkhorn_log(ll, temp=t_post * 1.05, device=device)
        pm_r = (P_cal[sl] @ bin_pics.reshape(N_CHARS_TRAIN, -1)).reshape(-1, 64, 64)
        pm_r = pm_r / np.maximum(pm_r.max(axis=(1, 2), keepdims=True), 0.15)
        pm_s = (P_cal[perm] @ bin_pics.reshape(N_CHARS_TRAIN, -1)).reshape(-1, 64, 64)
        pm_s = pm_s / np.maximum(pm_s.max(axis=(1, 2), keepdims=True), 0.15)
        opm_r = float(official_ocf_score(pm_r, gt, device=device, batch_size=64).mean())
        opm_s = float(official_ocf_score(pm_s, gt, device=device, batch_size=64).mean())
        print(f"  Raw P-mean (norm)        : real={opm_r:.2f} ({opm_r-o_m:+.2f}) | swap={opm_s:.2f} | dSG={opm_r-opm_s:+.2f} ({(opm_r-opm_s)-(o_m-o_ms):+.2f})", flush=True)

        for lbl, imode, t_mult, ns, ae, lr_v in [
            ("FastAlign(mbr, 24st/12ae)",   "mbr",   1.05, 24, 12, 0.12),
            ("FastAlign(pmean, 24st/12ae)", "pmean", 1.05, 24, 12, 0.12),
            ("FastAlign(blend, 24st/12ae)", "blend", 1.05, 24, 12, 0.12),
            ("FastAlign(pmean, 30st/10ae)", "pmean", 1.15, 30, 10, 0.12),
        ]:
            P_ocf = sinkhorn_log(ll, temp=t_post * t_mult, device=device)
            out_r, st_r = optimize_expected_ocf_fast_aligned(
                P_ocf[sl], mbr[sl], bin_pics, maxp_thresh=0.85,
                top_k=16, tail_k=16, n_steps=ns, align_every=ae, lr=lr_v,
                init_mode=imode, eval_k=64, accept_margin=0.05, batch_rows=16,
                device=device, seed=42,
            )
            out_s, _ = optimize_expected_ocf_fast_aligned(
                P_ocf[perm], mbr[perm], bin_pics, maxp_thresh=0.85,
                top_k=16, tail_k=16, n_steps=ns, align_every=ae, lr=lr_v,
                init_mode=imode, eval_k=64, accept_margin=0.05, batch_rows=16,
                device=device, seed=43,
            )
            or_ = float(official_ocf_score(out_r.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
            os_ = float(official_ocf_score(out_s.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
            spr = st_r["elapsed_s"] / max(st_r["n_opt"], 1)
            print(f"  {lbl:28s}: real={or_:.2f} ({or_-o_m:+.2f}) | swap={os_:.2f} | "
                  f"dSG={or_-os_:+.2f} ({(or_-os_)-(o_m-o_ms):+.2f}) | acc={st_r['accept_rate']*100:.0f}% | {spr:.3f}s/row", flush=True)


if __name__ == "__main__":
    main()
