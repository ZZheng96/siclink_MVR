"""Fast 45-second OCF Ceiling & Bayes-Optimal Synthesis Diagnostic on V1_Pro 3-FAM OOF (with SwapGuard!).

Tests on ACTUAL V1_Pro 3-FAM OOF (T3 mice1 s4, T3 mice2 s3, T2 mice2 s3, N=128):
  1. Binary MBR (`pics >= 128`) vs Raw anti-aliased MBR (`pics / 255.0`)
  2. Stratified OCF breakdown by `maxP` bucket & exact-hit vs miss rows!
  3. Fast Rigid-Only Aligned Expected-OCF (`rigid_candidates` ONLY — 8x faster than 60-iter smooth_reference!)
     with `mbr` init vs `pmean` init vs `binary-thresholded-pmean` init!
  4. Exact Rigid+Smooth Aligned Expected-OCF with `mbr` init vs `pmean` init (16 steps, align_every=8, K=16)
  5. Universal zero-signal prior image OCF (what is the Bayes-optimal constant image under OCF?!)
"""
from __future__ import annotations

import time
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
from src.ocf.ocf_cuda import kernel_spectrum, rigid_candidates
from ocf_optimizer import exact_align_targets
from test_fast_aligned_ocf import (
    diff_ocf_cached_aligned,
    load_v1pro_oof_fused,
    precompute_aligned_target_contours,
)


@torch.no_grad()
def rigid_only_align(pred_imgs: torch.Tensor, target_imgs: torch.Tensor, pad_extra: int = 16) -> torch.Tensor:
    """10x faster than smooth_reference: applies ONLY the official rigid (rotation +/-10, trans +/-2) alignment!"""
    _, _, rigid, _, _ = rigid_candidates(pred_imgs, target_imgs)
    return F.pad(rigid, (pad_extra,) * 4).detach().clone()


def run_fast_ocf_opt(
    P_sub: np.ndarray,
    mbr_sub: np.ndarray,
    bin_pics: np.ndarray,
    init_mode: str = "mbr",
    align_mode: str = "rigid",  # "rigid" or "smooth"
    top_k: int = 12,
    tail_k: int = 4,
    n_steps: int = 20,
    align_every: int = 10,
    lr: float = 0.14,
    batch_rows: int = 32,
    device: str = "cuda:0",
    seed: int = 42,
):
    t0 = time.time()
    N, M = P_sub.shape
    pad_extra = 16
    pad_total = 8 + pad_extra
    K_tot = top_k + tail_k
    kernel_spectrum.cache_clear()
    bin_t = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)
    P_t = torch.as_tensor(P_sub, dtype=torch.float32, device=device).clamp_min(1e-12)
    P_t = P_t / P_t.sum(dim=1, keepdim=True)
    gen = torch.Generator(device=device).manual_seed(seed)
    out_u8 = np.zeros((N, 64, 64), dtype=np.uint8)

    for s in range(0, N, batch_rows):
        e = min(N, s + batch_rows)
        B_r = e - s
        Pb = P_t[s:e]
        init_bin = bin_t[mbr_sub[s:e]]
        with torch.no_grad():
            top_w, top_idx = torch.topk(Pb, k=top_k, dim=1)
            if tail_k > 0:
                Pt = Pb.clone()
                Pt.scatter_(1, top_idx, 0.0)
                tm = Pt.sum(dim=1, keepdim=True)
                st_p = torch.where(tm > 1e-6, Pt / tm.clamp_min(1e-6), Pb)
                tail_idx = torch.multinomial(st_p, num_samples=tail_k, replacement=True, generator=gen)
                tail_w = tm.expand(B_r, tail_k) / float(tail_k)
                cand_idx = torch.cat([top_idx, tail_idx], dim=1)
                cand_w = torch.cat([top_w, tail_w], dim=1)
                cand_w = cand_w / cand_w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            else:
                cand_idx = top_idx
                cand_w = top_w / top_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

            if init_mode == "pmean":
                pm = torch.einsum("bm,mhw->bhw", Pb, bin_t)
                pm = (pm / pm.amax(dim=(1, 2), keepdim=True).clamp_min(0.10)).clamp(0.0, 1.0)
                init_p = pm
            elif init_mode == "pmean_sharp":
                pm = torch.einsum("bm,mhw->bhw", Pb, bin_t)
                pm = (pm / pm.amax(dim=(1, 2), keepdim=True).clamp_min(0.10)).clamp(0.0, 1.0)
                init_p = (pm > 0.35).float()
            elif init_mode == "blend":
                pm = torch.einsum("bm,mhw->bhw", Pb, bin_t)
                pm = (pm / pm.amax(dim=(1, 2), keepdim=True).clamp_min(0.10)).clamp(0.0, 1.0)
                init_p = (0.5 * init_bin + 0.5 * pm).clamp(0.0, 1.0)
            else:
                init_p = init_bin

        P_var = init_p.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([P_var], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)
        t_feats = None
        for st in range(n_steps):
            if st % align_every == 0:
                with torch.no_grad():
                    if tail_k > 0 and st > 0:
                        tail_idx = torch.multinomial(st_p, num_samples=tail_k, replacement=True, generator=gen)
                        cand_idx = torch.cat([top_idx, tail_idx], dim=1)
                    P_rep = P_var.detach()[:, None].expand(B_r, K_tot, 64, 64).reshape(B_r * K_tot, 64, 64)
                    T_rep = bin_t[cand_idx.reshape(-1)]
                    al = rigid_only_align(P_rep, T_rep, pad_extra=pad_extra) if align_mode == "rigid" else exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                    t_feats = precompute_aligned_target_contours(al)
                    del al, P_rep, T_rep
            opt.zero_grad(set_to_none=True)
            ocf_rk = diff_ocf_cached_aligned(P_var, t_feats, K_tot, pad_total=pad_total)
            loss = -(ocf_rk * cand_w).sum(dim=1).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                P_var.clamp_(0.0, 1.0)
            sched.step()
        del t_feats
        out_u8[s:e] = (P_var.detach().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    kernel_spectrum.cache_clear()
    return out_u8, time.time() - t0


def main():
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_pics = pics_u8.astype(np.float32) / 255.0
    O_mat = load_ocf_matrix()
    fused, t_map = load_v1pro_oof_fused(device=device)

    rng = np.random.default_rng(77)
    sl = np.sort(rng.choice(N_CHARS_TRAIN, size=128, replace=False))
    gt = bin_pics[sl]
    perm = rng.permutation(N_CHARS_TRAIN)[sl]

    # 0. Quick check: Universal constant zero-signal OCF image vs random binary character!
    unif_P = np.full((1, N_CHARS_TRAIN), 1.0 / N_CHARS_TRAIN, dtype=np.float32)
    # Optimize 1 universal prototype against 32 random chars (x3 refreshes = 96 chars)
    u_img, _ = run_fast_ocf_opt(unif_P, np.array([0]), bin_pics, init_mode="pmean", align_mode="rigid", top_k=1, tail_k=47, n_steps=30, align_every=10, lr=0.15, batch_rows=1, device=device, seed=1)
    s_unif = float(official_ocf_score(np.repeat(u_img.astype(np.float32) / 255.0, len(gt), axis=0), gt, device=device, batch_size=64).mean())
    s_rand = float(official_ocf_score(bin_pics[perm], gt, device=device, batch_size=64).mean())
    print(f"[NULL CEILING] Random binary char OCF={s_rand:.2f} | Universal Prior Proto OCF={s_unif:.2f} (ink={(u_img>=128).mean():.3f}, mean_val={u_img.mean()/255:.3f})", flush=True)

    for key in [("T3", "mice1", "s4"), ("T3", "mice2", "s3"), ("T2", "mice2", "s3")]:
        ll = fused[key]
        t_post = t_map[key]
        mult_mbr = 0.80 if key[0] == "T2" else 0.90
        P_mbr = sinkhorn_log(ll, temp=t_post * mult_mbr, device=device)
        mbr = mbr_select(P_mbr, O_mat, device=device)
        mp_sl = P_mbr[sl].max(axis=1)
        exact_hit = (mbr[sl] == sl)

        s_bin_r = official_ocf_score(bin_pics[mbr[sl]], gt, device=device, batch_size=64)
        s_bin_s = official_ocf_score(bin_pics[mbr[perm]], gt, device=device, batch_size=64)
        s_raw_r = official_ocf_score(raw_pics[mbr[sl]], gt, device=device, batch_size=64)
        s_raw_s = official_ocf_score(raw_pics[mbr[perm]], gt, device=device, batch_size=64)

        print(f"\n================ {key} (N=128, exact_hit={exact_hit.sum()}/128, mean_maxP={mp_sl.mean():.3f}) ================", flush=True)
        print(f"  Binary MBR : real={s_bin_r.mean():.2f} (hit={s_bin_r[exact_hit].mean() if exact_hit.any() else 0:.1f}, miss={s_bin_r[~exact_hit].mean():.2f}) | swap={s_bin_s.mean():.2f} | dSG={s_bin_r.mean()-s_bin_s.mean():+.2f}")
        print(f"  Raw AA MBR : real={s_raw_r.mean():.2f} ({s_raw_r.mean()-s_bin_r.mean():+.2f}) | swap={s_raw_s.mean():.2f} | dSG={s_raw_r.mean()-s_raw_s.mean():+.2f}")

        P_cal = sinkhorn_log(ll, temp=t_post * 1.0, device=device)
        for lbl, imode, amode, ns, ae, lr_v in [
            ("Rigid(mbr,  20st/10ae)",       "mbr",         "rigid",  20, 10, 0.14),
            ("Rigid(pmean,24st/8ae)",        "pmean",       "rigid",  24,  8, 0.16),
            ("Rigid(blend,20st/10ae)",       "blend",       "rigid",  20, 10, 0.14),
            ("Smooth(pmean,20st/10ae)",      "pmean",       "smooth", 20, 10, 0.16),
            ("Smooth(mbr, 20st/10ae)",       "mbr",         "smooth", 20, 10, 0.12),
        ]:
            out_r, dt = run_fast_ocf_opt(P_cal[sl], mbr[sl], bin_pics, init_mode=imode, align_mode=amode, top_k=12, tail_k=4, n_steps=ns, align_every=ae, lr=lr_v, batch_rows=32, device=device, seed=42)
            out_s, _ = run_fast_ocf_opt(P_cal[perm], mbr[perm], bin_pics, init_mode=imode, align_mode=amode, top_k=12, tail_k=4, n_steps=ns, align_every=ae, lr=lr_v, batch_rows=32, device=device, seed=43)
            sr = official_ocf_score(out_r.astype(np.float32) / 255.0, gt, device=device, batch_size=64)
            ss = official_ocf_score(out_s.astype(np.float32) / 255.0, gt, device=device, batch_size=64)
            # Also compute gated combination: use opt ONLY when maxP < thresh (0.10, 0.20, 0.35)!
            g_str = []
            for th in (0.08, 0.20, 0.40):
                m_th = mp_sl < th
                r_th = np.where(m_th, sr, s_bin_r).mean()
                s_th = np.where(P_mbr[perm].max(1) < th, ss, s_bin_s).mean()
                g_str.append(f"<{th:.2f}:{r_th:.2f}({r_th-s_bin_r.mean():+.2f},dSG={(r_th-s_th)-(s_bin_r.mean()-s_bin_s.mean()):+.2f})")
            print(f"  {lbl:25s}: ALL real={sr.mean():.2f}({sr.mean()-s_bin_r.mean():+.2f}) [hit={sr[exact_hit].mean() if exact_hit.any() else 0:.1f}, miss={sr[~exact_hit].mean():.2f}] | "
                  f"swap={ss.mean():.2f} | dSG={sr.mean()-ss.mean():+.2f} | {dt/128:.3f}s/row", flush=True)
            print(f"    gated by maxP: {' | '.join(g_str)}", flush=True)


if __name__ == "__main__":
    main()
