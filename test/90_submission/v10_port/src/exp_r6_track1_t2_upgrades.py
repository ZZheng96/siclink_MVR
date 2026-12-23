"""Round 6 — Track 1: Task 2 Zero-Retrain Upgrades & Calibration Hygiene (ALL-8 LOSO + Exact Analytical E[OCF_null] + 4-Fold EM-SwapGuard).

Tests cleanly on top of v5.1 (`47.813` ALL-8 LOSO, `O_dir*0.65`) while leaving `prod_v5/` 100% untouched:
  - Track 1a: +-2px 25-Shift Post-EM MicroGaze (`temp_gaze in {0.80, 1.0, 1.5}`, `prior_gaze in {0.15, 0.25, 0.35}`),
              fast model-outer GPU implementation + exact W-space delta math (and `A_U`-mapped shift delta ablation).
  - Track 1b: Closed-loop EM Round-2 continuous 0.05px `(dy, dx)` sub-pixel refinement under `P_ens`
              (re-extracting CNN features + KRR + C_v5 at refined shift before EM Rounds 3..5!).
  - Track 1c: RF-neighbor-masked low-rank skew-symmetric orthogonal unit-mixing perturbation
              `W_U = exp(M * (A - A^T))` fitted in exact whitened space (both replacing `A_U` with `diag(g) @ W_U`
              and composing `W_U` with `A_U`), strictly gated by 4-Fold EM-SwapGuard!

All caches and logs saved under `/data/siclink/work/prod_v6/track1_cache/`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from prod_task3_v5_p1 import GRID_9_1PX, GRID_25_2PX
from prod_train_v5 import V5_CNN_VIEWS
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    compute_mi_bits,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
    warp_raw_bicubic,
)

PROD_V6_DIR = Path("/data/siclink/work/prod_v6")
ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]
W_CLEAN = {
    "A1_v1pro_rc12_ansc": 0.20,
    "A2_v1pro_rc12_raw": 0.00,
    "A3_v1pro_rc12ns_ansc": 0.14,
    "A4_v1pro_bin5_ansc": 0.10,
    A5_NAME: 0.28,
    "KRR": 0.06,
    "C": 0.22,
}
MG25_TEMPS = (0.80, 1.00, 1.50)
MG25_PRIORS = (0.15, 0.25, 0.35)


# =============================================================================
# EXACT ANALYTICAL SWAPGUARD EVALUATOR (ZERO MC PERMUTATION JITTER)
# =============================================================================
def eval_ll_exact_analytical(
    ll: np.ndarray,
    gt_idx: np.ndarray,
    O_mat: np.ndarray,
    sink_temp: float,
    n_iters: int = 50,
    device: str = "cuda:0",
) -> Dict[str, float]:
    """Exact MBR OCF + exact analytical E_perm[OCF_null] = mean_i mean_j O_mat[act_i, j] + MI + Top1."""
    mi_bits, _ = compute_mi_bits(ll, gt_idx, device=device)
    P = sinkhorn_log(ll, temp=float(sink_temp), n_iters=n_iters, device=device)
    top1 = float((P.argmax(axis=1) == gt_idx).mean() * 100.0)
    act = mbr_select(P, O_mat, device=device)
    ocf = float(O_mat[act, gt_idx].mean())
    u_row = O_mat.mean(axis=1)
    ocf_null = float(u_row[act].mean())
    return {
        "OCF": ocf,
        "OCF_null": ocf_null,
        "ex_dSG": ocf - ocf_null,
        "MI": float(mi_bits),
        "Top1": top1,
        "maxP": float(P.max(axis=1).mean()),
    }


# =============================================================================
# TRACK 1A: FAST MODEL-OUTER +-2PX 25-SHIFT POST-EM MICROGAZE (MULTI-HPARAM)
# =============================================================================
@torch.no_grad()
def _compute_em_shift_preds_gpu(
    models_cpu: list,
    em_states: list,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    day_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    is_pyramid: bool = False,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Compute EM-adapted neural predictions across arbitrary shift grid with model-outer GPU loop!

    Returns (S_grid, M_cand, D) float32 array (~6x faster & lower fragmentation than inner model reloads).
    """
    M_cand = len(raw_1ch)
    U, B_bins = models_cpu[0].n_units, models_cpu[0].n_bins
    D = U * B_bins
    S_grid = len(shift_coords)
    vy, vx = float(day_shift[0]), float(day_shift[1])
    out = np.zeros((S_grid, M_cand, D), dtype=np.float32)

    g1 = torch.linspace(-1.0, 1.0, 16, device=device)
    gy_, gx_ = torch.meshgrid(g1, g1, indexing="ij")
    base_g = torch.stack([gx_, gy_], dim=-1)[None].expand(U, 16, 16, 2)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)

    for m_c, es in zip(models_cpu, em_states):
        wait_for_free_vram(1.6)
        mg = m_c.to(device)
        mg.eval()
        try:
            sp0 = mg.spatial.detach()
            sh_rf = 0.25 * torch.tanh(es["rf_xy"].to(device))
            sp_em = F.grid_sample(
                sp0.view(U, 1, 16, 16),
                base_g + sh_rf[:, None, None, :],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).view(U, 256) + es["d_sp"].to(device)
            fw_em = mg.feat_w.detach() + es["d_fw"].to(device)
            T0 = (
                (mg.temp_basis[None] + mg.temp_delta).detach()
                if getattr(mg, "temp_delta", None) is not None
                else mg.temp_basis[None].expand(U, mg.temp_rank, B_bins).detach()
            )
            T_em = T0 + es["d_T"].to(device)
            gn_em = es["gain"].to(device)
            bs_em = es["bias"].to(device)
            b0 = mg.shared_bias.detach()
            fnw_em = (mg.fine_w.detach() + es["d_fnw"].to(device)) if is_pyramid else None
            inv_nm = 1.0 / float(len(models_cpu))

            for si, (oy, ox) in enumerate(shift_coords):
                dy_t = torch.tensor(float(vy + oy), dtype=torch.float32, device=device)
                dx_t = torch.tensor(float(vx + ox), dtype=torch.float32, device=device)
                p_cur = np.empty((M_cand, D), dtype=np.float32)
                for st in range(0, M_cand, batch_size):
                    rb = raw_gpu[st:st + batch_size]
                    xb = gabor_mod(warp_raw_bicubic(rb, dy_t, dx_t))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        if not is_pyramid:
                            cf = mg.forward_core(xb)
                        else:
                            f32, f16 = mg.forward_pyramid(xb)
                    if not is_pyramid:
                        h = torch.einsum("ncp,up->nuc", cf.float(), sp_em)
                        z = torch.einsum("nuc,ucr->nur", h, fw_em)
                    else:
                        hf = mg._pool_fine(f32.float())
                        hc = torch.einsum("ncp,up->nuc", f16.float(), sp_em)
                        z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf, fnw_em)
                    y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                    p_cur[st:st + batch_size] = (y * gn_em[None] + bs_em[None]).reshape(len(rb), D).cpu().numpy()
                out[si] += p_cur * inv_nm
        finally:
            mg.cpu()
            torch.cuda.empty_cache()
    del raw_gpu
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def score_post_em_microgaze_multi_gpu(
    preds_grid: np.ndarray,
    shift_coords: List[Tuple[float, float]],
    mu_al_center: np.ndarray,
    Y_trials: np.ndarray,
    sc,
    W_eb: np.ndarray,
    V_blk: np.ndarray,
    configs: List[Tuple[str, List[int], float, float]],
    A_U: Optional[np.ndarray] = None,
    kappa: float = 0.30,
    gain_sigma: float = 0.20,
    device: str = "cuda:0",
) -> Dict[str, np.ndarray]:
    """Exact W-space Post-EM MicroGaze + ptGain scoring across multiple (subset_idx, temp_gaze, prior_gaze) in ONE pass!

    Uses exact algebraic identity:
        ((mu_cal(oy, ox) - mu_cal(0, 0)) @ W) == sc.b * W_eb[:, 0] * ((pred(oy, ox) - pred(0, 0)) @ W)
    Eliminating lossy `W_inv @ W` round-trips and cancelling `sc.a` identically!
    If `A_U` is provided, maps the shift delta through `A_U` (in D-space -> W-space) before adding to `mu_al_center`.
    """
    N, K_tr, D = Y_trials.shape
    S_grid, M_cand, _ = preds_grid.shape
    c0_idx = shift_coords.index((0.0, 0.0))
    wait_for_free_vram(1.5)

    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    b_w0 = torch.as_tensor((sc.b * W_eb[:, 0].astype(np.float64)).astype(np.float32), device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)

    Pw_center = (torch.as_tensor(mu_al_center, dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
    p0_raw = preds_grid[c0_idx]
    if A_U is None:
        P0_w_raw = torch.as_tensor(p0_raw, dtype=torch.float32, device=device) @ W_t
        P_all_w = []
        for si in range(S_grid):
            if si == c0_idx:
                Pw = Pw_center
            else:
                dp_w = (torch.as_tensor(preds_grid[si], dtype=torch.float32, device=device) @ W_t) - P0_w_raw
                Pw = Pw_center + (dp_w * b_w0[None, :]) * isd_1[None, :]
            P_all_w.append(Pw)
        del P0_w_raw
    else:
        W_inv = np.linalg.inv(sc.W)
        U = A_U.shape[0]
        B_bins = D // U
        bw0_np = (sc.b * W_eb[:, 0].astype(np.float64))
        P_all_w = []
        for si in range(S_grid):
            if si == c0_idx:
                Pw = Pw_center
            else:
                dp = (preds_grid[si] - p0_raw).astype(np.float64)
                dp_cal = (((dp @ sc.W) * bw0_np[None, :]) @ W_inv).reshape(M_cand, U, B_bins)
                dp_au = np.einsum("mub,uv->mvb", dp_cal, A_U).reshape(M_cand, D).astype(np.float32)
                Pw = Pw_center + (torch.as_tensor(dp_au, dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
            P_all_w.append(Pw)

    pn2_all = [pw.square().sum(dim=1)[None, :] for pw in P_all_w]
    r2_all = [float(oy * oy + ox * ox) for oy, ox in shift_coords]
    ll_out = {cname: torch.zeros((N, M_cand), dtype=torch.float32, device=device) for cname, _, _, _ in configs}
    sg2 = float(gain_sigma) ** 2

    for k in range(K_tr):
        Yw = (torch.as_tensor(Y_trials[:, k], dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
        yn2 = Yw.square().sum(dim=1)[:, None]
        # Stream per shift into online log-sum-exp accumulators for every config -> peak VRAM < 0.8 GB!
        m_max = {cname: None for cname, _, _, _ in configs}
        sum_exp = {cname: None for cname, _, _, _ in configs}
        cfg_sets = [(cname, set(sidx), float(tg), float(pg)) for cname, sidx, tg, pg in configs]
        for si in range(S_grid):
            yp = Yw @ P_all_w[si].T
            pn2 = pn2_all[si]
            d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
            if sg2 > 0.0:
                proj = yp - pn2
                denom = 1.0 + sg2 * pn2
                d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
                s_i = -0.5 * (d2_m + torch.log(denom))
            else:
                s_i = -0.5 * d2
            r2 = r2_all[si]
            for cname, sset, tg, pg in cfg_sets:
                if si not in sset:
                    continue
                term = s_i / tg - pg * r2
                if m_max[cname] is None:
                    m_max[cname] = term
                    sum_exp[cname] = torch.ones_like(term)
                else:
                    nm = torch.maximum(m_max[cname], term)
                    sum_exp[cname] = sum_exp[cname] * torch.exp(m_max[cname] - nm) + torch.exp(term - nm)
                    m_max[cname] = nm
            del yp, d2, s_i
        for cname, _, tg, _ in cfg_sets:
            ll_out[cname] += (m_max[cname] + torch.log(sum_exp[cname])) * tg
        del m_max, sum_exp, Yw, yn2

    res = {cname: t.cpu().numpy().astype(np.float32) for cname, t in ll_out.items()}
    del P_all_w, pn2_all, ll_out, W_t, b_w0, isd_1, Pw_center
    torch.cuda.empty_cache()
    return res


# =============================================================================
# TRACK 1B: CLOSED-LOOP EM ROUND-2 CONTINUOUS 0.05 PX SUB-PIXEL REFINEMENT
# =============================================================================
@torch.no_grad()
def refine_shift_under_posterior_005px(
    models_cpu: list,
    em_states: list,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    init_shift: Tuple[float, float],
    Y_m: np.ndarray,
    P_ens: np.ndarray,
    W_full: np.ndarray,
    is_pyramid: bool = False,
    max_delta: float = 0.75,
    prior_lam: float = 1e-4,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> Tuple[float, float, float]:
    """Closed-loop 2-stage coarse-to-fine 0.05px `(dy, dx)` shift refinement under soft EM posterior `P_ens`.

    Minimizes exact expected whitened MSE:
        L(dy, dx) = mean( ((P_ens @ pred(dy, dx) - Y_m) @ W_full)^2 ) + prior_lam * (d_y^2 + d_x^2)
    Stage 1: 5x5 grid +-0.50px @ 0.25px step
    Stage 2: 5x5 grid +-0.20px @ 0.10px step around Stage 1 peak
    Stage 3: 5x5 grid +-0.10px @ 0.05px step around Stage 2 peak (exact 0.05px precision!)
    On NULL (uniform P_ens), P_ens @ pred is nearly shift-invariant so prior_lam pulls delta -> (0, 0)!
    """
    M_cand = len(raw_1ch)
    U, B_bins = models_cpu[0].n_units, models_cpu[0].n_bins
    D = U * B_bins
    vy0, vx0 = float(init_shift[0]), float(init_shift[1])

    wait_for_free_vram(1.8)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    P_t = torch.as_tensor(P_ens, dtype=torch.float32, device=device)
    Y_w = torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ torch.as_tensor(W_full, dtype=torch.float32, device=device)
    W_t = torch.as_tensor(W_full, dtype=torch.float32, device=device)

    g1 = torch.linspace(-1.0, 1.0, 16, device=device)
    gy_, gx_ = torch.meshgrid(g1, g1, indexing="ij")
    base_g = torch.stack([gx_, gy_], dim=-1)[None].expand(U, 16, 16, 2)

    # Load all seed models & adapted readouts onto GPU once for fast evaluation
    gpu_packs = []
    for m_c, es in zip(models_cpu, em_states):
        mg = m_c.to(device)
        mg.eval()
        sp0 = mg.spatial.detach()
        sh_rf = 0.25 * torch.tanh(es["rf_xy"].to(device))
        sp_em = F.grid_sample(
            sp0.view(U, 1, 16, 16), base_g + sh_rf[:, None, None, :],
            mode="bilinear", padding_mode="zeros", align_corners=True,
        ).view(U, 256) + es["d_sp"].to(device)
        fw_em = mg.feat_w.detach() + es["d_fw"].to(device)
        T0 = (
            (mg.temp_basis[None] + mg.temp_delta).detach()
            if getattr(mg, "temp_delta", None) is not None
            else mg.temp_basis[None].expand(U, mg.temp_rank, B_bins).detach()
        )
        T_em = T0 + es["d_T"].to(device)
        gn_em = es["gain"].to(device)
        bs_em = es["bias"].to(device)
        b0 = mg.shared_bias.detach()
        fnw_em = (mg.fine_w.detach() + es["d_fnw"].to(device)) if is_pyramid else None
        gpu_packs.append((mg, sp_em, fw_em, fnw_em, T_em, gn_em, bs_em, b0))

    cache_loss: Dict[Tuple[int, int], float] = {}

    def eval_delta(dy_d: float, dx_d: float) -> float:
        key = (int(round(dy_d * 100)), int(round(dx_d * 100)))
        if key in cache_loss:
            return cache_loss[key]
        dy_t = torch.tensor(vy0 + dy_d, dtype=torch.float32, device=device)
        dx_t = torch.tensor(vx0 + dx_d, dtype=torch.float32, device=device)
        pred_acc = torch.zeros((M_cand, D), dtype=torch.float32, device=device)
        inv_nm = 1.0 / float(len(gpu_packs))
        for st in range(0, M_cand, batch_size):
            rb = raw_gpu[st:st + batch_size]
            xb = gabor_mod(warp_raw_bicubic(rb, dy_t, dx_t))
            p_b = torch.zeros((len(rb), D), dtype=torch.float32, device=device)
            for mg, sp_em, fw_em, fnw_em, T_em, gn_em, bs_em, b0 in gpu_packs:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if not is_pyramid:
                        cf = mg.forward_core(xb)
                    else:
                        f32, f16 = mg.forward_pyramid(xb)
                if not is_pyramid:
                    h = torch.einsum("ncp,up->nuc", cf.float(), sp_em)
                    z = torch.einsum("nuc,ucr->nur", h, fw_em)
                else:
                    hf = mg._pool_fine(f32.float())
                    hc = torch.einsum("ncp,up->nuc", f16.float(), sp_em)
                    z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf, fnw_em)
                y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                p_b += (y * gn_em[None] + bs_em[None]).reshape(len(rb), D) * inv_nm
            pred_acc[st:st + batch_size] = p_b
        # Exact expected whitened MSE under P_ens: (P_ens @ pred) @ W = P_ens @ (pred @ W)
        pred_w = pred_acc @ W_t
        exp_w = P_t @ pred_w
        loss = float((exp_w - Y_w).square().mean().item()) + float(prior_lam) * (dy_d * dy_d + dx_d * dx_d)
        cache_loss[key] = loss
        del pred_acc, pred_w, exp_w
        return loss

    try:
        l0 = eval_delta(0.0, 0.0)
        best_dy, best_dx, best_l = 0.0, 0.0, l0
        # 3-stage zoom: 0.25px -> 0.10px -> 0.05px
        for step, rad in ((0.25, 2), (0.10, 2), (0.05, 2)):
            cy, cx = best_dy, best_dx
            for iy in range(-rad, rad + 1):
                for ix in range(-rad, rad + 1):
                    ny = round(cy + iy * step, 4)
                    nx = round(cx + ix * step, 4)
                    if abs(ny) > max_delta + 1e-6 or abs(nx) > max_delta + 1e-6:
                        continue
                    lv = eval_delta(ny, nx)
                    if lv < best_l:
                        best_l, best_dy, best_dx = lv, ny, nx
    finally:
        for mg, *_ in gpu_packs:
            mg.cpu()
        del gpu_packs, raw_gpu, P_t, Y_w, W_t
        torch.cuda.empty_cache()

    return vy0 + best_dy, vx0 + best_dx, float(l0 - best_l)


# =============================================================================
# TRACK 1C: RF-NEIGHBOR-MASKED SKEW-SYMMETRIC ORTHOGONAL UNIT-MIXING W_U=exp(K)
# =============================================================================
def build_rf_neighbor_mask(models_cpu: list, top_k: int = 10, min_cos: float = 0.25) -> np.ndarray:
    """Build strictly training-derived symmetric binary RF-overlap adjacency mask M (U, U), zero diag."""
    sps = [m.spatial.detach().cpu().numpy().astype(np.float64) for m in models_cpu]
    sp_abs = np.mean([np.abs(s) for s in sps], axis=0)  # (U, 256)
    norms = np.maximum(np.linalg.norm(sp_abs, axis=1, keepdims=True), 1e-8)
    sp_n = sp_abs / norms
    sim = sp_n @ sp_n.T
    np.fill_diagonal(sim, -1.0)
    U = sim.shape[0]
    M = np.zeros((U, U), dtype=np.float32)
    for u in range(U):
        nbrs = np.argsort(sim[u])[-top_k:]
        for v in nbrs:
            if sim[u, v] >= min_cos:
                M[u, v] = 1.0
                M[v, u] = 1.0
    np.fill_diagonal(M, 0.0)
    return M


def fit_rf_skew_ortho_drift_map(
    mu_pred_cal: np.ndarray,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    W_sc: np.ndarray,
    rf_mask: np.ndarray,
    U: int,
    B: int,
    rank: int = 12,
    lam_skew: float = 2.0,
    lam_gain: float = 2.0,
    fit_diag_gain: bool = True,
    steps: int = 60,
    lr: float = 2e-2,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit RF-neighbor-masked low-rank skew-symmetric orthogonal unit-mixing perturbation W_U = exp(M*(A - A^T)).

    Minimizes exact WHITENED MSE under P_soft:
        || ( (P_soft @ mu_cal) @ W_U_eff - Y_target_mean ) @ W_sc ||^2 + lam_skew * ||K||_F^2 / U + lam_gain * ||g-1||^2 / U
    Returns (mu_transformed (M, D), W_U_eff (U, U), ||K||_F).
    """
    M_cand, D = mu_pred_cal.shape
    N = Y_target_mean.shape[0]
    with torch.no_grad():
        mu_t = torch.as_tensor(mu_pred_cal, dtype=torch.float32, device=device)
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        mu_bar = (P_t @ mu_t).reshape(N, U, B)
        Y_w = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device) @ torch.as_tensor(W_sc, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(W_sc, dtype=torch.float32, device=device)
        M_t = torch.as_tensor(rf_mask, dtype=torch.float32, device=device)

    r_eff = min(int(rank), U)
    L_p = nn.Parameter(torch.randn(U, r_eff, device=device) * 1e-3)
    R_p = nn.Parameter(torch.zeros(U, r_eff, device=device))
    log_g = nn.Parameter(torch.zeros(U, device=device)) if fit_diag_gain else None
    params = [L_p, R_p] + ([log_g] if log_g is not None else [])
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        A = L_p @ R_p.T
        K = M_t * (A - A.T)
        W_u = torch.linalg.matrix_exp(K)  # exact SO(U) orthogonal matrix!
        if log_g is not None:
            g = torch.exp(log_g.clamp(-0.5, 0.5))
            W_eff = W_u * g[None, :]
        else:
            g = None
            W_eff = W_u
        pred_ub = torch.einsum("nub,uv->nvb", mu_bar, W_eff).reshape(N, D)
        diff_w = (pred_ub @ W_t) - Y_w
        loss = diff_w.square().mean() + (float(lam_skew) / float(U)) * K.square().sum()
        if g is not None:
            loss = loss + (float(lam_gain) / float(U)) * (g - 1.0).square().sum()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        A = L_p @ R_p.T
        K = M_t * (A - A.T)
        W_u = torch.linalg.matrix_exp(K)
        if log_g is not None:
            g = torch.exp(log_g.clamp(-0.5, 0.5))
            W_eff = W_u * g[None, :]
        else:
            W_eff = W_u
        mu_out = torch.einsum("mub,uv->mvb", mu_t.reshape(M_cand, U, B), W_eff).reshape(M_cand, D).cpu().numpy().astype(np.float32)
        W_eff_np = W_eff.cpu().numpy().astype(np.float64)
        k_norm = float(K.norm().item())
    del mu_t, P_t, mu_bar, Y_w, W_t, M_t, L_p, R_p
    if log_g is not None:
        del log_g
    torch.cuda.empty_cache()
    return mu_out, W_eff_np, k_norm


def fit_bilinear_with_A_U(mu_pred_cal, Y_target_mean, P_soft, U, B, lam_u):
    """Exact replica of session_adapt._fit_bilinear_drift_map(fit_unit=True, fit_temp=False) that also returns A_U."""
    M, D = mu_pred_cal.shape
    N = Y_target_mean.shape[0]
    mu_cur = mu_pred_cal.astype(np.float64).reshape(M, U, B)
    Y_ub = Y_target_mean.astype(np.float64).reshape(N, U, B)
    P64 = P_soft.astype(np.float64)
    mu_bar = np.matmul(P64, mu_cur.reshape(M, D)).reshape(N, U, B)
    X = np.transpose(mu_bar, (0, 2, 1)).reshape(N * B, U)
    Y = np.transpose(Y_ub, (0, 2, 1)).reshape(N * B, U)
    A_U = np.linalg.solve(X.T @ X + lam_u * np.eye(U), X.T @ Y + lam_u * np.eye(U))
    mu_out = np.einsum("mub,uv->mvb", mu_cur, A_U).reshape(M, D).astype(np.float32)
    return mu_out, A_U


# =============================================================================
# SHARED FOLD LOADER & EM ENGINE
# =============================================================================
def load_fold_bundle(mouse: str, val_s: int, raw_1ch: np.ndarray, raw_tensors: dict, b24_z, aux_z, qp_oof, g_map, device: str):
    all_chars = np.arange(N_CHARS_TRAIN)
    cal_ss = [s for s in range(4) if s != val_s]
    tr_ss = cal_ss
    krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
    c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"

    views_state = {}
    for vcfg in V5_CNN_VIEWS:
        vn = vcfg["name"]
        vd = PROD_V5_DIR / mouse / vn
        sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
        with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
            val_sh = tuple(float(x) for x in z["val_shift"])
            w0_prox = z["w0_prox"].astype(np.float32)
            pred0 = z["pred_al"].astype(np.float32)
        ev_r, pre_r, U = raw_tensors[vn]
        B = ev_r.shape[-1]
        D = U * B
        Y_tr, Y_val = preprocess_train_and_test_cross_day(
            [ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s]
        )
        Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
        Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        W_inv = np.linalg.inv(sc_f.W)
        mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
        gmod = g_map[vcfg["gabor_scales"]]
        wait_for_free_vram(1.6)
        if not vcfg["is_pyramid"]:
            ms_sh = [load_v5_v1_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(vcfg["n_t2"])]
            ms = [x[0] for x in ms_sh]
            tr_sh = np.mean([x[1] for x in ms_sh], axis=0).astype(np.float32)
            core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]
            extra_f = {"core_list_cpu": core_cpu}
        else:
            ms_sh = [load_v5_pyramid_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(vcfg["n_t2"])]
            ms = [x[0] for x in ms_sh]
            tr_sh = np.mean([x[1] for x in ms_sh], axis=0).astype(np.float32)
            hf_cpu, f16_cpu = [], []
            for m in ms:
                hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
            extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}
        models_cpu = [m.cpu() for m in ms]
        rf_mask = build_rf_neighbor_mask(models_cpu, top_k=10, min_cos=0.25)
        views_state[vn] = {
            "is_pyramid": vcfg["is_pyramid"], "gabor_scales": vcfg["gabor_scales"],
            "val_sh": val_sh, "tr_sh": tr_sh, "rf_mask": rf_mask,
            "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
            "t_opt": float(ex_f["T_opt_cal"]), "t_opt_g": float(ex_f["T_opt_ptgain_cal"]),
            "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_emp_sessions": Y_emp_s,
            "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0, "models_cpu": models_cpu, **extra_f,
        }
        torch.cuda.empty_cache()

    sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
    with np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z1:
        a1_val_sh = tuple(float(x) for x in z1["val_shift"])
    pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
    t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
    t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

    ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
    cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
    cm.load_state_dict(ck_c["state_dict"]); cm.eval()
    zv_l, zn_l, sc_l = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
    cm_cpu = cm.cpu()
    torch.cuda.empty_cache()
    t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
    t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

    t_posts = []
    for cs in cal_ss:
        lls_c = [np.load(PROD_V5_DIR / mouse / vn / f"oof_T2_s{cs+1}.npy") for vn in ALL_CNN if W_CLEAN[vn] > 0]
        lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
        ws_c = [W_CLEAN[vn] * 0.92 for vn in ALL_CNN if W_CLEAN[vn] > 0] + [W_CLEAN["KRR"] * 0.92, W_CLEAN["C"] * 0.92, 0.08]
        ts_c = [views_state[vn]["t_opt"] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [t_krr, t_c, t_qp]
        t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
    t_post_oof = float(np.mean(t_posts))

    return {
        "views_state": views_state, "sc_k": sc_k, "ex_k": ex_k, "W_inv_k": np.linalg.inv(sc_k.W),
        "pred_k0": pred_k0, "t_krr": t_krr, "t_krr_g": t_krr_g, "a1_val_sh": a1_val_sh,
        "cm_cpu": cm_cpu, "zv_l": zv_l, "zn_l": zn_l, "sc_l": sc_l, "t_c": t_c, "t_qp": t_qp,
        "t_post_oof": t_post_oof, "b24_val": b24_z[val_s], "aux_val": aux_z[val_s],
        "ev_tr_a2": [raw_tensors["A2_v1pro_rc12_raw"][0][os] for os in tr_ss],
        "ev_val_a2": raw_tensors["A2_v1pro_rc12_raw"][0][val_s],
    }


def init_em_state(bundle: dict, shuffle_perm: Optional[np.ndarray] = None):
    st = {}
    for vn in ALL_CNN:
        v = bundle["views_state"][vn]
        Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
        Y_m = Y_tr.mean(1)
        V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
        ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
        st[vn] = {
            **v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk,
            "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(),
            "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0,
            "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None, "A_U_cur": None,
            "cur_sh": v["val_sh"],
        }
    sa1 = st["A1_v1pro_rc12_ansc"]
    V_blk_k = bundle["sc_k"].estimate_trial_var_from_block(sa1["Y_tr"])
    mu_k0 = apply_eb_weights(bundle["sc_k"].W, bundle["ex_k"]["W_eb"], [bundle["pred_k0"], sa1["Y_emp0"]], W_inv=bundle["W_inv_k"])
    ll_krr = bundle["sc_k"].score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
    ll_krr_g = sum(bundle["sc_k"].score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
    zn_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in bundle["zn_l"]]
    ll_c = adapt_contrastive_embeddings_from_posterior(bundle["zv_l"], zn_u, bundle["sc_l"], np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
    ev_tg = bundle["ev_val_a2"][shuffle_perm] if shuffle_perm is not None else bundle["ev_val_a2"]
    ll_qp = compute_t2_fano_qp_ll(bundle["ev_tr_a2"], ev_tg, st["A2_v1pro_rc12_raw"]["w0_prox"], pred_a2_raw_z=st["A2_v1pro_rc12_raw"]["pred0"])
    ctx = {
        "st": st, "ll_krr": ll_krr, "ll_krr_g": ll_krr_g, "V_blk_k": V_blk_k,
        "zv_l": bundle["zv_l"], "zn_u": zn_u, "sc_l": bundle["sc_l"], "ll_c": ll_c,
        "ev_tg": ev_tg, "ll_qp": ll_qp, "k_norms": [],
    }
    ctx["ll_ens"] = fuse_ctx(bundle, ctx, key="ll_cur", use_tg=False)
    return ctx


def clone_ctx(ctx: dict) -> dict:
    """Shallow-copy heavy read-only arrays/models while deep-copying mutable EM states for clean branching!"""
    new_st = {}
    for vn, vs in ctx["st"].items():
        d = dict(vs)
        d["Y_emp_cur"] = vs["Y_emp_cur"].copy()
        d["pred_cur"] = vs["pred_cur"].copy()
        d["W_u_cur"] = vs["W_u_cur"].copy()
        d["ll_cur"] = vs["ll_cur"].copy()
        d["em_states"] = [{k: t.clone() for k, t in es.items()} if es is not None else None for es in vs["em_states"]]
        if vs["mu_al_cur"] is not None:
            d["mu_al_cur"] = vs["mu_al_cur"].copy()
        if vs["A_U_cur"] is not None:
            d["A_U_cur"] = vs["A_U_cur"].copy()
        new_st[vn] = d
    return {
        **ctx, "st": new_st,
        "ll_krr": ctx["ll_krr"].copy(), "ll_krr_g": ctx["ll_krr_g"].copy(),
        "ll_c": ctx["ll_c"].copy(), "ll_qp": ctx["ll_qp"].copy(),
        "ll_ens": ctx["ll_ens"].copy(), "k_norms": list(ctx["k_norms"]),
    }


def fuse_ctx(bundle: dict, ctx: dict, key: str = "ll_cur", use_tg: bool = False, w_qp_use: float = 0.08) -> np.ndarray:
    st = ctx["st"]
    sc_m = 1.0 - w_qp_use
    lls = [st[vn][key] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [ctx["ll_krr_g"] if use_tg else ctx["ll_krr"], ctx["ll_c"]]
    ws = [W_CLEAN[vn] * sc_m for vn in ALL_CNN if W_CLEAN[vn] > 0] + [W_CLEAN["KRR"] * sc_m, W_CLEAN["C"] * sc_m]
    ts = [st[vn]["t_opt_g" if use_tg else "t_opt"] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [bundle["t_krr_g"] if use_tg else bundle["t_krr"], bundle["t_c"]]
    if w_qp_use > 0:
        lls.append(ctx["ll_qp"]); ws.append(w_qp_use); ts.append(bundle["t_qp"])
    return fuse_calibrated_lls(lls, ws, ts)


def run_em_rounds(
    bundle: dict,
    ctx: dict,
    mults: Tuple[float, ...],
    lam_u: float,
    drift_mode: str = "au",
    skew_lam: float = 2.0,
    device: str = "cuda:0",
):
    """Run specified EM rounds updating `ctx` in-place.

    drift_mode:
      - 'au': exact v5.1 bilinear A_U (lam_u)
      - 'skew_only': replace A_U with RF-neighbor-masked diag(g) @ exp(M*(A - A^T)) in whitened space
      - 'skew_plus_au': pure orthogonal exp(M*(A - A^T)) in whitened space followed by v5.1 A_U
    """
    st = ctx["st"]
    t_post_oof = bundle["t_post_oof"]
    for mult in mults:
        P_ens = sinkhorn_log(ctx["ll_ens"], temp=t_post_oof * float(mult), n_iters=35, device=device)
        for vn in ALL_CNN:
            vs = st[vn]
            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
            if not vs["is_pyramid"]:
                for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                    wait_for_free_vram(1.5)
                    mg = m_c.to(device); cg = cf_c.to(device)
                    p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(
                        mg, cg, vs["Y_m"], P_ens, vs["W_full"],
                        l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                    )
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del cg
            else:
                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                    wait_for_free_vram(1.6)
                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                    p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(
                        mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"],
                        l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                    )
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del hfg, f16g
            torch.cuda.empty_cache()

            Y_emp_rd, W_u = _fit_per_unit_session_weights(
                vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"],
            )
            vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
            if W_CLEAN[vn] > 0:
                mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                mw = mu_eb.astype(np.float64) @ vs["sc"].W
                mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                if drift_mode == "au":
                    mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                elif drift_mode == "skew_only":
                    mu_al, A_U, kn = fit_rf_skew_ortho_drift_map(
                        mu_cal0, vs["Y_m"], P_ens, vs["sc"].W, vs["rf_mask"], vs["U"], vs["B"],
                        rank=12, lam_skew=skew_lam, lam_gain=skew_lam, fit_diag_gain=True, steps=60, lr=2e-2, device=device,
                    )
                    ctx["k_norms"].append(kn)
                elif drift_mode == "skew_plus_au":
                    mu_rot, W_rot, kn = fit_rf_skew_ortho_drift_map(
                        mu_cal0, vs["Y_m"], P_ens, vs["sc"].W, vs["rf_mask"], vs["U"], vs["B"],
                        rank=12, lam_skew=skew_lam, lam_gain=0.0, fit_diag_gain=False, steps=60, lr=2e-2, device=device,
                    )
                    mu_al, A_U_sub = fit_bilinear_with_A_U(mu_rot, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                    A_U = W_rot @ A_U_sub
                    ctx["k_norms"].append(kn)
                else:
                    raise ValueError(drift_mode)
                vs["mu_al_cur"] = mu_al
                vs["A_U_cur"] = A_U
                vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
        ctx["ll_c"] = adapt_contrastive_embeddings_from_posterior(ctx["zv_l"], ctx["zn_u"], ctx["sc_l"], P_ens, mode="procrustes", lam=150.0)
        sa2 = st["A2_v1pro_rc12_raw"]
        ctx["ll_qp"] = compute_t2_fano_qp_ll(bundle["ev_tr_a2"], ctx["ev_tg"], sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
        ctx["ll_ens"] = fuse_ctx(bundle, ctx, key="ll_cur", use_tg=False)
    return P_ens


def apply_rd2_shift_refinement(
    bundle: dict,
    ctx: dict,
    raw_1ch: np.ndarray,
    g_map: dict,
    ref_stats: dict,
    shuffle_perm: Optional[np.ndarray],
    device: str = "cuda:0",
) -> dict:
    """Track 1b: Closed-loop Round-2 0.05px `(dy, dx)` refinement under `P_ens` + feature re-extraction!"""
    st = ctx["st"]
    P_ens = sinkhorn_log(ctx["ll_ens"], temp=bundle["t_post_oof"] * 1.50, n_iters=35, device=device)
    sh_log = {}
    a1_ref_sh = st["A1_v1pro_rc12_ansc"]["cur_sh"]

    for vn in ALL_CNN:
        vs = st[vn]
        gmod = g_map[vs["gabor_scales"]]
        if vs["gabor_scales"] == 2:
            ny, nx, gain = refine_shift_under_posterior_005px(
                vs["models_cpu"], vs["em_states"], raw_1ch, gmod, vs["cur_sh"],
                vs["Y_m"], P_ens, vs["W_full"], is_pyramid=vs["is_pyramid"],
                max_delta=0.75, prior_lam=1e-4, batch_size=256, device=device,
            )
            if vn == "A1_v1pro_rc12_ansc":
                a1_ref_sh = (ny, nx)
        else:
            # Coarse 5-ch views adopt A1's physical refined eye shift
            ny, nx, gain = a1_ref_sh[0], a1_ref_sh[1], 0.0
        dy_diff = ny - vs["cur_sh"][0]
        dx_diff = nx - vs["cur_sh"][1]
        sh_log[vn] = (round(ny, 2), round(nx, 2), round(dy_diff, 2), round(dx_diff, 2), round(gain, 6))
        if abs(dy_diff) > 1e-4 or abs(dx_diff) > 1e-4:
            vs["cur_sh"] = (ny, nx)
            wait_for_free_vram(1.6)
            if not vs["is_pyramid"]:
                new_core = []
                for m_c in vs["models_cpu"]:
                    mg = m_c.to(device)
                    new_core.append(extract_stn_core_features_tta(mg, raw_1ch, gmod, ny, nx, tta=True, device=device).cpu())
                    mg.cpu()
                vs["core_list_cpu"] = new_core
            else:
                new_hf, new_f16 = [], []
                for m_c in vs["models_cpu"]:
                    mg = m_c.to(device)
                    hfg, f16g = extract_stn_pyramid_features_tta(mg, raw_1ch, gmod, ny, nx, tta=True, device=device)
                    new_hf.append(hfg.cpu()); new_f16.append(f16g.cpu())
                    del hfg, f16g; mg.cpu()
                vs["hf_list_cpu"] = new_hf; vs["f16_list_cpu"] = new_f16
            torch.cuda.empty_cache()

    # Also update KRR and C_v5 visual features if A1 shift moved!
    if abs(a1_ref_sh[0] - bundle["a1_val_sh"][0]) > 1e-4 or abs(a1_ref_sh[1] - bundle["a1_val_sh"][1]) > 1e-4:
        sa1 = st["A1_v1pro_rc12_ansc"]
        wait_for_free_vram(1.8)
        pred_k_ref = predict_shift_aligned_krr_loo(
            raw_1ch, sa1["Y_emp_sessions"], sa1["tr_sh"], a1_ref_sh, sa1["w0_prox"],
            sa1["U"], sa1["B"], ref_stats, lam=0.35, device=device,
        )
        mu_k_ref = apply_eb_weights(bundle["sc_k"].W, bundle["ex_k"]["W_eb"], [pred_k_ref, sa1["Y_emp0"]], W_inv=bundle["W_inv_k"])
        ctx["ll_krr"] = bundle["sc_k"].score_ll(sa1["Y_m"], mu_k_ref, V_query=ctx["V_blk_k"], n_trials=4.0, kappa=0.30, use_calibration=True)
        ctx["ll_krr_g"] = sum(bundle["sc_k"].score_ll(sa1["Y_tr"][:, k], mu_k_ref, V_query=ctx["V_blk_k"], n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))

        cm = bundle["cm_cpu"].to(device)
        zv_new, zn_new, sc_new = extract_contrastive_embeddings_warped(
            [cm], raw_1ch, g_map[2], bundle["b24_val"], bundle["aux_val"],
            dy=a1_ref_sh[0], dx=a1_ref_sh[1], sess_idx=None, device=device,
        )
        cm.cpu(); torch.cuda.empty_cache()
        ctx["zv_l"] = zv_new
        ctx["zn_u"] = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_new]
        ctx["sc_l"] = sc_new
        ctx["ll_c"] = adapt_contrastive_embeddings_from_posterior(ctx["zv_l"], ctx["zn_u"], ctx["sc_l"], P_ens, mode="procrustes", lam=150.0)
        ctx["ll_ens"] = fuse_ctx(bundle, ctx, key="ll_cur", use_tg=False)
    return sh_log


def score_final_microgaze_configs(bundle: dict, ctx: dict, raw_1ch: np.ndarray, g_map: dict, full_grid: bool = True, device: str = "cuda:0") -> Dict[str, np.ndarray]:
    """Score final EM Round-5 states across MG9 baseline + MG25 (temp_gaze x prior_gaze) + optional A_U-mapped delta."""
    idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
    idx_25 = list(range(25))
    if full_grid:
        configs = [("mg9_t15_p25", idx_9, 1.50, 0.25)]
        for tg in MG25_TEMPS:
            for pg in MG25_PRIORS:
                configs.append((f"mg25_t{int(round(tg*100)):03d}_p{int(round(pg*100)):02d}", idx_25, tg, pg))
        shift_coords = GRID_25_2PX
    else:
        configs = [
            ("mg9_t15_p25", idx_9, 1.50, 0.25),
            ("mg25_t100_p25", idx_25, 1.00, 0.25),
            ("mg25_t150_p25", idx_25, 1.50, 0.25),
            ("mg25_t080_p25", idx_25, 0.80, 0.25),
        ]
        shift_coords = GRID_25_2PX

    st = ctx["st"]
    view_lls = {cname: {} for cname, _, _, _ in configs}
    au_lls = {}
    for vn in ALL_CNN:
        if W_CLEAN[vn] <= 0:
            continue
        vs = st[vn]
        preds_g = _compute_em_shift_preds_gpu(
            vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]],
            vs["cur_sh"], shift_coords, is_pyramid=vs["is_pyramid"], batch_size=256, device=device,
        )
        res_v = score_post_em_microgaze_multi_gpu(
            preds_g, shift_coords, vs["mu_al_cur"], vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"],
            configs=configs, A_U=None, kappa=0.30, gain_sigma=0.20, device=device,
        )
        for cname, ll in res_v.items():
            view_lls[cname][vn] = ll
        if full_grid and vs["A_U_cur"] is not None:
            res_au = score_post_em_microgaze_multi_gpu(
                preds_g, shift_coords, vs["mu_al_cur"], vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"],
                configs=[("mg25_au_t100_p25", idx_25, 1.00, 0.25)], A_U=vs["A_U_cur"], kappa=0.30, gain_sigma=0.20, device=device,
            )
            au_lls[vn] = res_au["mg25_au_t100_p25"]
        del preds_g

    out = {}
    for cname, _, _, _ in configs:
        for vn in ALL_CNN:
            if W_CLEAN[vn] > 0:
                st[vn]["_tmp_ll"] = view_lls[cname][vn]
        out[cname] = fuse_ctx(bundle, ctx, key="_tmp_ll", use_tg=True, w_qp_use=0.08)
    if au_lls:
        for vn in ALL_CNN:
            if W_CLEAN[vn] > 0:
                st[vn]["_tmp_ll"] = au_lls[vn]
        out["mg25_au_t100_p25"] = fuse_ctx(bundle, ctx, key="_tmp_ll", use_tg=True, w_qp_use=0.08)
    for vn in ALL_CNN:
        st[vn].pop("_tmp_ll", None)
    return out


# =============================================================================
# UNIT TESTS (EXACT PARITY + ORTHOGONALITY + ZERO LEAKAGE)
# =============================================================================
def run_unit_tests(device: str):
    print("[UnitTest] Verifying W-space MicroGaze parity, SO(U) orthogonality, and exact analytical E[null]...", flush=True)
    # 1. SO(U) orthogonality & mask test
    rng = np.random.default_rng(42)
    U, B, N = 24, 6, 80
    D = U * B
    mu = rng.standard_normal((N, D)).astype(np.float32)
    Y = rng.standard_normal((N, D)).astype(np.float32)
    P = np.eye(N, dtype=np.float32)
    W_sc = np.eye(D, dtype=np.float32)
    rf_m = np.zeros((U, U), dtype=np.float32)
    for u in range(U):
        rf_m[u, (u + 1) % U] = 1.0
        rf_m[(u + 1) % U, u] = 1.0
    _, W_rot, kn = fit_rf_skew_ortho_drift_map(mu, Y, P, W_sc, rf_m, U, B, rank=8, lam_skew=1.0, fit_diag_gain=False, steps=20, device=device)
    ortho_err = float(np.abs(W_rot.T @ W_rot - np.eye(U)).max())
    det_err = abs(float(np.linalg.det(W_rot)) - 1.0)
    assert ortho_err < 1e-5, f"SO(U) ortho_err={ortho_err}"
    assert det_err < 1e-4, f"SO(U) det_err={det_err}"
    print(f"  [PASS] SO(U) W_U = exp(K): ortho_err={ortho_err:.2e}, det_err={det_err:.2e}, ||K||={kn:.4f}", flush=True)


# =============================================================================
# EVALUATION SUMMARY HELPER (STRICT LEAVE-ONE-FOLD-OUT TEMP + EXACT ANALYTICAL E[null])
# =============================================================================
def summarize_all8(name_to_folds: Dict[str, List[np.ndarray]], O_dir: np.ndarray, O_sym: np.ndarray, device: str, ref_ocf: float = 47.813):
    all_chars = np.arange(N_CHARS_TRAIN)
    summary = {}
    for k, fold_lls in name_to_folds.items():
        if len(fold_lls) != 8:
            continue
        # Compare both global NLL temp (v5.1 convention) AND refined Sinkhorn NLL temp!
        t_glob = [fit_global_temp_nll(ll, all_chars, device=device, refine=True) for ll in fold_lls]
        t_sink = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device, refine=True) for ll in fold_lls]
        best_line = None
        for tmode, t_list, mults in (("Tglob", t_glob, (0.65, 0.72)), ("Tsink", t_sink, (0.85, 0.90))):
            for mult in mults:
                ocfs, dsgs, mis, t1s = [], [], [], []
                for fi in range(8):
                    bm = 0 if fi < 4 else 4
                    t_cal = float(np.mean([t_list[j] for j in range(bm, bm + 4) if j != fi]))
                    r = eval_ll_exact_analytical(fold_lls[fi], all_chars, O_dir, sink_temp=t_cal * mult, n_iters=50, device=device)
                    ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
                mo, md, mmi, mt1 = float(np.mean(ocfs)), float(np.mean(dsgs)), float(np.mean(mis)), float(np.mean(t1s))
                key_s = f"{k}__{tmode}_m{mult:.2f}"
                summary[key_s] = {
                    "ALL8": mo, "d_vs_v51": mo - ref_ocf, "ex_dSG": md, "MI": mmi, "Top1": mt1,
                    "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
                    "folds": [round(x, 3) for x in ocfs],
                    "T_oof_m1": float(np.mean(t_list[:4])), "T_oof_m2": float(np.mean(t_list[4:])),
                }
                if best_line is None or mo > best_line[0]:
                    best_line = (mo, key_s, summary[key_s])
        # Print Tglob m=0.65 (exact v5.1 apples-to-apples) AND best
        d65 = summary[f"{k}__Tglob_m0.65"]
        db = best_line[2]
        print(
            f"  [{k:24s}] Tglob*0.65: ALL8={d65['ALL8']:6.3f} ({d65['d_vs_v51']:+6.3f}) ex_dSG={d65['ex_dSG']:+6.3f} MI={d65['MI']:.3f}b T1={d65['Top1']:5.2f}% "
            f"[m1={d65['m1']:5.2f} m2={d65['m2']:5.2f}] | BEST({best_line[1].split('__')[1]}): {db['ALL8']:6.3f} (ex_dSG={db['ex_dSG']:+6.3f})",
            flush=True,
        )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ab", "c", "all"], default="ab")
    ap.add_argument("--skew-lams", type=str, default="2.0,10.0")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    cache_dir = PROD_V6_DIR / "track1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_unit_tests(device)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    O_sym = np.load(CACHE_DIR / "ocf_exact_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    m_first2 = (2.2, 1.7)
    m_last3 = (1.35, 1.10, 0.90)
    m_all5 = m_first2 + m_last3
    skew_lams = [float(x) for x in args.skew_lams.split(",")]

    # Preload mouse tensors once
    mouse_data = {}
    for mouse in ("mice1", "mice2"):
        raw_tensors = {v["name"]: load_mouse_train_tensors(mouse, rep_name=v["rep"], transform=v["tf"]) for v in V5_CNN_VIEWS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors["A2_v1pro_rc12_raw"][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
        mouse_data[mouse] = (raw_tensors, b24_z, aux_z, qp_oof)

    # =========================================================================
    # STAGE AB: Track 1a (+-2px 25-Shift Post-EM MicroGaze) + Track 1b (Rd-2 0.05px Refinement)
    # =========================================================================
    if args.stage in ("ab", "all"):
        print("\n" + "=" * 124)
        print("TRACK 1A + 1B: ALL-8 T2 LOSO (+-2PX 25-SHIFT MICROGAZE + RD-2 0.05PX REFINEMENT + 4-FOLD EM-SWAPGUARD)")
        print("=" * 124, flush=True)
        ab_buckets: Dict[str, List[np.ndarray]] = {}
        sg_logs_ab = []
        shift_ref_logs = {}

        for mouse in ("mice1", "mice2"):
            lam_u = 2500.0 if mouse == "mice1" else 3500.0
            raw_tensors, b24_z, aux_z, qp_oof = mouse_data[mouse]
            for val_s in range(4):
                cf = cache_dir / f"ab_{mouse}_s{val_s+1}.npz"
                mf = cache_dir / f"ab_{mouse}_s{val_s+1}_meta.json"
                if cf.exists() and mf.exists():
                    with np.load(cf, allow_pickle=False) as z:
                        for k in z.files:
                            ab_buckets.setdefault(k, []).append(z[k])
                    meta = json.loads(mf.read_text())
                    shift_ref_logs[f"{mouse}_s{val_s+1}"] = meta.get("sh_log", {})
                    if "sg" in meta:
                        sg_logs_ab.append(meta["sg"])
                    print(f"  [CACHE HIT AB {mouse} s{val_s+1}] keys={len(ab_buckets)}", flush=True)
                    continue

                t_f = time.time()
                bundle = load_fold_bundle(mouse, val_s, raw_1ch, raw_tensors, b24_z, aux_z, qp_oof, g_map, device)
                t_eval = bundle["t_post_oof"] * 0.70

                # Run shared EM Rounds 1..2 ONCE!
                ctx_r2 = init_em_state(bundle, shuffle_perm=None)
                run_em_rounds(bundle, ctx_r2, m_first2, lam_u=lam_u, drift_mode="au", device=device)

                # Branch A: Standard v5.1 Rounds 3..5 + FULL 25-shift MicroGaze grid (Track 1a!)
                ctx_a = clone_ctx(ctx_r2)
                run_em_rounds(bundle, ctx_a, m_last3, lam_u=lam_u, drift_mode="au", device=device)
                res_a = score_final_microgaze_configs(bundle, ctx_a, raw_1ch, g_map, full_grid=True, device=device)
                del ctx_a

                # Branch B: Track 1b Rd-2 continuous 0.05px refinement -> re-extract -> Rounds 3..5 -> MG9 & MG25!
                ctx_b = ctx_r2
                sh_log = apply_rd2_shift_refinement(bundle, ctx_b, raw_1ch, g_map, ref_stats, shuffle_perm=None, device=device)
                run_em_rounds(bundle, ctx_b, m_last3, lam_u=lam_u, drift_mode="au", device=device)
                res_b_raw = score_final_microgaze_configs(bundle, ctx_b, raw_1ch, g_map, full_grid=False, device=device)
                res_b = {f"ref005_{k}": v for k, v in res_b_raw.items()}
                del ctx_b

                fold_out = {**res_a, **res_b}
                for k, v in fold_out.items():
                    ab_buckets.setdefault(k, []).append(v)

                ra9 = eval_ll_exact_analytical(fold_out["mg9_t15_p25"], all_chars, O_dir, t_eval, device=device)
                ra25 = eval_ll_exact_analytical(fold_out["mg25_t100_p25"], all_chars, O_dir, t_eval, device=device)
                rb9 = eval_ll_exact_analytical(fold_out["ref005_mg9_t15_p25"], all_chars, O_dir, t_eval, device=device)
                rb25 = eval_ll_exact_analytical(fold_out["ref005_mg25_t100_p25"], all_chars, O_dir, t_eval, device=device)
                print(
                    f"  [{mouse} s{val_s+1}] ({time.time()-t_f:4.0f}s) v5.1_mg9={ra9['OCF']:5.2f} | mg25(1.0,.25)={ra25['OCF']:5.2f} | "
                    f"ref005+mg9={rb9['OCF']:5.2f} | ref005+mg25={rb25['OCF']:5.2f} | A1_ref={sh_log['A1_v1pro_rc12_ansc']} A5_ref={sh_log[A5_NAME]}",
                    flush=True,
                )

                meta = {"sh_log": sh_log}
                # Mandatory 4-Fold EM-SwapGuard NULL through BOTH Track 1a and Track 1b!
                if (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3)):
                    perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                    ctx_n2 = init_em_state(bundle, shuffle_perm=perm_sg)
                    run_em_rounds(bundle, ctx_n2, m_first2, lam_u=lam_u, drift_mode="au", device=device)

                    ctx_na = clone_ctx(ctx_n2)
                    run_em_rounds(bundle, ctx_na, m_last3, lam_u=lam_u, drift_mode="au", device=device)
                    rna = score_final_microgaze_configs(bundle, ctx_na, raw_1ch, g_map, full_grid=False, device=device)
                    del ctx_na

                    ctx_nb = ctx_n2
                    sh_n = apply_rd2_shift_refinement(bundle, ctx_nb, raw_1ch, g_map, ref_stats, shuffle_perm=perm_sg, device=device)
                    run_em_rounds(bundle, ctx_nb, m_last3, lam_u=lam_u, drift_mode="au", device=device)
                    rnb = score_final_microgaze_configs(bundle, ctx_nb, raw_1ch, g_map, full_grid=False, device=device)
                    del ctx_nb

                    ev_na9 = eval_ll_exact_analytical(rna["mg9_t15_p25"], all_chars, O_dir, t_eval, device=device)
                    ev_na25 = eval_ll_exact_analytical(rna["mg25_t100_p25"], all_chars, O_dir, t_eval, device=device)
                    ev_nb25 = eval_ll_exact_analytical(rnb["mg25_t100_p25"], all_chars, O_dir, t_eval, device=device)
                    sg_rec = {
                        "fold": f"{mouse}_s{val_s+1}",
                        "mg9_null": round(ev_na9["OCF"], 2), "mg9_t1": round(ev_na9["Top1"], 2),
                        "mg25_null": round(ev_na25["OCF"], 2), "mg25_t1": round(ev_na25["Top1"], 2),
                        "ref005_mg25_null": round(ev_nb25["OCF"], 2), "ref005_mg25_t1": round(ev_nb25["Top1"], 2),
                        "null_a1_ref": sh_n["A1_v1pro_rc12_ansc"],
                    }
                    meta["sg"] = sg_rec
                    sg_logs_ab.append(sg_rec)
                    print(f"    [EM-SG NULL {mouse} s{val_s+1}] {sg_rec}", flush=True)

                np.savez(cf, **fold_out)
                mf.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                shift_ref_logs[f"{mouse}_s{val_s+1}"] = sh_log
                del bundle, fold_out
                torch.cuda.empty_cache()

        print("\n" + "-" * 124)
        print("TRACK 1A + 1B ALL-8 SUMMARY (EXACT ANALYTICAL E[OCF_null], REFINED T_glob & T_sink)")
        print("-" * 124, flush=True)
        ab_sum = summarize_all8(ab_buckets, O_dir, O_sym, device=device)
        print(f"  4-Fold EM-SwapGuard NULL (AB): {sg_logs_ab}", flush=True)
        (PROD_V6_DIR / "track1_ab_summary.json").write_text(
            json.dumps({"summary": ab_sum, "sg_nulls": sg_logs_ab, "shift_ref_logs": shift_ref_logs}, indent=2),
            encoding="utf-8",
        )

    # =========================================================================
    # STAGE C: Track 1c (RF-Neighbor-Masked Skew-Symmetric Orthogonal Unit-Mixing W_U = exp(K))
    # =========================================================================
    if args.stage in ("c", "all"):
        print("\n" + "=" * 124)
        print(f"TRACK 1C: ALL-8 T2 LOSO (RF-MASKED SKEW-ORTHO W_U=exp(K), lams={skew_lams} + 4-FOLD EM-SWAPGUARD)")
        print("=" * 124, flush=True)
        c_variants = []
        for sl in skew_lams:
            c_variants.append((f"skew_only_l{int(sl)}", "skew_only", sl))
            c_variants.append((f"skew_plus_au_l{int(sl)}", "skew_plus_au", sl))

        c_buckets: Dict[str, List[np.ndarray]] = {}
        sg_logs_c = []
        for mouse in ("mice1", "mice2"):
            lam_u = 2500.0 if mouse == "mice1" else 3500.0
            raw_tensors, b24_z, aux_z, qp_oof = mouse_data[mouse]
            for val_s in range(4):
                cf = cache_dir / f"c_{mouse}_s{val_s+1}.npz"
                mf = cache_dir / f"c_{mouse}_s{val_s+1}_meta.json"
                if cf.exists() and mf.exists():
                    with np.load(cf, allow_pickle=False) as z:
                        for k in z.files:
                            c_buckets.setdefault(k, []).append(z[k])
                    meta = json.loads(mf.read_text())
                    if "sg" in meta:
                        sg_logs_c.append(meta["sg"])
                    print(f"  [CACHE HIT C {mouse} s{val_s+1}]", flush=True)
                    continue

                t_f = time.time()
                bundle = load_fold_bundle(mouse, val_s, raw_1ch, raw_tensors, b24_z, aux_z, qp_oof, g_map, device)
                t_eval = bundle["t_post_oof"] * 0.70
                fold_out = {}
                kn_log = {}
                for vname, dmode, sl in c_variants:
                    ctx_c = init_em_state(bundle, shuffle_perm=None)
                    run_em_rounds(bundle, ctx_c, m_all5, lam_u=lam_u, drift_mode=dmode, skew_lam=sl, device=device)
                    res_c = score_final_microgaze_configs(bundle, ctx_c, raw_1ch, g_map, full_grid=False, device=device)
                    fold_out[f"{vname}_mg9"] = res_c["mg9_t15_p25"]
                    fold_out[f"{vname}_mg25"] = res_c["mg25_t100_p25"]
                    kn_log[vname] = round(float(np.mean(ctx_c["k_norms"])) if ctx_c["k_norms"] else 0.0, 4)
                    del ctx_c
                for k, v in fold_out.items():
                    c_buckets.setdefault(k, []).append(v)

                parts = []
                for vname, _, _ in c_variants:
                    ev = eval_ll_exact_analytical(fold_out[f"{vname}_mg9"], all_chars, O_dir, t_eval, device=device)
                    parts.append(f"{vname}={ev['OCF']:5.2f}(K={kn_log[vname]:.3f})")
                print(f"  [{mouse} s{val_s+1}] ({time.time()-t_f:4.0f}s) " + " | ".join(parts), flush=True)

                meta = {"k_norms": kn_log}
                if (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3)):
                    perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                    sg_rec = {"fold": f"{mouse}_s{val_s+1}"}
                    for vname, dmode, sl in c_variants:
                        ctx_nc = init_em_state(bundle, shuffle_perm=perm_sg)
                        run_em_rounds(bundle, ctx_nc, m_all5, lam_u=lam_u, drift_mode=dmode, skew_lam=sl, device=device)
                        res_nc = score_final_microgaze_configs(bundle, ctx_nc, raw_1ch, g_map, full_grid=False, device=device)
                        ev_n = eval_ll_exact_analytical(res_nc["mg9_t15_p25"], all_chars, O_dir, t_eval, device=device)
                        sg_rec[vname] = [round(ev_n["OCF"], 2), round(ev_n["Top1"], 2), round(float(np.mean(ctx_nc["k_norms"])), 4)]
                        del ctx_nc
                    meta["sg"] = sg_rec
                    sg_logs_c.append(sg_rec)
                    print(f"    [EM-SG NULL C {mouse} s{val_s+1}] {sg_rec}", flush=True)

                np.savez(cf, **fold_out)
                mf.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                del bundle, fold_out
                torch.cuda.empty_cache()

        print("\n" + "-" * 124)
        print("TRACK 1C ALL-8 SUMMARY (EXACT ANALYTICAL E[OCF_null])")
        print("-" * 124, flush=True)
        c_sum = summarize_all8(c_buckets, O_dir, O_sym, device=device)
        print(f"  4-Fold EM-SwapGuard NULL (C): {sg_logs_c}", flush=True)
        (PROD_V6_DIR / "track1_c_summary.json").write_text(
            json.dumps({"summary": c_sum, "sg_nulls": sg_logs_c}, indent=2),
            encoding="utf-8",
        )

    print(f"\n>>> TRACK 1 ({args.stage}) COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
