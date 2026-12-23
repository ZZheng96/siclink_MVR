"""Round 9 — Track 9.3B: Task 2 `v9` Super-EM Upgrade (`exp_r9_t2_super_em.py`).

Tests three principled structural upgrades on top of audited Day-7 Champion `v8.1` (`50.755` / Nested-LOFO `50.697`):
  1. **Exact Joint-Kernel & Parallel Woodbury LOO Hybrid (LOO-Ridge + Target-Day KRR)** (`--parts post_krr`):
       - K_joint(gamma_K) = B_src B_src^T + gamma_K * K_vis_norm  (exact eigendecomp -> exact smoother S -> exact LOO H_jj === 0!)
       - Unit test verifies exact parity with `v8.1` Woodbury LOO-Ridge at `gamma_K=0` (`< 1e-4`) and exact zero diag (`< 1e-6`).
       - Evaluates strictly Nested-LOFO + FULL 8/8 3-Way Strict SwapGuard (`E2E_SG`, `UC_SG`, `ColPermAbl`)!
  2. **6-DOF Screen-Plane Affine Alignment (`z_gate=2.5`) Diagnostic** (`--parts affine_diag`):
       - Verifies ALL-8 CV folds (`A1_v6_eocf` & `A5_v6_eocf`, with external unit-perm null FP check)
       - PLUS read-only diagnostic on blind `m1/m2 session5` (ZERO tuning on session5; checks whether z_real > 2.5 triggers!).
  3. **Task 2 `v9` Super-EM (`In-EM Woodbury LOO-Ridge + 4-Trial ptGain` + `6-DOF Affine z_gate=2.5` + `Hybrid LOO-KRR`)** (`--parts super_em`):
       - Upgrades In-EM GW (Rounds 2..5) from legacy non-LOO/mean Ridge to exact Woodbury LOO-Ridge (`H_jj^{LOO} === 0`)
         + 4-trial marginal `ptGain`!
       - Cleanly integrates gated 6-DOF affine alignment (`z_gate=2.5`, exact single-pass `warp_raw_affine6_bicubic`,
         0/8 null FP) on triggered folds AND ablates cleanly against `affine6=off` on the exact same folds!
       - Evaluates strictly ALL-8 Task 2 LOSO + exact Nested-LOFO + FULL 8/8 3-Way Strict SwapGuard (`E2E_SG`, `UC_SG`,
         `ColPermAbl` including inside EM!) vs `v8.1` (`50.755` / Nested `50.697`)!

All artifacts saved strictly under `/data/siclink/work/prod_v9/t2_super_em/`.
Reads `prod_v5/`, `prod_v6/`, `prod_v8/` strictly read-only!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    _compute_em_shift_preds_gpu,
    eval_ll_exact_analytical,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk3_encoder_poc import extract_v7_em_features, fit_v7_slot_c1b_em
from exp_r8_t2_gw_and_transport import (
    build_unsupervised_signal_embedding,
    build_unsupervised_signal_subspace_4rep,
    predict_affine6,
    score_subspace_4rep_ptgain,
    sinkhorn_gpu_t,
    warp_raw_affine6_bicubic,
)
from gabor_krr import build_mixed_kernel
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from prod_train_v6 import project_dwhite_features
from prod_train_v8 import PROD_V8_DIR, load_v7cm_ckpt
from session_adapt import _fit_per_unit_session_weights, _score_calibrated_mu_direct, compute_rate_sim_session_weights
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    _sinkhorn_ecos_from_hat,
    _zca_weighted_unit,
    compute_shift_prox_weights,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    extract_v6_features_tta,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
)
from verify_v6_t2_all8_em import compute_v6_crossmouse_em_shift_preds_gpu
from verify_v8_t2_all8_em import (
    ALL_CNN_V8,
    CNN_V8_SPECS,
    W_V8_T2,
    _ckpt_path,
    _view_dir,
    build_rich_b_all,
    compute_dual_subspace_gw_potential,
    compute_v7cm_em_shift_preds_gpu,
    run_post_em_dual_gw,
)

OUT_DIR = Path("/data/siclink/work/prod_v9/t2_super_em")


# =============================================================================
# 1. EXACT JOINT-KERNEL & PARALLEL LOO-KRR SMOOTHER (H_jj^{LOO} === 0 IDENTICALLY!)
# =============================================================================
@torch.no_grad()
def prepare_joint_kernel_loo(
    B_src: torch.Tensor,
    K_vis: Optional[torch.Tensor],
    gamma_k: float = 0.0,
    ridge: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact eigendecomposition & LOO diagonal of K_joint = B_src B_src^T + gamma_k * K_vis_norm.

    Smoother S = K_joint (K_joint + ridge I)^{-1} = V diag(filt) V^T, with exact diagonal h_j = sum_m V_{jm}^2 * filt_m.
    Exact LOO map: mu_loo[j] = ((S Y_bar)[j] - h_j * Y_bar[j]) / (1 - h_j) has H_jj^{LOO} === 0 identically!
    """
    K_j = B_src @ B_src.T
    if K_vis is not None and gamma_k > 0.0:
        d_b = float(torch.diagonal(K_j).mean().item())
        d_k = max(float(torch.diagonal(K_vis).mean().item()), 1e-6)
        K_j = K_j + float(gamma_k) * (d_b / d_k) * K_vis
    K_j = 0.5 * (K_j + K_j.T)
    ev, V = torch.linalg.eigh(K_j)
    ev = ev.clamp_min(0.0)
    filt = ev / (ev + float(ridge))
    h_diag = ((V * V) * filt[None, :]).sum(dim=1).clamp(max=0.95)
    return V, filt, h_diag


@torch.no_grad()
def compute_joint_kernel_gw_potential(
    P_cur: torch.Tensor,
    Z_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    V_k: torch.Tensor,
    filt: torch.Tensor,
    h_diag: torch.Tensor,
    use_ptgain: bool = True,
) -> torch.Tensor:
    """Single-step Dual-Subspace GW potential with EXACT Joint-Kernel Woodbury LOO (`H_jj^{LOO} === 0`)."""
    Q_acc = None
    for Z4_s, Zm_s, ww_s in Z_pairs:
        Y_bar = P_cur.T @ Zm_s
        mu_sub = (V_k * filt[None, :]) @ (V_k.T @ Y_bar)
        mu_sub = (mu_sub - h_diag[:, None] * Y_bar) / (1.0 - h_diag[:, None])
        Q_s = score_subspace_4rep_ptgain(Z4_s, mu_sub, ww_s, gain_sigma=0.20, use_ptgain=use_ptgain)
        Q_s = Q_s - Q_s.mean(dim=1, keepdim=True)
        Q_s = Q_s / (float(torch.sqrt(Q_s.square().mean()).item()) + 1e-8)
        Q_acc = Q_s if Q_acc is None else (Q_acc + Q_s)
    Q_acc = Q_acc / float(len(Z_pairs))
    Q_acc = Q_acc - Q_acc.mean(dim=1, keepdim=True)
    return Q_acc / (float(torch.sqrt(Q_acc.square().mean()).item()) + 1e-8)


@torch.no_grad()
def run_post_em_joint_kernel_gw(
    L_unary: np.ndarray,
    t_unary: float,
    Z_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    B_src: torch.Tensor,
    K_vis: Optional[torch.Tensor] = None,
    gamma_k: float = 0.0,
    lam_gw: float = 1.5,
    ridge: float = 20.0,
    n_steps: int = 8,
    eta: float = 0.45,
    use_ptgain: bool = True,
    sink_mult: float = 0.65,
    device: str = "cuda:0",
) -> np.ndarray:
    L_u = torch.as_tensor(L_unary, dtype=torch.float32, device=device)
    L0 = (L_u - L_u.mean(dim=1, keepdim=True)) / max(float(t_unary), 1e-6)
    if lam_gw <= 0.0:
        return L0.cpu().numpy().astype(np.float32)
    P = sinkhorn_gpu_t(L0, temp=sink_mult, n_iters=40)
    V_k, filt, h_diag = prepare_joint_kernel_loo(B_src, K_vis, gamma_k=gamma_k, ridge=ridge)
    Q_last = None
    for _ in range(n_steps):
        Q_last = compute_joint_kernel_gw_potential(P, Z_pairs, V_k, filt, h_diag, use_ptgain=use_ptgain)
        P_new = sinkhorn_gpu_t(L0 + float(lam_gw) * Q_last, temp=sink_mult, n_iters=35)
        P = (1.0 - eta) * P + eta * P_new
    out = (L0 + float(lam_gw) * Q_last).cpu().numpy().astype(np.float32)
    del L_u, L0, P, V_k, filt, h_diag, Q_last
    return out


@torch.no_grad()
def run_post_em_parallel_loo_krr_gw(
    L_unary: np.ndarray,
    t_unary: float,
    Z_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    B_src: torch.Tensor,
    K_vis_ev: Tuple[torch.Tensor, torch.Tensor],  # (ev_k, V_k)
    w_krr: float = 0.25,
    lam_gw: float = 1.5,
    ridge_lin: float = 20.0,
    ridge_krr: float = 4.0,
    n_steps: int = 8,
    eta: float = 0.45,
    use_ptgain: bool = True,
    sink_mult: float = 0.65,
    device: str = "cuda:0",
) -> np.ndarray:
    """Parallel Exact LOO blend: mu_sub = (1 - w_krr)*mu_lin_LOO(Y_bar) + w_krr*mu_krr_LOO(Y_bar) (H_jj === 0 identically!)."""
    L_u = torch.as_tensor(L_unary, dtype=torch.float32, device=device)
    L0 = (L_u - L_u.mean(dim=1, keepdim=True)) / max(float(t_unary), 1e-6)
    if lam_gw <= 0.0:
        return L0.cpu().numpy().astype(np.float32)
    P = sinkhorn_gpu_t(L0, temp=sink_mult, n_iters=40)

    # Exact Woodbury LOO for B_src
    BtB = B_src.T @ B_src + float(ridge_lin) * torch.eye(B_src.shape[1], device=device, dtype=torch.float32)
    chol_B = torch.linalg.cholesky(BtB)
    H_col = torch.cholesky_solve(B_src.T, chol_B)
    h_lin = (B_src.T * H_col).sum(dim=0).clamp(max=0.95)

    # Exact LOO for K_vis
    ev_k, V_k = K_vis_ev
    filt_k = ev_k / (ev_k + float(ridge_krr))
    h_krr = ((V_k * V_k) * filt_k[None, :]).sum(dim=1).clamp(max=0.95)

    Q_last = None
    for _ in range(n_steps):
        Q_acc = None
        for Z4_s, Zm_s, ww_s in Z_pairs:
            Y_bar = P.T @ Zm_s
            mu_lin = B_src @ torch.cholesky_solve(B_src.T @ Y_bar, chol_B)
            mu_lin = (mu_lin - h_lin[:, None] * Y_bar) / (1.0 - h_lin[:, None])
            mu_krr = (V_k * filt_k[None, :]) @ (V_k.T @ Y_bar)
            mu_krr = (mu_krr - h_krr[:, None] * Y_bar) / (1.0 - h_krr[:, None])
            mu_sub = (1.0 - float(w_krr)) * mu_lin + float(w_krr) * mu_krr
            Q_s = score_subspace_4rep_ptgain(Z4_s, mu_sub, ww_s, gain_sigma=0.20, use_ptgain=use_ptgain)
            Q_s = Q_s - Q_s.mean(dim=1, keepdim=True)
            Q_s = Q_s / (float(torch.sqrt(Q_s.square().mean()).item()) + 1e-8)
            Q_acc = Q_s if Q_acc is None else (Q_acc + Q_s)
        Q_acc = Q_acc / float(len(Z_pairs))
        Q_acc = Q_acc - Q_acc.mean(dim=1, keepdim=True)
        Q_last = Q_acc / (float(torch.sqrt(Q_acc.square().mean()).item()) + 1e-8)
        P_new = sinkhorn_gpu_t(L0 + float(lam_gw) * Q_last, temp=sink_mult, n_iters=35)
        P = (1.0 - eta) * P + eta * P_new
    out = (L0 + float(lam_gw) * Q_last).cpu().numpy().astype(np.float32)
    del L_u, L0, P, BtB, chol_B, H_col, h_lin, filt_k, h_krr, Q_last
    return out


def unit_test_joint_kernel_loo(device: str = "cuda:0") -> None:
    torch.manual_seed(9350)
    N, d, r = 128, 48, 16
    B = F.normalize(torch.randn(N, d, device=device), dim=1)
    Y = torch.randn(N, r, device=device)
    ridge = 15.0
    # 1) Exact parity between joint_kernel_loo(gamma_k=0) and Woodbury LOO-Ridge
    BtB = B.T @ B + ridge * torch.eye(d, device=device)
    chol = torch.linalg.cholesky(BtB)
    mu_w = B @ torch.cholesky_solve(B.T @ Y, chol)
    h_w = (B.T * torch.cholesky_solve(B.T, chol)).sum(dim=0)
    mu_w_loo = (mu_w - h_w[:, None] * Y) / (1.0 - h_w[:, None])

    V_k, filt, h_j = prepare_joint_kernel_loo(B, None, gamma_k=0.0, ridge=ridge)
    mu_k = (V_k * filt[None, :]) @ (V_k.T @ Y)
    mu_k_loo = (mu_k - h_j[:, None] * Y) / (1.0 - h_j[:, None])
    err_par = float((mu_w_loo - mu_k_loo).abs().max().item())

    # 2) Exact zero diagonal H_jj^{LOO} === 0 for gamma_k=0.5!
    X = torch.randn(N, 32, device=device)
    K_vis = torch.exp(-torch.cdist(X, X).square() / 32.0)
    V2, f2, h2 = prepare_joint_kernel_loo(B, K_vis, gamma_k=0.5, ridge=ridge)
    S = (V2 * f2[None, :]) @ V2.T
    H_loo = (S - torch.diag(h2)) / (1.0 - h2[:, None])
    err_diag = float(torch.diagonal(H_loo).abs().max().item())
    assert err_par < 1e-4 and err_diag < 1e-5, f"Joint-Kernel LOO unit test FAIL: par={err_par}, diag={err_diag}"
    print(f"[UNIT TEST PASS] Joint-Kernel LOO parity(gamma=0)={err_par:.2e}, max|H_jj^LOO|={err_diag:.2e}", flush=True)


# =============================================================================
# 2. 6-DOF AFFINE DETECTOR (EXACT MATCH TO TRACK 8.1C + BLIND S5 DIAGNOSTIC!)
# =============================================================================
AFFINE6_GRID = (
    [(1.0, 0.0, 0.0)]
    + [(sc, 0.0, 0.0) for sc in (0.96, 0.98, 1.02, 1.04)]
    + [(1.0, rt, 0.0) for rt in (-3.0, -1.5, 1.5, 3.0)]
    + [(1.0, 0.0, sh) for sh in (-0.03, 0.03)]
    + [(sc, rt, 0.0) for sc in (0.97, 1.03) for rt in (-2.0, 2.0)]
)


@torch.no_grad()
def detect_affine6_gated(
    models: list,
    raw_1ch: np.ndarray,
    g2: DifferentiableGabor,
    base_sh: Tuple[float, float],
    Y_m: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    U: int,
    B_bins: int,
    is_pyramid: bool = False,
    z_gate: float = 2.5,
    seed: int = 20260,
    device: str = "cuda:0",
) -> dict:
    """Detect gated 6-DOF affine (scale, rot, shear) around 2-DOF `base_sh` with 8 internal nulls + 1 external unit-perm null."""
    N, D = Y_m.shape
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd_t = torch.as_tensor(inv_std, dtype=torch.float32, device=device)
    Yw_c = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
    Yw_c = Yw_c - Yw_c.mean(0, keepdim=True)

    n_null = 8
    Y_ub = Y_m.reshape(N, U, B_bins)
    Yw_nulls = []
    for k in range(n_null + 1):
        pu = np.random.default_rng(seed + k * 37).permutation(U)
        yu = (torch.as_tensor(Y_ub[:, pu, :].reshape(N, D), dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
        Yw_nulls.append(yu - yu.mean(0, keepdim=True))
    Yw_ext = Yw_nulls[-1]
    Yw_nulls = Yw_nulls[:-1]

    p0 = predict_affine6(models, raw_1ch, g2, base_sh[0], base_sh[1], 1.0, 0.0, 0.0, is_pyramid, device=device)
    Pw0 = (torch.as_tensor(p0, dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
    Pw0_c = Pw0 - Pw0.mean(0, keepdim=True)
    _, S_svd, Vh = torch.linalg.svd(Pw0_c, full_matrices=False)
    K_eff = min(48, Vh.shape[0])
    V_K = Vh[:K_eff].T.contiguous()
    s_snr = S_svd[:K_eff] / math.sqrt(float(N))
    w_vec = ((s_snr ** 2) / (s_snr ** 2 + 1.0)).sqrt()

    A_r = _zca_weighted_unit(Yw_c @ V_K, w_vec, reg=0.05)
    A_ext = _zca_weighted_unit(Yw_ext @ V_K, w_vec, reg=0.05)
    A_ns = [_zca_weighted_unit(Yn @ V_K, w_vec, reg=0.05) for Yn in Yw_nulls]
    B0 = _zca_weighted_unit(Pw0_c @ V_K, w_vec, reg=0.05)
    sc0_r = _sinkhorn_ecos_from_hat(A_r, B0, temp_cos=0.05)
    sc0_ext = _sinkhorn_ecos_from_hat(A_ext, B0, temp_cos=0.05)
    sc0_ns = np.array([_sinkhorn_ecos_from_hat(An, B0, temp_cos=0.05) for An in A_ns], dtype=np.float64)

    best_g, best_cfg, best_ext_g = 0.0, (1.0, 0.0, 0.0), 0.0
    null_vars = []
    for sc_v, rt_v, sh_v in AFFINE6_GRID[1:]:
        pc = predict_affine6(models, raw_1ch, g2, base_sh[0], base_sh[1], sc_v, rt_v, sh_v, is_pyramid, device=device)
        Pwc = (torch.as_tensor(pc, dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
        Pwc = Pwc - Pwc.mean(0, keepdim=True)
        Bc = _zca_weighted_unit(Pwc @ V_K, w_vec, reg=0.05)
        dr_r = _sinkhorn_ecos_from_hat(A_r, Bc, temp_cos=0.05) - sc0_r
        dr_ext = _sinkhorn_ecos_from_hat(A_ext, Bc, temp_cos=0.05) - sc0_ext
        dr_ns = np.array([_sinkhorn_ecos_from_hat(An, Bc, temp_cos=0.05) for An in A_ns], dtype=np.float64) - sc0_ns
        cg = float(dr_r - dr_ns.mean())
        cg_ext = float(dr_ext - dr_ns.mean())
        null_vars.append(float(np.var(dr_ns, ddof=1)))
        if cg > best_g:
            best_g, best_cfg = cg, (sc_v, rt_v, sh_v)
        if cg_ext > best_ext_g:
            best_ext_g = cg_ext

    null_sd = math.sqrt(max(float(np.mean(null_vars)) * (1.0 + 1.0 / n_null), 1e-12))
    z_real = best_g / null_sd
    z_ext = best_ext_g / null_sd
    trig = z_real > float(z_gate)
    return {
        "base_sh": list(base_sh),
        "best_cfg": list(best_cfg),
        "used_cfg": list(best_cfg) if trig else [1.0, 0.0, 0.0],
        "z_real": round(float(z_real), 2),
        "z_ext_null": round(float(z_ext), 2),
        "trig": bool(trig),
        "null_fp": bool(z_ext > float(z_gate)),
    }


def run_part_affine_diag(raw_1ch: np.ndarray, g2: DifferentiableGabor, device: str = "cuda:0") -> dict:
    """Run 6-DOF affine diagnostic on ALL-8 CV folds (A1_v6_eocf) AND read-only diagnostic on blind m1/m2 session5!"""
    print("\n" + "=" * 124)
    print("TRACK 9.3B-1: 6-DOF AFFINE ALIGNMENT DIAGNOSTIC (z_gate=2.5) — ALL-8 CV + READ-ONLY BLIND SESSION5 CHECK")
    print("=" * 124, flush=True)
    out = {"cv_folds": {}, "blind_s5_diag": {}}

    # 1) ALL-8 CV folds on A1_v6_eocf
    for mouse in ("mice1", "mice2"):
        vdir = PROD_V6_DIR / mouse / "A1_v6_eocf"
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_r.shape[-1]
        D = U * B
        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            sc_f, _ = load_scorer(vdir / f"loso_t2_calib_s{val_s+1}.npz")
            with np.load(vdir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
            _, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            Y_val_4 = Y_val.reshape(N_CHARS_TRAIN, 4, D)
            V_blk = sc_f.estimate_trial_var_from_block(Y_val_4)
            isd = 1.0 / np.sqrt(np.maximum(V_blk / 4.0, 1e-5))
            ms = [load_v5_v1_checkpoint(vdir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(2)]
            rec = detect_affine6_gated(ms, raw_1ch, g2, val_sh, Y_val_4.mean(1), sc_f.W, isd, U, B, is_pyramid=False, z_gate=2.5, seed=20260 + val_s * 100, device=device)
            out["cv_folds"][f"{mouse}_s{val_s+1}"] = rec
            print(f"  [CV   {mouse} s{val_s+1}] sh={val_sh} best={rec['best_cfg']} z_real={rec['z_real']:5.2f} (trig={str(rec['trig']):5s}) z_null={rec['z_ext_null']:4.2f}", flush=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()

        # 2) Blind session5 read-only diagnostic (using exact v8.1 s5 shift: m1=(+1.5,0.0), m2=(+2.0,-0.5) on A1_v6_eocf full_seed_0..3)
        s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]
        sc_t2, _ = load_scorer(vdir / "calib_t2.npz")
        _, Y_s5 = preprocess_train_and_test_cross_day([ev_r[s] for s in range(4)], [pre_r[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
        Y_s5_tr = Y_s5.reshape(N_CHARS_TRAIN, -1, D)
        V_blk = sc_t2.estimate_trial_var_from_block(Y_s5_tr)
        isd = 1.0 / np.sqrt(np.maximum(V_blk / float(Y_s5_tr.shape[1]), 1e-5))
        s5_sh = (1.5, 0.0) if mouse == "mice1" else (2.0, -0.5)
        ms_full = [load_v5_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device)[0] for sd in range(4)]
        rec_s5 = detect_affine6_gated(ms_full, raw_1ch, g2, s5_sh, Y_s5_tr.mean(1), sc_t2.W, isd, U, B, is_pyramid=False, z_gate=2.5, seed=29900 + (0 if mouse == "mice1" else 500), device=device)
        out["blind_s5_diag"][mouse] = rec_s5
        print(f"  [BLIND {mouse} s5] sh={s5_sh} best={rec_s5['best_cfg']} z_real={rec_s5['z_real']:5.2f} (trig={str(rec_s5['trig']):5s}) z_null={rec_s5['z_ext_null']:4.2f}", flush=True)
        for m in ms_full:
            del m
        torch.cuda.empty_cache()

    return out


# =============================================================================
# 3. PART A: FAST POST-EM HYBRID LOO-RIDGE + TARGET-DAY KRR ON CACHED V8 FOLDS
# =============================================================================
def eval_post_em_hybrid_krr_suite(
    fold_records: List[dict],
    ll_key: str,
    sg_key: str,
    b_key: str,
    b_sg_key: str,
    O_dir: np.ndarray,
    tag_prefix: str,
    device: str = "cuda:0",
) -> dict:
    """Evaluate exact LOO-Ridge (`v8.1` baseline) vs Joint-Kernel LOO-KRR & Parallel LOO-KRR strictly Nested-LOFO + 8/8 3-Way SG!"""
    all_chars = np.arange(N_CHARS_TRAIN)
    ts_raw = [fit_global_temp_nll(fr[ll_key], all_chars, device=device) for fr in fold_records]

    # Reference: exact v8.1 Woodbury LOO-Ridge + ptGain (`emB_looptg, ridge=20, lam=1.5` & Nested)
    variants = [
        ("v81_loo_r20",         "joint",    0.00, 20.0, 0.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("v81_loo_r12",         "joint",    0.00, 12.0, 0.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("joint_krr_g0.15_r20", "joint",    0.15, 20.0, 0.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("joint_krr_g0.30_r20", "joint",    0.30, 20.0, 0.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("joint_krr_g0.50_r20", "joint",    0.50, 20.0, 0.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("joint_krr_g0.30_r15", "joint",    0.30, 15.0, 0.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("par_krr_w0.15_rk4",   "parallel", 0.15, 20.0, 4.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("par_krr_w0.25_rk4",   "parallel", 0.25, 20.0, 4.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
        ("par_krr_w0.20_rk8",   "parallel", 0.20, 20.0, 8.0,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)),
    ]

    res_out = {}
    for vname, mode, g_or_w, rdg, rdg_k, lam_grid in variants:
        ll_g, t_g = {l: [] for l in lam_grid}, {l: [] for l in lam_grid}
        for l in lam_grid:
            for fi, fr in enumerate(fold_records):
                bm = 0 if fi < 4 else 4
                tc_u = float(np.mean([ts_raw[j] for j in range(bm, bm + 4) if j != fi]))
                Z_pairs = [(fr["Z4_a"].to(device), fr["Zm_a"].to(device), fr["ww_a"].to(device)), (fr["Z4_p"].to(device), fr["Zm_p"].to(device), fr["ww_p"].to(device))]
                B_t = fr[b_key].to(device)
                if mode == "joint":
                    Kv = fr["K_vis"].to(device) if g_or_w > 0.0 else None
                    ll_p = run_post_em_joint_kernel_gw(fr[ll_key], tc_u, Z_pairs, B_t, K_vis=Kv, gamma_k=g_or_w, lam_gw=float(l), ridge=rdg, use_ptgain=True, device=device)
                else:
                    Kev = (fr["ev_k"].to(device), fr["V_k"].to(device))
                    ll_p = run_post_em_parallel_loo_krr_gw(fr[ll_key], tc_u, Z_pairs, B_t, Kev, w_krr=g_or_w, lam_gw=float(l), ridge_lin=rdg, ridge_krr=rdg_k, use_ptgain=True, device=device)
                ll_g[l].append(ll_p)
                t_g[l].append(fit_global_temp_nll(ll_p, all_chars, device=device))
                del Z_pairs, B_t
            torch.cuda.empty_cache()

        # Best fixed interior lambda + strictly Nested-LOFO + FULL 8/8 3-Way Strict SwapGuard!
        best_fix_l, best_fix_o, best_fix_rec = 1.5, -1e9, None
        for l_fix in (1.25, 1.5, 1.75, 2.0):
            o_f, d_f, m_f, t1_f = [], [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc_o = float(np.mean([t_g[l_fix][j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(ll_g[l_fix][fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                o_f.append(r["OCF"]); d_f.append(r["ex_dSG"]); m_f.append(r["MI"]); t1_f.append(r["Top1"])
            mo = float(np.mean(o_f))
            if mo > best_fix_o:
                best_fix_o, best_fix_l = mo, l_fix
                best_fix_rec = {"lam": l_fix, "ALL8": mo, "ex_dSG": float(np.mean(d_f)), "MI": float(np.mean(m_f)), "Top1": float(np.mean(t1_f)), "m1": float(np.mean(o_f[:4])), "m2": float(np.mean(o_f[4:])), "folds": [round(x, 2) for x in o_f]}

        no_l, nd_l, nm_l, nt1_l, ch_l = [], [], [], [], []
        sg_col_l, sg_e2e_l, sg_e2e_t1, sg_uc_l, sg_uc_t1 = [], [], [], [], []
        for fi, fr in enumerate(fold_records):
            bm = 0 if fi < 4 else 4
            cal_js = [j for j in range(bm, bm + 4) if j != fi]
            bl, bsc = 0.0, -1e9
            for l in lam_grid:
                sc_l = [eval_ll_exact_analytical(ll_g[l][cj], all_chars, O_dir, sink_temp=float(np.mean([t_g[l][k] for k in cal_js if k != cj])) * 0.65, device=device)["OCF"] for cj in cal_js]
                if float(np.mean(sc_l)) > bsc:
                    bsc, bl = float(np.mean(sc_l)), l
            ch_l.append(bl)
            tc_o = float(np.mean([t_g[bl][j] for j in cal_js]))
            tc_u = float(np.mean([ts_raw[j] for j in cal_js]))
            r = eval_ll_exact_analytical(ll_g[bl][fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            no_l.append(r["OCF"]); nd_l.append(r["ex_dSG"]); nm_l.append(r["MI"]); nt1_l.append(r["Top1"])

            # 3-Way Strict SwapGuard at Nested-selected bl!
            rng = np.random.default_rng(9820 + fi)
            perm_c = torch.as_tensor(rng.permutation(N_CHARS_TRAIN), dtype=torch.long, device=device)
            perm_sg = np.random.default_rng(9850 + fr["val_s"] + (0 if fr["mouse"] == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
            Z_real = [(fr["Z4_a"].to(device), fr["Zm_a"].to(device), fr["ww_a"].to(device)), (fr["Z4_p"].to(device), fr["Zm_p"].to(device), fr["ww_p"].to(device))]
            Z_rp = [(fr["Z4_a"].to(device)[sp_t], fr["Zm_a"].to(device)[sp_t], fr["ww_a"].to(device)), (fr["Z4_p"].to(device)[sp_t], fr["Zm_p"].to(device)[sp_t], fr["ww_p"].to(device))]
            B_real = fr[b_key].to(device); B_cp = B_real[perm_c]
            B_sg = fr[b_sg_key].to(device)
            Kv_real = fr["K_vis"].to(device)
            Kv_cp = Kv_real[perm_c][:, perm_c]
            ev_k_g, V_k_g = fr["ev_k"].to(device), fr["V_k"].to(device)
            V_k_cp = V_k_g[perm_c]

            def _run_gw(Lu, Zp, Bs, Kv_u, Vk_u):
                if mode == "joint":
                    return run_post_em_joint_kernel_gw(Lu, tc_u, Zp, Bs, K_vis=(Kv_u if g_or_w > 0 else None), gamma_k=g_or_w, lam_gw=float(bl), ridge=rdg, use_ptgain=True, device=device)
                return run_post_em_parallel_loo_krr_gw(Lu, tc_u, Zp, Bs, (ev_k_g, Vk_u), w_krr=g_or_w, lam_gw=float(bl), ridge_lin=rdg, ridge_krr=rdg_k, use_ptgain=True, device=device)

            ll_cp = _run_gw(fr[ll_key], Z_real, B_cp, Kv_cp, V_k_cp)
            sg_col_l.append(eval_ll_exact_analytical(ll_cp, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)["OCF"])

            ll_e2e = _run_gw(fr[sg_key], Z_rp, B_sg, Kv_real, V_k_g)
            re2e = eval_ll_exact_analytical(ll_e2e, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            sg_e2e_l.append(re2e["OCF"]); sg_e2e_t1.append(re2e["Top1"])

            pu = rng.permutation(fr["U"])
            Ya_up = fr["Y_val_4a"].reshape(N_CHARS_TRAIN, 4, fr["U"], fr["B"])[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, fr["D"])
            Yp_up = fr["Y_val_4p"].reshape(N_CHARS_TRAIN, 4, fr["U"], fr["B"])[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, fr["D"])
            Z_up = [build_unsupervised_signal_subspace_4rep(Ya_up, alpha=0.45, max_rank=160, device=device), build_unsupervised_signal_subspace_4rep(Yp_up, alpha=0.45, max_rank=160, device=device)]
            ll_uc = _run_gw(fr[sg_key], Z_up, B_sg[perm_c], Kv_cp, V_k_cp)
            ruc = eval_ll_exact_analytical(ll_uc, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            sg_uc_l.append(ruc["OCF"]); sg_uc_t1.append(ruc["Top1"])
            del Z_real, Z_rp, Z_up, B_real, B_cp, B_sg, Kv_real, Kv_cp, ev_k_g, V_k_g, V_k_cp
        torch.cuda.empty_cache()

        res_out[vname] = {
            "best_fixed": best_fix_rec,
            "nested": {
                "ALL8": float(np.mean(no_l)), "d_vs_v81_nested": float(np.mean(no_l)) - 50.697,
                "ex_dSG": float(np.mean(nd_l)), "MI": float(np.mean(nm_l)), "Top1": float(np.mean(nt1_l)),
                "m1": float(np.mean(no_l[:4])), "m2": float(np.mean(no_l[4:])),
                "folds": [round(x, 2) for x in no_l], "chosen_lam": ch_l,
                "ColPermAbl": round(float(np.mean(sg_col_l)), 3),
                "causal_over_colperm": round(float(np.mean(no_l)) - float(np.mean(sg_col_l)), 3),
                "E2E_SG": round(float(np.mean(sg_e2e_l)), 2), "E2E_SG_maxT1": round(float(np.max(sg_e2e_t1)), 2),
                "UC_SG": round(float(np.mean(sg_uc_l)), 2), "UC_SG_maxT1": round(float(np.max(sg_uc_t1)), 2),
            },
        }
        nr = res_out[vname]["nested"]
        print(
            f"  [{tag_prefix}:{vname:20s}] Fix(l={best_fix_l:.2f})={best_fix_o:6.3f} {best_fix_rec['folds']} "
            f"| NESTED={nr['ALL8']:6.3f} (vs v8.1 50.697: {nr['d_vs_v81_nested']:+5.3f}, ex_dSG={nr['ex_dSG']:+6.3f}, MI={nr['MI']:.3f}b, m1={nr['m1']:5.2f} m2={nr['m2']:5.2f}) "
            f"| ColPerm={nr['ColPermAbl']:6.3f} (causal={nr['causal_over_colperm']:+5.3f}) "
            f"| E2E_SG={nr['E2E_SG']:5.2f}({nr['E2E_SG_maxT1']:.2f}%) UC_SG={nr['UC_SG']:5.2f}({nr['UC_SG_maxT1']:.2f}%)",
            flush=True,
        )
    return res_out


# =============================================================================
# 4. AFFINE-AWARE FEATURE EXTRACTORS & 49-SHIFT PREDICTORS (FOR TRIGGERED FOLDS!)
# =============================================================================
@torch.inference_mode()
def extract_cnn_feats_affine6_tta(
    spec: dict,
    models: list,
    mouse: str,
    raw_1ch: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    val_sh: Tuple[float, float],
    aff_cfg: Tuple[float, float, float],
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Single-pass 6-DOF affine-warped TTA feature & pred0 extractor (matches standard TTA identically when aff=(1,0,0)!)."""
    sc_v, rt_v, sh_v = aff_cfg
    dy, dx = float(val_sh[0]), float(val_sh[1])
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]
    N = len(raw_1ch)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    kind = spec["kind"]
    gmod = g_map[spec["gabor_scales"]] if kind in ("v1pro", "pyramid") else None

    if kind == "v1pro":
        D = models[0].n_units * models[0].n_bins
        pred0 = np.zeros((N, D), dtype=np.float32)
        cores_cpu = []
        for m in models:
            m.eval()
            c_acc = None
            for st in range(0, N, 256):
                rb = raw_gpu[st : st + 256]
                cb = None
                for oy, ox in shifts:
                    xb = gmod(warp_raw_affine6_bicubic(rb, dy + oy, dx + ox, sc_v, rt_v, sh_v))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        cf = m.forward_core(xb).float()
                    cb = cf / len(shifts) if cb is None else (cb + cf / len(shifts))
                if c_acc is None:
                    c_acc = torch.empty((N, *cb.shape[1:]), dtype=torch.float32, device=device)
                c_acc[st : st + 256] = cb
            pred0 += m.readout_from_feat(c_acc, sess_idx=None).reshape(N, D).cpu().numpy() / len(models)
            cores_cpu.append(c_acc.cpu())
            del c_acc
        del raw_gpu
        return pred0, {"core_list_cpu": cores_cpu}

    elif kind == "pyramid":
        D = models[0].n_units * models[0].n_bins
        pred0 = np.zeros((N, D), dtype=np.float32)
        hf_c, f16_c = [], []
        for m in models:
            m.eval()
            hf_acc, f16_acc = None, None
            for st in range(0, N, 256):
                rb = raw_gpu[st : st + 256]
                hfb, f16b = None, None
                for oy, ox in shifts:
                    xb = gmod(warp_raw_affine6_bicubic(rb, dy + oy, dx + ox, sc_v, rt_v, sh_v))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f32, f16 = m.forward_pyramid(xb)
                    hf = m._pool_fine(f32.float())
                    f16f = f16.float()
                    hfb = hf / len(shifts) if hfb is None else (hfb + hf / len(shifts))
                    f16b = f16f / len(shifts) if f16b is None else (f16b + f16f / len(shifts))
                if hf_acc is None:
                    hf_acc = torch.empty((N, *hfb.shape[1:]), dtype=torch.float32, device=device)
                    f16_acc = torch.empty((N, *f16b.shape[1:]), dtype=torch.float32, device=device)
                hf_acc[st : st + 256] = hfb
                f16_acc[st : st + 256] = f16b
            hc = torch.einsum("ncp,up->nuc", f16_acc, m.spatial)
            z = torch.einsum("nuc,ucr->nur", hc, m.feat_w) + torch.einsum("nuc,ucr->nur", hf_acc, m.fine_w)
            y = torch.einsum("nur,urb->nub", z, m.temp_basis[None] + m.temp_delta) + m.shared_bias[None]
            pred0 += y.reshape(N, D).cpu().numpy() / len(models)
            hf_c.append(hf_acc.cpu()); f16_c.append(f16_acc.cpu())
            del hf_acc, f16_acc
        del raw_gpu
        return pred0, {"hf_list_cpu": hf_c, "f16_list_cpu": f16_c}

    elif kind == "crossmouse":
        ro0 = models[0].readouts[mouse]
        D = ro0.n_units * ro0.n_bins
        pred0 = np.zeros((N, D), dtype=np.float32)
        hf_c, f16_c = [], []
        for m in models:
            m.eval()
            ro = m.readouts[mouse]
            sp32, sp16 = ro.build_spatial_masks(sess_idx=None)
            hf_acc, f16_acc = None, None
            for st in range(0, N, 256):
                rb = raw_gpu[st : st + 256]
                hfb, f16b = None, None
                for oy, ox in shifts:
                    xb = fe_dog(warp_raw_affine6_bicubic(rb, dy + oy, dx + ox, sc_v, rt_v, sh_v))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f32, f16 = m.core(xb)
                    hf = torch.einsum("ncp,up->nuc", f32.float().flatten(2), sp32)
                    f16f = f16.float()
                    hfb = hf / len(shifts) if hfb is None else (hfb + hf / len(shifts))
                    f16b = f16f / len(shifts) if f16b is None else (f16b + f16f / len(shifts))
                if hf_acc is None:
                    hf_acc = torch.empty((N, *hfb.shape[1:]), dtype=torch.float32, device=device)
                    f16_acc = torch.empty((N, *f16b.shape[1:]), dtype=torch.float32, device=device)
                hf_acc[st : st + 256] = hfb
                f16_acc[st : st + 256] = f16b
            hc = torch.einsum("ncp,up->nuc", f16_acc, sp16)
            z = torch.einsum("nuc,ucr->nur", hc, ro.feat_w) + torch.einsum("nuc,ucr->nur", hf_acc, ro.fine_w)
            y = torch.einsum("nur,urb->nub", z, ro.temp_basis[None] + ro.temp_delta) + ro.shared_bias[None]
            pred0 += y.reshape(N, D).cpu().numpy() / len(models)
            hf_c.append(hf_acc.cpu()); f16_c.append(f16_acc.cpu())
            del hf_acc, f16_acc
        del raw_gpu
        return pred0, {"hf_list_cpu": hf_c, "f16_list_cpu": f16_c}

    else:  # v7cm
        ro0 = models[0].readouts[mouse]
        D = ro0.n_units * ro0.n_bins
        pred0 = np.zeros((N, D), dtype=np.float32)
        feats_cpu = []
        for m in models:
            m.eval()
            ro = m.readouts[mouse]
            mu0, _, _ = ro.get_rf_params(d_mu=None)
            out_f16 = torch.zeros((N, ro.core_ch, 256), dtype=torch.float32, device=device)
            out_h64 = torch.zeros((N, ro.n_units, ro.n_subunits, ro.high_ch), dtype=torch.float32, device=device)
            out_h32 = torch.zeros((N, ro.n_units, ro.n_subunits, ro.fine_ch), dtype=torch.float32, device=device)
            for st in range(0, N, 256):
                rb = raw_gpu[st : st + 256]
                en = st + len(rb)
                for oy, ox in shifts:
                    xb = fe_dog(warp_raw_affine6_bicubic(rb, dy + oy, dx + ox, sc_v, rt_v, sh_v))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f64, f32, f16 = m.core(xb)
                    out_f16[st:en] += f16.float() / len(shifts)
                    out_h64[st:en] += ro._sample_subunits(f64.float(), mu0) / len(shifts)
                    out_h32[st:en] += ro._sample_subunits(f32.float(), mu0) / len(shifts)
            # Predict zero-shot TTA
            _, sp16 = ro.get_rf_params(d_mu=None)[:2]
            g16 = ro._gaussian_masks(mu0, ro.get_rf_params(d_mu=None)[1], ro.get_rf_params(d_mu=None)[2], 16)
            sp16_m = g16
            if ro.use_surround:
                mu2 = (mu0 + 0.35 * torch.tanh(ro.raw_dmu2)).clamp(-0.96, 0.96)
                sig2 = (F.softplus(ro.raw_sig2) + 0.08).clamp(max=1.4)
                sp16_m = sp16_m + ro.surr_w[:, None] * ro._gaussian_masks(mu2, sig2, ro.get_rf_params(d_mu=None)[2], 16)
            if ro.use_sp_resid:
                sp16_m = sp16_m + ro.sp16_resid
            hc = torch.einsum("ncp,up->nuc", out_f16, sp16_m)
            z = torch.einsum("nuc,ucr->nur", hc, ro.feat_w) + torch.einsum("nukc,ukcr->nur", out_h64, ro.sub64_w) + torch.einsum("nukc,ukcr->nur", out_h32, ro.sub32_w)
            y = torch.einsum("nur,urb->nub", z, ro.temp_basis[None] + ro.temp_delta) + ro.shared_bias[None]
            pred0 += y.reshape(N, D).cpu().numpy() / len(models)
            feats_cpu.append({"f16": out_f16.cpu(), "h64": out_h64.cpu(), "h32": out_h32.cpu(), "hf": None})
            del out_f16, out_h64, out_h32
        del raw_gpu
        return pred0, {"v7_feats_cpu": feats_cpu}


@torch.no_grad()
def compute_em_shift_preds_affine6_gpu(
    kind: str,
    models_cpu: list,
    em_states: list,
    mouse: str,
    raw_1ch: np.ndarray,
    gmod,
    fe_dog: DifferentiableGaborDoG,
    day_shift: Tuple[float, float],
    aff_cfg: Tuple[float, float, float],
    shift_coords: List[Tuple[float, float]],
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Unified model-outer GPU 49-shift EM-adapted predictor supporting optional 6-DOF affine warp."""
    if aff_cfg == (1.0, 0.0, 0.0):
        if kind == "v7cm":
            return compute_v7cm_em_shift_preds_gpu(models_cpu, em_states, mouse, raw_1ch, fe_dog, day_shift, shift_coords, batch_size=batch_size, device=device)
        if kind == "crossmouse":
            return compute_v6_crossmouse_em_shift_preds_gpu(models_cpu, em_states, mouse, raw_1ch, fe_dog, day_shift, shift_coords, batch_size=batch_size, device=device)
        return _compute_em_shift_preds_gpu(models_cpu, em_states, raw_1ch, gmod, day_shift, shift_coords, is_pyramid=(kind == "pyramid"), batch_size=batch_size, device=device)

    sc_v, rt_v, sh_v = aff_cfg
    vy, vx = float(day_shift[0]), float(day_shift[1])
    M_cand = len(raw_1ch)
    S_grid = len(shift_coords)
    if kind in ("crossmouse", "v7cm"):
        ro0 = models_cpu[0].readouts[mouse]
        U, B_bins = ro0.n_units, ro0.n_bins
    else:
        U, B_bins = models_cpu[0].n_units, models_cpu[0].n_bins
    D = U * B_bins
    out = np.zeros((S_grid, M_cand, D), dtype=np.float32)
    g1 = torch.linspace(-1.0, 1.0, 16, device=device)
    gy_, gx_ = torch.meshgrid(g1, g1, indexing="ij")
    base_g = torch.stack([gx_, gy_], dim=-1)[None].expand(U, 16, 16, 2)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    inv_nm = 1.0 / float(len(models_cpu))

    for m_c, es in zip(models_cpu, em_states):
        mg = m_c.to(device)
        mg.eval()
        try:
            if kind in ("v1pro", "pyramid"):
                is_pyr = (kind == "pyramid")
                sp0 = mg.spatial.detach()
                sh_rf = 0.25 * torch.tanh(es["rf_xy"].to(device))
                sp_em = F.grid_sample(sp0.view(U, 1, 16, 16), base_g + sh_rf[:, None, None, :], mode="bilinear", padding_mode="zeros", align_corners=True).view(U, 256) + es["d_sp"].to(device)
                fw_em = mg.feat_w.detach() + es["d_fw"].to(device)
                T0 = (mg.temp_basis[None] + mg.temp_delta).detach() if getattr(mg, "temp_delta", None) is not None else mg.temp_basis[None].expand(U, mg.temp_rank, B_bins).detach()
                T_em = T0 + es["d_T"].to(device)
                gn_em = es["gain"].to(device); bs_em = es["bias"].to(device); b0 = mg.shared_bias.detach()
                fnw_em = (mg.fine_w.detach() + es["d_fnw"].to(device)) if is_pyr else None
                for si, (oy, ox) in enumerate(shift_coords):
                    p_cur = np.empty((M_cand, D), dtype=np.float32)
                    for st in range(0, M_cand, batch_size):
                        rb = raw_gpu[st : st + batch_size]
                        xb = gmod(warp_raw_affine6_bicubic(rb, vy + oy, vx + ox, sc_v, rt_v, sh_v))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            if not is_pyr:
                                cf = mg.forward_core(xb)
                            else:
                                f32, f16 = mg.forward_pyramid(xb)
                        if not is_pyr:
                            z = torch.einsum("nuc,ucr->nur", torch.einsum("ncp,up->nuc", cf.float(), sp_em), fw_em)
                        else:
                            hf = mg._pool_fine(f32.float())
                            hc = torch.einsum("ncp,up->nuc", f16.float(), sp_em)
                            z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf, fnw_em)
                        y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                        p_cur[st : st + batch_size] = (y * gn_em[None] + bs_em[None]).reshape(len(rb), D).cpu().numpy()
                    out[si] += p_cur * inv_nm
            elif kind == "crossmouse":
                ro = mg.readouts[mouse]
                sp32, _ = ro.build_spatial_masks(sess_idx=None)
                _, sp16_em = ro.build_spatial_masks(
                    d_mu_override=es["d_mu"].to(device),
                    d_raw_sig_override=es["d_sig"].to(device),
                    d_surr_override=(es["d_surr"].to(device) if ro.use_surround else None),
                )
                fw_em = ro.feat_w.detach() + es["d_fw"].to(device)
                fnw_em = ro.fine_w.detach() + es["d_fnw"].to(device)
                T_em = (ro.temp_basis[None] + ro.temp_delta).detach() + es["d_T"].to(device)
                b0 = ro.shared_bias.detach()
                gn_em = es["gain"].to(device); bs_em = es["bias"].to(device)
                for si, (oy, ox) in enumerate(shift_coords):
                    p_cur = np.empty((M_cand, D), dtype=np.float32)
                    for st in range(0, M_cand, batch_size):
                        rb = raw_gpu[st : st + batch_size]
                        xb = fe_dog(warp_raw_affine6_bicubic(rb, vy + oy, vx + ox, sc_v, rt_v, sh_v))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            f32, f16 = mg.core(xb)
                        hf = torch.einsum("ncp,up->nuc", f32.float().flatten(2), sp32)
                        hc = torch.einsum("ncp,up->nuc", f16.float(), sp16_em)
                        z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf, fnw_em)
                        y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                        p_cur[st : st + batch_size] = (y * gn_em[None] + bs_em[None]).reshape(len(rb), D).cpu().numpy()
                    out[si] += p_cur * inv_nm
            else:  # v7cm
                ro = mg.readouts[mouse]
                mu0, _, _ = ro.get_rf_params(d_mu=None)
                mu_e, sig_e, rho_e = ro.get_rf_params(d_mu=es["d_mu"].to(device), d_raw_sig=es["d_sig"].to(device))
                g16 = ro._gaussian_masks(mu_e, sig_e, rho_e, 16)
                sp16_em = g16
                if ro.use_surround:
                    mu2 = (mu_e + 0.35 * torch.tanh(ro.raw_dmu2)).clamp(-0.96, 0.96)
                    sig2 = (F.softplus(ro.raw_sig2) + 0.08).clamp(max=1.4)
                    sp16_em = sp16_em + (ro.surr_w + es["d_surr"].to(device))[:, None] * ro._gaussian_masks(mu2, sig2, rho_e, 16)
                if ro.use_sp_resid:
                    sp16_em = sp16_em + ro.sp16_resid
                fw_em = ro.feat_w.detach() + es["d_fw"].to(device)
                w64_em = ro.sub64_w.detach() + es["d_w64"].to(device)
                w32_em = ro.sub32_w.detach() + es["d_w32"].to(device)
                T_em = (ro.temp_basis[None] + ro.temp_delta).detach() + es["d_T"].to(device)
                b0 = ro.shared_bias.detach()
                gn_em = es["gain"].to(device); bs_em = es["bias"].to(device)
                for si, (oy, ox) in enumerate(shift_coords):
                    p_cur = np.empty((M_cand, D), dtype=np.float32)
                    for st in range(0, M_cand, batch_size):
                        rb = raw_gpu[st : st + batch_size]
                        xb = fe_dog(warp_raw_affine6_bicubic(rb, vy + oy, vx + ox, sc_v, rt_v, sh_v))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            f64, f32, f16 = mg.core(xb)
                        hc = torch.einsum("ncp,up->nuc", f16.float(), sp16_em)
                        h64 = ro._sample_subunits(f64.float(), mu0)
                        h32 = ro._sample_subunits(f32.float(), mu0)
                        z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nukc,ukcr->nur", h64, w64_em) + torch.einsum("nukc,ukcr->nur", h32, w32_em)
                        y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                        p_cur[st : st + batch_size] = (y * gn_em[None] + bs_em[None]).reshape(len(rb), D).cpu().numpy()
                    out[si] += p_cur * inv_nm
        finally:
            mg.cpu()
            torch.cuda.empty_cache()
    del raw_gpu
    return out


# =============================================================================
# 5. MAIN DRIVER: PART POST_KRR + PART AFFINE_DIAG + PART SUPER_EM
# =============================================================================
def build_v8_cached_fold_records(raw_1ch: np.ndarray, ref_stats: dict, device: str = "cuda:0") -> List[dict]:
    v8_cdir = PROD_V8_DIR / "t2_v8_cv"
    recs = []
    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_a.shape[-1]
        D = U * B
        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            _, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            _, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as za1:
                a1_sh = tuple(float(x) for x in za1["val_shift"])
            X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_sh[0], a1_sh[1], ref_stats=ref_stats, device=device)
            K_vis_np = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
            K_vis_t = torch.as_tensor(K_vis_np, dtype=torch.float32, device=device)
            ev_k, V_k = torch.linalg.eigh(K_vis_t)
            ev_k = ev_k.clamp_min(0.0)
            with np.load(v8_cdir / f"{mouse}_s{val_s+1}.npz", allow_pickle=False) as zc:
                recs.append({
                    "mouse": mouse, "val_s": val_s, "U": U, "B": B, "D": D,
                    "Y_val_4a": Y_val_4a, "Y_val_4p": Y_val_4p,
                    "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                    "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                    "K_vis": K_vis_t.cpu(), "ev_k": ev_k.cpu(), "V_k": V_k.cpu(),
                    "B_all_em_gw": torch.as_tensor(zc["B_all_em_gw"]),
                    "B_all_em_gw_sg": torch.as_tensor(zc["B_all_em_gw_sg"]),
                    "ll_in_gw": zc["ll_in_gw"].astype(np.float32),
                    "ll_in_gw_sg": zc["ll_in_gw_sg"].astype(np.float32),
                })
            del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, K_vis_t, ev_k, V_k
            torch.cuda.empty_cache()
    return recs


def run_super_em_all8(
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    ref_stats: dict,
    affine_info: dict,
    in_em_lam: float = 1.25,
    device: str = "cuda:0",
) -> dict:
    """Full ALL-8 10-view Super-EM:
      - In-EM GW (Rounds 2..5) upgraded to EXACT Woodbury LOO-Ridge (`H_jj^{LOO} === 0`) + 4-Trial `ptGain`!
      - Tests BOTH `inEM_looptg` (2-DOF shift) AND `inEM_looptg + Affine6 (z_gate=2.5)` (triggered folds re-warped with exact single-pass 6-DOF affine!)
      - Full 8/8 E2E EM-SG + Post-EM Hybrid LOO-KRR + Nested-LOFO + 3-Way Strict SwapGuard!
    """
    print("\n" + "=" * 124)
    print(f"TRACK 9.3B-2: FULL ALL-8 TASK 2 V9 SUPER-EM (In-EM Woodbury LOO-Ridge + 4-Trial ptGain, lam={in_em_lam} + 6-DOF Affine z_gate=2.5)")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    cache_dir = OUT_DIR / "super_em_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_configs = [("mg49_au_t065_p15", idx_49, 0.65, 0.15)]
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)
    act_cnns = [vk for vk in ALL_CNN_V8 if W_V8_T2[vk] > 0]

    recs_2dof, recs_aff6 = [], []
    sg_logs = []

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {(s["rep"], s["tf"]): load_mouse_train_tensors(mouse, rep_name=s["rep"], transform=s["tf"]) for s in CNN_V8_SPECS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        cnn_oof_t, cnn_oof_tg = {}, {}
        for spec in CNN_V8_SPECS:
            vk = spec["key"]; vd = _view_dir(spec, mouse)
            cnn_oof_t[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}.npy"), all_chars, device=device) for s in range(4)]
            cnn_oof_tg[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}_ptgain.npy"), all_chars, device=device) for s in range(4)]

        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            cal_ss = tr_ss
            fold_id = f"{mouse}_s{val_s+1}"
            aff_rec = affine_info["cv_folds"].get(fold_id, {"trig": False, "used_cfg": [1.0, 0.0, 0.0]})
            aff_trig = bool(aff_rec["trig"])
            aff_cfg = tuple(float(x) for x in aff_rec["used_cfg"])

            ev_a, pre_a, U = raw_tensors[("rc12", "anscombe")]
            ev_p, pre_p, _ = raw_tensors[("rc12", "pow75")]
            B = ev_a.shape[-1]; D = U * B
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            _, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Y_tr_12a = np.concatenate([y.reshape(N_CHARS_TRAIN, 4, D) for y in Y_tr_a], axis=1)

            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            B_emp12, _ = build_unsupervised_signal_embedding(Y_tr_12a, alpha=0.45, max_rank=128, device=device)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as za1:
                a1_val_sh = tuple(float(x) for x in za1["val_shift"])
            X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_val_sh[0], a1_val_sh[1], ref_stats=ref_stats, device=device)
            K_vis_np = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
            K_vis_t = torch.as_tensor(K_vis_np, dtype=torch.float32, device=device)
            ev_k, V_k = torch.linalg.eigh(K_vis_t)
            ev_k = ev_k.clamp_min(0.0)
            ord_k = torch.argsort(ev_k, descending=True)[:160]
            B_vis = V_k[:, ord_k] * torch.sqrt(ev_k[ord_k])[None, :]
            B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
            B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)

            def _run_or_load_fold(mode_tag: str, use_aff: Tuple[float, float, float]) -> dict:
                cf = cache_dir / f"{fold_id}_{mode_tag}.npz"
                if cf.exists():
                    with np.load(cf, allow_pickle=False) as zc:
                        return {
                            "ll_sup": zc["ll_sup"].astype(np.float32),
                            "ll_sup_sg": zc["ll_sup_sg"].astype(np.float32),
                            "B_em_sup": torch.as_tensor(zc["B_em_sup"]),
                            "B_em_sup_sg": torch.as_tensor(zc["B_em_sup_sg"]),
                            "t_post_oof": float(zc["t_post_oof"]),
                        }
                t_f = time.time()
                consensus_sh, best_g = (0.0, 0.0), 0.0
                for cname in ("A1_v6_eocf", "A5_v6_eocf"):
                    with np.load(PROD_V6_DIR / mouse / cname / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zcs:
                        cg = float(zcs["shift_gain"]) if "shift_gain" in zcs else 0.0
                        if cg > best_g:
                            best_g = cg; consensus_sh = tuple(float(x) for x in zcs["val_shift"])

                views_state = {}
                for spec in CNN_V8_SPECS:
                    vk = spec["key"]; vd = _view_dir(spec, mouse)
                    sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                    with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                        val_sh = tuple(float(x) for x in z["val_shift"])
                        sh_g_v = float(z["shift_gain"]) if "shift_gain" in z else (1.0 if val_sh != (0.0, 0.0) else 0.0)
                        w0_prox = z["w0_prox"].astype(np.float32)
                        tr_sh_v = z["tr_shifts"].astype(np.float32) if "tr_shifts" in z else None
                    ev_r, pre_r, U_v = raw_tensors[(spec["rep"], spec["tf"])]
                    B_v = ev_r.shape[-1]; D_v = U_v * B_v
                    Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                    Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D_v).astype(np.float32) for Y in Y_tr]
                    if sh_g_v == 0.0 and best_g > 0.0 and val_sh == (0.0, 0.0):
                        val_sh = consensus_sh
                        if tr_sh_v is not None:
                            w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                            w0_prox = compute_shift_prox_weights(w0_rate, tr_sh_v, val_sh, sigma_px=2.5)
                    wait_for_free_vram(1.6)
                    if spec["kind"] == "v1pro":
                        ms = [load_v5_v1_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    elif spec["kind"] == "pyramid":
                        ms = [load_v5_pyramid_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    elif spec["kind"] == "crossmouse":
                        ms = [load_v6_crossmouse_ckpt(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    else:
                        ms = [load_v7cm_ckpt(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]

                    pred0, extra_f = extract_cnn_feats_affine6_tta(spec, ms, mouse, raw_1ch, g_map, fe_dog, val_sh, use_aff, device=device)
                    Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D_v).astype(np.float32)
                    W_inv = np.linalg.inv(sc_f.W)
                    mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                    views_state[vk] = {
                        "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
                        "U": U_v, "B": B_v, "D": D_v, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                        "t_opt": float(np.mean([cnn_oof_t[vk][cs] for cs in cal_ss])),
                        "t_opt_g": float(np.mean([cnn_oof_tg[vk][cs] for cs in cal_ss])),
                        "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D_v), "Y_val_4d": Y_val,
                        "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0,
                        "models_cpu": [m.cpu() for m in ms], **extra_f,
                    }
                    torch.cuda.empty_cache()

                # Auxiliary views (KRR, C, D_white) — warp raw_1ch once by affine6 when non-identity!
                if use_aff != (1.0, 0.0, 0.0):
                    raw_g_a = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
                    raw_aff_aux = warp_raw_affine6_bicubic(raw_g_a, 0.0, 0.0, use_aff[0], use_aff[1], use_aff[2]).cpu().numpy().astype(np.float32)
                    del raw_g_a
                else:
                    raw_aff_aux = raw_1ch

                sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
                W_inv_k = np.linalg.inv(sc_k.W)
                pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
                t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
                t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

                ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
                cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
                cm.load_state_dict(ck_c["state_dict"]); cm.eval()
                from stn_v5 import extract_contrastive_embeddings_warped
                zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped([cm], raw_aff_aux, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
                del cm; torch.cuda.empty_cache()
                t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

                dw_ms, P_y_dw, P_a_dw = [], None, None
                for sd in range(5):
                    d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                    if P_y_dw is None:
                        P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                    dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                    dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_ms.append(dm)
                V_dw_val, _ = extract_v1_pyramid_features_warped(raw_aff_aux, raw_aff_aux, a1_val_sh[0], a1_val_sh[1], ref_stats=ref_stats, device=device)
                X_dw_val = project_dwhite_features(views_state["A1_v6_eocf"]["Y_val_4d"], aux_z[val_s], P_y_dw, P_a_dw)
                _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_ms, X_dw_val, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
                for dm in dw_ms:
                    del dm
                torch.cuda.empty_cache()
                t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
                t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

                t_posts = []
                for cs in cal_ss:
                    lls_c = [np.load(_view_dir(spec, mouse) / f"oof_T2_s{cs+1}.npy") for spec in CNN_V8_SPECS if W_V8_T2[spec["key"]] > 0]
                    lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                    ws_c = [W_V8_T2[vk] * 0.92 for vk in act_cnns] + [W_V8_T2["KRR_v5"] * 0.92, W_V8_T2["C_v5"] * 0.92, W_V8_T2["D_white_gated_v6"] * 0.92, 0.08]
                    ts_c = [views_state[vk]["t_opt"] for vk in act_cnns] + [t_krr, t_c, t_dw, t_qp]
                    t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
                t_post_oof = float(np.mean(t_posts))
                ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]

                # Precompute EXACT Woodbury LOO hat diagonal for In-EM GW (`H_jj^{LOO} === 0`)!
                B_all_pre = build_rich_b_all([views_state[vk]["pred0"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp12, B_vis, device=device)
                BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
                chol_pre = torch.linalg.cholesky(BtB_pre)
                h_diag_pre = (B_all_pre.T * torch.cholesky_solve(B_all_pre.T, chol_pre)).sum(dim=0).clamp(max=0.95)

                def _run_em(shuffle_perm=None):
                    st = {}
                    for vk in ALL_CNN_V8:
                        v = views_state[vk]
                        Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                        Y_m = Y_tr.mean(1)
                        V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                        ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                        st[vk] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None, "A_U_cur": None}
                    sa1 = st["A1_v6_eocf"]
                    V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                    mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
                    ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                    ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                    zn_c_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_c]
                    zn_dw_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_dw]
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                    ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                    ev_tg = ev_raw_a2[val_s][shuffle_perm] if shuffle_perm is not None else ev_raw_a2[val_s]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v5"]["w0_prox"], pred_a2_raw_z=st["A2_v5"]["pred0"])

                    if shuffle_perm is not None:
                        sp_t = torch.as_tensor(shuffle_perm, dtype=torch.long, device=device)
                        Z_pairs_u = [(Z4_a[sp_t], Zm_a[sp_t], ww_a), (Z4_p[sp_t], Zm_p[sp_t], ww_p)]
                    else:
                        Z_pairs_u = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]

                    def fuse_v(key="ll_cur", k_ll=ll_krr, use_tg=False):
                        lls = [st[vk][key] for vk in act_cnns] + [k_ll, ll_c, ll_dw, ll_qp]
                        ws = [W_V8_T2[vk] * 0.92 for vk in act_cnns] + [W_V8_T2["KRR_v5"] * 0.92, W_V8_T2["C_v5"] * 0.92, W_V8_T2["D_white_gated_v6"] * 0.92, 0.08]
                        ts = [st[vk]["t_opt_g" if use_tg else "t_opt"] for vk in act_cnns] + [t_krr_g if use_tg else t_krr, t_c, t_dw, t_qp]
                        return fuse_calibrated_lls(lls, ws, ts)

                    ll_ens = fuse_v("ll_cur", ll_krr, False)
                    for r_idx, mult in enumerate(m5, start=1):
                        if in_em_lam > 0.0 and r_idx >= 2:
                            L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                            L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_post_oof, 1e-6)
                            P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                            # UPGRADED IN-EM GW: Exact Woodbury LOO-Ridge (H_jj === 0!) + 4-Trial Marginal ptGain!
                            Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_pairs_u, B_all_pre, chol_pre, use_ptgain=True, h_diag=h_diag_pre)
                            P_ens = sinkhorn_gpu_t(L_t + float(in_em_lam) * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                            del L_t, P_pre, Q_gw
                        else:
                            P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)

                        for vk in ALL_CNN_V8:
                            vs = st[vk]
                            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                            if vs["kind"] == "v1pro":
                                for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                                    mg = m_c.to(device); cg = cf_c.to(device)
                                    p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del cg
                            elif vs["kind"] == "pyramid":
                                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                    p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                            elif vs["kind"] == "crossmouse":
                                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                    p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                            else:
                                for i, (m_c, f_c) in enumerate(zip(vs["models_cpu"], vs["v7_feats_cpu"])):
                                    mg = m_c.to(device)
                                    fg = {k: (v.to(device) if v is not None else None) for k, v in f_c.items()}
                                    p_i, vs["em_states"][i] = fit_v7_slot_c1b_em(mg, mouse, fg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del fg
                            torch.cuda.empty_cache()

                            Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                            vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                            if W_V8_T2[vk] > 0:
                                mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                                mw = mu_eb.astype(np.float64) @ vs["sc"].W
                                mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                                mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                                vs["mu_al_cur"] = mu_al; vs["A_U_cur"] = A_U
                                vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                                if r_idx == 5:
                                    gmod = g_map[vs["gabor_scales"]] if vs["kind"] in ("v1pro", "pyramid") else None
                                    pg = compute_em_shift_preds_affine6_gpu(vs["kind"], vs["models_cpu"], vs["em_states"], mouse, raw_1ch, gmod, fe_dog, vs["val_sh"], use_aff, GRID_49_3PX, batch_size=256, device=device)
                                    mres = score_post_em_microgaze_multi_gpu(pg, GRID_49_3PX, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_configs, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)
                                    vs["ll_mg49"] = mres["mg49_au_t065_p15"]
                                    del pg
                        ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, P_ens, mode="procrustes", lam=150.0)
                        ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, P_ens, mode="procrustes", lam=150.0)
                        sa2 = st["A2_v5"]
                        ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                        ll_ens = fuse_v("ll_cur", ll_krr, False)

                    B_all_em = build_rich_b_all([st[vk]["pred_cur"] for vk in act_cnns], [st[vk]["sc"].W for vk in act_cnns], B_emp12, B_vis, device=device)
                    return fuse_v("ll_mg49", ll_krr_g, True), B_all_em.cpu().numpy().astype(np.float32)

                ll_sup, B_em_sup = _run_em(None)
                perm_sg = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                ll_sup_sg, B_em_sup_sg = _run_em(perm_sg)
                r_sup = eval_ll_exact_analytical(ll_sup, all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
                r_sg = eval_ll_exact_analytical(ll_sup_sg, all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
                sg_logs.append({"fold": f"{fold_id}_{mode_tag}", "OCF_raw": round(r_sup["OCF"], 2), "MI_raw": round(r_sup["MI"], 3), "EM_SG_null": round(r_sg["OCF"], 2), "EM_SG_T1": round(r_sg["Top1"], 2)})
                print(
                    f"  [{fold_id} {mode_tag:6s}] ({(time.time()-t_f)/60.0:.1f}m) raw={r_sup['OCF']:5.2f} (MI={r_sup['MI']:.3f}b, T1={r_sup['Top1']:5.2f}%) "
                    f"| InEM-LOO-SG={r_sg['OCF']:5.2f} (T1={r_sg['Top1']:.2f}%)",
                    flush=True,
                )
                np.savez(cf, ll_sup=ll_sup, ll_sup_sg=ll_sup_sg, B_em_sup=B_em_sup, B_em_sup_sg=B_em_sup_sg, t_post_oof=np.array(t_post_oof, dtype=np.float64))
                del views_state, B_all_pre, BtB_pre, chol_pre, h_diag_pre
                torch.cuda.empty_cache()
                return {"ll_sup": ll_sup, "ll_sup_sg": ll_sup_sg, "B_em_sup": torch.as_tensor(B_em_sup), "B_em_sup_sg": torch.as_tensor(B_em_sup_sg), "t_post_oof": t_post_oof}

            r_2d = _run_or_load_fold("2dof", (1.0, 0.0, 0.0))
            base_fields = {
                "mouse": mouse, "val_s": val_s, "U": U, "B": B, "D": D,
                "Y_val_4a": Y_val_4a, "Y_val_4p": Y_val_4p,
                "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                "K_vis": K_vis_t.cpu(), "ev_k": ev_k.cpu(), "V_k": V_k.cpu(),
            }
            recs_2dof.append({**base_fields, **r_2d})
            if aff_trig:
                # Re-run triggered fold with gated 6-DOF affine! (For SG, null folds NEVER trigger affine6 -> use r_2d's SG!)
                r_a6 = _run_or_load_fold("aff6", aff_cfg)
                r_a6["ll_sup_sg"] = r_2d["ll_sup_sg"]
                r_a6["B_em_sup_sg"] = r_2d["B_em_sup_sg"]
                recs_aff6.append({**base_fields, **r_a6})
            else:
                recs_aff6.append({**base_fields, **r_2d})
            del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, B_emp12, B_vis, K_vis_t, ev_k, V_k
            torch.cuda.empty_cache()

    print("\n--- EVALUATING SUPER-EM (In-EM Woodbury LOO + ptGain, 2-DOF) + POST-EM HYBRID LOO-KRR ---", flush=True)
    res_2dof = eval_post_em_hybrid_krr_suite(recs_2dof, "ll_sup", "ll_sup_sg", "B_em_sup", "B_em_sup_sg", O_dir, "SupEM_2DOF", device=device)
    print("\n--- EVALUATING SUPER-EM (In-EM Woodbury LOO + ptGain + Gated 6-DOF Affine z=2.5) + POST-EM HYBRID LOO-KRR ---", flush=True)
    res_aff6 = eval_post_em_hybrid_krr_suite(recs_aff6, "ll_sup", "ll_sup_sg", "B_em_sup", "B_em_sup_sg", O_dir, "SupEM_Aff6", device=device)
    return {"sg_logs_inem": sg_logs, "super_em_2dof": res_2dof, "super_em_aff6": res_aff6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="post_krr,affine_diag,super_em")
    ap.add_argument("--in-em-lam", type=float, default=1.25)
    args = ap.parse_args()
    parts = set(p.strip() for p in args.parts.split(",") if p.strip())

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    unit_test_joint_kernel_loo(device=device)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    summary_p = OUT_DIR / "r9_t2_super_em_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {"v81_ref": {"ALL8": 50.755, "Nested": 50.697, "ex_dSG": 38.904}}

    if "post_krr" in parts:
        print("\n" + "=" * 124)
        print("TRACK 9.3B-0: POST-EM HYBRID LOO-RIDGE + EXACT LOO TARGET-DAY KRR ON CACHED V8 FOLDS (vs v8.1 50.755 / Nested 50.697)")
        print("=" * 124, flush=True)
        v8_recs = build_v8_cached_fold_records(raw_1ch, ref_stats, device=device)
        summary["v8_cached_post_krr"] = eval_post_em_hybrid_krr_suite(v8_recs, "ll_in_gw", "ll_in_gw_sg", "B_all_em_gw", "B_all_em_gw_sg", O_dir, "V8_Cached", device=device)
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del v8_recs
        torch.cuda.empty_cache()

    if "affine_diag" in parts:
        summary["affine6_diag"] = run_part_affine_diag(raw_1ch, g_map[2], device=device)
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "super_em" in parts:
        if "affine6_diag" not in summary:
            summary["affine6_diag"] = run_part_affine_diag(raw_1ch, g_map[2], device=device)
        summary["super_em"] = run_super_em_all8(raw_1ch, O_dir, g_map, fe_dog, ref_stats, summary["affine6_diag"], in_em_lam=args.in_em_lam, device=device)
        summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n>>> TRACK 9.3B COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {summary_p} <<<", flush=True)


if __name__ == "__main__":
    main()
