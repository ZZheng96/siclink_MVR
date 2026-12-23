"""Round 11.0 — Step 1 Zero-Retrain High-Leverage Verification Suite (`exp_r11_0_zero_retrain_high_leverage.py`).

Tests TWO zero-retrain, zero-bloat physics breakthroughs strictly on ALL-8 zero-leakage CV + 3-way SwapGuard:
  PART A — TASK 3 ZERO-RETRAIN BREAKTHROUGHS (`rep 0..2 -> rep 3` ALL-8, ZERO model retraining!):
    A1. Interior `w_nc` optimum sweep `w in [0.00, 0.32..0.64]` on T3 Bank (`v7.1 10v + 5-sd Triple-NC MG49_t05`),
        resolving the `w=0.40` upper boundary hit in Track 10.4 (`25.970`, `MI=3.443b`).
    A2. Same-Day `NeuroCLIP` Empirical `N2N` (`rep 0..2 -> rep 3`!) from existing 15 `rep 0..2`-only checkpoints:
        extracts empirical neural embeddings `zn_tr` (3 same-day reps) & `zn_val` (rep 3, real + TRUE unit-perm),
        scores `N2N-mean`, microgaze-marginalized `N2N-LSE(tau=0.5/1.0)`, and `N2N-same+xday` (using all 4 sessions'
        aligned neural embeddings), then fuses cleanly with `N2V (MG49_t05)` + `v7.1` 10-view Bank!
    A3. Same-Day Task 3 `PostGW` (Exact Woodbury LOO-Ridge, `H_jj^LOO == 0`, 3-subspace `Z_ansc + Z_pow75 + Z_nc`
        fitted strictly on `rep 0..2` same-day noise/signal subspace, `B_src = B_emp3 + B_nc_vis + B_vis`)
        with full Strict Nested-LOFO + `ColPermAbl` + `RowSG` + `TrueUC_SG`!

  PART B — TASK 2 COLUMN-PURITY WEIGHTED GENERALIZED WOODBURY LOO-RIDGE `PostGW` (ZERO retrain!):
    Replaces uniform character weights `w_j == 1` in Post-EM 3-Subspace LOO-Ridge `PostGW` with column-purity weights
      `w_j = (sum_i P_{ij}^2)^gamma / mean(...)`   (and `max_i P_{ij}` check)
    using exact generalized weighted Woodbury hat diagonal:
      `h_jj^(W) = w_j * B_j (B^T W B + ridge I)^{-1} B_j^T`,   `mu_j^LOO = (mu_j - h_jj^(W) Y_bar_j) / (1 - h_jj^(W))`.
    Includes mandatory brute-force numerical unit test (`max|err| < 1e-4`, `max|d mu_j^LOO / d Y_j| < 1e-5`) and runs
    on cached Stage-2 `inEM_nc` ALL-8 folds + Strict Nested-LOFO + FULL 8/8 3-way `TrueUC_SG`!

Saves strictly under `/data/siclink/work/prod_v11/r11_0_zero_retrain/`.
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

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r8_t2_gw_and_transport import (
    build_unsupervised_signal_embedding,
    sinkhorn_gpu_t,
)
from exp_r9_neuroclip_poc import (
    NeuroCLIPNet,
    fit_unit_spatial_whitener,
    make_dual_channel_neural,
)
from exp_r9_t2_super_em import OUT_DIR as SUP_R9_DIR
from exp_r10_neuroclip_v2_poc import (
    CM_DIR,
    POW75_DIR,
    PROD_V10_DIR,
    NeuroCLIPCrossMouseNet,
    NeuroCLIPPow75Net,
    load_t3_base_10v,
)
from gabor_krr import build_mixed_kernel
from neural_decoder import load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, load_spec_cluster_bank
from prod_task3_v6 import W_V6_T3
from prod_train_v10 import ANSC_DIR
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    extract_v1_pyramid_features_warped,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v10_t2_all8_em import (
    NC_DIRS,
    NC_FAMS,
    V10_CV_DIR,
    augment_b_with_nc,
    build_nc_vis_basis,
    build_shared_fold_geometry,
    build_triple_nc_for_folds,
    load_all8_neuroclip_bundle,
)

OUT_DIR = Path("/data/siclink/work/prod_v11/r11_0_zero_retrain")
NC_FAMILIES = (
    ("ansc", ANSC_DIR, "anscombe"),
    ("pow75", POW75_DIR, "pow75"),
    ("cm", CM_DIR, "anscombe"),
)


# =============================================================================
# 0. EXACT GENERALIZED WEIGHTED WOODBURY LOO-RIDGE + NUMERICAL UNIT TEST
# =============================================================================
@torch.no_grad()
def score_subspace_r_rep_ptgain(
    Zr_sub: torch.Tensor,   # (N, R, r)
    mu_sub: torch.Tensor,   # (N, r)
    w_mode: torch.Tensor,   # (r,)
    gain_sigma: float = 0.20,
    use_ptgain: bool = True,
) -> torch.Tensor:
    """Exact Gaussian / marginal ptGain log-likelihood across R target trials in target whitened subspace (R=1 or R=4)."""
    R = Zr_sub.shape[1]
    sw = torch.sqrt(w_mode.clamp_min(1e-4))[None, :]
    M_w = mu_sub * sw
    mn2 = M_w.square().sum(dim=1)[None, :]
    if not use_ptgain:
        Zm_w = Zr_sub.mean(dim=1) * sw
        zn2 = Zm_w.square().sum(dim=1, keepdim=True)
        return -0.5 * (zn2 + mn2 - 2.0 * (Zm_w @ M_w.T)) * float(R)

    sg2 = float(gain_sigma) ** 2
    denom = 1.0 + sg2 * mn2
    log_den = torch.log(denom)
    ll = torch.zeros((Zr_sub.shape[0], mu_sub.shape[0]), dtype=torch.float32, device=Zr_sub.device)
    for r_i in range(R):
        Zr_w = Zr_sub[:, r_i, :] * sw
        zn2 = Zr_w.square().sum(dim=1, keepdim=True)
        zm = Zr_w @ M_w.T
        d2 = (zn2 + mn2 - 2.0 * zm).clamp_min(0.0)
        proj = zm - mn2
        d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
        ll = ll - 0.5 * (d2_m + log_den)
    return ll


@torch.no_grad()
def weighted_woodbury_loo_predict(
    B_src: torch.Tensor,    # (N, d)
    Y_bar: torch.Tensor,    # (N, r)
    w_col: torch.Tensor,    # (N,) positive weights (mean=1)
    ridge: float = 20.0,
    max_h: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact column-weighted Woodbury Leave-One-Out Ridge: H_jj^LOO == 0 identically!"""
    d = B_src.shape[1]
    Bw = B_src * w_col[:, None]
    A_w = B_src.T @ Bw + float(ridge) * torch.eye(d, device=B_src.device, dtype=torch.float32)
    chol_w = torch.linalg.cholesky(A_w)
    M_hat = torch.cholesky_solve(Bw.T @ Y_bar, chol_w)
    mu = B_src @ M_hat
    H_col = torch.cholesky_solve(B_src.T, chol_w)
    h_diag = (w_col * (B_src.T * H_col).sum(dim=0)).clamp(min=0.0, max=float(max_h))
    mu_loo = (mu - h_diag[:, None] * Y_bar) / (1.0 - h_diag[:, None])
    return mu_loo, h_diag


@torch.no_grad()
def unit_test_weighted_woodbury_loo(device: str = "cuda:0") -> dict:
    """Brute-force verify exact equality of weighted Woodbury LOO vs dropping row j, and exact H_jj^LOO == 0."""
    torch.manual_seed(11001)
    N, d, r = 320, 48, 12
    B = F.normalize(torch.randn((N, d), device=device, dtype=torch.float32), dim=1)
    Y = torch.randn((N, r), device=device, dtype=torch.float32)
    raw_w = torch.exp(torch.randn(N, device=device, dtype=torch.float32) * 0.9)
    w = raw_w / raw_w.mean()
    ridge = 15.0

    mu_wb, h_diag = weighted_woodbury_loo_predict(B, Y, w, ridge=ridge, max_h=0.9999)
    # Brute-force leave-one-out on 20 rows + sensitivity check d(mu_wb[j]) / d(Y[j])
    max_bf_err = 0.0
    max_self_echo = 0.0
    I_d = torch.eye(d, device=device, dtype=torch.float32)
    for j in range(0, N, 16):
        mask = torch.ones(N, dtype=torch.bool, device=device)
        mask[j] = False
        Bm, Ym, wm = B[mask], Y[mask], w[mask]
        M_mj = torch.linalg.solve(Bm.T @ (Bm * wm[:, None]) + ridge * I_d, (Bm * wm[:, None]).T @ Ym)
        mu_bf = B[j] @ M_mj
        err = float((mu_wb[j] - mu_bf).abs().max().item())
        if err > max_bf_err:
            max_bf_err = err
        # Perturb Y[j] by +100.0 and confirm mu_wb[j] is 100% invariant (H_jj^LOO == 0!)
        Y_pert = Y.clone()
        Y_pert[j] += 100.0
        mu_p, _ = weighted_woodbury_loo_predict(B, Y_pert, w, ridge=ridge, max_h=0.9999)
        se = float((mu_p[j] - mu_wb[j]).abs().max().item()) / 100.0
        if se > max_self_echo:
            max_self_echo = se

    assert max_bf_err < 1e-4, f"Weighted Woodbury LOO brute-force mismatch: {max_bf_err}"
    assert max_self_echo < 1e-5, f"Weighted Woodbury LOO self-echo leak: {max_self_echo}"
    print(
        f"[UNIT TEST PASS] Weighted Woodbury LOO-Ridge: max|bf_err|={max_bf_err:.2e}, "
        f"max|H_jj^LOO|={max_self_echo:.2e}, max(h_diag)={float(h_diag.max().item()):.4f}",
        flush=True,
    )
    return {"max_bf_err": max_bf_err, "max_H_jj_LOO": max_self_echo}


@torch.no_grad()
def run_post_gw_weighted_loo(
    L_unary: np.ndarray,
    t_unary: float,
    Z_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],  # list of (Zr_sub, Zm_sub, w_wien)
    B_src: torch.Tensor,
    lam_gw: float = 2.25,
    ridge: float = 20.0,
    gamma_purity: float = 0.0,       # 0.0 == exact v10 unweighted Woodbury LOO!
    purity_mode: str = "p2",         # "p2" (sum_i P_{ij}^2) or "pmax" (max_i P_{ij})
    n_steps: int = 8,
    eta: float = 0.45,
    use_ptgain: bool = True,
    sink_mult: float = 0.65,
    device: str = "cuda:0",
) -> np.ndarray:
    """Generalized Column-Purity Weighted Woodbury LOO-Ridge Post-EM GW (exact v10 parity when gamma_purity==0)."""
    L_u = torch.as_tensor(L_unary, dtype=torch.float32, device=device)
    L0 = (L_u - L_u.mean(dim=1, keepdim=True)) / max(float(t_unary), 1e-6)
    if lam_gw <= 0.0:
        return L0.cpu().numpy().astype(np.float32)

    N, d = B_src.shape
    P = sinkhorn_gpu_t(L0, temp=sink_mult, n_iters=40)

    # Precompute static Cholesky/hat diagonal ONLY when unweighted (gamma_purity == 0)
    static_chol = static_h = None
    if gamma_purity == 0.0:
        BtB = B_src.T @ B_src + float(ridge) * torch.eye(d, device=device, dtype=torch.float32)
        static_chol = torch.linalg.cholesky(BtB)
        H_col = torch.cholesky_solve(B_src.T, static_chol)
        static_h = (B_src.T * H_col).sum(dim=0).clamp(max=0.95)
        del BtB, H_col

    Q_last = None
    for _ in range(n_steps):
        if gamma_purity > 0.0:
            if purity_mode == "p2":
                pj = P.square().sum(dim=0).clamp_min(1e-6)
            elif purity_mode == "pmax":
                pj = P.max(dim=0).values.clamp_min(1e-6)
            else:
                raise ValueError(purity_mode)
            w_raw = pj.pow(float(gamma_purity))
            w_col = w_raw / w_raw.mean().clamp_min(1e-8)
            # Precompute weighted Cholesky & h_diag ONCE per step, shared across all subspaces in Z_pairs!
            Bw = B_src * w_col[:, None]
            A_w = B_src.T @ Bw + float(ridge) * torch.eye(d, device=device, dtype=torch.float32)
            chol_s = torch.linalg.cholesky(A_w)
            H_col = torch.cholesky_solve(B_src.T, chol_s)
            h_s = (w_col * (B_src.T * H_col).sum(dim=0)).clamp(min=0.0, max=0.95)
            del A_w, H_col
        else:
            Bw = B_src
            chol_s = static_chol
            h_s = static_h

        Q_acc = None
        for Zr_s, Zm_s, ww_s in Z_pairs:
            Y_bar = P.T @ Zm_s
            M_hat = torch.cholesky_solve(Bw.T @ Y_bar, chol_s)
            mu_sub = B_src @ M_hat
            mu_sub = (mu_sub - h_s[:, None] * Y_bar) / (1.0 - h_s[:, None])
            Q_s = score_subspace_r_rep_ptgain(Zr_s, mu_sub, ww_s, gain_sigma=0.20, use_ptgain=use_ptgain)
            Q_s = Q_s - Q_s.mean(dim=1, keepdim=True)
            Q_s = Q_s / (float(torch.sqrt(Q_s.square().mean()).item()) + 1e-8)
            Q_acc = Q_s if Q_acc is None else (Q_acc + Q_s)
        Q_acc = Q_acc / float(len(Z_pairs))
        Q_acc = Q_acc - Q_acc.mean(dim=1, keepdim=True)
        Q_last = Q_acc / (float(torch.sqrt(Q_acc.square().mean()).item()) + 1e-8)
        P_new = sinkhorn_gpu_t(L0 + float(lam_gw) * Q_last, temp=sink_mult, n_iters=35)
        P = (1.0 - eta) * P + eta * P_new

    out = (L0 + float(lam_gw) * Q_last).cpu().numpy().astype(np.float32)
    del L_u, L0, P, Q_last, static_chol, static_h
    return out


# =============================================================================
# 1. PART B — TASK 2 COLUMN-PURITY WEIGHTED WOODBURY LOO-RIDGE POST-EM GW
# =============================================================================
def run_part_b_t2_purity_weighted_gw(
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    ref_stats: dict,
    device: str = "cuda:0",
) -> dict:
    print("\n" + "=" * 128)
    print("PART B: TASK 2 COLUMN-PURITY WEIGHTED GENERALIZED WOODBURY LOO-RIDGE PostGW (ZERO RETRAIN, ALL-8 + 8/8 3-WAY TrueUC_SG)")
    print("=" * 128, flush=True)
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)

    affine_info = json.loads((SUP_R9_DIR / "r9_t2_super_em_summary.json").read_text())["affine6_diag"]
    nc_recs, nc_ts = load_all8_neuroclip_bundle(raw_1ch, fe_dog, affine_info, all_chars, n_seeds=5, device=device)
    geom = build_shared_fold_geometry(raw_1ch, ref_stats, device=device)

    # Load cached Stage-2 `inEM_nc` (Aff6 where triggered, exact v10 champion inputs!)
    em_recs = []
    for fi, g in enumerate(geom):
        fold_id = g["fold_id"]
        aff_trig = bool(affine_info["cv_folds"].get(fold_id, {}).get("trig", False))
        with np.load(V10_CV_DIR / "inEM_nc" / f"{fold_id}_2dof.npz", allow_pickle=False) as z2:
            ll_r = z2["ll_base"].astype(np.float32)
            ll_sg = z2["ll_base_sg"].astype(np.float32)
            B_r = torch.as_tensor(z2["B_em"].astype(np.float32))
            B_sg = torch.as_tensor(z2["B_em_sg"].astype(np.float32))
        if aff_trig:
            with np.load(V10_CV_DIR / "inEM_nc" / f"{fold_id}_aff6.npz", allow_pickle=False) as za:
                ll_r = za["ll_base"].astype(np.float32)
                B_r = torch.as_tensor(za["B_em"].astype(np.float32))
        em_recs.append({**g, "ll_base": ll_r, "ll_base_sg": ll_sg, "B_em": B_r, "B_em_sg": B_sg})

    # Precompute TRUE ZERO-LEAK unary LLs (w_nc=0.32, Aff6 + 2dof for SG, exact match to Stage 3c!)
    ts_base_all = [fit_global_temp_nll(r["ll_base"], all_chars, device=device) for r in em_recs]
    nc_a6_lofo, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_aff6", "mg49_t05", fams=NC_FAMS)
    nc_2d_lofo, nc_2d_up_lofo = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", "mg49_t05", fams=NC_FAMS)

    # Strict inner-only temps per outer fold fi (ZERO denominator pollution!)
    ll_u_outer, tc_u_outer, ll_u_sg_outer, ll_u_cp_outer, ll_u_uc_outer = [], [], [], [], []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        in_cal_map = {cj: [k for k in cjs if k != cj] for cj in cjs}
        nc_in, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_aff6", "mg49_t05", fams=NC_FAMS, cal_override=in_cal_map)
        t_nc_in = {cj: fit_global_temp_nll(nc_in[cj], all_chars, device=device) for cj in cjs}
        in_tu = []
        for cj in cjs:
            inc = in_cal_map[cj]
            tb_i = float(np.mean([ts_base_all[k] for k in inc]))
            tn_i = float(np.mean([t_nc_in[k] for k in inc]))
            lu_c = fuse_calibrated_lls([em_recs[cj]["ll_base"], nc_in[cj]], [0.68, 0.32], [tb_i, tn_i])
            in_tu.append(fit_global_temp_nll(lu_c, all_chars, device=device))
        tb_o = float(np.mean([ts_base_all[j] for j in cjs]))
        tn_o = float(np.mean([t_nc_in[j] for j in cjs]))
        tc_u = float(np.mean(in_tu))
        ll_u_outer.append(fuse_calibrated_lls([em_recs[fi]["ll_base"], nc_a6_lofo[fi]], [0.68, 0.32], [tb_o, tn_o]))
        tc_u_outer.append(tc_u)

        perm_sg = em_recs[fi]["perm_sg"]
        perm_c = em_recs[fi]["perm_c"]
        ll_u_cp_outer.append(fuse_calibrated_lls([em_recs[fi]["ll_base"], nc_a6_lofo[fi][:, perm_c]], [0.68, 0.32], [tb_o, tn_o]))
        ll_u_sg_outer.append(fuse_calibrated_lls([em_recs[fi]["ll_base_sg"], nc_2d_lofo[fi][perm_sg]], [0.68, 0.32], [tb_o, tn_o]))
        ll_u_uc_outer.append(fuse_calibrated_lls([em_recs[fi]["ll_base_sg"], nc_2d_up_lofo[fi][:, perm_c]], [0.68, 0.32], [tb_o, tn_o]))

    def _get_fold_tensors(fi: int):
        er, nr = em_recs[fi], nc_recs[fi]
        Z_r = [
            (er["Z4_a"].to(device), er["Zm_a"].to(device), er["ww_a"].to(device)),
            (er["Z4_p"].to(device), er["Zm_p"].to(device), er["ww_p"].to(device)),
            (nr["Z4_nc"].to(device), nr["Zm_nc"].to(device), nr["ww_nc"].to(device)),
        ]
        B_r = augment_b_with_nc(er["B_em"].to(device), nr["B_nc_vis_aff6"].to(device), 0.55)
        return Z_r, B_r

    # Sweep (purity_mode, gamma, lam_gw, ridge)
    configs = [
        ("v10_ref_g0.00_l2.25_r20",    "p2",   0.00, 2.25, 20.0),
        ("p2_g0.25_l2.25_r20",         "p2",   0.25, 2.25, 20.0),
        ("p2_g0.50_l2.25_r20",         "p2",   0.50, 2.25, 20.0),
        ("p2_g0.75_l2.25_r20",         "p2",   0.75, 2.25, 20.0),
        ("p2_g1.00_l2.25_r20",         "p2",   1.00, 2.25, 20.0),
        ("p2_g1.50_l2.25_r20",         "p2",   1.50, 2.25, 20.0),
        ("p2_g0.50_l3.00_r20",         "p2",   0.50, 3.00, 20.0),
        ("p2_g0.75_l3.00_r20",         "p2",   0.75, 3.00, 20.0),
        ("p2_g1.00_l3.00_r20",         "p2",   1.00, 3.00, 20.0),
        ("p2_g0.50_l2.25_r10",         "p2",   0.50, 2.25, 10.0),
        ("p2_g0.75_l2.25_r10",         "p2",   0.75, 2.25, 10.0),
        ("p2_g1.00_l2.25_r10",         "p2",   1.00, 2.25, 10.0),
        ("pmax_g0.50_l2.25_r20",       "pmax", 0.50, 2.25, 20.0),
        ("pmax_g1.00_l2.25_r20",       "pmax", 1.00, 2.25, 20.0),
        ("pmax_g1.50_l2.25_r20",       "pmax", 1.50, 2.25, 20.0),
    ]

    results = {}
    best_cfg, best_ocf, best_tpg = None, -1e9, None
    ref_ocf = None

    for cname, pmode, gam, lam, rdg in configs:
        lps, tpgs = [], []
        for fi in range(8):
            Z_r, B_r = _get_fold_tensors(fi)
            lp = run_post_gw_weighted_loo(
                ll_u_outer[fi], tc_u_outer[fi], Z_r, B_r,
                lam_gw=lam, ridge=rdg, gamma_purity=gam, purity_mode=pmode,
                n_steps=8, eta=0.45, use_ptgain=True, sink_mult=0.65, device=device,
            )
            lps.append(lp)
            tpgs.append(fit_global_temp_nll(lp, all_chars, device=device))
            del Z_r, B_r
        torch.cuda.empty_cache()

        ocfs, dsgs, mis, t1s = [], [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tc_o = float(np.mean([tpgs[j] for j in cjs]))
            ev = eval_ll_exact_analytical(lps[fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"]); t1s.append(ev["Top1"])
        mo = float(np.mean(ocfs))
        if ref_ocf is None:
            ref_ocf = mo
        rec = {
            "purity_mode": pmode, "gamma": gam, "lam": lam, "ridge": rdg,
            "ALL8": round(mo, 4), "d_vs_v10": round(mo - ref_ocf, 4),
            "ex_dSG": round(float(np.mean(dsgs)), 4), "MI": round(float(np.mean(mis)), 4),
            "Top1": round(float(np.mean(t1s)), 2),
            "m1": round(float(np.mean(ocfs[:4])), 3), "m2": round(float(np.mean(ocfs[4:])), 3),
            "folds": [round(x, 2) for x in ocfs],
        }
        results[cname] = rec
        print(
            f"  [{cname:26s}] ALL8={mo:6.3f} ({mo-ref_ocf:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.4f}b "
            f"T1={np.mean(t1s):5.2f}% | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f} {rec['folds']}",
            flush=True,
        )
        if mo > best_ocf:
            best_ocf = mo; best_cfg = (cname, pmode, gam, lam, rdg); best_tpg = tpgs

    # Mandatory FULL 8/8 3-Way TRUE Unit-Perm SwapGuard on top candidate (and v10 ref)!
    sg_reports = {}
    check_list = [("v10_ref_g0.00_l2.25_r20", "p2", 0.00, 2.25, 20.0)]
    if best_cfg[0] != "v10_ref_g0.00_l2.25_r20":
        check_list.append(best_cfg)

    for cname, pmode, gam, lam, rdg in check_list:
        cp_l, e2e_l, e2e_t1, uc_l, uc_t1 = [], [], [], [], []
        # Recompute tpgs cleanly for this cfg
        tpgs_c = []
        for fi in range(8):
            Z_r, B_r = _get_fold_tensors(fi)
            lp = run_post_gw_weighted_loo(ll_u_outer[fi], tc_u_outer[fi], Z_r, B_r, lam_gw=lam, ridge=rdg, gamma_purity=gam, purity_mode=pmode, device=device)
            tpgs_c.append(fit_global_temp_nll(lp, all_chars, device=device))
            del Z_r, B_r

        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tc_o = float(np.mean([tpgs_c[j] for j in cjs]))
            er, nr = em_recs[fi], nc_recs[fi]
            sp_t = torch.as_tensor(er["perm_sg"], dtype=torch.long, device=device)
            pc_t = torch.as_tensor(er["perm_c"], dtype=torch.long, device=device)
            Z_r, B_r = _get_fold_tensors(fi)
            B_sg_aug = augment_b_with_nc(er["B_em_sg"].to(device), nr["B_nc_vis_2dof"].to(device), 0.55)

            # 1) ColPermAbl
            lp_cp = run_post_gw_weighted_loo(ll_u_cp_outer[fi], tc_u_outer[fi], Z_r, B_r[pc_t], lam_gw=lam, ridge=rdg, gamma_purity=gam, purity_mode=pmode, device=device)
            cp_l.append(eval_ll_exact_analytical(lp_cp, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)["OCF"])

            # 2) E2E_SG
            Z_rp = [
                (er["Z4_a"].to(device)[sp_t], er["Zm_a"].to(device)[sp_t], er["ww_a"].to(device)),
                (er["Z4_p"].to(device)[sp_t], er["Zm_p"].to(device)[sp_t], er["ww_p"].to(device)),
                (nr["Z4_nc"].to(device)[sp_t], nr["Zm_nc"].to(device)[sp_t], nr["ww_nc"].to(device)),
            ]
            lp_sg = run_post_gw_weighted_loo(ll_u_sg_outer[fi], tc_u_outer[fi], Z_rp, B_sg_aug, lam_gw=lam, ridge=rdg, gamma_purity=gam, purity_mode=pmode, device=device)
            re = eval_ll_exact_analytical(lp_sg, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            e2e_l.append(re["OCF"]); e2e_t1.append(re["Top1"])

            # 3) TrueUC_SG
            Z_up = [
                (er["Z4_a_up"].to(device), er["Zm_a_up"].to(device), er["ww_a_up"].to(device)),
                (er["Z4_p_up"].to(device), er["Zm_p_up"].to(device), er["ww_p_up"].to(device)),
                (nr["Z4_nc_up"].to(device), nr["Zm_nc_up"].to(device), nr["ww_nc_up"].to(device)),
            ]
            lp_uc = run_post_gw_weighted_loo(ll_u_uc_outer[fi], tc_u_outer[fi], Z_up, B_sg_aug[pc_t], lam_gw=lam, ridge=rdg, gamma_purity=gam, purity_mode=pmode, device=device)
            ru = eval_ll_exact_analytical(lp_uc, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            uc_l.append(ru["OCF"]); uc_t1.append(ru["Top1"])
            del Z_r, B_r, B_sg_aug, Z_rp, Z_up
        torch.cuda.empty_cache()

        sg_rep = {
            "ALL8": results[cname]["ALL8"],
            "ColPermAbl": round(float(np.mean(cp_l)), 3),
            "causal_colperm": round(results[cname]["ALL8"] - float(np.mean(cp_l)), 3),
            "E2E_SG": round(float(np.mean(e2e_l)), 2), "E2E_SG_maxT1": round(float(np.max(e2e_t1)), 2),
            "TrueUC_SG": round(float(np.mean(uc_l)), 2), "TrueUC_SG_maxT1": round(float(np.max(uc_t1)), 2),
        }
        sg_reports[cname] = sg_rep
        print(
            f"  [8/8 3-Way SG {cname:24s}] ALL8={sg_rep['ALL8']:6.3f} | ColPerm={sg_rep['ColPermAbl']:6.3f} (+{sg_rep['causal_colperm']:.2f}) "
            f"| E2E_SG={sg_rep['E2E_SG']:5.2f}({sg_rep['E2E_SG_maxT1']:.2f}%) TrueUC_SG={sg_rep['TrueUC_SG']:5.2f}({sg_rep['TrueUC_SG_maxT1']:.2f}%)",
            flush=True,
        )

    del nc_recs, geom, em_recs
    torch.cuda.empty_cache()
    return {"configs": results, "best_cfg": best_cfg[0], "sg_3way": sg_reports, "elapsed_min": round((time.time() - t0) / 60.0, 2)}


# =============================================================================
# 2. PART A — TASK 3 ZERO-RETRAIN SUITE (`w_nc` SWEEP + SAME-DAY N2N + SAME-DAY PostGW)
# =============================================================================
@torch.no_grad()
def build_sameday_t3_subspace_from_tr(
    Y_tr_3: np.ndarray,       # (N, 3, D) strictly rep 0..2!
    Y_val_1: np.ndarray,      # (N, 1, D) rep 3
    Y_val_1_up: np.ndarray,   # (N, 1, D) TRUE unit-permuted rep 3
    alpha: float = 0.45,
    max_rank: int = 160,
    device: str = "cuda:0",
) -> dict:
    """Fit noise whitener & signal subspace STRICTLY on `rep 0..2`, then project single-trial `rep 3` (zero leakage!)."""
    N, R_tr, D = Y_tr_3.shape
    Yt = torch.as_tensor(Y_tr_3, dtype=torch.float64, device=device)
    Ym = Yt.mean(dim=1)
    res = (Yt - Ym[:, None, :]).reshape(-1, D)
    Sn = (res.T @ res) / float(N * (R_tr - 1))
    Sn_reg = (1.0 - alpha) * Sn + alpha * torch.diag(torch.diagonal(Sn))
    ev_n, vec_n = torch.linalg.eigh(Sn_reg)
    isq = (vec_n * (1.0 / torch.sqrt(ev_n.clamp_min(1e-6)))[None, :]) @ vec_n.T

    Z_tr = (Yt.reshape(-1, D) @ isq).reshape(N, R_tr, D)
    Z_tr = Z_tr - Z_tr.mean(dim=0, keepdim=True)
    Z_sum = Z_tr.sum(dim=1)
    C_sig = (Z_sum.T @ Z_sum - sum(Z_tr[:, r].T @ Z_tr[:, r] for r in range(R_tr))) / float(N * R_tr * (R_tr - 1))
    C_sig = 0.5 * (C_sig + C_sig.T)
    eig_s, U_s = torch.linalg.eigh(C_sig)
    order = torch.argsort(eig_s, descending=True)
    k = min(max_rank, D)
    eig_top = eig_s[order[:k]].clamp_min(0.0)
    keep = eig_top > 0.005
    if int(keep.sum().item()) < 16:
        keep[:min(32, k)] = True
    U_keep = U_s[:, order[:k]][:, keep]  # (D, r)
    eig_k = eig_top[keep]

    # Single-trial Wiener weight (R_test = 1 -> eig / (eig + 1.0)) and 3-rep empirical basis weight (eig / (eig + 1/3))
    w_wien_1rep = (eig_k / (eig_k + 1.0)).float()
    w_wien_3rep = (eig_k / (eig_k + 1.0 / float(R_tr))).float()

    # Exact within-char single-trial std from rep 0..2 ONLY!
    Z_tr_sub = (Z_tr.reshape(-1, D) @ U_keep).reshape(N, R_tr, -1).float()
    v_w = ((Z_tr_sub - Z_tr_sub.mean(dim=1, keepdim=True)).square().mean(dim=(0, 1)) * (float(R_tr) / float(R_tr - 1))).clamp_min(1e-4)
    inv_sw = 1.0 / torch.sqrt(v_w)

    # Source basis B_emp3 strictly from rep 0..2!
    B_emp3 = ((Z_tr_sub.mean(dim=1) * inv_sw[None, :]) * torch.sqrt(w_wien_3rep)[None, :]).float()
    B_emp3 = B_emp3 - B_emp3.mean(dim=0, keepdim=True)
    B_emp3 = B_emp3 / B_emp3.norm(dim=1, keepdim=True).clamp_min(1e-6)

    # Project single-trial rep 3 (real and TRUE unit-permuted) strictly using training projection (isq, U_keep, inv_sw)!
    def _proj_1(Y1_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        Y1 = torch.as_tensor(Y1_np[:, 0, :], dtype=torch.float64, device=device)
        Z1 = (Y1 @ isq)
        Z1 = Z1 - Z1.mean(dim=0, keepdim=True)
        Z1_s = ((Z1 @ U_keep).float() * inv_sw[None, :])
        return Z1_s.unsqueeze(1), Z1_s  # (N, 1, r), (N, r)

    Z1_r, Zm_r = _proj_1(Y_val_1)
    Z1_u, Zm_u = _proj_1(Y_val_1_up)
    del Yt, Ym, res, Sn, Sn_reg, ev_n, vec_n, isq, Z_tr, Z_sum, C_sig, eig_s, U_s, Z_tr_sub
    return {
        "Z1_r": Z1_r.cpu(), "Zm_r": Zm_r.cpu(), "Z1_u": Z1_u.cpu(), "Zm_u": Zm_u.cpu(),
        "ww": w_wien_1rep.cpu(), "B_emp3": B_emp3.cpu(),
    }


@torch.inference_mode()
def extract_t3_nc_sameday_embs_and_n2n(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    device: str = "cuda:0",
) -> dict:
    """Extract strictly `rep 0..2 -> rep 3` NeuroCLIP embeddings & score same-day N2N across all 3 families (cached!)."""
    cache_dir = OUT_DIR / "t3_nc_n2n_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)

    out = {m: {s: {} for s in range(4)} for m in ("mice1", "mice2")}
    for fnm, fdir, tf in NC_FAMILIES:
        all_cached = all((cache_dir / f"{fnm}_{m}_s{s+1}.npz").exists() for m in ("mice1", "mice2") for s in range(4))
        if all_cached:
            for m in ("mice1", "mice2"):
                for s in range(4):
                    with np.load(cache_dir / f"{fnm}_{m}_s{s+1}.npz", allow_pickle=False) as zc:
                        out[m][s][fnm] = {k: zc[k] for k in zc.files}
            print(f"  [T3 NC-N2N cache HIT] {fnm}", flush=True)
            continue

        print(f"  [T3 NC-N2N extract] {fnm} (5 seeds x 2 mice x 4 sessions, strictly rep 0..2 -> rep 3)...", flush=True)
        # Prepare neural data per mouse
        data_m = {}
        for m in ("mice1", "mice2"):
            ev_r, pre_r, U = load_mouse_train_tensors(m, rep_name="rc12", transform=tf)
            B = ev_r.shape[-1]
            _, aux_raw, _ = load_mouse_fine_train(m)
            sh_t3 = np.mean([load_v5_v1_checkpoint(PROD_V6_DIR / m / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)], axis=0).astype(np.float32)
            Y_tr_3, Y_val_3, Aux_tr_3, Aux_val_3 = [], [], [], []
            for s in range(4):
                yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                Y_tr_3.append(yt); Y_val_3.append(yv)
                at, _, _ = zscore_session(aux_raw[s, :, :3], ref=aux_raw[s, :, :3])
                av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
                Aux_tr_3.append(at); Aux_val_3.append(av)
            W_u_3 = fit_unit_spatial_whitener(Y_tr_3, alpha=0.45)
            X_tr_3 = [make_dual_channel_neural(y, W_u_3) for y in Y_tr_3]
            X_val_3 = [make_dual_channel_neural(y, W_u_3) for y in Y_val_3]
            X_val_up, A_val_up = [], []
            for s in range(4):
                pu = np.random.default_rng(9460 + s + (0 if m == "mice1" else 50)).permutation(U)
                X_val_up.append(make_dual_channel_neural(Y_val_3[s][:, :, pu, :], W_u_3))
                A_val_up.append(Aux_val_3[s][:, :, pu, :])
            data_m[m] = dict(U=U, B=B, sh_t3=sh_t3, X_tr=X_tr_3, X_val=X_val_3, X_up=X_val_up, A_tr=Aux_tr_3, A_val=Aux_val_3, A_up=A_val_up)

        # Load models and encode
        for m in ("mice1", "mice2"):
            dm = data_m[m]
            ms = []
            for sd in range(5):
                if fnm == "ansc":
                    ck = torch.load(fdir / f"nc_ansc_t3_{m}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPNet(dm["U"], dm["B"], 4, in_ch_vis=fe_dog.out_ch).to(device)
                elif fnm == "pow75":
                    ck = torch.load(fdir / f"nc_pow75_t3_{m}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPPow75Net(dm["U"], dm["B"], 4, in_ch_vis=fe_dog.out_ch).to(device)
                else:
                    ck = torch.load(fdir / f"nc_cm_t3_joint_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval(); ms.append(mc)

            m_arg = m if fnm == "cm" else None
            # Encode ALL 4 sessions' zn_tr (5, N, 3, D), zn_val (5, N, D), zn_up (5, N, D), zv_9 (5, N, D)
            zn_tr_all, zn_val_all, zn_up_all, zv_all = [], [], [], []
            scales = [
                float(mc.logit_scales[m].exp().clamp(max=50.0).item()) if (m_arg is not None and hasattr(mc, "logit_scales"))
                else float(mc.logit_scale.exp().clamp(max=50.0).item())
                for mc in ms
            ]
            for s in range(4):
                Xt_g = torch.as_tensor(dm["X_tr"][s], dtype=torch.float32, device=device)
                At_g = torch.as_tensor(dm["A_tr"][s], dtype=torch.float32, device=device)
                Xv_g = torch.as_tensor(dm["X_val"][s], dtype=torch.float32, device=device)
                Av_g = torch.as_tensor(dm["A_val"][s], dtype=torch.float32, device=device)
                Xu_g = torch.as_tensor(dm["X_up"][s], dtype=torch.float32, device=device)
                Au_g = torch.as_tensor(dm["A_up"][s], dtype=torch.float32, device=device)
                dy_s, dx_s = float(dm["sh_t3"][s, 0]), float(dm["sh_t3"][s, 1])

                zt_s, zv_s, zu_s, zvis_s = [], [], [], []
                for mc in ms:
                    D_e = mc.emb_dim
                    zt = torch.empty((N_CHARS_TRAIN, 3, D_e), dtype=torch.float32, device=device)
                    zv = torch.empty((N_CHARS_TRAIN, D_e), dtype=torch.float32, device=device)
                    zu = torch.empty((N_CHARS_TRAIN, D_e), dtype=torch.float32, device=device)
                    for st in range(0, N_CHARS_TRAIN, 256):
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            for r_i in range(3):
                                if m_arg is not None:
                                    b = mc.encode_neural(Xt_g[st:st+256, r_i], At_g[st:st+256, r_i], mouse=m_arg, sess_idx=s)
                                else:
                                    b = mc.encode_neural(Xt_g[st:st+256, r_i], At_g[st:st+256, r_i], sess_idx=s)
                                zt[st:st+256, r_i] = b.float()
                            if m_arg is not None:
                                bv = mc.encode_neural(Xv_g[st:st+256, 0], Av_g[st:st+256, 0], mouse=m_arg, sess_idx=s)
                                bu = mc.encode_neural(Xu_g[st:st+256, 0], Au_g[st:st+256, 0], mouse=m_arg, sess_idx=s)
                            else:
                                bv = mc.encode_neural(Xv_g[st:st+256, 0], Av_g[st:st+256, 0], sess_idx=s)
                                bu = mc.encode_neural(Xu_g[st:st+256, 0], Au_g[st:st+256, 0], sess_idx=s)
                            zv[st:st+256] = bv.float(); zu[st:st+256] = bu.float()
                    # 9-shift TTA visual embeddings at sh_t3[s]
                    zvs = torch.zeros((N_CHARS_TRAIN, D_e), dtype=torch.float32, device=device)
                    for oy, ox in GRID_9_1PX:
                        dy_t = torch.tensor(float(dy_s + oy), dtype=torch.float32, device=device)
                        dx_t = torch.tensor(float(dx_s + ox), dtype=torch.float32, device=device)
                        for st in range(0, N_CHARS_TRAIN, 256):
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                xb = fe_dog(warp_raw_bicubic(raw_gpu[st:st+256], dy_t, dx_t))
                                zvb = mc.encode_visual(xb, mouse=m_arg) if m_arg is not None else mc.encode_visual(xb)
                            zvs[st:st+256] += zvb.float()
                    zt_s.append(zt); zv_s.append(zv); zu_s.append(zu); zvis_s.append(F.normalize(zvs, dim=-1))
                zn_tr_all.append(zt_s); zn_val_all.append(zv_s); zn_up_all.append(zu_s); zv_all.append(zvis_s)
                del Xt_g, At_g, Xv_g, Av_g, Xu_g, Au_g

            # Compute N2N LLs per session s: same-day mean, same-day LSE(0.5/1.0), and same+xday!
            n_sd = len(ms)
            for s in range(4):
                other_ss = [os for os in range(4) if os != s]
                ll_mean_r = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                ll_mean_u = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                ll_xday_r = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                ll_xday_u = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                S_rep_r = [torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device) for _ in range(3)]
                S_rep_u = [torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device) for _ in range(3)]

                for sd in range(n_sd):
                    sc_w = scales[sd] / float(n_sd)
                    zt_s = zn_tr_all[s][sd]          # (N, 3, D)
                    zv_q = zn_val_all[s][sd]         # (N, D)
                    zu_q = zn_up_all[s][sd]          # (N, D)
                    zm_same = F.normalize(zt_s.mean(dim=1), dim=-1)
                    zm_other = F.normalize(torch.stack([zn_tr_all[os][sd].mean(dim=1) for os in other_ss], dim=0).mean(dim=0), dim=-1)
                    zm_comb = F.normalize(0.70 * zm_same + 0.30 * zm_other, dim=-1)
                    ll_mean_r += sc_w * (zv_q @ zm_same.T)
                    ll_mean_u += sc_w * (zu_q @ zm_same.T)
                    ll_xday_r += sc_w * (zv_q @ zm_comb.T)
                    ll_xday_u += sc_w * (zu_q @ zm_comb.T)
                    for r_i in range(3):
                        S_rep_r[r_i] += sc_w * (zv_q @ zt_s[:, r_i, :].T)
                        S_rep_u[r_i] += sc_w * (zu_q @ zt_s[:, r_i, :].T)

                def _lse3(S_list, tau: float) -> np.ndarray:
                    stk = torch.stack([S / float(tau) for S in S_list], dim=0)
                    return (float(tau) * (torch.logsumexp(stk, dim=0) - math.log(3.0))).cpu().numpy().astype(np.float32)

                rec_s = {
                    "n2n_mean": ll_mean_r.cpu().numpy().astype(np.float32),
                    "n2n_mean_up": ll_mean_u.cpu().numpy().astype(np.float32),
                    "n2n_xday": ll_xday_r.cpu().numpy().astype(np.float32),
                    "n2n_xday_up": ll_xday_u.cpu().numpy().astype(np.float32),
                    "n2n_lse05": _lse3(S_rep_r, 0.5),
                    "n2n_lse05_up": _lse3(S_rep_u, 0.5),
                    "n2n_lse10": _lse3(S_rep_r, 1.0),
                    "n2n_lse10_up": _lse3(S_rep_u, 1.0),
                    "zn_tr": np.stack([z.cpu().numpy() for z in zn_tr_all[s]], axis=0).astype(np.float16),
                    "zn_val": np.stack([z.cpu().numpy() for z in zn_val_all[s]], axis=0).astype(np.float16),
                    "zn_up": np.stack([z.cpu().numpy() for z in zn_up_all[s]], axis=0).astype(np.float16),
                    "zv_t3": np.stack([z.cpu().numpy() for z in zv_all[s]], axis=0).astype(np.float16),
                }
                np.savez_compressed(cache_dir / f"{fnm}_{m}_s{s+1}.npz", **rec_s)
                out[m][s][fnm] = rec_s
                del ll_mean_r, ll_mean_u, ll_xday_r, ll_xday_u, S_rep_r, S_rep_u

            for mc in ms:
                del mc
            del zn_tr_all, zn_val_all, zn_up_all, zv_all
            torch.cuda.empty_cache()

    del raw_gpu
    torch.cuda.empty_cache()
    return out


def _eval_t3_ll_all8(
    ll_by_m: Dict[str, List[np.ndarray]],
    O_exp: np.ndarray,
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    mult_by_mouse: dict,
    up_by_m: Optional[Dict[str, List[np.ndarray]]] = None,
    device: str = "cuda:0",
) -> Tuple[dict, Dict[str, List[float]]]:
    ocfs, dsgs, mis, sg_rows, ups = [], [], [], [], []
    ts_sink = {}
    for m in ("mice1", "mice2"):
        mult = mult_by_mouse[m]
        ts_m = [fit_sinkhorn_temp_nll(ll_by_m[m][s], all_chars, n_iters=40, device=device) for s in range(4)]
        ts_sink[m] = ts_m
        for vs in range(4):
            cal_ss = [s for s in range(4) if s != vs]
            tc = float(np.mean([ts_m[s] for s in cal_ss]))
            P = sinkhorn_log(ll_by_m[m][vs], temp=tc * mult, n_iters=50, device=device)
            act = mbr_select(P, O_exp, device=device)
            ocf = float(O_exp[act, all_chars].mean()); ex_n = float(O_exp[act].mean())
            r_mi = eval_ll_exact_analytical(ll_by_m[m][vs], all_chars, O_dir, sink_temp=tc * mult, device=device)
            ocfs.append(ocf); dsgs.append(ocf - ex_n); mis.append(r_mi["MI"])
            perm = np.random.default_rng(11080 + vs + (0 if m == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            act_sg = mbr_select(sinkhorn_log(ll_by_m[m][vs][perm], temp=tc * mult, n_iters=50, device=device), O_exp, device=device)
            sg_rows.append(float(O_exp[act_sg, all_chars].mean()))
            if up_by_m is not None:
                act_up = mbr_select(sinkhorn_log(up_by_m[m][vs], temp=tc * mult, n_iters=50, device=device), O_exp, device=device)
                ups.append(float(O_exp[act_up, all_chars].mean()))
    rec = {
        "ALL8": round(float(np.mean(ocfs)), 4), "d_vs_v71": round(float(np.mean(ocfs)) - 25.434, 4),
        "d_vs_r10w40": round(float(np.mean(ocfs)) - 25.970, 4),
        "ex_dSG": round(float(np.mean(dsgs)), 4), "MI": round(float(np.mean(mis)), 4),
        "m1": round(float(np.mean(ocfs[:4])), 3), "m2": round(float(np.mean(ocfs[4:])), 3),
        "folds": [round(x, 2) for x in ocfs],
        "RowSG": round(float(np.mean(sg_rows)), 3),
    }
    if up_by_m is not None:
        rec["UnitPermAbl"] = round(float(np.mean(ups)), 3)
        rec["causal_over_up"] = round(float(np.mean(ocfs)) - float(np.mean(ups)), 3)
    return rec, ts_sink


def run_part_a_t3_zero_retrain(
    raw_1ch: np.ndarray,
    bin_pics: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    ref_stats: dict,
    device: str = "cuda:0",
) -> dict:
    print("\n" + "=" * 128)
    print("PART A: TASK 3 ZERO-RETRAIN SUITE (A1: w_nc Interior Sweep | A2: Same-Day NC-N2N | A3: Same-Day Woodbury LOO PostGW)")
    print("=" * 128, flush=True)
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    # Load v7.1 10-view base & 5-seed Triple-NC N2V (mg49_t05)
    base_10v = load_t3_base_10v(raw_1ch, ref_stats, all_chars, device=device)
    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]
    v71_ll, n2v_ll, n2v_up, n2v_ts = {}, {}, {}, {}
    for m in ("mice1", "mice2"):
        oof_lls, oof_ts = base_10v[m]
        v71_ll[m] = [
            fuse_calibrated_lls([oof_lls[k][s] for k in keys_10v], ws_10v, [float(np.mean([oof_ts[k][cs] for cs in range(4) if cs != s])) for k in keys_10v])
            for s in range(4)
        ]
        fl, fu, ft = {}, {}, {}
        for fnm, fdir, _ in NC_FAMILIES:
            fl[fnm] = [np.load(fdir / f"oof_T3_{m}_s{s+1}_mg49_t05.npy").astype(np.float32) for s in range(4)]
            fu[fnm] = [np.load(fdir / f"oof_T3_{m}_s{s+1}_up_mg49_t05.npy").astype(np.float32) for s in range(4)]
            ft[fnm] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in fl[fnm]]
        n2v_ll[m], n2v_up[m] = [], []
        for s in range(4):
            tc = [float(np.mean([ft[fnm][cs] for cs in range(4) if cs != s])) for fnm, _, _ in NC_FAMILIES]
            n2v_ll[m].append(fuse_calibrated_lls([fl[fnm][s] for fnm, _, _ in NC_FAMILIES], [1/3, 1/3, 1/3], tc))
            n2v_up[m].append(fuse_calibrated_lls([fu[fnm][s] for fnm, _, _ in NC_FAMILIES], [1/3, 1/3, 1/3], tc))
        n2v_ts[m] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in n2v_ll[m]]

    # -------------------------------------------------------------------------
    # PART A1: Interior `w_nc` sweep (fixing Track 10.4's w=0.40 boundary hit!)
    # -------------------------------------------------------------------------
    print("\n--- PART A1: TASK 3 INTERIOR `w_nc` SWEEP ON v7.1 + TRIPLE-NC N2V (MG49_t05) ---", flush=True)
    a1_res = {}
    w_grid_a1 = (0.00, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64)
    best_a1_w, best_a1_ocf = 0.40, -1e9
    for w_nc in w_grid_a1:
        f_m, fu_m = {}, {}
        for m in ("mice1", "mice2"):
            f_m[m], fu_m[m] = [], []
            for s in range(4):
                t_nc = float(np.mean([n2v_ts[m][cs] for cs in range(4) if cs != s]))
                f_m[m].append(v71_ll[m][s] if w_nc == 0.0 else fuse_calibrated_lls([v71_ll[m][s], n2v_ll[m][s]], [1.0 - w_nc, w_nc], [1.0, t_nc]))
                fu_m[m].append(v71_ll[m][s] if w_nc == 0.0 else fuse_calibrated_lls([v71_ll[m][s], n2v_up[m][s]], [1.0 - w_nc, w_nc], [1.0, t_nc]))
        r, _ = _eval_t3_ll_all8(f_m, O_exp, O_dir, all_chars, mult_by_mouse, up_by_m=fu_m, device=device)
        a1_res[f"w{w_nc:.2f}"] = r
        print(
            f"  [A1 N2V w={w_nc:4.2f}] Spec435={r['ALL8']:6.3f} (vs v7.1:{r['d_vs_v71']:+6.3f}, vs w40:{r['d_vs_r10w40']:+6.3f}) "
            f"ex_dSG={r['ex_dSG']:+6.3f} MI={r['MI']:.4f}b | m1={r['m1']:5.2f} m2={r['m2']:5.2f} | RowSG={r['RowSG']:5.2f} UpAbl={r['UnitPermAbl']:5.2f}",
            flush=True,
        )
        if r["ALL8"] > best_a1_ocf:
            best_a1_ocf = r["ALL8"]; best_a1_w = w_nc

    # -------------------------------------------------------------------------
    # PART A2: Same-Day NeuroCLIP Empirical N2N (ZERO retrain!)
    # -------------------------------------------------------------------------
    print("\n--- PART A2: TASK 3 SAME-DAY `NeuroCLIP` EMPIRICAL N2N (`rep 0..2 -> rep 3`, ZERO RETRAIN!) ---", flush=True)
    n2n_pack = extract_t3_nc_sameday_embs_and_n2n(raw_1ch, fe_dog, device=device)
    a2_standalone = {}
    n2n_fused_by_mode = {}
    n2n_up_by_mode = {}
    n2n_ts_by_mode = {}

    for nmode in ("n2n_mean", "n2n_lse05", "n2n_lse10", "n2n_xday"):
        n2n_fused_by_mode[nmode], n2n_up_by_mode[nmode], n2n_ts_by_mode[nmode] = {}, {}, {}
        for m in ("mice1", "mice2"):
            fl = {fnm: [n2n_pack[m][s][fnm][nmode].astype(np.float32) for s in range(4)] for fnm, _, _ in NC_FAMILIES}
            fu = {fnm: [n2n_pack[m][s][fnm][f"{nmode}_up"].astype(np.float32) for s in range(4)] for fnm, _, _ in NC_FAMILIES}
            ft = {fnm: [fit_global_temp_nll(ll, all_chars, device=device) for ll in fl[fnm]] for fnm, _, _ in NC_FAMILIES}
            n2n_fused_by_mode[nmode][m], n2n_up_by_mode[nmode][m] = [], []
            for s in range(4):
                tc = [float(np.mean([ft[fnm][cs] for cs in range(4) if cs != s])) for fnm, _, _ in NC_FAMILIES]
                n2n_fused_by_mode[nmode][m].append(fuse_calibrated_lls([fl[fnm][s] for fnm, _, _ in NC_FAMILIES], [1/3, 1/3, 1/3], tc))
                n2n_up_by_mode[nmode][m].append(fuse_calibrated_lls([fu[fnm][s] for fnm, _, _ in NC_FAMILIES], [1/3, 1/3, 1/3], tc))
            n2n_ts_by_mode[nmode][m] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in n2n_fused_by_mode[nmode][m]]
        r_st, _ = _eval_t3_ll_all8(n2n_fused_by_mode[nmode], O_exp, O_dir, all_chars, mult_by_mouse, up_by_m=n2n_up_by_mode[nmode], device=device)
        a2_standalone[nmode] = r_st
        print(
            f"  [A2 Standalone {nmode:10s}] Spec435={r_st['ALL8']:6.3f} ex_dSG={r_st['ex_dSG']:+6.3f} MI={r_st['MI']:.4f}b "
            f"| m1={r_st['m1']:5.2f} m2={r_st['m2']:5.2f} | RowSG={r_st['RowSG']:5.2f} TrueUnitSG={r_st['UnitPermAbl']:5.2f}",
            flush=True,
        )

    best_n2n_mode = max(a2_standalone.keys(), key=lambda k: a2_standalone[k]["MI"])
    print(f"  >>> Best standalone N2N mode by MI: `{best_n2n_mode}` (MI={a2_standalone[best_n2n_mode]['MI']:.4f}b) <<<", flush=True)

    # Fuse v7.1 + NC_N2V (MG49) + NC_N2N! Test both best_n2n_mode and n2n_xday / n2n_mean!
    a2_fusion = {}
    best_a2_key, best_a2_ocf, best_a2_ll, best_a2_up = None, -1e9, None, None
    cand_modes = list(dict.fromkeys([best_n2n_mode, "n2n_mean", "n2n_xday"]))
    for nmode in cand_modes:
        for w_n2v, w_n2n in [
            (0.40, 0.00), (best_a1_w, 0.00),
            (0.32, 0.16), (0.36, 0.16), (0.36, 0.24),
            (0.40, 0.16), (0.40, 0.24), (0.44, 0.20),
            (0.32, 0.32), (0.28, 0.28),
        ]:
            w_base = round(1.0 - w_n2v - w_n2n, 4)
            if w_base < 0.20:
                continue
            f_m, fu_m = {}, {}
            for m in ("mice1", "mice2"):
                f_m[m], fu_m[m] = [], []
                for s in range(4):
                    t_v = float(np.mean([n2v_ts[m][cs] for cs in range(4) if cs != s]))
                    t_n = float(np.mean([n2n_ts_by_mode[nmode][m][cs] for cs in range(4) if cs != s]))
                    if w_n2n == 0.0:
                        f_m[m].append(fuse_calibrated_lls([v71_ll[m][s], n2v_ll[m][s]], [1.0 - w_n2v, w_n2v], [1.0, t_v]))
                        fu_m[m].append(fuse_calibrated_lls([v71_ll[m][s], n2v_up[m][s]], [1.0 - w_n2v, w_n2v], [1.0, t_v]))
                    else:
                        f_m[m].append(fuse_calibrated_lls([v71_ll[m][s], n2v_ll[m][s], n2n_fused_by_mode[nmode][m][s]], [w_base, w_n2v, w_n2n], [1.0, t_v, t_n]))
                        fu_m[m].append(fuse_calibrated_lls([v71_ll[m][s], n2v_up[m][s], n2n_up_by_mode[nmode][m][s]], [w_base, w_n2v, w_n2n], [1.0, t_v, t_n]))
            r, _ = _eval_t3_ll_all8(f_m, O_exp, O_dir, all_chars, mult_by_mouse, up_by_m=fu_m, device=device)
            tag = f"{nmode}_wv{w_n2v:.2f}_wn{w_n2n:.2f}"
            a2_fusion[tag] = r
            print(
                f"  [A2 {tag:28s}] Spec435={r['ALL8']:6.3f} (vs v7.1:{r['d_vs_v71']:+6.3f}, vs w40:{r['d_vs_r10w40']:+6.3f}) "
                f"ex_dSG={r['ex_dSG']:+6.3f} MI={r['MI']:.4f}b | m1={r['m1']:5.2f} m2={r['m2']:5.2f} | RowSG={r['RowSG']:5.2f} UpAbl={r['UnitPermAbl']:5.2f}",
                flush=True,
            )
            if r["ALL8"] > best_a2_ocf:
                best_a2_ocf = r["ALL8"]; best_a2_key = tag; best_a2_ll = f_m; best_a2_up = fu_m

    # Also evaluate pure 2-paradigm Lean T3 (ONLY Triple-NC N2V + Triple-NC N2N, ZERO 10-view legacy!)
    a2_nc_only = {}
    for w_n in (0.00, 0.30, 0.40, 0.50, 0.60):
        f_m, fu_m = {}, {}
        for m in ("mice1", "mice2"):
            f_m[m], fu_m[m] = [], []
            for s in range(4):
                t_v = float(np.mean([n2v_ts[m][cs] for cs in range(4) if cs != s]))
                t_n = float(np.mean([n2n_ts_by_mode[best_n2n_mode][m][cs] for cs in range(4) if cs != s]))
                f_m[m].append(n2v_ll[m][s] if w_n == 0.0 else fuse_calibrated_lls([n2v_ll[m][s], n2n_fused_by_mode[best_n2n_mode][m][s]], [1.0 - w_n, w_n], [t_v, t_n]))
                fu_m[m].append(n2v_up[m][s] if w_n == 0.0 else fuse_calibrated_lls([n2v_up[m][s], n2n_up_by_mode[best_n2n_mode][m][s]], [1.0 - w_n, w_n], [t_v, t_n]))
        r, _ = _eval_t3_ll_all8(f_m, O_exp, O_dir, all_chars, mult_by_mouse, up_by_m=fu_m, device=device)
        a2_nc_only[f"nc_only_wn{w_n:.2f}"] = r
        print(
            f"  [A2 NC-ONLY N2V+{best_n2n_mode} wn={w_n:.2f}] Spec435={r['ALL8']:6.3f} ex_dSG={r['ex_dSG']:+6.3f} MI={r['MI']:.4f}b "
            f"| m1={r['m1']:5.2f} m2={r['m2']:5.2f} | TrueUnitSG={r['UnitPermAbl']:5.2f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # PART A3: Same-Day Task 3 PostGW (Exact Woodbury LOO-Ridge, H_jj^LOO == 0!)
    # -------------------------------------------------------------------------
    print("\n--- PART A3: TASK 3 SAME-DAY `PostGW` (WOODBURY LOO-RIDGE ON TOP OF BEST UNARY, ZERO RETRAIN!) ---", flush=True)
    # Build strictly rep 0..2-derived target subspaces + source bases per (mouse, s)
    t3_geom = {}
    for m in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(m, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(m, rep_name="rc12", transform="pow75")
        B_b = ev_a.shape[-1]; D = U * B_b
        sh_t3 = np.mean([load_v5_v1_checkpoint(PROD_V6_DIR / m / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)], axis=0).astype(np.float32)
        for s in range(4):
            pu = np.random.default_rng(9460 + s + (0 if m == "mice1" else 50)).permutation(U)
            yta, yva = preprocess_train_and_test_same_session(ev_a[s, :, :3], pre_a[s, :, :3], ev_a[s, :, 3:4], pre_a[s, :, 3:4])
            ytp, yvp = preprocess_train_and_test_same_session(ev_p[s, :, :3], pre_p[s, :, :3], ev_p[s, :, 3:4], pre_p[s, :, 3:4])
            sub_a = build_sameday_t3_subspace_from_tr(yta.reshape(N_CHARS_TRAIN, 3, D), yva.reshape(N_CHARS_TRAIN, 1, D), yva[:, :, pu, :].reshape(N_CHARS_TRAIN, 1, D), device=device)
            sub_p = build_sameday_t3_subspace_from_tr(ytp.reshape(N_CHARS_TRAIN, 3, D), yvp.reshape(N_CHARS_TRAIN, 1, D), yvp[:, :, pu, :].reshape(N_CHARS_TRAIN, 1, D), device=device)

            # NeuroCLIP same-day subspace strictly from rep 0..2 zn_tr (projected to 384 PCA dims first!)
            nc_tr_blocks, nc_va_blocks, nc_up_blocks, zv_list = [], [], [], []
            for fnm, _, _ in NC_FAMILIES:
                pk = n2n_pack[m][s][fnm]
                S_sd, _, R_tr, D_e = pk["zn_tr"].shape
                bt = torch.as_tensor(pk["zn_tr"], dtype=torch.float32, device=device).permute(1, 2, 0, 3).reshape(N_CHARS_TRAIN * R_tr, S_sd * D_e)
                bv = torch.as_tensor(pk["zn_val"], dtype=torch.float32, device=device).permute(1, 0, 2).reshape(N_CHARS_TRAIN, S_sd * D_e)
                bu = torch.as_tensor(pk["zn_up"], dtype=torch.float32, device=device).permute(1, 0, 2).reshape(N_CHARS_TRAIN, S_sd * D_e)
                mu_b = bt.mean(dim=0, keepdim=True)
                sc_b = (bt - mu_b).norm().clamp_min(1e-6) / math.sqrt(float(N_CHARS_TRAIN * R_tr))
                nc_tr_blocks.append((bt - mu_b) / sc_b)
                nc_va_blocks.append((bv - bv.mean(dim=0, keepdim=True)) / sc_b)
                nc_up_blocks.append((bu - bu.mean(dim=0, keepdim=True)) / sc_b)
                zv_list.append(pk["zv_t3"].astype(np.float32))
            X_nc_tr = torch.cat(nc_tr_blocks, dim=1)
            _, S_nc, Vh_nc = torch.linalg.svd(X_nc_tr, full_matrices=False)
            kp = min(384, len(S_nc))
            P_nc = Vh_nc[:kp].T  # (D_tot, kp) fitted strictly on rep 0..2!
            Y_nc_tr = (X_nc_tr @ P_nc).reshape(N_CHARS_TRAIN, 3, kp).cpu().numpy().astype(np.float32)
            Y_nc_va = (torch.cat(nc_va_blocks, dim=1) @ P_nc).reshape(N_CHARS_TRAIN, 1, kp).cpu().numpy().astype(np.float32)
            Y_nc_up = (torch.cat(nc_up_blocks, dim=1) @ P_nc).reshape(N_CHARS_TRAIN, 1, kp).cpu().numpy().astype(np.float32)
            sub_nc = build_sameday_t3_subspace_from_tr(Y_nc_tr, Y_nc_va, Y_nc_up, device=device)

            # Visual bases at sh_t3[s]
            B_nc_vis = build_nc_vis_basis(zv_list, max_rank=160, device=device)
            X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh_t3[s, 0]), float(sh_t3[s, 1]), ref_stats=ref_stats, device=device)
            K_vis_np = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
            ev_k, V_k = torch.linalg.eigh(torch.as_tensor(K_vis_np, dtype=torch.float32, device=device))
            ev_k = ev_k.clamp_min(0.0)
            ord_k = torch.argsort(ev_k, descending=True)[:160]
            B_vis = V_k[:, ord_k] * torch.sqrt(ev_k[ord_k])[None, :]
            B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
            B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)

            def _norm_cat(tensors: List[Tuple[torch.Tensor, float]]) -> torch.Tensor:
                cat = torch.cat([t * float(w) for t, w in tensors], dim=1)
                cat = cat - cat.mean(dim=0, keepdim=True)
                return (cat / cat.norm(dim=1, keepdim=True).clamp_min(1e-6)).cpu()

            B_emp_all = _norm_cat([(sub_a["B_emp3"].to(device), 0.60), (sub_p["B_emp3"].to(device), 0.60), (sub_nc["B_emp3"].to(device), 0.55)])
            B_vis_all = _norm_cat([(B_nc_vis, 0.70), (B_vis, 0.70)])
            B_comb = _norm_cat([(B_emp_all.to(device), 0.75), (B_vis_all.to(device), 0.65)])

            t3_geom[(m, s)] = {
                "sub_a": sub_a, "sub_p": sub_p, "sub_nc": sub_nc,
                "B_emp": B_emp_all, "B_vis": B_vis_all, "B_comb": B_comb,
                "perm_r": np.random.default_rng(11090 + s + (0 if m == "mice1" else 50)).permutation(N_CHARS_TRAIN),
                "perm_c": np.random.default_rng(11099 + s + (0 if m == "mice1" else 50)).permutation(N_CHARS_TRAIN),
            }
            del nc_tr_blocks, nc_va_blocks, nc_up_blocks, X_nc_tr, S_nc, Vh_nc, P_nc, B_nc_vis, B_vis, ev_k, V_k
            torch.cuda.empty_cache()

    # Precompute LOFO global temperatures of best_a2_ll unary
    u_ts = {m: [fit_global_temp_nll(best_a2_ll[m][s], all_chars, device=device) for s in range(4)] for m in ("mice1", "mice2")}
    a3_res = {}
    pgw_cfgs = [
        ("t3_pgw_Bcomb_g0.0_l0.50",  "B_comb", 0.00, 0.50, 20.0),
        ("t3_pgw_Bcomb_g0.0_l1.00",  "B_comb", 0.00, 1.00, 20.0),
        ("t3_pgw_Bcomb_g0.0_l1.50",  "B_comb", 0.00, 1.50, 20.0),
        ("t3_pgw_Bcomb_g0.0_l2.25",  "B_comb", 0.00, 2.25, 20.0),
        ("t3_pgw_Bcomb_g0.5_l1.00",  "B_comb", 0.50, 1.00, 20.0),
        ("t3_pgw_Bcomb_g0.5_l1.50",  "B_comb", 0.50, 1.50, 20.0),
        ("t3_pgw_Bemp_g0.0_l1.00",   "B_emp",  0.00, 1.00, 20.0),
        ("t3_pgw_Bvis_g0.0_l1.00",   "B_vis",  0.00, 1.00, 20.0),
    ]
    best_a3_cfg, best_a3_ocf = None, best_a2_ocf
    for nm, bkey, gam, lam, rdg in pgw_cfgs:
        f_pg, cp_pg, row_pg, uc_pg = {m: [] for m in ("mice1", "mice2")}, {m: [] for m in ("mice1", "mice2")}, {m: [] for m in ("mice1", "mice2")}, {m: [] for m in ("mice1", "mice2")}
        for m in ("mice1", "mice2"):
            mult = mult_by_mouse[m]
            for s in range(4):
                tc_u = float(np.mean([u_ts[m][cs] for cs in range(4) if cs != s]))
                gm = t3_geom[(m, s)]
                Z_r = [
                    (gm["sub_a"]["Z1_r"].to(device), gm["sub_a"]["Zm_r"].to(device), gm["sub_a"]["ww"].to(device)),
                    (gm["sub_p"]["Z1_r"].to(device), gm["sub_p"]["Zm_r"].to(device), gm["sub_p"]["ww"].to(device)),
                    (gm["sub_nc"]["Z1_r"].to(device), gm["sub_nc"]["Zm_r"].to(device), gm["sub_nc"]["ww"].to(device)),
                ]
                Z_u = [
                    (gm["sub_a"]["Z1_u"].to(device), gm["sub_a"]["Zm_u"].to(device), gm["sub_a"]["ww"].to(device)),
                    (gm["sub_p"]["Z1_u"].to(device), gm["sub_p"]["Zm_u"].to(device), gm["sub_p"]["ww"].to(device)),
                    (gm["sub_nc"]["Z1_u"].to(device), gm["sub_nc"]["Zm_u"].to(device), gm["sub_nc"]["ww"].to(device)),
                ]
                B_t = gm[bkey].to(device)
                pr_t = torch.as_tensor(gm["perm_r"], dtype=torch.long, device=device)
                pc_t = torch.as_tensor(gm["perm_c"], dtype=torch.long, device=device)
                Z_rp = [(z1[pr_t], zm[pr_t], ww) for (z1, zm, ww) in Z_r]

                f_pg[m].append(run_post_gw_weighted_loo(best_a2_ll[m][s], tc_u, Z_r, B_t, lam_gw=lam, ridge=rdg, gamma_purity=gam, n_steps=6, eta=0.45, use_ptgain=True, sink_mult=mult, device=device))
                cp_pg[m].append(run_post_gw_weighted_loo(best_a2_ll[m][s], tc_u, Z_r, B_t[pc_t], lam_gw=lam, ridge=rdg, gamma_purity=gam, n_steps=6, eta=0.45, use_ptgain=True, sink_mult=mult, device=device))
                row_pg[m].append(run_post_gw_weighted_loo(best_a2_ll[m][s][gm["perm_r"]], tc_u, Z_rp, B_t, lam_gw=lam, ridge=rdg, gamma_purity=gam, n_steps=6, eta=0.45, use_ptgain=True, sink_mult=mult, device=device))
                uc_pg[m].append(run_post_gw_weighted_loo(best_a2_up[m][s][gm["perm_r"]], tc_u, Z_u, B_t[pc_t], lam_gw=lam, ridge=rdg, gamma_purity=gam, n_steps=6, eta=0.45, use_ptgain=True, sink_mult=mult, device=device))
                del Z_r, Z_u, Z_rp, B_t
            torch.cuda.empty_cache()

        r_real, ts_r = _eval_t3_ll_all8(f_pg, O_exp, O_dir, all_chars, mult_by_mouse, device=device)
        # Evaluate ColPermAbl, RowSG, TrueUC_SG at exact same LOFO sinkhorn temperatures `ts_r`!
        cp_o, row_o, uc_o = [], [], []
        for m in ("mice1", "mice2"):
            mult = mult_by_mouse[m]
            for vs in range(4):
                tc = float(np.mean([ts_r[m][cs] for cs in range(4) if cs != vs]))
                cp_o.append(float(O_exp[mbr_select(sinkhorn_log(cp_pg[m][vs], temp=tc * mult, n_iters=50, device=device), O_exp, device=device), all_chars].mean()))
                row_o.append(float(O_exp[mbr_select(sinkhorn_log(row_pg[m][vs], temp=tc * mult, n_iters=50, device=device), O_exp, device=device), all_chars].mean()))
                uc_o.append(float(O_exp[mbr_select(sinkhorn_log(uc_pg[m][vs], temp=tc * mult, n_iters=50, device=device), O_exp, device=device), all_chars].mean()))
        r_real["d_vs_unary"] = round(r_real["ALL8"] - best_a2_ocf, 4)
        r_real["ColPermAbl"] = round(float(np.mean(cp_o)), 3)
        r_real["causal_colperm"] = round(r_real["ALL8"] - float(np.mean(cp_o)), 3)
        r_real["RowSG_full"] = round(float(np.mean(row_o)), 3)
        r_real["TrueUC_SG"] = round(float(np.mean(uc_o)), 3)
        a3_res[nm] = r_real
        print(
            f"  [A3 {nm:24s}] Spec435={r_real['ALL8']:6.3f} (vs unary:{r_real['d_vs_unary']:+6.3f}, vs v7.1:{r_real['d_vs_v71']:+6.3f}) "
            f"ex_dSG={r_real['ex_dSG']:+6.3f} MI={r_real['MI']:.4f}b | m1={r_real['m1']:5.2f} m2={r_real['m2']:5.2f} "
            f"| ColPerm={r_real['ColPermAbl']:6.3f}({r_real['causal_colperm']:+5.3f}) RowSG={r_real['RowSG_full']:5.2f} TrueUC_SG={r_real['TrueUC_SG']:5.2f}",
            flush=True,
        )
        if r_real["ALL8"] > best_a3_ocf and r_real["causal_colperm"] > 0.05:
            best_a3_ocf = r_real["ALL8"]; best_a3_cfg = nm

    return {
        "part_a1_w_sweep": a1_res,
        "best_a1_w": best_a1_w,
        "part_a2_n2n_standalone": a2_standalone,
        "best_n2n_mode": best_n2n_mode,
        "part_a2_fusion": a2_fusion,
        "best_a2_key": best_a2_key,
        "best_a2_ocf": best_a2_ocf,
        "part_a2_nc_only": a2_nc_only,
        "part_a3_sameday_postgw": a3_res,
        "best_a3_cfg": best_a3_cfg,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="unit,part_a,part_b")
    args = ap.parse_args()
    parts = set(p.strip() for p in args.parts.split(",") if p.strip())

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(3.0)

    sum_p = OUT_DIR / "r11_0_zero_retrain_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}

    if "unit" in parts:
        summary["unit_test_weighted_woodbury"] = unit_test_weighted_woodbury_loo(device=device)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    if "part_a" in parts:
        summary["part_a_task3"] = run_part_a_t3_zero_retrain(raw_1ch, bin_pics, O_dir, fe_dog, ref_stats, device=device)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "part_b" in parts:
        summary["part_b_task2_purity_gw"] = run_part_b_t2_purity_weighted_gw(raw_1ch, O_dir, fe_dog, ref_stats, device=device)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["total_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> ROUND 11.0 ZERO-RETRAIN SUITE COMPLETE in {summary['total_elapsed_min']:.2f}m! Saved {sum_p} <<<", flush=True)


if __name__ == "__main__":
    main()
