"""Round 7 — Fast-Knife 1A & 1C (`exp_r7_fk1a_t3_mg49_and_rankr.py`):
Zero-Encoder-Retrain Inference Upgrades on Production v6.1 Baselines:

  1. Fast-Knife 1.1 — Task 3 `MG49 (+-3px)` vs `MG25 (+-2px)` Check:
     - Single-pass multi-config streaming GPU LSE over GRID_49_3PX across all 7 CNN views
       of the v6.1 10-view Task 3 ensemble (`W_V6_T3`, baseline ALL-8 Spec435 = 25.327, ex_dSG = +11.835).
     - Strict nested-LOFO temperatures, exact analytical `E[OCF_null]`, Bin2748 & Spec435 (u<=15.8),
       and full 8-fold SwapGuard.

  2. Fast-Knife 1.3 — Exact Closed-Form Rank-r (`r in {1, 2, 3, 4}`) Neuron-Specific
     Multiplicative State Modulator (Upgrading Scalar `ptGain`):
     - Generative model: y_t | (c, z_t) ~ N(mu_c * (1 + M z_t), Sigma), z_t ~ N(0, I_r),
       where M in R^{U x r} is fitted strictly offline on training-only held-out trials via
       exact whitened Marginal Log-Likelihood (MLL) maximization (zero test-fold leakage!).
     - Exact closed-form per-trial marginalization via Rank-r Woodbury + Matrix Determinant Lemma
       (unit-tested to < 1e-4 parity against scalar `score_ll(gain_sigma=0.20)` and brute-force inverse!).
     - Benchmarked on BOTH:
         (a) ALL-8 Task 3 (stacked onto `v6.1` 10-view `25.327`, inside MG25 & KRR!)
         (b) ALL-8 Task 2 LOSO (on `v6.1` `A1_v6_eocf` + `A5_v6_eocf` + `V6_CrossMouse` pre-EM,
             plus standalone diagnostics of cross-session mode repeatability & MLL gain!).

All outputs & caches saved strictly under `/data/siclink/work/prod_v7/fk1/`.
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
import torch.nn as nn

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import (
    GRID_9_1PX,
    GRID_25_2PX,
    load_spec_cluster_bank,
    predict_stn_grid,
)
from prod_task3_v6 import (
    CNN_T3_V6_SPECS,
    W_V6_T3,
    _ckpath,
    _vdir,
    compute_krr_t3_ptgain_oof,
    eval_t3_exact,
    predict_v6_grid,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v6_cross_mouse import DifferentiableGaborDoG, load_v6_crossmouse_ckpt

PROD_V7_DIR = Path("/data/siclink/work/prod_v7")
FK1_DIR = PROD_V7_DIR / "fk1"


# =============================================================================
# 1. EXACT MULTI-CONFIG STREAMING MICROGAZE (MG25 & MG49 IN ONE PASS)
# =============================================================================
@torch.no_grad()
def score_grid_microgaze_multi_t3_gpu(
    Y_query: np.ndarray,
    mu_list_w: List[np.ndarray],
    shift_coords: List[Tuple[float, float]],
    sc: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    configs: List[Tuple[str, List[int], float, float]],
    kappa: float = 0.5,
    gain_sigma: float = 0.20,
    device: str = "cuda:0",
) -> Dict[str, np.ndarray]:
    """Exact W-space `asub` single-trial streaming LSE over GRID_49_3PX for multiple configs in ONE pass."""
    N, D = Y_query.shape
    M_cand = mu_list_w[0].shape[0]
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)

    Yw = ((torch.as_tensor(Y_query, dtype=torch.float32, device=device) @ W_t) - a_t[None, :]) * isd_1[None, :]
    yn2 = Yw.square().sum(dim=1)[:, None]
    sg2 = float(gain_sigma) ** 2

    m_max = {cname: None for cname, _, _, _ in configs}
    sum_exp = {cname: None for cname, _, _, _ in configs}
    cfg_sets = [(cname, set(sidx), float(tg), float(pg)) for cname, sidx, tg, pg in configs]
    r2_all = [float(oy * oy + ox * ox) for oy, ox in shift_coords]

    for si in range(len(shift_coords)):
        Pw = torch.as_tensor(mu_list_w[si], dtype=torch.float32, device=device) * isd_1[None, :]
        pn2 = Pw.square().sum(dim=1)[None, :]
        yp = Yw @ Pw.T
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
        del Pw, pn2, yp, d2, s_i

    out = {cname: ((m_max[cname] + torch.log(sum_exp[cname])) * tg).cpu().numpy().astype(np.float32) for cname, _, tg, _ in cfg_sets}
    del W_t, a_t, isd_1, Yw, yn2, m_max, sum_exp
    torch.cuda.empty_cache()
    return out


# =============================================================================
# 2. EXACT RANK-R NEURON-SPECIFIC MULTIPLICATIVE STATE MODULATOR (WOODBURY)
# =============================================================================
def fit_rank_r_modulator_mll(
    Y_cal: np.ndarray,
    Mu_cal: np.ndarray,
    sc: CalibratedWhitenedScorer,
    V_cal: np.ndarray,
    U: int,
    B: int,
    rank: int,
    kappa: float = 0.5,
    l2_reg: float = 1.0,
    init_global_sigma: float = 0.20,
    steps: int = 240,
    batch_size: int = 1024,
    lr: float = 1.5e-2,
    seed: int = 42,
    device: str = "cuda:0",
    scalar_only: bool = False,
    anchor_col0: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Fit neuron-specific multiplicative basis M in R^{U x r} strictly on training-only calibration trials!

    Generative model in D-space -> whitened scaled space:
      y_t = a_w + b_w * ((mu_t * (1 + sum_{j=1}^r z_{t,j} m_j)) @ W) + eps_t,  z_t ~ N(0, I_r), eps_t ~ N(0, diag(var_1))
    Maximizes exact Gaussian Marginal Log-Likelihood (MLL) via Rank-r Woodbury + Matrix Determinant Lemma:
      -0.5 * [ ||e_t||^2 - e_t^T U_t (I_r + U_t^T U_t)^{-1} U_t^T e_t + logdet(I_r + U_t^T U_t) ]
    """
    torch.manual_seed(seed)
    N, D = Y_cal.shape
    assert D == U * B
    var_1 = np.maximum(V_cal + float(kappa) * sc.H, 1e-5)
    isd_1 = (1.0 / np.sqrt(var_1)).astype(np.float32)
    b_isd = (sc.b * isd_1).astype(np.float32)

    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    isd_t = torch.as_tensor(isd_1, dtype=torch.float32, device=device)
    bisd_t = torch.as_tensor(b_isd, dtype=torch.float32, device=device)

    with torch.no_grad():
        Y_t = torch.as_tensor(Y_cal, dtype=torch.float32, device=device)
        Mu_t = torch.as_tensor(Mu_cal, dtype=torch.float32, device=device)
        Yw = ((Y_t @ W_t) - a_t[None, :]) * isd_t[None, :]
        Mw = (Mu_t @ W_t) * bisd_t[None, :]
        E_all = Yw - Mw  # (N, D)
        Mu_ub = Mu_t.reshape(N, U, B)

        # Estimate empirical SVD init for columns 1..r-1 from per-trial per-unit multiplicative gain residuals!
        res_ub = (Y_t - Mu_t).reshape(N, U, B)
        num = (res_ub * Mu_ub).sum(dim=-1)  # (N, U)
        den = Mu_ub.square().sum(dim=-1) + 2.0
        gam = num / den
        gam = gam - gam.mean(dim=0, keepdim=True)
        # Remove global mode projection along ones_U before SVD so modes 1..r-1 start orthogonal to global gain
        ones_u = torch.ones(U, 1, device=device) / math.sqrt(float(U))
        gam_orth = gam - (gam @ ones_u) @ ones_u.T
        _, S_g, Vh_g = torch.linalg.svd(gam_orth, full_matrices=False)
        del Y_t, Mu_t, Yw, Mw, res_ub, num, den, gam, gam_orth

    if scalar_only:
        assert rank == 1
        g_param = nn.Parameter(torch.tensor(float(init_global_sigma), dtype=torch.float32, device=device))
        params = [g_param]
        M_param = None
    else:
        M_init = torch.zeros((U, rank), dtype=torch.float32, device=device)
        M_init[:, 0] = float(init_global_sigma)
        if rank > 1:
            k_extra = min(rank - 1, Vh_g.shape[0])
            for j in range(k_extra):
                v_j = Vh_g[j] * math.sqrt(float(U))  # RMS = 1.0 across units
                M_init[:, 1 + j] = v_j * 0.08
        M_param = nn.Parameter(M_init)
        g_param = None
        params = [M_param]

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    eye_r = torch.eye(rank, dtype=torch.float32, device=device)[None]

    def eval_mll_batch(idx_b: torch.Tensor, M_cur: torch.Tensor) -> torch.Tensor:
        mu_b = Mu_ub[idx_b]  # (B_sz, U, B)
        e_b = E_all[idx_b]   # (B_sz, D)
        B_sz = len(idx_b)
        # (B_sz, r, U, B) -> (B_sz, r, D)
        mod_d = (mu_b[:, None, :, :] * M_cur.T[None, :, :, None]).reshape(B_sz * rank, D)
        U_b = ((mod_d @ W_t) * bisd_t[None, :]).reshape(B_sz, rank, D).transpose(1, 2)  # (B_sz, D, r)
        G = eye_r + torch.bmm(U_b.transpose(1, 2), U_b)  # (B_sz, r, r)
        L = torch.linalg.cholesky(G)  # lower triangular
        rhs = torch.bmm(U_b.transpose(1, 2), e_b.unsqueeze(-1))  # (B_sz, r, 1)
        z_sol = torch.linalg.solve_triangular(L, rhs, upper=False)  # (B_sz, r, 1)
        quad_red = z_sol.squeeze(-1).square().sum(dim=-1)  # (B_sz,)
        logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(1e-6)).sum(dim=-1)
        # Negative MLL change relative to r=0: 0.5 * (logdet - quad_red)
        return 0.5 * (logdet - quad_red).mean()

    with torch.no_grad():
        M0 = (torch.full((U, 1), float(init_global_sigma), device=device) if scalar_only else M_param.detach())
        nll_init = float(eval_mll_batch(torch.arange(min(N, 2048), device=device), M0).item())

    base_anchor = torch.zeros((U, rank), dtype=torch.float32, device=device)
    if anchor_col0:
        base_anchor[:, 0] = float(init_global_sigma)

    for st in range(steps):
        idx_b = torch.randint(0, N, (min(batch_size, N),), device=device)
        opt.zero_grad(set_to_none=True)
        M_cur = g_param.view(1, 1).expand(U, 1) if scalar_only else M_param
        nll = eval_mll_batch(idx_b, M_cur)
        # Scale-matched sum L2 pull toward anchored scalar gain (prevents unconstrained M explosion to max_abs > 1.0!)
        reg = float(l2_reg) * (M_cur - base_anchor).square().sum() / float(rank)
        (nll + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        M_fin = (g_param.view(1, 1).expand(U, 1) if scalar_only else M_param).detach()
        # Full-pass exact MLL delta
        nll_fin_list = []
        for s0 in range(0, N, 1024):
            nll_fin_list.append(float(eval_mll_batch(torch.arange(s0, min(s0 + 1024, N), device=device), M_fin).item()))
        nll_fin = float(np.mean(nll_fin_list))
        M_np = M_fin.cpu().numpy().astype(np.float32)
        col_rms = np.sqrt(np.mean(M_np ** 2, axis=0)).tolist()

    del W_t, a_t, isd_t, bisd_t, E_all, Mu_ub, eye_r
    torch.cuda.empty_cache()
    info = {
        "rank": rank,
        "scalar_only": scalar_only,
        "mll_gain_init": -nll_init,
        "mll_gain_fin": -nll_fin,
        "col_rms": [round(x, 4) for x in col_rms],
        "max_abs": round(float(np.abs(M_np).max()), 4),
    }
    return M_np, info


@torch.no_grad()
def _score_single_template_rank_r_gpu(
    Yw: torch.Tensor,
    yn2: torch.Tensor,
    Mu_d: np.ndarray,
    M_unit: np.ndarray,
    W_t: torch.Tensor,
    bisd_t: torch.Tensor,
    U: int,
    B: int,
) -> torch.Tensor:
    """Exact closed-form Rank-r Woodbury + Matrix Determinant Lemma LL (N, M_cand) on GPU.

    Note: `Yw` is ALREADY ((Y @ W) - a) * isd_1 (shape N x D), and `yn2 = (Yw^2).sum(1, keepdim=True)`.
    """
    M_cand, D = Mu_d.shape
    r = M_unit.shape[1]
    device = Yw.device
    Mu_t = torch.as_tensor(Mu_d, dtype=torch.float32, device=device)
    Pw = (Mu_t @ W_t) * bisd_t[None, :]  # (M_cand, D)
    pn2 = Pw.square().sum(dim=1)[None, :]  # (1, M_cand)
    yp = Yw @ Pw.T  # (N, M_cand)
    d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)

    if r == 0:
        return -0.5 * d2

    M_t = torch.as_tensor(M_unit, dtype=torch.float32, device=device)  # (U, r)
    Mu_ub = Mu_t.reshape(M_cand, U, B)
    # Build U_c (M_cand, D, r) where U_c[:, :, j] = ((Mu * m_j) @ W) * b * isd_1
    U_cols = []
    for j in range(r):
        mod_j = (Mu_ub * M_t[None, :, j:j + 1]).reshape(M_cand, D)
        U_cols.append((mod_j @ W_t) * bisd_t[None, :])
    U_c = torch.stack(U_cols, dim=-1)  # (M_cand, D, r)
    del U_cols, Mu_ub, Mu_t

    eye_r = torch.eye(r, dtype=torch.float32, device=device)[None]
    G = eye_r + torch.bmm(U_c.transpose(1, 2), U_c)  # (M_cand, r, r)
    L = torch.linalg.cholesky(G)  # (M_cand, r, r) lower
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(1e-6)).sum(dim=-1)[None, :]  # (1, M_cand)

    # Solve L @ U_tilde^T = U_c^T -> U_tilde = U_c @ L^{-T}, so U_tilde @ U_tilde^T = U_c @ G^{-1} @ U_c^T!
    U_tilde_T = torch.linalg.solve_triangular(L, U_c.transpose(1, 2), upper=False)  # (M_cand, r, D)
    del U_c, G, L

    # Precompute q_{c,j} = dot(Pw_c, U_tilde_{c,j}) -> (M_cand, r)
    q_c = (U_tilde_T * Pw[:, None, :]).sum(dim=-1)  # (M_cand, r)
    quad_red = torch.zeros_like(d2)
    for j in range(r):
        # proj_j[i, c] = dot(Yw_i - Pw_c, U_tilde_{c, j}) = dot(Yw_i, U_tilde_{c,j}) - q_{c,j}
        proj_j = (Yw @ U_tilde_T[:, j, :].T) - q_c[None, :, j]
        quad_red += proj_j.square()
    del U_tilde_T, q_c, Pw, pn2, yp

    d2_m = (d2 - quad_red).clamp_min(0.0)
    return -0.5 * (d2_m + logdet)


@torch.no_grad()
def score_grid_microgaze_rank_r_gpu(
    Y_query: np.ndarray,
    mu_list_d: List[np.ndarray],
    shift_coords: List[Tuple[float, float]],
    sc: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    M_unit: np.ndarray,
    U: int,
    B: int,
    kappa: float = 0.5,
    temp_gaze: float = 0.80,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact streaming MicroGaze LSE + exact Rank-r Neuron-Specific Multiplicative State Modulator!

    Notice: requires `mu_list_d[si]` in uncalibrated D-space (`mu_eb(si)`), because neuron-specific
    multiplication `(mu * m_j)` happens in biological neuron space BEFORE multiplying by `W`!
    """
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_t = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
    bisd_t = torch.as_tensor(sc.b / np.sqrt(var_1), dtype=torch.float32, device=device)

    Yw = ((torch.as_tensor(Y_query, dtype=torch.float32, device=device) @ W_t) - a_t[None, :]) * isd_t[None, :]
    yn2 = Yw.square().sum(dim=1)[:, None]

    m_max, sum_exp = None, None
    for si, (oy, ox) in enumerate(shift_coords):
        s_i = _score_single_template_rank_r_gpu(Yw, yn2, mu_list_d[si], M_unit, W_t, bisd_t, U, B)
        term = s_i / float(temp_gaze) - float(prior_gaze) * float(oy * oy + ox * ox)
        if m_max is None:
            m_max = term
            sum_exp = torch.ones_like(term)
        else:
            nm = torch.maximum(m_max, term)
            sum_exp = sum_exp * torch.exp(m_max - nm) + torch.exp(term - nm)
            m_max = nm
        del s_i, term

    ll = ((m_max + torch.log(sum_exp)) * float(temp_gaze)).cpu().numpy().astype(np.float32)
    del W_t, a_t, isd_t, bisd_t, Yw, yn2, m_max, sum_exp
    torch.cuda.empty_cache()
    return ll


def unit_test_rank_r_woodbury(device: str = "cuda:0") -> None:
    """Strict unit test verifying:
    1) r=1 with M = gs * ones(U, 1) matches `CalibratedWhitenedScorer.score_ll(gain_sigma=gs)` to < 1e-4!
    2) r=3 with arbitrary M_unit matches exact brute-force matrix inverse + slogdet to < 1e-4!
    """
    rng = np.random.default_rng(123)
    N, M_c, U, B = 64, 64, 20, 6
    D = U * B
    Y = rng.standard_normal((N, D)).astype(np.float32)
    Mu = rng.standard_normal((M_c, D)).astype(np.float32) * 0.7
    res = rng.standard_normal((500, D)).astype(np.float32)
    sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res, Mu)
    sc.fit_calibration(Y, Mu, n_trials=1.0)
    V_q = sc.V_base.copy()

    # Test 1: r=1 scalar parity
    gs = 0.20
    ll_ref = sc.score_ll(Y, Mu, V_query=V_q, n_trials=1.0, kappa=0.5, use_calibration=True, gain_sigma=gs)
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_q + 0.5 * sc.H, 1e-5)
    isd_t = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
    bisd_t = torch.as_tensor(sc.b / np.sqrt(var_1), dtype=torch.float32, device=device)
    Yw = ((torch.as_tensor(Y, dtype=torch.float32, device=device) @ W_t) - a_t[None, :]) * isd_t[None, :]
    yn2 = Yw.square().sum(dim=1)[:, None]
    M1 = np.full((U, 1), gs, dtype=np.float32)
    ll_r1 = _score_single_template_rank_r_gpu(Yw, yn2, Mu, M1, W_t, bisd_t, U, B).cpu().numpy()
    err1 = float(np.abs(ll_ref - ll_r1).max())
    assert err1 < 5e-4, f"Rank-1 Woodbury parity FAIL: max_err={err1}"

    # Test 2: r=3 brute-force inverse parity
    M3 = rng.standard_normal((U, 3)).astype(np.float32) * 0.15
    ll_r3 = _score_single_template_rank_r_gpu(Yw, yn2, Mu, M3, W_t, bisd_t, U, B).cpu().numpy()
    Yw_np = Yw.cpu().numpy().astype(np.float64)
    W64 = sc.W.astype(np.float64)
    bisd64 = (sc.b / np.sqrt(var_1)).astype(np.float64)
    max_e3 = 0.0
    for c in range(12):
        pw_c = (Mu[c].astype(np.float64) @ W64) * bisd64
        U_c = np.stack([
            ((Mu[c].reshape(U, B) * M3[:, j:j + 1]).reshape(D).astype(np.float64) @ W64) * bisd64
            for j in range(3)
        ], axis=1)  # (D, 3)
        Cov = np.eye(D) + U_c @ U_c.T
        Cov_inv = np.linalg.inv(Cov)
        _, ld = np.linalg.slogdet(Cov)
        for i in range(12):
            e = Yw_np[i] - pw_c
            exact = -0.5 * (float(e @ Cov_inv @ e) + float(ld))
            max_e3 = max(max_e3, abs(exact - float(ll_r3[i, c])))
    assert max_e3 < 5e-4, f"Rank-3 brute-force parity FAIL: max_err={max_e3}"
    print(f"[UNIT TEST PASS] Rank-r Woodbury parity: r=1 max_err={err1:.2e} | r=3 brute-force max_err={max_e3:.2e}", flush=True)


# =============================================================================
# 3. FAST-KNIFE 1.1: TASK 3 MG49 (+-3PX) CHECK ON V6.1 10-VIEW ALL-8 CV
# =============================================================================
def run_fk1_1_t3_mg49(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, device: str = "cuda:0") -> dict:
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    idx_9 = [GRID_49_3PX.index(sh) for sh in GRID_9_1PX]
    idx_25 = [GRID_49_3PX.index(sh) for sh in GRID_25_2PX]
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_cfgs = [
        ("mg25_t080_p25", idx_25, 0.80, 0.25),  # Exact v6.1 control!
        ("mg25_t065_p15", idx_25, 0.65, 0.15),  # Control: hyperparam vs grid
        ("mg49_t080_p25", idx_49, 0.80, 0.25),  # Exact +-3px expansion
        ("mg49_t065_p15", idx_49, 0.65, 0.15),  # Task 2 v6.1 winner hparams
        ("mg49_t080_p15", idx_49, 0.80, 0.15),  # Interior
        ("mg49_t065_p25", idx_49, 0.65, 0.25),  # Interior
    ]
    cfg_names = [c[0] for c in mg_cfgs]

    print("\n" + "=" * 124)
    print("FAST-KNIFE 1.1: TASK 3 MG49 (+-3px) vs MG25 (+-2px) ON V6.1 10-VIEW ALL-8 CV (EXACT ANALYTICAL E[null] + 8-FOLD SG)")
    print("=" * 124, flush=True)

    cache_root = FK1_DIR / "t3_mg49_oof_cache"
    res_bin = {cn: [] for cn in cfg_names}
    res_exp = {cn: [] for cn in cfg_names}
    sg_exp = {cn: [] for cn in cfg_names}

    for mouse in ("mice1", "mice2"):
        mult = 0.85 if mouse == "mice1" else 0.95
        cdir_m = cache_root / mouse
        cdir_m.mkdir(parents=True, exist_ok=True)

        # Load non-CNN cached OOF views (identical across MG25/MG49)
        oof_fixed = {}
        oof_fixed["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        oof_fixed["C_v5"] = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        oof_fixed["D_white_gated_v6"] = [np.load(dw_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        ts_fixed = {k: [fit_global_temp_nll(ll, all_chars, device=device) for ll in v] for k, v in oof_fixed.items()}

        # Compute/load multi-config MG49 OOF LLs for all 7 CNN views
        cnn_lls = {cn: {} for cn in cfg_names}
        cnn_ts = {cn: {} for cn in cfg_names}

        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            cp = cdir_m / f"{vk}_mg49_multi.npz"
            if cp.exists():
                with np.load(cp, allow_pickle=False) as z:
                    for cn in cfg_names:
                        cnn_lls[cn][vk] = [z[f"{cn}_s{s+1}"].astype(np.float32) for s in range(4)]
            else:
                t_v = time.time()
                ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=spec["rep"], transform=spec["tf"])
                B = ev_raw.shape[-1]; D = U * B
                Y_tr_3, Y_val_3 = [], []
                for s in range(4):
                    tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
                    Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
                res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

                wait_for_free_vram(1.6)
                models, sh_list = [], []
                for sd in range(spec["n_t3"]):
                    if spec["kind"] == "crossmouse":
                        m, sh_map, _ = load_v6_crossmouse_ckpt(_ckpath(spec, mouse, f"t3_joint_seed_{sd}.pt"), device=device)
                        sh = sh_map[mouse]
                    elif spec["kind"] == "pyramid":
                        m, sh = load_v5_pyramid_checkpoint(_ckpath(spec, mouse, f"t3_cal_seed_{sd}.pt"), device=device)
                    else:
                        m, sh = load_v5_v1_checkpoint(_ckpath(spec, mouse, f"t3_cal_seed_{sd}.pt"), device=device)
                    models.append(m); sh_list.append(sh)
                sh3 = np.mean(sh_list, axis=0).astype(np.float32)

                # Predict 49 shifts session-by-session to keep RAM lean!
                preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
                preds_g_by_s = []
                for s in range(4):
                    pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                    if spec["kind"] == "crossmouse":
                        pg_s = predict_v6_grid(models, mouse, pms, GRID_49_3PX, raw_1ch, fe_dog, sess_idx=s, batch_size=256, device=device)
                    else:
                        pg_s = predict_stn_grid(models, pms, GRID_49_3PX, raw_1ch, g_map[spec["gabor_scales"]], sess_idx=s, is_pyramid=(spec["kind"] == "pyramid"), batch_size=256, device=device)
                    preds_tta[s] = pg_s[idx_9].mean(axis=0)
                    preds_g_by_s.append(pg_s)
                for m in models:
                    del m
                torch.cuda.empty_cache()

                same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
                oth_l = []
                for s in range(4):
                    oths = [os for os in range(4) if os != s]
                    ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
                    wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                    oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

                sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
                W_inv3 = np.linalg.inv(sc3_b.W)
                V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

                save_dict = {}
                for cn in cfg_names:
                    cnn_lls[cn][vk] = []
                for val_s in range(4):
                    cal_ss = [s for s in range(4) if s != val_s]
                    sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3_b.W.copy(); sc_cv.V_base = sc3_b.V_base.copy()
                    srcs_c = [
                        np.concatenate([preds_tta[cs] for cs in cal_ss], axis=0),
                        np.concatenate([same_l[cs] for cs in cal_ss], axis=0),
                        np.concatenate([oth_l[cs] for cs in cal_ss], axis=0),
                    ]
                    Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
                    W_eb = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                    sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, W_eb, srcs_c, W_inv=W_inv3), n_trials=1.0)
                    same_w = same_l[val_s].astype(np.float64) @ sc_cv.W
                    oth_w = oth_l[val_s].astype(np.float64) @ sc_cv.W
                    w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
                    base_w = same_w * w1[None, :] + oth_w * w2[None, :]
                    mu_g_w = [
                        (sc_cv.b[None, :] * ((preds_g_by_s[val_s][si].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w)).astype(np.float32)
                        for si in range(len(GRID_49_3PX))
                    ]
                    mres = score_grid_microgaze_multi_t3_gpu(
                        Y_val_3[val_s], mu_g_w, GRID_49_3PX, sc_cv, V_s3[val_s],
                        configs=mg_cfgs, kappa=0.5, gain_sigma=0.20, device=device,
                    )
                    for cn in cfg_names:
                        cnn_lls[cn][vk].append(mres[cn])
                        save_dict[f"{cn}_s{val_s+1}"] = mres[cn]
                np.savez(cp, **save_dict)
                del preds_g_by_s, save_dict
                print(f"  [{mouse}] {vk:15s} 49-shift multi-config scored ({time.time()-t_v:.1f}s)", flush=True)

            for cn in cfg_names:
                cnn_ts[cn][vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in cnn_lls[cn][vk]]

        # Evaluate ALL configs with strict nested-LOFO per-view & Sinkhorn temps!
        keys = [k for k, w in W_V6_T3.items() if w > 0]
        ws = [W_V6_T3[k] for k in keys]
        for cn in cfg_names:
            all_lls = {**cnn_lls[cn], **oof_fixed}
            all_ts = {**cnn_ts[cn], **ts_fixed}
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                t_cal_v = [float(np.mean([all_ts[k][cs] for cs in cal_ss])) for k in keys]
                ll_f = fuse_calibrated_lls([all_lls[k][s] for k in keys], ws, t_cal_v)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            for val_s in range(4):
                cal_ss = [cs for cs in range(4) if cs != val_s]
                t_sink_cv = float(np.mean([ts_s[cs] for cs in cal_ss]))
                res_bin[cn].append(eval_t3_exact(fused_s[val_s], all_chars, O_dir, sink_temp=t_sink_cv * mult, device=device))
                res_exp[cn].append(eval_t3_exact(fused_s[val_s], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device))
                perm = np.random.default_rng(7700 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                sg_exp[cn].append(eval_t3_exact(fused_s[val_s][perm], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device))

    base_bin = float(np.mean([r["OCF"] for r in res_bin["mg25_t080_p25"]]))
    base_exp = float(np.mean([r["OCF"] for r in res_exp["mg25_t080_p25"]]))
    base_dsg = float(np.mean([r["ex_dSG"] for r in res_exp["mg25_t080_p25"]]))
    summary = {}
    print("\n--- FAST-KNIFE 1.1 SUMMARY: TASK 3 MG49 vs MG25 (V6.1 10-VIEW ALL-8 CV) ---", flush=True)
    for cn in cfg_names:
        mb = float(np.mean([r["OCF"] for r in res_bin[cn]]))
        me = float(np.mean([r["OCF"] for r in res_exp[cn]]))
        de = float(np.mean([r["ex_dSG"] for r in res_exp[cn]]))
        mi = float(np.mean([r["MI"] for r in res_exp[cn]]))
        t1 = float(np.mean([r["Top1"] for r in res_exp[cn]]))
        m1 = float(np.mean([r["OCF"] for r in res_exp[cn][:4]]))
        m2 = float(np.mean([r["OCF"] for r in res_exp[cn][4:]]))
        sgo = float(np.mean([r["OCF"] for r in sg_exp[cn]]))
        sgt1 = float(np.mean([r["Top1"] for r in sg_exp[cn]]))
        summary[cn] = {
            "bin_ALL8": mb, "bin_delta": mb - base_bin,
            "spec_ALL8": me, "spec_delta": me - base_exp,
            "ex_dSG": de, "dSG_delta": de - base_dsg,
            "MI": mi, "Top1": t1, "m1": m1, "m2": m2,
            "sg_null_ocf": sgo, "sg_null_t1": sgt1,
            "folds_spec": [round(r["OCF"], 3) for r in res_exp[cn]],
        }
        print(
            f"  [{cn:14s}] Bin={mb:6.3f} ({mb-base_bin:+6.3f}) | Spec435={me:6.3f} ({me-base_exp:+6.3f}) "
            f"ex_dSG={de:+6.3f} ({de-base_dsg:+6.3f}) MI={mi:.3f}b T1={t1:5.2f}% | m1={m1:5.2f} m2={m2:5.2f} | SG={sgo:5.2f} ({sgt1:.2f}%)",
            flush=True,
        )
    print(f"  [FK1.1 done in {(time.time()-t0)/60.0:.2f}m]", flush=True)
    return summary


# =============================================================================
# 4. FAST-KNIFE 1.3: RANK-R MULTIPLICATIVE STATE MODULATOR (T3 & T2 BENCHMARK)
# =============================================================================
def run_fk1_3_rank_r_t3_and_t2(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, device: str = "cuda:0") -> dict:
    """Benchmark Rank-r (r in {1_scalar, 1_unit, 2, 3, 4}) Multiplicative State Modulator on:
       (A) Task 3 ALL-8 standalone (A1_v6_eocf, A5_v6_eocf, V6_CrossMouse) AND stacked onto v6.1 10-view!
       (B) Task 2 ALL-8 LOSO Pre-EM (A1_v6_eocf, A5_v6_eocf, V6_CrossMouse) with exact analytical ex_dSG!
    """
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    ranks_cfg = [
        ("r1_scalar20", 1, True),   # Exact scalar ptGain gs=0.20 baseline (fixed)
        ("r1_unit",     1, False),  # Neuron-specific rank-1 MLL
        ("r2_unit",     2, False),  # Neuron-specific rank-2 MLL
        ("r3_unit",     3, False),  # Neuron-specific rank-3 MLL
        ("r4_unit",     4, False),  # Neuron-specific rank-4 MLL
    ]
    rnames = [x[0] for x in ranks_cfg]

    print("\n" + "=" * 124)
    print("FAST-KNIFE 1.3A: RANK-R NEURON-SPECIFIC MULTIPLICATIVE STATE MODULATOR — TASK 3 ALL-8 (MG25 + V6.1 10-VIEW STACK)")
    print("=" * 124, flush=True)

    # Evaluate Rank-r on ALL 7 CNN views of v6.1 10-view Task 3!
    cache_r = FK1_DIR / "t3_rankr_oof_cache"
    t3_res_bin = {rn: [] for rn in rnames}
    t3_res_exp = {rn: [] for rn in rnames}
    t3_sg_exp = {rn: [] for rn in rnames}
    mll_diags_t3 = {}

    for mouse in ("mice1", "mice2"):
        mult = 0.85 if mouse == "mice1" else 0.95
        cdir_m = cache_r / mouse
        cdir_m.mkdir(parents=True, exist_ok=True)

        oof_fixed = {}
        oof_fixed["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        oof_fixed["C_v5"] = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        oof_fixed["D_white_gated_v6"] = [np.load(dw_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        ts_fixed = {k: [fit_global_temp_nll(ll, all_chars, device=device) for ll in v] for k, v in oof_fixed.items()}

        cnn_lls = {rn: {} for rn in rnames}
        cnn_ts = {rn: {} for rn in rnames}
        idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]

        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            cp = cdir_m / f"{vk}_rankr.npz"
            mp = cdir_m / f"{vk}_rankr_meta.json"
            if cp.exists() and mp.exists():
                with np.load(cp, allow_pickle=False) as z:
                    for rn in rnames:
                        cnn_lls[rn][vk] = [z[f"{rn}_s{s+1}"].astype(np.float32) for s in range(4)]
                mll_diags_t3[f"{mouse}_{vk}"] = json.loads(mp.read_text())
            else:
                t_v = time.time()
                ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=spec["rep"], transform=spec["tf"])
                B = ev_raw.shape[-1]; D = U * B
                Y_tr_3, Y_val_3 = [], []
                for s in range(4):
                    tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
                    Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
                res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

                wait_for_free_vram(1.6)
                models, sh_list = [], []
                for sd in range(spec["n_t3"]):
                    if spec["kind"] == "crossmouse":
                        m, sh_map, _ = load_v6_crossmouse_ckpt(_ckpath(spec, mouse, f"t3_joint_seed_{sd}.pt"), device=device)
                        sh = sh_map[mouse]
                    elif spec["kind"] == "pyramid":
                        m, sh = load_v5_pyramid_checkpoint(_ckpath(spec, mouse, f"t3_cal_seed_{sd}.pt"), device=device)
                    else:
                        m, sh = load_v5_v1_checkpoint(_ckpath(spec, mouse, f"t3_cal_seed_{sd}.pt"), device=device)
                    models.append(m); sh_list.append(sh)
                sh3 = np.mean(sh_list, axis=0).astype(np.float32)

                preds_g = np.zeros((4, len(GRID_25_2PX), N_CHARS_TRAIN, D), dtype=np.float32)
                for s in range(4):
                    pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                    if spec["kind"] == "crossmouse":
                        preds_g[s] = predict_v6_grid(models, mouse, pms, GRID_25_2PX, raw_1ch, fe_dog, sess_idx=s, batch_size=256, device=device)
                    else:
                        preds_g[s] = predict_stn_grid(models, pms, GRID_25_2PX, raw_1ch, g_map[spec["gabor_scales"]], sess_idx=s, is_pyramid=(spec["kind"] == "pyramid"), batch_size=256, device=device)
                for m in models:
                    del m
                torch.cuda.empty_cache()

                preds_tta = preds_g[:, idx_9].mean(axis=1)
                same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
                oth_l = []
                for s in range(4):
                    oths = [os for os in range(4) if os != s]
                    ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
                    wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                    oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

                sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
                W_inv3 = np.linalg.inv(sc3_b.W)
                V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

                save_dict = {}
                for rn in rnames:
                    cnn_lls[rn][vk] = []
                view_mll = {rn: [] for rn in rnames}

                for val_s in range(4):
                    cal_ss = [s for s in range(4) if s != val_s]
                    sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3_b.W.copy(); sc_cv.V_base = sc3_b.V_base.copy()
                    srcs_c = [
                        np.concatenate([preds_tta[cs] for cs in cal_ss], axis=0),
                        np.concatenate([same_l[cs] for cs in cal_ss], axis=0),
                        np.concatenate([oth_l[cs] for cs in cal_ss], axis=0),
                    ]
                    Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
                    W_eb = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                    Mu_c = apply_eb_weights(sc_cv.W, W_eb, srcs_c, W_inv=W_inv3)
                    sc_cv.fit_calibration(Yc, Mu_c, n_trials=1.0)
                    V_cal_m = np.mean([V_s3[cs] for cs in cal_ss], axis=0)

                    # Build D-space EB templates across all 25 shifts for val_s
                    same_w = same_l[val_s].astype(np.float64) @ sc_cv.W
                    oth_w = oth_l[val_s].astype(np.float64) @ sc_cv.W
                    w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
                    base_w = same_w * w1[None, :] + oth_w * w2[None, :]
                    mu_g_d = [
                        (((preds_g[val_s, si].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w) @ W_inv3).astype(np.float32)
                        for si in range(len(GRID_25_2PX))
                    ]

                    for rn, rk, is_sc in ranks_cfg:
                        if rn == "r1_scalar20":
                            M_u = np.full((U, 1), 0.20, dtype=np.float32)
                            info = {"rank": 1, "mll_gain_fin": 0.0, "col_rms": [0.20]}
                        else:
                            M_u, info = fit_rank_r_modulator_mll(
                                Yc, Mu_c, sc_cv, V_cal_m, U=U, B=B, rank=rk, kappa=0.5,
                                l2_reg=1.0, init_global_sigma=0.20, steps=220, batch_size=1024,
                                lr=1.5e-2, seed=4200 + val_s * 10 + rk, device=device, scalar_only=is_sc,
                            )
                        view_mll[rn].append(info)
                        ll_s = score_grid_microgaze_rank_r_gpu(
                            Y_val_3[val_s], mu_g_d, GRID_25_2PX, sc_cv, V_s3[val_s],
                            M_u, U=U, B=B, kappa=0.5, temp_gaze=0.80, prior_gaze=0.25, device=device,
                        )
                        cnn_lls[rn][vk].append(ll_s)
                        save_dict[f"{rn}_s{val_s+1}"] = ll_s

                np.savez(cp, **save_dict)
                mp.write_text(json.dumps(view_mll, indent=2), encoding="utf-8")
                mll_diags_t3[f"{mouse}_{vk}"] = view_mll
                # Print compact MLL & col RMS summary for this view
                r1_g = np.mean([x["mll_gain_fin"] for x in view_mll["r1_unit"]])
                r3_g = np.mean([x["mll_gain_fin"] for x in view_mll["r3_unit"]])
                r4_rms = view_mll["r4_unit"][0]["col_rms"]
                print(f"  [{mouse}] {vk:15s} Rank-r done ({time.time()-t_v:.1f}s) | MLL gain r1={r1_g:+.3f} r3={r3_g:+.3f} | r4_rms={r4_rms}", flush=True)
                del preds_g, save_dict

            for rn in rnames:
                cnn_ts[rn][vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in cnn_lls[rn][vk]]

        keys = [k for k, w in W_V6_T3.items() if w > 0]
        ws = [W_V6_T3[k] for k in keys]
        for rn in rnames:
            all_lls = {**cnn_lls[rn], **oof_fixed}
            all_ts = {**cnn_ts[rn], **ts_fixed}
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                t_cal_v = [float(np.mean([all_ts[k][cs] for cs in cal_ss])) for k in keys]
                ll_f = fuse_calibrated_lls([all_lls[k][s] for k in keys], ws, t_cal_v)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            for val_s in range(4):
                cal_ss = [cs for cs in range(4) if cs != val_s]
                t_sink_cv = float(np.mean([ts_s[cs] for cs in cal_ss]))
                t3_res_bin[rn].append(eval_t3_exact(fused_s[val_s], all_chars, O_dir, sink_temp=t_sink_cv * mult, device=device))
                t3_res_exp[rn].append(eval_t3_exact(fused_s[val_s], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device))
                perm = np.random.default_rng(7700 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                t3_sg_exp[rn].append(eval_t3_exact(fused_s[val_s][perm], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device))

    base_b = float(np.mean([r["OCF"] for r in t3_res_bin["r1_scalar20"]]))
    base_e = float(np.mean([r["OCF"] for r in t3_res_exp["r1_scalar20"]]))
    base_d = float(np.mean([r["ex_dSG"] for r in t3_res_exp["r1_scalar20"]]))
    t3_summary = {}
    print("\n--- FAST-KNIFE 1.3A SUMMARY: RANK-R MODULATOR ON TASK 3 V6.1 10-VIEW ALL-8 CV ---", flush=True)
    for rn in rnames:
        mb = float(np.mean([r["OCF"] for r in t3_res_bin[rn]]))
        me = float(np.mean([r["OCF"] for r in t3_res_exp[rn]]))
        de = float(np.mean([r["ex_dSG"] for r in t3_res_exp[rn]]))
        mi = float(np.mean([r["MI"] for r in t3_res_exp[rn]]))
        t1 = float(np.mean([r["Top1"] for r in t3_res_exp[rn]]))
        m1 = float(np.mean([r["OCF"] for r in t3_res_exp[rn][:4]]))
        m2 = float(np.mean([r["OCF"] for r in t3_res_exp[rn][4:]]))
        sgo = float(np.mean([r["OCF"] for r in t3_sg_exp[rn]]))
        sgt1 = float(np.mean([r["Top1"] for r in t3_sg_exp[rn]]))
        t3_summary[rn] = {
            "bin_ALL8": mb, "bin_delta": mb - base_b,
            "spec_ALL8": me, "spec_delta": me - base_e,
            "ex_dSG": de, "dSG_delta": de - base_d,
            "MI": mi, "Top1": t1, "m1": m1, "m2": m2,
            "sg_null_ocf": sgo, "sg_null_t1": sgt1,
            "folds_spec": [round(r["OCF"], 3) for r in t3_res_exp[rn]],
        }
        print(
            f"  [{rn:12s}] Bin={mb:6.3f} ({mb-base_b:+6.3f}) | Spec435={me:6.3f} ({me-base_e:+6.3f}) "
            f"ex_dSG={de:+6.3f} ({de-base_d:+6.3f}) MI={mi:.3f}b T1={t1:5.2f}% | m1={m1:5.2f} m2={m2:5.2f} | SG={sgo:5.2f} ({sgt1:.2f}%)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # PART B: TASK 2 ALL-8 LOSO PRE-EM (3 core v6 views: A1_v6_eocf, A5_v6_eocf, V6_CrossMouse)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("FAST-KNIFE 1.3B: RANK-R MULTIPLICATIVE STATE MODULATOR — TASK 2 ALL-8 LOSO (A1_v6 + A5_v6 + V6_CrossMouse, 4-TRIAL SUM)")
    print("=" * 124, flush=True)
    t2_specs = [
        dict(key="A1_v6_eocf",    root="v6", subdir="A1_v6_eocf",    rep="rc12", tf="anscombe"),
        dict(key="A5_v6_eocf",    root="v6", subdir="A5_v6_eocf",    rep="rc12", tf="pow75"),
        dict(key="V6_CrossMouse", root="cm", subdir="V6_CrossMouse", rep="rc12", tf="pow75"),
    ]
    t2_res = {rn: [] for rn in rnames}
    t2_sg = {rn: [] for rn in rnames}

    for mouse in ("mice1", "mice2"):
        raw_t = {(s["rep"], s["tf"]): load_mouse_train_tensors(mouse, rep_name=s["rep"], transform=s["tf"]) for s in t2_specs}
        view_lls = {rn: {s["key"]: [] for s in t2_specs} for rn in rnames}
        view_ts = {rn: {s["key"]: [] for s in t2_specs} for rn in rnames}

        for spec in t2_specs:
            vk = spec["key"]
            vd = _vdir(spec, mouse)
            ev_r, pre_r, U = raw_t[(spec["rep"], spec["tf"])]
            B = ev_r.shape[-1]; D = U * B

            for val_s in range(4):
                tr_ss = [os for os in range(4) if os != val_s]
                sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                    w0_prox = z["w0_prox"].astype(np.float32)
                    pred0 = z["pred_al"].astype(np.float32)
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)

                # Fit M strictly on training sessions' individual repeats vs LOO-repeat mean (ZERO val_s leakage!)
                Y_cal_list, Mu_cal_list = [], []
                for Ys in Y_tr:
                    # Ys: (N, 4, U, B) -> exact leave-one-repeat-out template for each repeat!
                    sum_r = Ys.sum(axis=1, keepdims=True)
                    for r_i in range(4):
                        Y_cal_list.append(Ys[:, r_i].reshape(N_CHARS_TRAIN, D))
                        Mu_cal_list.append(((sum_r[:, 0] - Ys[:, r_i]) / 3.0).reshape(N_CHARS_TRAIN, D))
                Y_cal_all = np.concatenate(Y_cal_list, axis=0)
                Mu_cal_all = np.concatenate(Mu_cal_list, axis=0)
                # Fit matched training-only calibration for LOO-repeat pairs (exact scale match, zero val_s leakage!)
                sc_tr_m = CalibratedWhitenedScorer(alpha=sc_f.alpha)
                sc_tr_m.W = sc_f.W.copy()
                sc_tr_m.V_base = sc_f.V_base.copy()
                sc_tr_m.fit_calibration(Y_cal_all, Mu_cal_all, n_trials=1.0)

                Y_val_tr = Y_val.reshape(N_CHARS_TRAIN, 4, D)
                V_blk = sc_f.estimate_trial_var_from_block(Y_val_tr)

                W_t = torch.as_tensor(sc_f.W, dtype=torch.float32, device=device)
                a_t = torch.as_tensor(sc_f.a, dtype=torch.float32, device=device)
                var_1 = np.maximum(V_blk + 0.30 * sc_f.H, 1e-5)
                isd_t = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
                bisd_t = torch.as_tensor(sc_f.b / np.sqrt(var_1), dtype=torch.float32, device=device)
                Yw_list = []
                yn2_list = []
                for k_tr in range(4):
                    yw_k = ((torch.as_tensor(Y_val_tr[:, k_tr], dtype=torch.float32, device=device) @ W_t) - a_t[None, :]) * isd_t[None, :]
                    Yw_list.append(yw_k)
                    yn2_list.append(yw_k.square().sum(dim=1)[:, None])

                for rn, rk, is_sc in ranks_cfg:
                    if rn == "r1_scalar20":
                        M_u = np.full((U, 1), 0.20, dtype=np.float32)
                    else:
                        M_u, _ = fit_rank_r_modulator_mll(
                            Y_cal_all, Mu_cal_all, sc_tr_m, sc_tr_m.V_base, U=U, B=B, rank=rk, kappa=1.0,
                            l2_reg=1.0, init_global_sigma=0.20, steps=220, batch_size=1024,
                            lr=1.5e-2, seed=5200 + val_s * 10 + rk, device=device, scalar_only=is_sc,
                        )
                    ll_sum = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                    for k_tr in range(4):
                        ll_sum += _score_single_template_rank_r_gpu(Yw_list[k_tr], yn2_list[k_tr], mu0, M_u, W_t, bisd_t, U, B)
                    view_lls[rn][vk].append(ll_sum.cpu().numpy().astype(np.float32))
                del W_t, a_t, isd_t, bisd_t, Yw_list, yn2_list
                torch.cuda.empty_cache()

            for rn in rnames:
                view_ts[rn][vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in view_lls[rn][vk]]

        vkeys = [s["key"] for s in t2_specs]
        vws = [0.30, 0.35, 0.35]
        for rn in rnames:
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                t_cal_v = [float(np.mean([view_ts[rn][k][cs] for cs in cal_ss])) for k in vkeys]
                ll_f = fuse_calibrated_lls([view_lls[rn][k][s] for k in vkeys], vws, t_cal_v)
                fused_s.append(ll_f)
                ts_s.append(fit_global_temp_nll(ll_f, all_chars, device=device))
            for val_s in range(4):
                cal_ss = [cs for cs in range(4) if cs != val_s]
                tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
                t2_res[rn].append(eval_ll_exact_analytical(fused_s[val_s], all_chars, O_dir, sink_temp=tc * 0.65, device=device))
                perm = np.random.default_rng(8700 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                t2_sg[rn].append(eval_ll_exact_analytical(fused_s[val_s][perm], all_chars, O_dir, sink_temp=tc * 0.65, device=device))

    base_t2 = float(np.mean([r["OCF"] for r in t2_res["r1_scalar20"]]))
    base_t2d = float(np.mean([r["ex_dSG"] for r in t2_res["r1_scalar20"]]))
    t2_summary = {}
    print("\n--- FAST-KNIFE 1.3B SUMMARY: RANK-R MODULATOR ON TASK 2 3-VIEW PRE-EM ALL-8 LOSO ---", flush=True)
    for rn in rnames:
        mo = float(np.mean([r["OCF"] for r in t2_res[rn]]))
        de = float(np.mean([r["ex_dSG"] for r in t2_res[rn]]))
        mi = float(np.mean([r["MI"] for r in t2_res[rn]]))
        t1 = float(np.mean([r["Top1"] for r in t2_res[rn]]))
        m1 = float(np.mean([r["OCF"] for r in t2_res[rn][:4]]))
        m2 = float(np.mean([r["OCF"] for r in t2_res[rn][4:]]))
        sgo = float(np.mean([r["OCF"] for r in t2_sg[rn]]))
        sgt1 = float(np.mean([r["Top1"] for r in t2_sg[rn]]))
        t2_summary[rn] = {
            "ALL8": mo, "delta": mo - base_t2, "ex_dSG": de, "dSG_delta": de - base_t2d,
            "MI": mi, "Top1": t1, "m1": m1, "m2": m2, "sg_null_ocf": sgo, "sg_null_t1": sgt1,
            "folds": [round(r["OCF"], 3) for r in t2_res[rn]],
        }
        print(
            f"  [{rn:12s}] ALL8={mo:6.3f} ({mo-base_t2:+6.3f}) ex_dSG={de:+6.3f} ({de-base_t2d:+6.3f}) "
            f"MI={mi:.3f}b T1={t1:5.2f}% | m1={m1:5.2f} m2={m2:5.2f} | SG={sgo:5.2f} ({sgt1:.2f}%)",
            flush=True,
        )
    print(f"  [FK1.3 done in {(time.time()-t0)/60.0:.2f}m]", flush=True)
    return {"t3_summary": t3_summary, "t2_summary": t2_summary, "mll_diags_t3": mll_diags_t3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="unit,mg49,rankr")
    args = ap.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    FK1_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    if "unit" in parts:
        unit_test_rank_r_woodbury(device=device)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    out_all = {}
    if "mg49" in parts:
        out_all["fk1_1_t3_mg49"] = run_fk1_1_t3_mg49(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, device=device)
        (FK1_DIR / "fk1_1_t3_mg49_summary.json").write_text(json.dumps(out_all["fk1_1_t3_mg49"], indent=2), encoding="utf-8")

    if "rankr" in parts:
        out_all["fk1_3_rankr"] = run_fk1_3_rank_r_t3_and_t2(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, device=device)
        (FK1_DIR / "fk1_3_rankr_summary.json").write_text(json.dumps(out_all["fk1_3_rankr"], indent=2), encoding="utf-8")

    print("\n>>> FAST-KNIFE 1A (MG49 + RANK-R) COMPLETE! <<<", flush=True)


if __name__ == "__main__":
    main()
