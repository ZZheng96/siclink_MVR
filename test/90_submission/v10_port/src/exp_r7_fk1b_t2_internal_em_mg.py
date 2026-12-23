"""Round 7 — Fast-Knife 1.2 (`exp_r7_fk1b_t2_internal_em_mg.py`):
Task 2 EM-Internal Per-Repeat MicroGaze Alignment & Gaze-Aligned M-Step (ALL-8 LOSO + 8-Fold EM-SwapGuard).

Tests cleanly on top of exact Production v6.1 9-view Task 2 EM (`ALL-8 = 50.179`, `ex_dSG = +38.327`,
`m1 = 59.21 [48.48, 69.64, 50.80, 67.94]`, `m2 = 41.14 [39.94, 36.29, 48.30, 40.04]`):

  Why v6.1 leaves signal on the table during EM Rounds 1..5:
    In v6.1, EM Rounds 1..5 average all 4 repeats (`Y_m`) and score only at unshifted `(0, 0)`,
    applying `mg49_au` ONLY at Round 5 (`48.372 -> 50.179`, `+1.807` OCF!).
    Individual repeats have `+-2..3 px` fixational saccades, blurring `Y_m` BEFORE E-step scoring
    and BEFORE M-step (`c1b` readout, `Y_emp`, `A_U`) updates.

  Variants tested cleanly with exact same cached v6.1 models & strict LOFO calibration:
    - `v61_ref`   : Exact v6.1 baseline (EM on `Y_m`, `mg49_au` at Rd 5 only) — sanity parity check!
    - `em_estep`  : EM-Internal Per-Repeat `MG25_au` E-step at Rounds 0..4 (`MG49_au` at Rd 5),
                    using strict LOFO `t_opt_g` & `t_post_oof_mg`, keeping `Y_m` M-step.
    - `em_au4n`   : `em_estep` + Exact `4N`-row Gaze-Aligned `A_U` M-step regressing
                    `sum_{c,delta} P_ens(i,c) q_{i,r}(delta|c) mu_cal0_c(delta)` onto `Y_tr[i,r]`!
    - `em_full`   : `em_au4n` + Gaze-De-Blurred `Y_degazed_m = mean_r(Y_tr[i,r] - E[mu_c(delta) - mu_c(0,0)])`
                    feeding `c1b` readout EM (`d_mu/d_sp/d_fw/d_T`) AND `Y_emp` session-weight M-step!

  Mandatory Verification:
    - Exact analytical `E[OCF_null]` (`ex_dSG`), strict LOFO temperatures, AND FULL 8-Fold EM-SwapGuard
      (must collapse to chance `~11.8-12.0`, `Top1 <= 0.15%`).

Outputs & caches saved strictly under `/data/siclink/work/prod_v7/fk1/t2_em_mg/`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    _compute_em_shift_preds_gpu,
    eval_ll_exact_analytical,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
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
from prod_task3_v5_p1 import GRID_25_2PX
from prod_train_v6 import project_dwhite_features
from session_adapt import (
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
)
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    extract_v6_features_tta,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
)
from verify_v6_t2_all8_em import (
    ALL_CNN_V6,
    CNN_V6_SPECS,
    W_V6_T2,
    _ckpt_path,
    _view_dir,
    compute_v6_crossmouse_em_shift_preds_gpu,
)

FK1_T2_DIR = Path("/data/siclink/work/prod_v7/fk1/t2_em_mg")


@torch.no_grad()
def compute_pre_em_shift_preds_gpu(
    models_cpu: list,
    kind: str,
    mouse: str,
    raw_1ch: np.ndarray,
    gabor_mod: Optional[DifferentiableGabor],
    fe_dog: Optional[DifferentiableGaborDoG],
    day_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    batch_size: int = 384,
    device: str = "cuda:0",
) -> np.ndarray:
    """Compute Round-0 (pre-EM) shift-grid predictions (S_grid, M_cand, D) cleanly on GPU."""
    M_cand = len(raw_1ch)
    S_grid = len(shift_coords)
    vy, vx = float(day_shift[0]), float(day_shift[1])
    if kind == "crossmouse":
        ro0 = models_cpu[0].readouts[mouse]
        D = ro0.n_units * ro0.n_bins
    else:
        D = models_cpu[0].n_units * models_cpu[0].n_bins
    out = np.zeros((S_grid, M_cand, D), dtype=np.float32)

    wait_for_free_vram(1.6)
    ms_g = [m.to(device).eval() for m in models_cpu]
    try:
        for si, (oy, ox) in enumerate(shift_coords):
            if kind == "crossmouse":
                out[si] = predict_v6_tta(ms_g, mouse, raw_1ch, fe_dog, vy + oy, vx + ox, sess_idx=None, tta=False, batch_size=batch_size, device=device)
            else:
                out[si] = predict_stn_tta(ms_g, raw_1ch, gabor_mod, vy + oy, vx + ox, sess_idx=None, tta=False, is_pyramid=(kind == "pyramid"), batch_size=batch_size, device=device)
    finally:
        for m in ms_g:
            m.cpu()
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def score_and_align_microgaze_gpu(
    preds_grid: np.ndarray,
    shift_coords: List[Tuple[float, float]],
    mu_cal0_center: np.ndarray,
    mu_al_center: np.ndarray,
    Y_trials: np.ndarray,
    sc,
    W_eb: np.ndarray,
    V_blk: np.ndarray,
    P_ens: Optional[np.ndarray] = None,
    A_U: Optional[np.ndarray] = None,
    temp_gaze: float = 0.55,
    prior_gaze: float = 0.05,
    temp_gaze_m: Optional[float] = None,
    prior_gaze_m: Optional[float] = None,
    kappa: float = 0.30,
    gain_sigma: float = 0.20,
    compute_mstep: bool = False,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Exact 2-pass streaming per-repeat MicroGaze E-step + Gaze-Aligned M-step sufficient statistics!

    Returns:
      - ll_mg: (N, M_cand) float32 exact per-repeat marginalized MicroGaze+ptGain log-likelihood
      - mu_cal0_gaze_4rep: (N, K_tr, D) float32 expected shifted pre-A_U template
            sum_{c,delta} P_ens(i,c) q_{i,r}(delta|c) mu_cal0_c(delta)  [if compute_mstep else None]
      - delta_mu_al_mean: (N, D) float32 mean over repeats of expected gaze shift perturbation
            (1/K_tr) sum_r sum_{c,delta} P_ens(i,c) q_{i,r}(delta|c) (mu_al_c(delta) - mu_al_c(0,0))
            so Y_degazed_m = Y_m - delta_mu_al_mean!  [if compute_mstep else None]
    """
    N, K_tr, D = Y_trials.shape
    S_grid, M_cand, _ = preds_grid.shape
    c0_idx = shift_coords.index((0.0, 0.0))
    wait_for_free_vram(1.6)

    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    W_inv_t = torch.as_tensor(np.linalg.inv(sc.W), dtype=torch.float32, device=device)
    bw0_t = torch.as_tensor((sc.b * W_eb[:, 0].astype(np.float64)).astype(np.float32), device=device)
    A_U_t = torch.as_tensor(A_U, dtype=torch.float32, device=device) if A_U is not None else None
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)

    Pw_center = (torch.as_tensor(mu_al_center, dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
    P0_gpu = torch.as_tensor(preds_grid[c0_idx], dtype=torch.float32, device=device)

    # 100% GPU-resident W-space shifted templates (500x faster than CPU float64 matmuls!)
    P_all_w = []
    dp_cal_list = [] if compute_mstep else None
    dp_au_list = [] if compute_mstep else None
    U = A_U.shape[0] if A_U is not None else None
    B_bins = (D // U) if U is not None else None

    for si in range(S_grid):
        if si == c0_idx:
            P_all_w.append(Pw_center)
            if compute_mstep:
                dp_cal_list.append(None)
                dp_au_list.append(None)
        else:
            dp_g = torch.as_tensor(preds_grid[si], dtype=torch.float32, device=device) - P0_gpu
            dp_w = (dp_g @ W_t) * bw0_t[None, :]
            if A_U_t is not None or compute_mstep:
                dp_cal_g = dp_w @ W_inv_t  # (M_cand, D)
                if A_U_t is not None:
                    dp_au_g = torch.einsum("mub,uv->mvb", dp_cal_g.reshape(M_cand, U, B_bins), A_U_t).reshape(M_cand, D)
                    Pw = Pw_center + (dp_au_g @ W_t) * isd_1[None, :]
                else:
                    dp_au_g = dp_cal_g
                    Pw = Pw_center + dp_w * isd_1[None, :]
                if compute_mstep:
                    dp_cal_list.append(dp_cal_g.cpu().numpy())
                    dp_au_list.append(dp_au_g.cpu().numpy())
                del dp_cal_g, dp_au_g
            else:
                Pw = Pw_center + dp_w * isd_1[None, :]
            P_all_w.append(Pw)
            del dp_g, dp_w
    del P0_gpu, W_inv_t, bw0_t
    if A_U_t is not None:
        del A_U_t

    pn2_all = [pw.square().sum(dim=1)[None, :] for pw in P_all_w]
    r2_all = [float(oy * oy + ox * ox) for oy, ox in shift_coords]
    sg2 = float(gain_sigma) ** 2
    tg = float(temp_gaze)
    pg = float(prior_gaze)
    tg_m = float(temp_gaze_m) if temp_gaze_m is not None else tg
    pg_m = float(prior_gaze_m) if prior_gaze_m is not None else pg
    decoupled_m = (abs(tg_m - tg) > 1e-6) or (abs(pg_m - pg) > 1e-6)

    ll_out = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
    mu_cal0_gaze_4rep = np.zeros((N, K_tr, D), dtype=np.float32) if compute_mstep else None
    delta_mu_al_mean = np.zeros((N, D), dtype=np.float32) if compute_mstep else None
    P_ens_t = torch.as_tensor(P_ens, dtype=torch.float32, device=device) if (compute_mstep and P_ens is not None) else None
    mu_cal0_bar_base = (P_ens_t @ torch.as_tensor(mu_cal0_center, dtype=torch.float32, device=device)) if P_ens_t is not None else None

    for k in range(K_tr):
        Yw = (torch.as_tensor(Y_trials[:, k], dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
        yn2 = Yw.square().sum(dim=1)[:, None]

        # Pass 1: exact online LSE over shifts -> log-normalizer logZ_k (N, M_cand)
        m_max, sum_exp = None, None
        m_max_m, sum_exp_m = None, None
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
            term = s_i / tg - pg * r2_all[si]
            if m_max is None:
                m_max = term
                sum_exp = torch.ones_like(term)
            else:
                nm = torch.maximum(m_max, term)
                sum_exp = sum_exp * torch.exp(m_max - nm) + torch.exp(term - nm)
                m_max = nm
            if compute_mstep and decoupled_m:
                tm = s_i / tg_m - pg_m * r2_all[si]
                if m_max_m is None:
                    m_max_m = tm
                    sum_exp_m = torch.ones_like(tm)
                else:
                    nmm = torch.maximum(m_max_m, tm)
                    sum_exp_m = sum_exp_m * torch.exp(m_max_m - nmm) + torch.exp(tm - nmm)
                    m_max_m = nmm
                del tm
            del yp, d2, s_i, term
        logZ_k = m_max + torch.log(sum_exp)
        logZ_k_m = (m_max_m + torch.log(sum_exp_m)) if (compute_mstep and decoupled_m) else logZ_k
        ll_out += logZ_k * tg
        del m_max, sum_exp
        if m_max_m is not None:
            del m_max_m, sum_exp_m

        # Pass 2: exact gaze-aligned M-step expectations using W_{k,si} = P_ens * exp(term_m - logZ_k_m)!
        if compute_mstep and P_ens_t is not None:
            acc_dcal = torch.zeros((N, D), dtype=torch.float32, device=device)
            acc_dau = torch.zeros((N, D), dtype=torch.float32, device=device)
            for si in range(S_grid):
                if si == c0_idx:
                    continue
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
                term_m = s_i / tg_m - pg_m * r2_all[si]
                W_si = P_ens_t * torch.exp((term_m - logZ_k_m).clamp(max=0.0))  # (N, M_cand)
                acc_dcal += W_si @ torch.as_tensor(dp_cal_list[si], dtype=torch.float32, device=device)
                acc_dau += W_si @ torch.as_tensor(dp_au_list[si], dtype=torch.float32, device=device)
                del yp, d2, s_i, term_m, W_si
            mu_cal0_gaze_4rep[:, k] = (mu_cal0_bar_base + acc_dcal).cpu().numpy().astype(np.float32)
            delta_mu_al_mean += (acc_dau.cpu().numpy().astype(np.float32) / float(K_tr))
            del acc_dcal, acc_dau
        del Yw, yn2, logZ_k
        if decoupled_m and compute_mstep:
            del logZ_k_m

    ll_np = ll_out.cpu().numpy().astype(np.float32)
    del P_all_w, pn2_all, ll_out, W_t, isd_1, Pw_center
    if P_ens_t is not None:
        del P_ens_t, mu_cal0_bar_base
    torch.cuda.empty_cache()
    return ll_np, mu_cal0_gaze_4rep, delta_mu_al_mean


def fit_bilinear_A_U_4rep(
    mu_cal0_center: np.ndarray,
    mu_cal0_gaze_4rep: np.ndarray,
    Y_tr: np.ndarray,
    U: int,
    B: int,
    lam_u: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 4N-row gaze-aligned bilinear unit drift map A_U (reduces 100% identically to fit_bilinear_with_A_U when q(0,0)=1!)."""
    M, D = mu_cal0_center.shape
    N, K_tr, _ = Y_tr.shape
    X = np.transpose(mu_cal0_gaze_4rep.astype(np.float64).reshape(N, K_tr, U, B), (0, 1, 3, 2)).reshape(N * K_tr * B, U)
    Y = np.transpose(Y_tr.astype(np.float64).reshape(N, K_tr, U, B), (0, 1, 3, 2)).reshape(N * K_tr * B, U)
    lam_eff = float(lam_u) * float(K_tr)
    A_U = np.linalg.solve(X.T @ X + lam_eff * np.eye(U), X.T @ Y + lam_eff * np.eye(U))
    mu_out = np.einsum("mub,uv->mvb", mu_cal0_center.astype(np.float64).reshape(M, U, B), A_U).reshape(M, D).astype(np.float32)
    return mu_out, A_U


def load_v6_fold_bundle(mouse: str, val_s: int, raw_1ch, raw_tensors, b24_z, aux_z, qp_oof, cnn_oof_t, cnn_oof_tg, g_map, fe_dog, ref_stats, device: str):
    """Load exact v6.1 fold state (100% matched to verify_v6_t2_all8_em.py!)."""
    all_chars = np.arange(N_CHARS_TRAIN)
    cal_ss = [s for s in range(4) if s != val_s]
    tr_ss = cal_ss
    ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
    krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
    c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
    dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

    consensus_sh = (0.0, 0.0)
    best_g = 0.0
    for cname in ("A1_v6_eocf", "A5_v6_eocf"):
        with np.load(PROD_V6_DIR / mouse / cname / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zc_s:
            cg = float(zc_s["shift_gain"]) if "shift_gain" in zc_s else 0.0
            if cg > best_g:
                best_g = cg
                consensus_sh = tuple(float(x) for x in zc_s["val_shift"])

    views_state = {}
    for spec in CNN_V6_SPECS:
        vk = spec["key"]
        vd = _view_dir(spec, mouse)
        sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
        with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
            val_sh = tuple(float(x) for x in z["val_shift"])
            sh_g_v = float(z["shift_gain"]) if "shift_gain" in z else (1.0 if val_sh != (0.0, 0.0) else 0.0)
            w0_prox = z["w0_prox"].astype(np.float32)
            pred0 = z["pred_al"].astype(np.float32)
            tr_sh_v = z["tr_shifts"].astype(np.float32) if "tr_shifts" in z else None
        ev_r, pre_r, U = raw_tensors[(spec["rep"], spec["tf"])]
        B = ev_r.shape[-1]; D = U * B
        Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
        Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]

        need_repred = (sh_g_v == 0.0 and best_g > 0.0 and val_sh == (0.0, 0.0))
        if need_repred:
            val_sh = consensus_sh
            if tr_sh_v is not None:
                w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                w0_prox = compute_shift_prox_weights(w0_rate, tr_sh_v, val_sh, sigma_px=2.5)

        wait_for_free_vram(1.6)
        if spec["kind"] == "v1pro":
            gmod = g_map[spec["gabor_scales"]]
            ms = [load_v5_v1_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
            if need_repred:
                pred0 = predict_stn_tta(ms, raw_1ch, gmod, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=False, device=device)
            core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]
            extra_f = {"core_list_cpu": core_cpu}
        elif spec["kind"] == "pyramid":
            gmod = g_map[spec["gabor_scales"]]
            ms = [load_v5_pyramid_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
            if need_repred:
                pred0 = predict_stn_tta(ms, raw_1ch, gmod, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=True, device=device)
            hf_cpu, f16_cpu = [], []
            for m in ms:
                hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
            extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}
        else:
            ms = [load_v6_crossmouse_ckpt(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
            if need_repred:
                pred0 = predict_v6_tta(ms, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            hf_cpu, f16_cpu = [], []
            for m in ms:
                hfg, f16g = extract_v6_features_tta(m, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], tta=True, device=device)
                hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
            extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}

        Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        W_inv = np.linalg.inv(sc_f.W)
        mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
        mw0 = mu0.astype(np.float64) @ sc_f.W
        mu0_cal = ((sc_f.a[None] + sc_f.b[None] * mw0) @ W_inv).astype(np.float32)

        t_opt_oof = float(np.mean([cnn_oof_t[vk][cs] for cs in cal_ss]))
        t_opt_g_oof = float(np.mean([cnn_oof_tg[vk][cs] for cs in cal_ss]))

        views_state[vk] = {
            "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
            "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
            "t_opt": t_opt_oof, "t_opt_g": t_opt_g_oof,
            "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_val_4d": Y_val,
            "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0, "mu0_cal": mu0_cal,
            "models_cpu": [m.cpu() for m in ms], **extra_f,
        }
        torch.cuda.empty_cache()

    sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
    W_inv_k = np.linalg.inv(sc_k.W)
    pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
    t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
    t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

    a1_val_sh = views_state["A1_v6_eocf"]["val_sh"]
    ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
    cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
    cm.load_state_dict(ck_c["state_dict"]); cm.eval()
    zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
    del cm; torch.cuda.empty_cache()
    t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

    dw_ms = []
    P_y_dw, P_a_dw = None, None
    for sd in range(5):
        d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
        if P_y_dw is None:
            P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
        dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
        dm.load_state_dict(d_ck["state_dict"]); dm.eval()
        dw_ms.append(dm)
    V_dw_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_val_sh[0], a1_val_sh[1], ref_stats=ref_stats, device=device)
    X_dw_val = project_dwhite_features(views_state["A1_v6_eocf"]["Y_val_4d"], aux_z[val_s], P_y_dw, P_a_dw)
    _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_ms, X_dw_val, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
    for dm in dw_ms:
        del dm
    torch.cuda.empty_cache()
    t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
    t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

    # Strict LOFO T_post_oof (mean-4tr) AND T_post_oof_g (per-repeat ptGain)
    t_posts, t_posts_g = [], []
    for cs in cal_ss:
        lls_c = [np.load(_view_dir(spec, mouse) / f"oof_T2_s{cs+1}.npy") for spec in CNN_V6_SPECS if W_V6_T2[spec["key"]] > 0]
        lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
        lls_cg = [np.load(_view_dir(spec, mouse) / f"oof_T2_s{cs+1}_ptgain.npy") for spec in CNN_V6_SPECS if W_V6_T2[spec["key"]] > 0]
        lls_cg += [np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
        ws_c = [W_V6_T2[spec["key"]] * 0.92 for spec in CNN_V6_SPECS if W_V6_T2[spec["key"]] > 0]
        ws_c += [W_V6_T2["KRR_v5"] * 0.92, W_V6_T2["C_v5"] * 0.92, W_V6_T2["D_white_gated_v6"] * 0.92, 0.08]
        ts_c = [views_state[spec["key"]]["t_opt"] for spec in CNN_V6_SPECS if W_V6_T2[spec["key"]] > 0] + [t_krr, t_c, t_dw, t_qp]
        ts_cg = [views_state[spec["key"]]["t_opt_g"] for spec in CNN_V6_SPECS if W_V6_T2[spec["key"]] > 0] + [t_krr_g, t_c, t_dw, t_qp]
        t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
        t_posts_g.append(fit_global_temp_nll(fuse_calibrated_lls(lls_cg, ws_c, ts_cg), all_chars, device=device))

    # Precompute Round-0 MG25 predictions for all 5 active CNN views ONCE per fold (shared across variants & SG!)
    pre_em_pg25 = {}
    for spec in CNN_V6_SPECS:
        vk = spec["key"]
        if W_V6_T2[vk] <= 0:
            continue
        vs = views_state[vk]
        pre_em_pg25[vk] = compute_pre_em_shift_preds_gpu(
            vs["models_cpu"], vs["kind"], mouse, raw_1ch,
            g_map[vs["gabor_scales"]] if vs["kind"] != "crossmouse" else None,
            fe_dog if vs["kind"] == "crossmouse" else None,
            vs["val_sh"], GRID_25_2PX, batch_size=384, device=device,
        )

    return {
        "mouse": mouse, "val_s": val_s, "views_state": views_state, "pre_em_pg25": pre_em_pg25,
        "sc_k": sc_k, "ex_k": ex_k, "W_inv_k": W_inv_k, "pred_k0": pred_k0, "t_krr": t_krr, "t_krr_g": t_krr_g,
        "zv_c": zv_c, "zn_c": zn_c, "sc_c": sc_c, "t_c": t_c,
        "zv_dw": zv_dw, "zn_dw": zn_dw, "sc_dw": sc_dw, "t_dw": t_dw, "t_qp": t_qp,
        "t_post_oof": float(np.mean(t_posts)), "t_post_oof_g": float(np.mean(t_posts_g)),
        "ev_tr_a2": [ev_raw_a2[os] for os in tr_ss], "ev_val_a2": ev_raw_a2[val_s],
    }


def run_t2_em_variant(
    bundle: dict,
    variant: str,
    raw_1ch: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    shuffle_perm: Optional[np.ndarray] = None,
    device: str = "cuda:0",
) -> dict:
    """Run one 5-round Task 2 EM variant (`v61_ref`, `em_estep`, `em_au4n`, `em_full`) on a loaded fold bundle."""
    mouse = bundle["mouse"]
    lam_u = 2500.0 if mouse == "mice1" else 3500.0
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)
    idx_49 = list(range(len(GRID_49_3PX)))
    idx_25 = [GRID_49_3PX.index(sh) for sh in GRID_25_2PX]
    mg_cfgs_final = [("mg49_au_t065_p15", idx_49, 0.65, 0.15), ("mg25_au_t055_p05", idx_25, 0.55, 0.05)]

    use_internal_mg = (variant != "v61_ref")
    use_au4n = variant in ("em_au4n", "em_full", "em_full_cal")
    use_degaze_m = variant in ("em_full", "em_full_cal")
    use_cal_m = variant in ("em_estep_cal", "em_full_cal")
    tg_e = 0.65 if use_cal_m else 0.55
    pg_e = 0.15 if use_cal_m else 0.05
    tg_m = 1.25 if use_cal_m else 0.55
    pg_m = 0.35 if use_cal_m else 0.05

    st = {}
    for vk in ALL_CNN_V6:
        v = bundle["views_state"][vk]
        Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
        Y_m = Y_tr.mean(1)
        V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
        if use_internal_mg and W_V6_T2[vk] > 0:
            ll0, _, _ = score_and_align_microgaze_gpu(
                bundle["pre_em_pg25"][vk], GRID_25_2PX, v["mu0_cal"], v["mu0_cal"], Y_tr,
                v["sc"], v["W_eb"], V_blk, P_ens=None, A_U=None,
                temp_gaze=tg_e, prior_gaze=pg_e, kappa=0.30, gain_sigma=0.20,
                compute_mstep=False, device=device,
            )
        else:
            ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
        st[vk] = {
            **v, "Y_tr": Y_tr, "Y_m": Y_m, "Y_m_fit": Y_m.copy(), "V_blk": V_blk,
            "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(),
            "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0,
            "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": v["mu0_cal"].copy(),
            "mu_cal0_cur": v["mu0_cal"].copy(), "A_U_cur": None,
            "pg25_cur": bundle["pre_em_pg25"].get(vk, None),
        }

    sa1 = st["A1_v6_eocf"]
    V_blk_k = bundle["sc_k"].estimate_trial_var_from_block(sa1["Y_tr"])
    mu_k0 = apply_eb_weights(bundle["sc_k"].W, bundle["ex_k"]["W_eb"], [bundle["pred_k0"], sa1["Y_emp0"]], W_inv=bundle["W_inv_k"])
    ll_krr = bundle["sc_k"].score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
    ll_krr_g = sum(bundle["sc_k"].score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
    zn_c_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in bundle["zn_c"]]
    zn_dw_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in bundle["zn_dw"]]
    ll_c = adapt_contrastive_embeddings_from_posterior(bundle["zv_c"], zn_c_u, bundle["sc_c"], np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
    ll_dw = adapt_contrastive_embeddings_from_posterior(bundle["zv_dw"], zn_dw_u, bundle["sc_dw"], np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
    ev_tg = bundle["ev_val_a2"][shuffle_perm] if shuffle_perm is not None else bundle["ev_val_a2"]
    ll_qp = compute_t2_fano_qp_ll(bundle["ev_tr_a2"], ev_tg, st["A2_v5"]["w0_prox"], pred_a2_raw_z=st["A2_v5"]["pred0"])

    def fuse_v(key="ll_cur", k_ll=None, use_tg=False):
        act_cnns = [vk for vk in ALL_CNN_V6 if W_V6_T2[vk] > 0]
        k_use = (ll_krr_g if use_tg else ll_krr) if k_ll is None else k_ll
        lls = [st[vk][key] for vk in act_cnns] + [k_use, ll_c, ll_dw, ll_qp]
        ws = [W_V6_T2[vk] * 0.92 for vk in act_cnns] + [W_V6_T2["KRR_v5"] * 0.92, W_V6_T2["C_v5"] * 0.92, W_V6_T2["D_white_gated_v6"] * 0.92, 0.08]
        t_key = "t_opt_mg25" if (use_tg and use_cal_m and "t_opt_mg25" in st[act_cnns[0]]) else ("t_opt_g" if use_tg else "t_opt")
        ts = [st[vk][t_key] for vk in act_cnns] + [bundle["t_krr_g"] if use_tg else bundle["t_krr"], bundle["t_c"], bundle["t_dw"], bundle["t_qp"]]
        return fuse_calibrated_lls(lls, ws, ts)

    ll_ens = fuse_v("ll_cur", use_tg=use_internal_mg)
    t_post_use = (
        bundle["t_post_oof_mg25"]
        if (use_internal_mg and use_cal_m and "t_post_oof_mg25" in bundle)
        else (bundle["t_post_oof_g"] if use_internal_mg else bundle["t_post_oof"])
    )

    for r_idx, mult in enumerate(m5, start=1):
        P_ens = sinkhorn_log(ll_ens, temp=t_post_use * float(mult), n_iters=35, device=device)

        # If gaze-aligned M-step is enabled, compute shift-expected targets using CURRENT pg25_cur & NEW P_ens!
        mstep_4rep_by_v = {}
        if use_au4n or use_degaze_m:
            for vk in ALL_CNN_V6:
                if W_V6_T2[vk] <= 0:
                    continue
                vs = st[vk]
                _, mu_cal0_g4, d_mu_al_m = score_and_align_microgaze_gpu(
                    vs["pg25_cur"], GRID_25_2PX, vs["mu_cal0_cur"], vs["mu_al_cur"], vs["Y_tr"],
                    vs["sc"], vs["W_eb"], vs["V_blk"], P_ens=P_ens, A_U=vs["A_U_cur"],
                    temp_gaze=tg_e, prior_gaze=pg_e, temp_gaze_m=tg_m, prior_gaze_m=pg_m,
                    kappa=0.30, gain_sigma=0.20,
                    compute_mstep=True, device=device,
                )
                mstep_4rep_by_v[vk] = mu_cal0_g4
                if use_degaze_m:
                    vs["Y_m_fit"] = (vs["Y_m"] - d_mu_al_m).astype(np.float32)

        for vk in ALL_CNN_V6:
            vs = st[vk]
            Y_target_m = vs["Y_m_fit"] if (use_degaze_m and W_V6_T2[vk] > 0) else vs["Y_m"]
            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
            if vs["kind"] == "v1pro":
                for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                    wait_for_free_vram(1.4)
                    mg = m_c.to(device); cg = cf_c.to(device)
                    p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, Y_target_m, P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del cg
            elif vs["kind"] == "pyramid":
                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                    wait_for_free_vram(1.5)
                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                    p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, Y_target_m, P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del hfg, f16g
            else:
                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                    wait_for_free_vram(1.5)
                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                    p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, Y_target_m, P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del hfg, f16g
            torch.cuda.empty_cache()

            Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], Y_target_m, P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
            vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u

            if W_V6_T2[vk] > 0:
                mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                mw = mu_eb.astype(np.float64) @ vs["sc"].W
                mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                vs["mu_cal0_cur"] = mu_cal0

                if use_au4n:
                    # Shift-adjusted 4N-row template: update center mean to new mu_cal0 while keeping shift deltas from q_{i,r}
                    d_center = (P_ens.astype(np.float64) @ (mu_cal0 - (vs["mu_cal0_prev"] if "mu_cal0_prev" in vs else vs["mu0_cal"])).astype(np.float64)).astype(np.float32)
                    mu_g4_new = mstep_4rep_by_v[vk] + d_center[:, None, :]
                    mu_al, A_U = fit_bilinear_A_U_4rep(mu_cal0, mu_g4_new, vs["Y_tr"], vs["U"], vs["B"], lam_u=lam_u)
                else:
                    mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                vs["mu_cal0_prev"] = mu_cal0
                vs["mu_al_cur"] = mu_al; vs["A_U_cur"] = A_U

                if r_idx < 5:
                    if use_internal_mg:
                        if vs["kind"] == "crossmouse":
                            pg25 = compute_v6_crossmouse_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["val_sh"], GRID_25_2PX, batch_size=384, device=device)
                        else:
                            pg25 = _compute_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["val_sh"], GRID_25_2PX, is_pyramid=(vs["kind"] == "pyramid"), batch_size=384, device=device)
                        vs["pg25_cur"] = pg25
                        vs["ll_cur"], _, _ = score_and_align_microgaze_gpu(
                            pg25, GRID_25_2PX, mu_cal0, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"],
                            P_ens=None, A_U=A_U, temp_gaze=tg_e, prior_gaze=pg_e, kappa=0.30, gain_sigma=0.20,
                            compute_mstep=False, device=device,
                        )
                    else:
                        vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                else:
                    # Round 5 final exact 49-shift + 25-shift scoring (100% GPU-resident)!
                    if vs["kind"] == "crossmouse":
                        pg49 = compute_v6_crossmouse_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["val_sh"], GRID_49_3PX, batch_size=384, device=device)
                    else:
                        pg49 = _compute_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["val_sh"], GRID_49_3PX, is_pyramid=(vs["kind"] == "pyramid"), batch_size=384, device=device)
                    vs["ll_mg49"], _, _ = score_and_align_microgaze_gpu(
                        pg49, GRID_49_3PX, mu_cal0, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"],
                        P_ens=None, A_U=A_U, temp_gaze=0.65, prior_gaze=0.15, kappa=0.30, gain_sigma=0.20,
                        compute_mstep=False, device=device,
                    )
                    vs["ll_mg25"], _, _ = score_and_align_microgaze_gpu(
                        pg49[idx_25], GRID_25_2PX, mu_cal0, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"],
                        P_ens=None, A_U=A_U, temp_gaze=0.55, prior_gaze=0.05, kappa=0.30, gain_sigma=0.20,
                        compute_mstep=False, device=device,
                    )
                    vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                    del pg49

        ll_c = adapt_contrastive_embeddings_from_posterior(bundle["zv_c"], zn_c_u, bundle["sc_c"], P_ens, mode="procrustes", lam=150.0)
        ll_dw = adapt_contrastive_embeddings_from_posterior(bundle["zv_dw"], zn_dw_u, bundle["sc_dw"], P_ens, mode="procrustes", lam=150.0)
        sa2 = st["A2_v5"]
        ll_qp = compute_t2_fano_qp_ll(bundle["ev_tr_a2"], ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
        if r_idx < 5:
            ll_ens = fuse_v("ll_cur", use_tg=use_internal_mg)

    return {
        "em5_mg49_au": fuse_v("ll_mg49", ll_krr_g, use_tg=True),
        "em5_mg25_au": fuse_v("ll_mg25", ll_krr_g, use_tg=True),
        "em5_mean": fuse_v("ll_cur", ll_krr, use_tg=False),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "all8"], default="pilot")
    ap.add_argument("--variants", type=str, default="em_estep,em_au4n,em_full")
    ap.add_argument("--out-subdir", type=str, default="t2_em_mg")
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    t0 = time.time()
    device = "cuda:0"
    out_dir = Path("/data/siclink/work/prod_v7/fk1") / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    # Load v6.1 cached baseline LLs for exact zero-variance paired comparison!
    v61_cache = PROD_V6_DIR / "t2_v6_cv_cache_v2"
    v61_lls = {}
    v61_ts = {}
    for m in ("mice1", "mice2"):
        v61_lls[m] = [np.load(v61_cache / f"{m}_s{s+1}.npz", allow_pickle=False)["em5_mg49_au"] for s in range(4)]
        v61_ts[m] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in v61_lls[m]]

    folds = [("mice1", 3), ("mice2", 2)] if args.mode == "pilot" else [(m, s) for m in ("mice1", "mice2") for s in range(4)]

    print("=" * 124)
    print(f"FAST-KNIFE 1.2: TASK 2 EM-INTERNAL PER-REPEAT MICROGAZE ({args.mode.upper()} | variants={variants} | EXACT E[null] + EM-SG)")
    print("=" * 124, flush=True)

    # Preload mouse-level data once per mouse
    mouse_data = {}
    for m in sorted(set(x[0] for x in folds)):
        raw_tensors = {(s["rep"], s["tf"]): load_mouse_train_tensors(m, rep_name=s["rep"], transform=s["tf"]) for s in CNN_V6_SPECS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(m)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
        a2_dir = PROD_V5_DIR / m / "A2_v1pro_rc12_raw"
        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
        cnn_oof_t, cnn_oof_tg = {}, {}
        for spec in CNN_V6_SPECS:
            vk = spec["key"]; vd = _view_dir(spec, m)
            cnn_oof_t[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}.npy"), all_chars, device=device) for s in range(4)]
            cnn_oof_tg[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}_ptgain.npy"), all_chars, device=device) for s in range(4)]
        mouse_data[m] = (raw_tensors, b24_z, aux_z, qp_oof, cnn_oof_t, cnn_oof_tg)

    buckets = {v: {} for v in variants}
    sg_records = {v: [] for v in variants}

    for mouse, val_s in folds:
        t_f = time.time()
        raw_tensors, b24_z, aux_z, qp_oof, cnn_oof_t, cnn_oof_tg = mouse_data[mouse]
        # Check cache per variant first
        need_any = any(not (out_dir / f"{v}_{mouse}_s{val_s+1}.npz").exists() for v in variants)
        bundle = load_v6_fold_bundle(mouse, val_s, raw_1ch, raw_tensors, b24_z, aux_z, qp_oof, cnn_oof_t, cnn_oof_tg, g_map, fe_dog, ref_stats, device=device) if need_any else None
        if bundle is not None and any(v in ("em_estep_cal", "em_full_cal") for v in variants):
            # Compute strict LOFO MG25 Round-0 per-view & ensemble temps (cached per mouse across all 4 sessions!)
            mg_oof_p = out_dir / f"oof_mg25_r0_{mouse}.npz"
            if not mg_oof_p.exists():
                save_m = {}
                for s0 in range(4):
                    b0 = bundle if s0 == val_s else load_v6_fold_bundle(mouse, s0, raw_1ch, raw_tensors, b24_z, aux_z, qp_oof, cnn_oof_t, cnn_oof_tg, g_map, fe_dog, ref_stats, device=device)
                    for vk in ALL_CNN_V6:
                        if W_V6_T2[vk] <= 0:
                            continue
                        vs0 = b0["views_state"][vk]
                        V_b0 = vs0["sc"].estimate_trial_var_from_block(vs0["Y_val_trials"])
                        ll_m0, _, _ = score_and_align_microgaze_gpu(
                            b0["pre_em_pg25"][vk], GRID_25_2PX, vs0["mu0_cal"], vs0["mu0_cal"], vs0["Y_val_trials"],
                            vs0["sc"], vs0["W_eb"], V_b0, P_ens=None, A_U=None,
                            temp_gaze=0.65, prior_gaze=0.15, kappa=0.30, gain_sigma=0.20, compute_mstep=False, device=device,
                        )
                        save_m[f"{vk}_s{s0+1}"] = ll_m0
                    if s0 != val_s:
                        del b0; torch.cuda.empty_cache()
                np.savez(mg_oof_p, **save_m)
            with np.load(mg_oof_p, allow_pickle=False) as zm:
                act_cnns = [vk for vk in ALL_CNN_V6 if W_V6_T2[vk] > 0]
                t_mg_all = {vk: [fit_global_temp_nll(zm[f"{vk}_s{s0+1}"], all_chars, device=device) for s0 in range(4)] for vk in act_cnns}
                cal_ss0 = [s0 for s0 in range(4) if s0 != val_s]
                for vk in act_cnns:
                    bundle["views_state"][vk]["t_opt_mg25"] = float(np.mean([t_mg_all[vk][cs] for cs in cal_ss0]))
                krr_d = PROD_V5_DIR / mouse / "KRR_v5"
                c_d = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
                dw_d = PROD_V6_DIR / mouse / "D_white_gated_v6"
                t_posts_mg = []
                ws_c = [W_V6_T2[vk] * 0.92 for vk in act_cnns] + [W_V6_T2["KRR_v5"] * 0.92, W_V6_T2["C_v5"] * 0.92, W_V6_T2["D_white_gated_v6"] * 0.92, 0.08]
                ts_mg = [bundle["views_state"][vk]["t_opt_mg25"] for vk in act_cnns] + [bundle["t_krr_g"], bundle["t_c"], bundle["t_dw"], bundle["t_qp"]]
                for cs in cal_ss0:
                    lls_cm = [zm[f"{vk}_s{cs+1}"] for vk in act_cnns] + [
                        np.load(krr_d / f"oof_T2_s{cs+1}_ptgain.npy"), np.load(c_d / f"oof_T2_s{cs+1}.npy"),
                        np.load(dw_d / f"oof_T2_s{cs+1}.npy"), qp_oof[cs],
                    ]
                    t_posts_mg.append(fit_global_temp_nll(fuse_calibrated_lls(lls_cm, ws_c, ts_mg), all_chars, device=device))
                bundle["t_post_oof_mg25"] = float(np.mean(t_posts_mg))
                print(f"    [MG25 LOFO Calib {mouse} s{val_s+1}] t_post_mg25={bundle['t_post_oof_mg25']:.4f} vs t_post_g={bundle['t_post_oof_g']:.4f} | A1 t_mg={bundle['views_state']['A1_v6_eocf']['t_opt_mg25']:.3f} vs t_g={bundle['views_state']['A1_v6_eocf']['t_opt_g']:.3f}", flush=True)

        # Reference v6.1 score on this fold (using strict LOFO temp from v61_ts)
        cal_ss = [s for s in range(4) if s != val_s]
        tc_v61 = float(np.mean([v61_ts[mouse][cs] for cs in cal_ss]))
        r_ref = eval_ll_exact_analytical(v61_lls[mouse][val_s], all_chars, O_dir, sink_temp=tc_v61 * 0.65, device=device)
        print(f"\n  [{mouse} s{val_s+1}] v6.1 REF: OCF={r_ref['OCF']:6.3f} ex_dSG={r_ref['ex_dSG']:+6.3f} MI={r_ref['MI']:.3f}b T1={r_ref['Top1']:5.2f}%", flush=True)

        for v in variants:
            cf = out_dir / f"{v}_{mouse}_s{val_s+1}.npz"
            mf = out_dir / f"{v}_{mouse}_s{val_s+1}_meta.json"
            if cf.exists() and mf.exists():
                with np.load(cf, allow_pickle=False) as zc:
                    out_r = {k: zc[k] for k in zc.files}
                meta = json.loads(mf.read_text())
                sg_rec = meta["sg"]
            else:
                t_v = time.time()
                out_r = run_t2_em_variant(bundle, v, raw_1ch, g_map, fe_dog, shuffle_perm=None, device=device)
                # Mandatory EM-SwapGuard NULL on EVERY evaluated fold!
                perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                out_n = run_t2_em_variant(bundle, v, raw_1ch, g_map, fe_dog, shuffle_perm=perm_sg, device=device)
                rn49 = eval_ll_exact_analytical(out_n["em5_mg49_au"], all_chars, O_dir, sink_temp=tc_v61 * 0.65, device=device)
                sg_rec = {"fold": f"{mouse}_s{val_s+1}", "mg49_null": round(rn49["OCF"], 2), "mg49_t1": round(rn49["Top1"], 2), "elapsed_s": round(time.time() - t_v, 1)}
                np.savez(cf, **out_r)
                mf.write_text(json.dumps({"sg": sg_rec}, indent=2), encoding="utf-8")

            buckets[v][(mouse, val_s)] = out_r["em5_mg49_au"]
            sg_records[v].append(sg_rec)
            r_v = eval_ll_exact_analytical(out_r["em5_mg49_au"], all_chars, O_dir, sink_temp=tc_v61 * 0.65, device=device)
            t_own_v = fit_global_temp_nll(out_r["em5_mg49_au"], all_chars, device=device)
            t_own_ref = fit_global_temp_nll(v61_lls[mouse][val_s], all_chars, device=device)
            r_own_v = eval_ll_exact_analytical(out_r["em5_mg49_au"], all_chars, O_dir, sink_temp=t_own_v * 0.65, device=device)
            r_own_ref = eval_ll_exact_analytical(v61_lls[mouse][val_s], all_chars, O_dir, sink_temp=t_own_ref * 0.65, device=device)
            print(
                f"    [{v:10s}] OCF={r_v['OCF']:6.3f} ({r_v['OCF']-r_ref['OCF']:+6.3f}) "
                f"| ownT({t_own_v:.3f} vs {t_own_ref:.3f})={r_own_v['OCF']:6.3f} ({r_own_v['OCF']-r_own_ref['OCF']:+6.3f}) "
                f"ex_dSG={r_own_v['ex_dSG']:+6.3f} MI={r_v['MI']:.3f}b ({r_v['MI']-r_ref['MI']:+.3f}) T1={r_own_v['Top1']:5.2f}% "
                f"| EM-SG={sg_rec['mg49_null']:.2f} ({sg_rec['mg49_t1']:.2f}%)",
                flush=True,
            )
        if bundle is not None:
            del bundle
            torch.cuda.empty_cache()

    print("\n" + "=" * 124)
    print(f"FAST-KNIFE 1.2 SUMMARY ({args.mode.upper()})")
    print("=" * 124, flush=True)
    summary = {}
    # Reference mean on same folds
    ref_ocfs, ref_dsgs, ref_mis, ref_t1s = [], [], [], []
    for m, s in folds:
        cal_ss = [cs for cs in range(4) if cs != s]
        tc = float(np.mean([v61_ts[m][cs] for cs in cal_ss]))
        r = eval_ll_exact_analytical(v61_lls[m][s], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
        ref_ocfs.append(r["OCF"]); ref_dsgs.append(r["ex_dSG"]); ref_mis.append(r["MI"]); ref_t1s.append(r["Top1"])
    base_o = float(np.mean(ref_ocfs)); base_d = float(np.mean(ref_dsgs))
    summary["v61_ref"] = {"OCF": base_o, "ex_dSG": base_d, "MI": float(np.mean(ref_mis)), "Top1": float(np.mean(ref_t1s)), "folds": [round(x, 3) for x in ref_ocfs]}
    print(f"  [v61_ref   ] OCF={base_o:6.3f}          ex_dSG={base_d:+6.3f} MI={np.mean(ref_mis):.3f}b T1={np.mean(ref_t1s):5.2f}%", flush=True)

    for v in variants:
        if args.mode == "all8":
            # Exact strict LOFO temps from variant's own 4 folds per mouse!
            v_ts = {m: [fit_global_temp_nll(buckets[v][(m, s)], all_chars, device=device) for s in range(4)] for m in ("mice1", "mice2")}
        ocfs, dsgs, mis, t1s = [], [], [], []
        for m, s in folds:
            cal_ss = [cs for cs in range(4) if cs != s]
            tc = float(np.mean([v_ts[m][cs] for cs in cal_ss])) if args.mode == "all8" else float(np.mean([v61_ts[m][cs] for cs in cal_ss]))
            r = eval_ll_exact_analytical(buckets[v][(m, s)], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
        mo = float(np.mean(ocfs)); md = float(np.mean(dsgs))
        summary[v] = {
            "OCF": mo, "delta": mo - base_o, "ex_dSG": md, "dSG_delta": md - base_d,
            "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
            "folds": [round(x, 3) for x in ocfs], "sg_nulls": sg_records[v],
        }
        if args.mode == "all8":
            summary[v]["m1"] = float(np.mean(ocfs[:4]))
            summary[v]["m2"] = float(np.mean(ocfs[4:]))
        sg_max_o = max(x["mg49_null"] for x in sg_records[v])
        sg_max_t1 = max(x["mg49_t1"] for x in sg_records[v])
        print(
            f"  [{v:10s}] OCF={mo:6.3f} ({mo-base_o:+6.3f}) ex_dSG={md:+6.3f} ({md-base_d:+6.3f}) "
            f"MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% | SG_max={sg_max_o:.2f} (T1_max={sg_max_t1:.2f}%)",
            flush=True,
        )

    out_p = out_dir / f"fk1_2_t2_em_mg_{args.mode}.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> FAST-KNIFE 1.2 ({args.mode}) COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
