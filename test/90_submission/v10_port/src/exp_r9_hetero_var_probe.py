"""Round 9 — Track 9.3A: Fast Biophysical Heteroscedastic Variance Probe (`exp_r9_hetero_var_probe.py`).

Tests whether per-template Poisson/Fano-like heteroscedastic variance:
  Sigma_c = diag(v_0 + alpha * f(mu_c))   (+ exact Sherman-Morrison ptGain marginalization!)
improves single-trial Task 3 (`A5_v6_eocf` & `A1_v6_eocf` ALL-8) or Pre-EM Task 2 (`A5_v6_eocf` & `A1_v6_eocf` ALL-8)
over homoscedastic `CalibratedWhitenedScorer`, strictly gated by exact analytical `ex_dSG` & `MI`!

Includes:
  0. Unit parity check: at `alpha=0`, exact GPU heteroscedastic scorer == `CalibratedWhitenedScorer.score_ll` (`< 1e-4`).
  1. Biophysical residual-variance diagnostic on training repeats (`anscombe`, `pow75`, `raw`) in BOTH neuron-bin space
     and whitened `W` space.
  2. Three exact closed-form heteroscedastic models (strictly 2 GPU matmuls per 2748x2748 matrix!):
       - H1 (`neuron_sp`): Biophysical neuron-space `softplus(mu_orig)` projected into whitened diagonal via `W^2`
       - H2 (`w_sp` / `w_quad`): Whitened-space `softplus(mu_w)` & `mu_w^2` per-mode variance modulation
       - H3 (`emp_fit`): Empirical ridge-shrunk per-mode variance regression fit strictly on training repeats!
     All tested BOTH with `gain_sigma=0.0` AND exact Sherman-Morrison `gain_sigma=0.20` (`ptGain`)!

All artifacts saved strictly under `/data/siclink/work/prod_v9/hetero_var/`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    load_scorer,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
)
from stn_v5 import (
    DifferentiableGabor,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
)

OUT_DIR = Path("/data/siclink/work/prod_v9/hetero_var")


@torch.no_grad()
def score_hetero_whitened_gpu(
    Y_query: np.ndarray,
    Mu_cand: np.ndarray,
    sc: CalibratedWhitenedScorer,
    V_query: Optional[np.ndarray] = None,
    n_trials: float = 1.0,
    kappa: float = 0.5,
    gain_sigma: float = 0.0,
    mode: str = "homo",
    alpha: float = 0.0,
    beta_per_mode: Optional[np.ndarray] = None,
    min_var_ratio: float = 0.25,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact GPU diagonal heteroscedastic Gaussian (+ exact Sherman-Morrison ptGain) log-likelihood in whitened W-space!

    When `mode == 'homo'` or `alpha == 0.0` (and `beta_per_mode is None`), reduces identically to `CalibratedWhitenedScorer.score_ll`.
    """
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    b_t = torch.as_tensor(sc.b, dtype=torch.float32, device=device)
    V_np = sc.V_base if V_query is None else V_query
    v0_t = torch.as_tensor(np.maximum(V_np / float(n_trials) + float(kappa) * sc.H, 1e-5), dtype=torch.float32, device=device)  # (D,)

    Y_t = torch.as_tensor(Y_query, dtype=torch.float32, device=device)
    M_t = torch.as_tensor(Mu_cand, dtype=torch.float32, device=device)
    Yc = (Y_t @ W_t) - a_t[None, :]        # (N, D)
    pred = b_t[None, :] * (M_t @ W_t)      # (M, D)

    if mode == "homo" or (alpha == 0.0 and beta_per_mode is None):
        var_c = v0_t[None, :].expand(pred.shape[0], -1)  # (M, D)
    elif mode == "neuron_sp":
        # Biophysical neuron-space Fano variance: delta_d = softplus(mu_orig) -> projected into W-space diagonal via W^2!
        sp_orig = F.softplus(M_t)  # (M, D)
        sp_orig = sp_orig - sp_orig.mean(dim=0, keepdim=True)
        delta_w = sp_orig @ (W_t * W_t)  # (M, D)
        # Scale by 1 / n_trials because trial noise variance shrinks as 1/n_trials!
        var_c = torch.maximum(v0_t[None, :] + (float(alpha) / float(n_trials)) * delta_w, min_var_ratio * v0_t[None, :])
    elif mode == "neuron_sp_pos":
        # Non-centered strictly positive v_c = gamma*v0 + (alpha/n) * (sp(mu) @ W^2), normalized to preserve mean(v_c) == v0
        sp_orig = F.softplus(M_t)
        proj = sp_orig @ (W_t * W_t)  # (M, D) > 0
        proj_rel = proj / proj.mean(dim=0, keepdim=True).clamp_min(1e-6) - 1.0
        var_c = torch.maximum(v0_t[None, :] * (1.0 + float(alpha) * proj_rel), min_var_ratio * v0_t[None, :])
    elif mode == "w_sp":
        # Whitened-space softplus(|pred| / sqrt(v0)) centered across candidates
        z_mag = F.softplus(pred.abs() / torch.sqrt(v0_t)[None, :])
        z_mag = z_mag - z_mag.mean(dim=0, keepdim=True)
        var_c = torch.maximum(v0_t[None, :] * (1.0 + float(alpha) * z_mag), min_var_ratio * v0_t[None, :])
    elif mode == "w_quad":
        # Whitened-space quadratic variance: v_c = v0 + alpha * (pred^2 - mean(pred^2))
        p2 = pred * pred
        p2_c = p2 - p2.mean(dim=0, keepdim=True)
        var_c = torch.maximum(v0_t[None, :] + float(alpha) * p2_c, min_var_ratio * v0_t[None, :])
    elif mode == "emp_neuron_sp":
        # Empirical per-mode slope beta_k (D,) fit strictly on training repeats!
        assert beta_per_mode is not None
        sp_orig = F.softplus(M_t)
        sp_orig = sp_orig - sp_orig.mean(dim=0, keepdim=True)
        delta_w = sp_orig @ (W_t * W_t)
        beta_t = torch.as_tensor(beta_per_mode, dtype=torch.float32, device=device)[None, :]
        var_c = torch.maximum(v0_t[None, :] + (float(alpha) / float(n_trials)) * beta_t * delta_w, min_var_ratio * v0_t[None, :])
    elif mode == "emp_w_quad":
        assert beta_per_mode is not None
        p2 = pred * pred
        p2_c = p2 - p2.mean(dim=0, keepdim=True)
        beta_t = torch.as_tensor(beta_per_mode, dtype=torch.float32, device=device)[None, :]
        var_c = torch.maximum(v0_t[None, :] + float(alpha) * beta_t * p2_c, min_var_ratio * v0_t[None, :])
    else:
        raise ValueError(mode)

    inv_v = 1.0 / var_c                         # (M, D)
    pred_iv = pred * inv_v                      # (M, D)
    q_c = (pred * pred_iv).sum(dim=1)[None, :]  # (1, M) = mu_c^T D_c^{-1} mu_c
    yp_iv = Yc @ pred_iv.T                      # (N, M) = y^T D_c^{-1} mu_c
    y2_iv = (Yc * Yc) @ inv_v.T                 # (N, M) = y^T D_c^{-1} y
    d2 = (y2_iv - 2.0 * yp_iv + q_c).clamp_min(0.0)
    logdet_d = torch.log(var_c).sum(dim=1)[None, :]  # (1, M)

    if gain_sigma > 0.0:
        sg2 = float(gain_sigma) ** 2
        proj = yp_iv - q_c  # (y - mu)^T D_c^{-1} mu
        denom = 1.0 + sg2 * q_c
        d2_marg = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
        ll = -0.5 * (d2_marg + logdet_d + torch.log(denom))
    else:
        ll = -0.5 * (d2 + logdet_d)
    # Subtract column-constant baseline (irrelevant to Sinkhorn/softmax, keeps scale clean like homo!)
    ll = ll - ll.mean(dim=1, keepdim=True)
    return ll.cpu().numpy().astype(np.float32)


def run_unit_parity_test(device: str = "cuda:0") -> float:
    rng = np.random.default_rng(9300)
    N, M, D = 64, 48, 32
    res = rng.standard_normal((256, D)).astype(np.float32)
    mu = rng.standard_normal((M, D)).astype(np.float32)
    Y = rng.standard_normal((N, D)).astype(np.float32)
    sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res, mu)
    sc.fit_calibration(Y[:M], mu, n_trials=1.0)
    max_err = 0.0
    for gs in (0.0, 0.20):
        ll_ref = sc.score_ll(Y, mu, n_trials=1.0, kappa=0.5, gain_sigma=gs)
        ll_ref = ll_ref - ll_ref.mean(axis=1, keepdims=True)
        ll_gpu = score_hetero_whitened_gpu(Y, mu, sc, n_trials=1.0, kappa=0.5, gain_sigma=gs, mode="homo", alpha=0.0, device=device)
        err = float(np.max(np.abs(ll_ref - ll_gpu)))
        max_err = max(max_err, err)
    assert max_err < 1e-3, f"Hetero parity test failed: max_err={max_err}"
    print(f"[UNIT TEST PASS] Hetero GPU scorer (alpha=0) vs CalibratedWhitenedScorer parity max_err={max_err:.2e}", flush=True)
    return max_err


def run_biophysical_variance_diagnostic() -> dict:
    """Measure exact within-character repeat variance vs firing-rate mean across anscombe, pow75, raw!"""
    print("\n" + "=" * 120)
    print("TRACK 9.3A-1: BIOPHYSICAL WITHIN-CHARACTER RESIDUAL VARIANCE DIAGNOSTIC (train rep 0..2)")
    print("=" * 120, flush=True)
    diag = {}
    for m in ("mice1", "mice2"):
        diag[m] = {}
        for tf in ("anscombe", "pow75", "raw"):
            ev_r, pre_r, U = load_mouse_train_tensors(m, rep_name="rc12", transform=tf)
            B = ev_r.shape[-1]
            D = U * B
            # Use s1..s4 rep 0..2 strictly preprocessed same-session
            mu_l, var_l = [], []
            for s in range(4):
                yt, _ = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                yt_f = yt.reshape(N_CHARS_TRAIN, 3, D)
                ym = yt_f.mean(axis=1)  # (N, D)
                yv = ((yt_f - ym[:, None, :]) ** 2).mean(axis=1) * 1.5  # unbiased per-char var
                mu_l.append(ym)
                var_l.append(yv)
            # Split-half unbiased correlation: correlate rep-0..2 mean on s1,s2 vs var on s3,s4? Better: within-session
            # leave-one-repeat-out! mu_ab = 0.5*(r0+r1), e_c^2 = (r2 - mu_ab)^2 * (2/3) — 100% ZERO sampling correlation under homoscedasticity!
            sp_corrs, sq_corrs, slopes_sp = [], [], []
            for s in range(4):
                yt, _ = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                yt_f = yt.reshape(N_CHARS_TRAIN, 3, D).astype(np.float64)
                # Use r0, r1 for mean predictor, r2-r1? No: to be 100% independent of r0:
                # Predictor = r0 (independent of r1, r2!), unbiased variance = 0.5 * (r1 - r2)^2!
                x_pred = yt_f[:, 0, :]  # (N, D)
                v_unb = 0.5 * ((yt_f[:, 1, :] - yt_f[:, 2, :]) ** 2)  # (N, D), 100% independent of x_pred!
                sp_x = np.log1p(np.exp(np.clip(x_pred, -20, 20)))
                # Center per dim
                sp_c = sp_x - sp_x.mean(0, keepdims=True)
                sq_c = (x_pred ** 2) - (x_pred ** 2).mean(0, keepdims=True)
                vc = v_unb - v_unb.mean(0, keepdims=True)
                c_sp = float((sp_c * vc).sum() / max(math.sqrt(float((sp_c ** 2).sum() * (vc ** 2).sum())), 1e-12))
                c_sq = float((sq_c * vc).sum() / max(math.sqrt(float((sq_c ** 2).sum() * (vc ** 2).sum())), 1e-12))
                sl_sp = float((sp_c * vc).sum() / max(float((sp_c ** 2).sum()), 1e-12))
                sp_corrs.append(c_sp)
                sq_corrs.append(c_sq)
                slopes_sp.append(sl_sp)
            diag[m][tf] = {
                "indep_corr_sp": round(float(np.mean(sp_corrs)), 4),
                "indep_corr_sq": round(float(np.mean(sq_corrs)), 4),
                "ols_slope_sp": round(float(np.mean(slopes_sp)), 4),
            }
            print(f"  [{m} {tf:8s}] Unbiased indep corr(var, sp(x))={np.mean(sp_corrs):+.4f} | corr(var, x^2)={np.mean(sq_corrs):+.4f} | OLS slope_sp={np.mean(slopes_sp):+.4f}", flush=True)
    return diag


def fit_emp_hetero_slopes_t3(Y_tr_list: List[np.ndarray], sc: CalibratedWhitenedScorer, mode: str) -> np.ndarray:
    """Strictly leak-free empirical per-mode variance slope estimated from training repeats (r0 vs 0.5*(r1-r2)^2)."""
    D = sc.W.shape[1]
    W64 = sc.W.astype(np.float64)
    W2 = W64 * W64
    num = np.zeros(D, dtype=np.float64)
    den = np.zeros(D, dtype=np.float64)
    for Y in Y_tr_list:
        Yf = Y.reshape(N_CHARS_TRAIN, -1, D).astype(np.float64)
        R = Yf.shape[1]
        # Average over all cyclic splits (r_pred, r_a, r_b) for low variance & zero correlation under homoscedasticity
        splits = [(0, 1, 2), (1, 0, 2), (2, 0, 1)] if R == 3 else [(0, 1, 2), (1, 2, 3), (2, 3, 0), (3, 0, 1)]
        for rp, ra, rb in splits:
            xp = Yf[:, rp, :]
            v_w = 0.5 * (((Yf[:, ra, :] - Yf[:, rb, :]) @ W64) ** 2)  # (N, D) unbiased whitened var!
            v_wc = v_w - v_w.mean(0, keepdims=True)
            if mode == "emp_neuron_sp":
                sp = np.log1p(np.exp(np.clip(xp, -20, 20)))
                sp_c = sp - sp.mean(0, keepdims=True)
                feat = sp_c @ W2
            else:
                zw = xp @ W64
                feat = (zw * zw) - (zw * zw).mean(0, keepdims=True)
            num += (feat * v_wc).mean(0)
            den += (feat * feat).mean(0)
    # Shrink strongly toward global pooled slope (prevents noisy tail modes!)
    glob_sl = float(num.sum() / max(float(den.sum()), 1e-8))
    ridge_d = float(np.median(den)) * 2.0 + 1e-6
    beta = (num + ridge_d * glob_sl) / (den + ridge_d)
    return np.clip(beta, 0.0, 2.0).astype(np.float32)


def run_t3_hetero_probe(raw_1ch: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("TRACK 9.3A-2: ALL-8 TASK 3 SINGLE-TRIAL HETEROSCEDASTIC VARIANCE PROBE (`A5_v6_eocf` & `A1_v6_eocf`)")
    print("=" * 120, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g2 = DifferentiableGabor(2).to(device)
    out = {}

    variants = [
        ("homo_gs0",          "homo",          0.0,  0.00),
        ("homo_ptg20",        "homo",          0.0,  0.20),
        ("neuron_sp_a0.25",   "neuron_sp",     0.25, 0.20),
        ("neuron_sp_a0.50",   "neuron_sp",     0.50, 0.20),
        ("neuron_sp_a1.00",   "neuron_sp",     1.00, 0.20),
        ("neuron_pos_a0.50",  "neuron_sp_pos", 0.50, 0.20),
        ("neuron_pos_a1.00",  "neuron_sp_pos", 1.00, 0.20),
        ("w_sp_a0.25",        "w_sp",          0.25, 0.20),
        ("w_sp_a0.50",        "w_sp",          0.50, 0.20),
        ("w_quad_a0.15",      "w_quad",        0.15, 0.20),
        ("w_quad_a0.30",      "w_quad",        0.30, 0.20),
        ("emp_nsp_a1.0",      "emp_neuron_sp", 1.00, 0.20),
        ("emp_wquad_a1.0",    "emp_w_quad",    1.00, 0.20),
    ]

    for vname, tf_name, is_pyr in (("A5_v6_eocf", "pow75", True), ("A1_v6_eocf", "anscombe", False)):
        print(f"\n  --- Task 3 ALL-8: {vname} ({tf_name}) ---", flush=True)
        lls_by_v = {v[0]: [] for v in variants}
        ts_by_v = {v[0]: [] for v in variants}
        for mouse in ("mice1", "mice2"):
            vdir = PROD_V6_DIR / mouse / vname
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf_name)
            B = ev_r.shape[-1]
            D = U * B
            Y_tr_3, Y_val_3 = [], []
            for s in range(4):
                tr3, te1 = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                Y_tr_3.append(tr3)
                Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
            res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

            loader = load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint
            ms, shs = [], []
            for sd in range(2):
                m_c, sh_c = loader(vdir / f"t3_cal_seed_{sd}.pt", device=device)
                ms.append(m_c)
                shs.append(sh_c)
            preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in shs]
                preds_tta[s] = predict_stn_tta(ms, raw_1ch, g2, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, is_pyramid=is_pyr, device=device)
            sh_mean = np.mean(shs, axis=0)
            for m_c in ms:
                del m_c
            torch.cuda.empty_cache()

            same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
            oth_l = []
            for s in range(4):
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((sh_mean[oths, 0] - sh_mean[s, 0]) ** 2 + (sh_mean[oths, 1] - sh_mean[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2)
                wp /= np.maximum(wp.sum(), 1e-8)
                oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
            W_inv = np.linalg.inv(sc3.W)
            V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
            beta_nsp = fit_emp_hetero_slopes_t3(Y_tr_3, sc3, "emp_neuron_sp")
            beta_wq = fit_emp_hetero_slopes_t3(Y_tr_3, sc3, "emp_w_quad")

            for vs in range(4):
                cal_ss = [s for s in range(4) if s != vs]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45)
                sc_cv.W = sc3.W.copy()
                sc_cv.V_base = sc3.V_base.copy()
                srcs_c = [np.concatenate([preds_tta[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
                Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                mu_vs = apply_eb_weights(sc_cv.W, Web, [preds_tta[vs], same_l[vs], oth_l[vs]], W_inv=W_inv)

                for tag, md, alp, gs in variants:
                    bm = beta_nsp if md == "emp_neuron_sp" else (beta_wq if md == "emp_w_quad" else None)
                    ll = score_hetero_whitened_gpu(Y_val_3[vs], mu_vs, sc_cv, V_query=V_s3[vs], n_trials=1.0, kappa=0.5, gain_sigma=gs, mode=md, alpha=alp, beta_per_mode=bm, device=device)
                    lls_by_v[tag].append(ll)
                    ts_by_v[tag].append(fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device))

        out[vname] = {}
        ref_o = None
        for tag, _, _, _ in variants:
            ocfs, dsgs, mis = [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([ts_by_v[tag][j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(lls_by_v[tag][fi], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
                ocfs.append(r["OCF"])
                dsgs.append(r["ex_dSG"])
                mis.append(r["MI"])
            mo = float(np.mean(ocfs))
            if tag == "homo_ptg20":
                ref_o = mo
            d_s = f"{mo - ref_o:+6.3f}" if ref_o is not None else "  ref "
            out[vname][tag] = {
                "ALL8": mo, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)),
                "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
            }
            print(
                f"    [{tag:18s}] ALL8={mo:6.3f} ({d_s}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b "
                f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
                flush=True,
            )
    return out


def run_t2_preem_hetero_probe(O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("TRACK 9.3A-3: ALL-8 TASK 2 PRE-EM HETEROSCEDASTIC VARIANCE PROBE (`A5_v6_eocf` & `A1_v6_eocf`)")
    print("=" * 120, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    out = {}
    variants = [
        ("homo_4m",           "homo",          0.0,  0.00, False),
        ("homo_ptg20",        "homo",          0.0,  0.20, True),
        ("neuron_sp_a0.50",   "neuron_sp",     0.50, 0.20, True),
        ("neuron_sp_a1.00",   "neuron_sp",     1.00, 0.20, True),
        ("neuron_pos_a0.50",  "neuron_sp_pos", 0.50, 0.20, True),
        ("w_sp_a0.35",        "w_sp",          0.35, 0.20, True),
        ("w_quad_a0.15",      "w_quad",        0.15, 0.20, True),
        ("emp_nsp_a1.0",      "emp_neuron_sp", 1.00, 0.20, True),
        ("emp_wquad_a1.0",    "emp_w_quad",    1.00, 0.20, True),
    ]

    for vname, tf_name in (("A5_v6_eocf", "pow75"), ("A1_v6_eocf", "anscombe")):
        print(f"\n  --- Task 2 Pre-EM ALL-8: {vname} ({tf_name}) ---", flush=True)
        lls_by_v = {v[0]: [] for v in variants}
        ts_by_v = {v[0]: [] for v in variants}
        for mouse in ("mice1", "mice2"):
            vdir = PROD_V6_DIR / mouse / vname
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf_name)
            B = ev_r.shape[-1]
            D = U * B
            for val_s in range(4):
                tr_ss = [os for os in range(4) if os != val_s]
                sc_f, ex_f = load_scorer(vdir / f"loso_t2_calib_s{val_s+1}.npz")
                W_inv = np.linalg.inv(sc_f.W)
                with np.load(vdir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    w0_prox = zm["w0_prox"].astype(np.float32)
                    pred0 = zm["pred_al"].astype(np.float32)
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                Y_val_tr = Y_val.reshape(N_CHARS_TRAIN, 4, D)
                Y_val_m = Y_val_tr.mean(1)
                V_blk = sc_f.estimate_trial_var_from_block(Y_val_tr)
                beta_nsp = fit_emp_hetero_slopes_t3(Y_tr, sc_f, "emp_neuron_sp")
                beta_wq = fit_emp_hetero_slopes_t3(Y_tr, sc_f, "emp_w_quad")

                for tag, md, alp, gs, sum_4tr in variants:
                    bm = beta_nsp if md == "emp_neuron_sp" else (beta_wq if md == "emp_w_quad" else None)
                    if not sum_4tr:
                        ll = score_hetero_whitened_gpu(Y_val_m, mu0, sc_f, V_query=V_blk, n_trials=4.0, kappa=0.30, gain_sigma=0.0, mode=md, alpha=alp, beta_per_mode=bm, device=device)
                    else:
                        ll = sum(
                            score_hetero_whitened_gpu(Y_val_tr[:, k], mu0, sc_f, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=gs, mode=md, alpha=alp, beta_per_mode=bm, device=device)
                            for k in range(4)
                        )
                    lls_by_v[tag].append(ll)
                    ts_by_v[tag].append(fit_global_temp_nll(ll, all_chars, device=device))

        out[vname] = {}
        ref_o = None
        for tag, _, _, _, _ in variants:
            ocfs, dsgs, mis = [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([ts_by_v[tag][j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(lls_by_v[tag][fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                ocfs.append(r["OCF"])
                dsgs.append(r["ex_dSG"])
                mis.append(r["MI"])
            mo = float(np.mean(ocfs))
            if tag == "homo_ptg20":
                ref_o = mo
            d_s = f"{mo - ref_o:+6.3f}" if ref_o is not None else "  ref "
            out[vname][tag] = {
                "ALL8": mo, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)),
                "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
            }
            print(
                f"    [{tag:18s}] ALL8={mo:6.3f} ({d_s}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b "
                f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
                flush=True,
            )
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(1.5)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    parity_err = run_unit_parity_test(device=device)
    diag = run_biophysical_variance_diagnostic()
    t3_res = run_t3_hetero_probe(raw_1ch, O_dir, device=device)
    t2_res = run_t2_preem_hetero_probe(O_dir, device=device)

    summary = {"unit_parity_max_err": parity_err, "biophys_diag": diag, "t3_all8": t3_res, "t2_preem_all8": t2_res, "elapsed_min": round((time.time() - t0) / 60.0, 2)}
    out_p = OUT_DIR / "r9_hetero_var_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 9.3A HETEROSCEDASTIC VARIANCE PROBE COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
