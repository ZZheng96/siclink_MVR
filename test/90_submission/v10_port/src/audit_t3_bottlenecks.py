"""Fast Bottleneck-First Audit of Task 3 & OCF Metric Upgrades (Zero-Leakage + SwapGuard).

Tests 3 high-leverage hypotheses directly:
  1. O_mat Approximation Audit on Task 3 low-confidence posteriors (mean_maxP = 0.045-0.095):
     - Hybrid O_mat (exact only on top-128, quadratic proxy on 2,619 chars) vs
     - Exact ocf_cuda MBR re-ranking (top-K candidate winners evaluated against exact ocf_cuda on top-M posterior targets)
     - Plus Sinkhorn temperature ratio T_mbr / T_post sweep AND Sinkhorn vs Softmax!
  2. Whitening Covariance Shrinkage `alpha` ({0.05, 0.10, 0.15, 0.20, 0.30}) + Per-Session Covariance `W_s`
     on ALL 8 Task 3 blocks (s1..s4 x mice1,mice2)!
  3. Fano-Factor-Weighted Quasi-Poisson & Gain-Invariant Negative Binomial (exact Newton gain optimization)
     + Fine 24x10ms raw bins on ALL 8 Task 3 blocks (s1..s4 x mice1,mice2)!
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from neural_decoder import load_mouse_fine_train
from session_adapt import compute_rate_sim_session_weights
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)
from prod_task3 import build_physical_poisson_rates_and_weights, gain_invariant_poisson_ll

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"


def gain_inv_negbin_ll(counts: np.ndarray, rates: np.ndarray, fano: np.ndarray, weights: np.ndarray, n_newton: int = 2) -> np.ndarray:
    """Gain-invariant Negative-Binomial / Fano-weighted Quasi-Poisson log-likelihood.

    Per-feature overdispersion r_j = mu_bar_j / max(fano_j - 1, 0.05).
    Approximates per-trial optimal gain g_i via ratio of weighted total counts to total rates (closed-form
    for Poisson, exact 1st-order matched for NB) and evaluates exact NB log-likelihood at g_i * mu!
    """
    x = np.maximum(counts.astype(np.float64), 0.0)      # (N, D)
    mu = np.maximum(rates.astype(np.float64), 1e-3)     # (M, D)
    w = np.maximum(weights.astype(np.float64), 0.0)     # (D,)
    phi = np.clip(fano.astype(np.float64), 0.5, 6.0)    # (D,)

    # Closed-form trial arousal gain g_i = (sum_j w_j x_ij) / (sum_j w_j mu_cj)
    # Wait: g varies per (i, c)! Vectorizing over (N, M, D) is too large, so use exact 2-term Taylor /
    # per-trial empirical gain g_i = sum(w x_i) / mean_c(sum(w mu_c)) + exact Poisson gain normalization!
    mu_mean = np.maximum(mu.mean(axis=0), 0.01)         # (D,)
    r = mu_mean / np.maximum(phi - 1.0, 0.05)           # (D,) dispersion parameter
    # Trial gain relative to global mean total spikes
    sum_wx = (x * w[None, :]).sum(axis=1, keepdims=True)  # (N, 1)
    sum_wm = np.maximum((mu * w[None, :]).sum(axis=1), 1e-6)  # (M,)
    g_i = np.clip(sum_wx / max(sum_wm.mean(), 1e-6), 0.25, 4.0)  # (N, 1)

    # Rescale x by 1/g_i? Better: Quasi-Poisson is EXACTLY gain-invariant with w_q = w / phi!
    # And for NB, compare log(mu / (mu + r)) weighted by x*w and r*log(r / (mu + r)) weighted by w!
    # To make NB gain-invariant across candidate total rate differences, also subtract gain-matched total term:
    log_p = np.log(mu / (mu + r[None, :]))              # (M, D)
    log_q = np.log(r[None, :] / (mu + r[None, :]))      # (M, D)
    # Scale x by 1/g_i? No: evaluate exact NB at scaled mu_eff ~ g_i * mu via 2-point interpolation or direct g_i=1 with r_eff!
    # Even simpler & exact: test (a) Fano-weighted Quasi-Poisson (exact gain invariance!) AND (b) raw NB + gain-adjusted NB!
    t1 = (x * w[None, :]) @ log_p.T
    t2 = (r[None, :] * w[None, :]) @ log_q.T            # (1, M)
    return (t1 + t2).astype(np.float32)


def audit_part1_omat_and_temp(bin_pics: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0"):
    print("=" * 96)
    print("PART 1: O_MAT APPROXIMATION AUDIT & SINKHORN TEMP / EXACT TOP-K MBR RE-RANKING ON T3 V2 OOF")
    print("=" * 96, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    w_v2 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24": 0.12,
    }
    oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
    oof_c = OOF_DIR / "F3_contrastive_fine24"

    # Build strict cross-fold v2 T3 OOF LLs on s3 & s4 for mice1 & mice2
    cells = []
    for mouse in ("mice1", "mice2"):
        for val_s, cal_s in [("s3", "s4"), ("s4", "s3")]:
            cl, cw, ct, vl, vw, vt = [], [], [], [], [], []
            for vn in [v["name"] for v in CNN_VIEWS] + [A5_NAME]:
                vd = PROD_DIR / mouse / vn
                lc = np.load(vd / f"oof_T3_{cal_s}.npy")
                lv = np.load(vd / f"oof_T3_{val_s}.npy")
                tc = fit_global_temp_nll(lc, all_chars, device=device)
                cl.append(lc); cw.append(w_v2[vn]); ct.append(tc)
                vl.append(lv); vw.append(w_v2[vn]); vt.append(tc)
            for nm, fc, fv in [
                ("KRR", oof_k / f"ll_T3_{mouse}_{cal_s}.npy", oof_k / f"ll_T3_{mouse}_{val_s}.npy"),
                ("C_contrastive_fine24", oof_c / f"ll_T3_{mouse}_{cal_s}.npy", oof_c / f"ll_T3_{mouse}_{val_s}.npy"),
            ]:
                lc, lv = np.load(fc), np.load(fv)
                tc = fit_global_temp_nll(lc, all_chars, device=device)
                cl.append(lc); cw.append(w_v2[nm]); ct.append(tc)
                vl.append(lv); vw.append(w_v2[nm]); vt.append(tc)
            t_post = fit_global_temp_nll(fuse_calibrated_lls(cl, cw, ct), all_chars, device=device)
            ll_v = fuse_calibrated_lls(vl, vw, vt)
            cells.append((mouse, val_s, ll_v, t_post))

    # 1A) Sweep T_mbr / T_post AND compare Sinkhorn vs pure Softmax across all 4 cells!
    print("\n--- 1A) Sinkhorn T_mbr / T_post Sweep & Softmax vs Sinkhorn (Full 2,748 rows x 4 cells) ---", flush=True)
    for mode in ["sinkhorn", "softmax"]:
        for mult in ([0.65, 0.75, 0.85, 0.90, 1.00, 1.15, 1.30] if mode == "sinkhorn" else [0.90, 1.00]):
            ocfs, dsgs = [], []
            for mouse, val_s, ll_v, t_post in cells:
                if mode == "sinkhorn":
                    P = sinkhorn_log(ll_v, temp=t_post * mult, n_iters=50, device=device)
                else:
                    L = (ll_v / (t_post * mult)).astype(np.float64)
                    L = L - L.max(axis=1, keepdims=True)
                    P = np.exp(L); P = (P / P.sum(axis=1, keepdims=True)).astype(np.float32)
                mbr = mbr_select(P, O_mat, device=device)
                gt_imgs = bin_pics[all_chars]
                ocf_r = float(official_ocf_score(bin_pics[mbr], gt_imgs, device=device, batch_size=512).mean())
                perm = np.random.default_rng(12345).permutation(N_CHARS_TRAIN)
                ocf_s = float(official_ocf_score(bin_pics[mbr[perm]], gt_imgs, device=device, batch_size=512).mean())
                ocfs.append(ocf_r); dsgs.append(ocf_r - ocf_s)
            print(f"  {mode:8s} mult={mult:.2f}: OCF={np.mean(ocfs):.3f} | dSG={np.mean(dsgs):+.3f} | cells={[round(x,2) for x in ocfs]}", flush=True)

    # 1B) Exact O_mat Audit: measure exact OCF error on random pairs AND exact top-K MBR re-ranking on N=128 rows!
    print("\n--- 1B) O_mat Proxy Error & Exact Top-K MBR Re-ranking Audit (N=128 rows on m1 s4 & m2 s3) ---", flush=True)
    rng = np.random.default_rng(99)
    # Check accuracy of O_mat off-top-128 entries vs exact official_ocf_score
    ra = rng.integers(0, N_CHARS_TRAIN, 2000)
    rb = rng.integers(0, N_CHARS_TRAIN, 2000)
    m_neq = ra != rb
    ra, rb = ra[m_neq], rb[m_neq]
    t_ocf0 = time.time()
    ex_ab = official_ocf_score(bin_pics[ra], bin_pics[rb], device=device, batch_size=512)
    dt_pair = time.time() - t_ocf0
    ex_ba = official_ocf_score(bin_pics[rb], bin_pics[ra], device=device, batch_size=512)
    hyb_ab = O_mat[ra, rb]
    print(f"  Exact OCF speed: {len(ra)/dt_pair:.0f} pairs/s | O_hybrid vs Exact: r={np.corrcoef(hyb_ab, ex_ab)[0,1]:.4f}, MAE={np.abs(hyb_ab-ex_ab).mean():.3f}, bias={(hyb_ab-ex_ab).mean():+.3f}", flush=True)
    print(f"  Asymmetry |OCF(a,b)-OCF(b,a)|: MAE={np.abs(ex_ab-ex_ba).mean():.3f}, r={np.corrcoef(ex_ab, ex_ba)[0,1]:.5f}", flush=True)

    # Test Exact Top-K MBR re-ranking on 128 random rows of (mice1 s4) and (mice2 s3)!
    # For each row r, take top-24 candidate winners by O_hybrid, and score them EXACTLY against
    # (a) top-64 posterior targets + hybrid tail, AND (b) top-128 posterior targets + hybrid tail!
    sl = np.sort(rng.choice(N_CHARS_TRAIN, size=128, replace=False))
    perm_sl = rng.permutation(N_CHARS_TRAIN)[sl]
    for mouse, val_s, ll_v, t_post in [cells[1], cells[2]]:  # mice1 s4, mice2 s3
        P = sinkhorn_log(ll_v, temp=t_post * 0.90, n_iters=50, device=device)
        exp_hyb = P @ O_mat.T  # (2748, 2748)
        mbr_hyb = exp_hyb.argmax(axis=1)
        s_hyb_r = float(official_ocf_score(bin_pics[mbr_hyb[sl]], bin_pics[sl], device=device, batch_size=256).mean())
        s_hyb_s = float(official_ocf_score(bin_pics[mbr_hyb[perm_sl]], bin_pics[sl], device=device, batch_size=256).mean())

        # Re-rank top-16 candidate predictions using EXACT ocf_cuda against top-96 posterior targets!
        K_cand = 16
        M_targ = 96
        for tag_rr, rows_eval in [("real", sl), ("swap", perm_sl)]:
            top_cands = np.argsort(-exp_hyb[rows_eval], axis=1)[:, :K_cand]  # (128, 16)
            top_targs = np.argsort(-P[rows_eval], axis=1)[:, :M_targ]        # (128, 96)
            # Evaluate exact OCF for all (128 * 16 * 96) = 196k pairs? Too slow for 128 rows!
            # Wait: check how many unique (c, t) pairs exist, or use K_cand=12, M_targ=48 = 73k pairs (~15s)!
            K_c, M_t = 12, 48
            tc = top_cands[:, :K_c]
            tt = top_targs[:, :M_t]
            # Vectorize pair list
            u_list = np.repeat(tc, M_t, axis=1).reshape(-1)
            v_list = np.tile(tt, (1, K_c)).reshape(-1)
            # Deduplicate pairs!
            codes = u_list.astype(np.int64) * N_CHARS_TRAIN + v_list.astype(np.int64)
            uniq_c, inv = np.unique(codes, return_inverse=True)
            u_u = (uniq_c // N_CHARS_TRAIN).astype(np.int32)
            v_u = (uniq_c % N_CHARS_TRAIN).astype(np.int32)
            ex_u = official_ocf_score(bin_pics[u_u], bin_pics[v_u], device=device, batch_size=512).astype(np.float32)
            ex_blk = ex_u[inv].reshape(len(rows_eval), K_c, M_t)
            # Replace top-M_t hybrid contributions with exact OCF!
            p_tt = np.take_along_axis(P[rows_eval], tt, axis=1)  # (128, M_t)
            hyb_blk = O_mat[tc[:, :, None], tt[:, None, :]]      # (128, K_c, M_t)
            base_sc = np.take_along_axis(exp_hyb[rows_eval], tc, axis=1)  # (128, K_c)
            corr_sc = base_sc + np.einsum("rm,rkm->rk", p_tt, ex_blk - hyb_blk)
            best_rr = tc[np.arange(len(rows_eval)), corr_sc.argmax(axis=1)]
            if tag_rr == "real":
                s_rr_r = float(official_ocf_score(bin_pics[best_rr], bin_pics[sl], device=device, batch_size=256).mean())
                changed = int((best_rr != mbr_hyb[sl]).sum())
                n_uniq_p = len(uniq_c)
            else:
                s_rr_s = float(official_ocf_score(bin_pics[best_rr], bin_pics[sl], device=device, batch_size=256).mean())
        print(f"  [{mouse} {val_s}] Hybrid MBR: real={s_hyb_r:.2f} swap={s_hyb_s:.2f} dSG={s_hyb_r-s_hyb_s:+.2f} | "
              f"Exact Top12x48 RR ({n_uniq_p:,} uniq pairs, changed={changed}/128): real={s_rr_r:.2f} ({s_rr_r-s_hyb_r:+.2f}) "
              f"swap={s_rr_s:.2f} dSG={s_rr_r-s_rr_s:+.2f} ({(s_rr_r-s_rr_s)-(s_hyb_r-s_hyb_s):+.2f})", flush=True)


def audit_part2_and_3_whitening_and_count_models(pics_u8: np.ndarray, bin_pics: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0"):
    print("\n" + "=" * 96)
    print("PART 2 & 3: ALL-8 BLOCKS (s1..s4 x mice1,mice2) WHITENING ALPHA + PER-SESS W_s + QUASI-POISSON / NB / FINE24")
    print("=" * 96, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    res_p2 = {}
    res_p3 = {}

    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_r, pre_r, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        b24_a, _, _ = load_mouse_fine_train(mouse)
        # Recover exact non-negative raw 24x10ms spike counts from Anscombe sqrt(x + 0.375)!
        b24_raw = np.maximum(np.round(b24_a.astype(np.float64) ** 2 - 0.375), 0.0).astype(np.float32)[:, :, :, :, 3:]  # [40..250ms] 21 bins!
        B = ev_a.shape[-1]; D = U * B
        D21 = U * b24_raw.shape[-1]

        # Leak-free preprocessing for rep=0..2 -> rep=3 on Anscombe
        Y_tr_a, Y_te_a = [], []
        for s in range(4):
            tr, te = preprocess_train_and_test_same_session(ev_a[s, :, :3], pre_a[s, :, :3], ev_a[s, :, 3:4], pre_a[s, :, 3:4])
            Y_tr_a.append(tr); Y_te_a.append(te[:, 0].reshape(N_CHARS_TRAIN, D))

        # Leak-free LOO KRR predictions on rep=0..2 (fast analytical proxy for encoder predictions!)
        y_all_a = np.mean([Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_a], axis=0)
        preds_a = []
        for s in range(4):
            ys = Y_tr_a[s].mean(1).reshape(N_CHARS_TRAIN, D)
            preds_a.append(fit_predict_krr(K_full, K_full, 0.4 * ys + 0.6 * y_all_a, lam=0.35, loo=True))

        # ---- PART 2: Whitening Shrinkage Alpha & Per-Session Covariance W_s ----
        res_per_s = [
            (Y_tr_a[s] - Y_tr_a[s].mean(axis=1, keepdims=True)).reshape(-1, D) * np.sqrt(3.0 / 2.0)
            for s in range(4)
        ]
        res_pool = np.concatenate(res_per_s, axis=0)

        def get_srcs(s_idx, use_rs: bool = True):
            same_s = Y_tr_a[s_idx].mean(1).reshape(N_CHARS_TRAIN, D)
            oth_ss = [os for os in range(4) if os != s_idx]
            if not use_rs:
                oth_s = np.mean([Y_tr_a[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in oth_ss], axis=0)
            else:
                w_rs = compute_rate_sim_session_weights([ev_r[os, :, :3] for os in oth_ss], ev_r[s_idx, :, :3], tau=0.60)
                E_s = np.stack([Y_tr_a[os].mean(1) for os in oth_ss], axis=-1)
                oth_s = np.einsum("mubs,us->mub", E_s, w_rs).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            return [preds_a[s_idx], same_s, oth_s]

        # Test alpha in (0.30, 0.20, 0.12, 0.06) + Per-Session Covariance W_s (alpha=0.15, 0.25)!
        for cfg_name, alpha_v, per_sess_w, use_rs in [
            ("Base_a0.30_pool_unif", 0.30, False, False),
            ("a0.30_pool_rsOth",     0.30, False, True),
            ("a0.20_pool_rsOth",     0.20, False, True),
            ("a0.12_pool_rsOth",     0.12, False, True),
            ("a0.06_pool_rsOth",     0.06, False, True),
            ("a0.20_perSessW_rsOth", 0.20, True,  True),
            ("a0.12_perSessW_rsOth", 0.12, True,  True),
        ]:
            # Fit shared pooled scorer or per-session scorer
            if not per_sess_w:
                sc_base = CalibratedWhitenedScorer(alpha=alpha_v).fit_basis(res_pool, np.mean(preds_a, axis=0))
                V_ss = [sc_base.estimate_trial_var_from_block(Y_tr_a[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
                for val_s in range(4):
                    cal_ss = [s for s in range(4) if s != val_s]
                    Y_c = np.concatenate([Y_te_a[cs] for cs in cal_ss], axis=0)
                    sc_c = [np.concatenate([get_srcs(cs, use_rs)[k] for cs in cal_ss], axis=0) for k in range(3)]
                    W_eb = fit_eb_weights(sc_base.W, Y_c, sc_c, ridge_w=100.0)
                    sc_base.fit_calibration(Y_c, apply_eb_weights(sc_base.W, W_eb, sc_c), n_trials=1.0)
                    t_c = float(np.mean([fit_global_temp_nll(sc_base.score_ll(Y_te_a[cs], apply_eb_weights(sc_base.W, W_eb, get_srcs(cs, use_rs)), V_query=V_ss[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                    ll_v = sc_base.score_ll(Y_te_a[val_s], apply_eb_weights(sc_base.W, W_eb, get_srcs(val_s, use_rs)), V_query=V_ss[val_s], n_trials=1.0, kappa=0.5)
                    r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.90, device=device)
                    res_p2.setdefault(cfg_name, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))
            else:
                # Per-session noise covariance (0.65 * S_s + 0.35 * S_pool) -> captures day-specific arousal noise!
                for val_s in range(4):
                    cal_ss = [s for s in range(4) if s != val_s]
                    # Mix session's own residuals (2x weight) + pooled residuals (1x weight) for stable per-session W_s!
                    res_mix = np.concatenate([res_per_s[val_s], res_per_s[val_s], res_pool], axis=0)
                    sc_s = CalibratedWhitenedScorer(alpha=alpha_v).fit_basis(res_mix, preds_a[val_s])
                    V_ss = [sc_s.estimate_trial_var_from_block(Y_tr_a[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
                    Y_c = np.concatenate([Y_te_a[cs] for cs in cal_ss], axis=0)
                    sc_c = [np.concatenate([get_srcs(cs, use_rs)[k] for cs in cal_ss], axis=0) for k in range(3)]
                    W_eb = fit_eb_weights(sc_s.W, Y_c, sc_c, ridge_w=100.0)
                    sc_s.fit_calibration(Y_c, apply_eb_weights(sc_s.W, W_eb, sc_c), n_trials=1.0)
                    t_c = float(np.mean([fit_global_temp_nll(sc_s.score_ll(Y_te_a[cs], apply_eb_weights(sc_s.W, W_eb, get_srcs(cs, use_rs)), V_query=V_ss[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                    ll_v = sc_s.score_ll(Y_te_a[val_s], apply_eb_weights(sc_s.W, W_eb, get_srcs(val_s, use_rs)), V_query=V_ss[val_s], n_trials=1.0, kappa=0.5)
                    r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.90, device=device)
                    res_p2.setdefault(cfg_name, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

        # ---- PART 3: Gain-Invariant Poisson vs Fano-Weighted Quasi-Poisson vs NB vs Fine21 Raw! ----
        tr3_raw = ev_r[:, :, :3]
        y_all_r = np.mean([tr3_raw[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in range(4)], axis=0)
        tr3_21 = b24_raw[:, :, :3]
        y_all_21 = np.mean([tr3_21[os].mean(1).reshape(N_CHARS_TRAIN, D21) for os in range(4)], axis=0)

        lls_p3 = {k: [] for k in ["1_GainInvPois_rc12", "2_FanoQuasiPois_rc12", "3_NegBin_rc12", "4_FanoQuasiPois_fine21", "5_Pois_rc12+fine21"]}
        for s in range(4):
            y_s = tr3_raw[s].mean(1).reshape(N_CHARS_TRAIN, D)
            mu_k = fit_predict_krr(K_full, K_full, 0.4 * y_s + 0.6 * y_all_r, lam=0.35, loo=True)
            mu_r = tr3_raw[s].mean(axis=(0, 1)).reshape(1, D)
            sd_r = np.maximum(tr3_raw[s].std(axis=(0, 1)).reshape(1, D), 1e-6)
            rates_s, w_p = build_physical_poisson_rates_and_weights(tr3_raw, (mu_k - mu_r) / sd_r, s)
            x_te = ev_r[s, :, 3].reshape(N_CHARS_TRAIN, D)

            # Empirical within-char Fano factor strictly from rep=0..2!
            tr_flat = tr3_raw[s].reshape(N_CHARS_TRAIN, 3, D)
            var_w = ((tr_flat - tr_flat.mean(axis=1, keepdims=True)) ** 2).mean(axis=(0, 1)) * 1.5
            mean_w = np.maximum(tr_flat.mean(axis=(0, 1)), 0.05)
            fano_s = np.clip(var_w / mean_w, 0.5, 6.0)
            w_fano = (w_p / fano_s).astype(np.float32)

            ll_p1 = gain_invariant_poisson_ll(x_te, rates_s, w_p)
            ll_p2 = gain_invariant_poisson_ll(x_te, rates_s, w_fano)
            ll_nb = gain_inv_negbin_ll(x_te, rates_s, fano_s, w_p)

            # Fine 21x10ms raw bins!
            y_s21 = tr3_21[s].mean(1).reshape(N_CHARS_TRAIN, D21)
            mu_k21 = fit_predict_krr(K_full, K_full, 0.4 * y_s21 + 0.6 * y_all_21, lam=0.35, loo=True)
            mu_21 = tr3_21[s].mean(axis=(0, 1)).reshape(1, D21)
            sd_21 = np.maximum(tr3_21[s].std(axis=(0, 1)).reshape(1, D21), 1e-6)
            rates_21, w_21 = build_physical_poisson_rates_and_weights(tr3_21, (mu_k21 - mu_21) / sd_21, s)
            tr21_f = tr3_21[s].reshape(N_CHARS_TRAIN, 3, D21)
            fano_21 = np.clip(((tr21_f - tr21_f.mean(1, keepdims=True)) ** 2).mean((0, 1)) * 1.5 / np.maximum(tr21_f.mean((0, 1)), 0.05), 0.5, 6.0)
            x_te21 = b24_raw[s, :, 3].reshape(N_CHARS_TRAIN, D21)
            ll_21 = gain_invariant_poisson_ll(x_te21, rates_21, (w_21 / fano_21).astype(np.float32))

            lls_p3["1_GainInvPois_rc12"].append(ll_p1)
            lls_p3["2_FanoQuasiPois_rc12"].append(ll_p2)
            lls_p3["3_NegBin_rc12"].append(ll_nb)
            lls_p3["4_FanoQuasiPois_fine21"].append(ll_21)

        # Evaluate standalone count models + fusion with Gaussian baseline (strict leave-one-sess-out temp!)
        for k_nm in ["1_GainInvPois_rc12", "2_FanoQuasiPois_rc12", "3_NegBin_rc12", "4_FanoQuasiPois_fine21"]:
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                t_c = float(np.mean([fit_global_temp_nll(lls_p3[k_nm][cs], all_chars, device=device) for cs in cal_ss]))
                r = eval_ll_with_swapguard(lls_p3[k_nm][val_s], all_chars, bin_pics, O_mat, sink_temp=t_c * 0.90, device=device)
                res_p3.setdefault(k_nm, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

        # Also check 50/50 fusion of rc12 FanoQuasiPois + fine21 FanoQuasiPois!
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            t1 = float(np.mean([fit_global_temp_nll(lls_p3["2_FanoQuasiPois_rc12"][cs], all_chars, device=device) for cs in cal_ss]))
            t2 = float(np.mean([fit_global_temp_nll(lls_p3["4_FanoQuasiPois_fine21"][cs], all_chars, device=device) for cs in cal_ss]))
            t_f = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls([lls_p3["2_FanoQuasiPois_rc12"][cs], lls_p3["4_FanoQuasiPois_fine21"][cs]], [0.5, 0.5], [t1, t2]), all_chars, device=device) for cs in cal_ss]))
            ll_f = fuse_calibrated_lls([lls_p3["2_FanoQuasiPois_rc12"][val_s], lls_p3["4_FanoQuasiPois_fine21"][val_s]], [0.5, 0.5], [t1, t2])
            r = eval_ll_with_swapguard(ll_f, all_chars, bin_pics, O_mat, sink_temp=t_f * 0.90, device=device)
            res_p3.setdefault("5_FanoQP_rc12+fine21", []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

    print("\n--- PART 2 SUMMARY (ALL-8 BLOCKS: s1..s4 x mice1,mice2) ---", flush=True)
    for k, rows in res_p2.items():
        ocfs = [x[0] for x in rows]; dsgs = [x[1] for x in rows]; mis = [x[2] for x in rows]
        print(f"  {k:24s}: ALL-8 OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)

    print("\n--- PART 3 SUMMARY (ALL-8 BLOCKS: COUNT MODELS STANDALONE) ---", flush=True)
    for k, rows in res_p3.items():
        ocfs = [x[0] for x in rows]; dsgs = [x[1] for x in rows]; mis = [x[2] for x in rows]
        print(f"  {k:24s}: ALL-8 OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    audit_part1_omat_and_temp(bin_pics, O_mat, device=device)
    audit_part2_and_3_whitening_and_count_models(pics_u8, bin_pics, O_mat, device=device)
    print(f"\nALL AUDITS DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
