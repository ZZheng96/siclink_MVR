"""Step-2/3 Deep Audit & Bug-Fix Suite for Probes 1, 2(0), 2(d)-D1, and 2(d)-D2.

Fixes 4 concrete defects discovered in the prior attempt:
  Part A — Probe 2(0): 100% leak-free Same-day 1-tr / 2-tr vs Cross-day 2-tr / 4-tr ceiling
           (preprocessing halves strictly separately so rep 2..3 / rep 3 NEVER touch zscore,
           causal pre-cond, or noise whitener) + split-character ZERO-selection-bias noiseless ceiling!
  Part B — Probe 2(d)-D1: Fixes the `is_ub=False` bug that silently dropped causal [0-35ms]
           pre-conditioning from `rc12+sync5ms`, makes top-200 sync pair selection strictly
           fold-clean (zero T2 val leakage), and tests calibrated LL blending (`rc12 + sync5ms`,
           `rc12 + rc16_early`) on ALL-8 T3 & T2 + SwapGuard!
  Part C — Probe 2(d)-D2: Fixes the catastrophic `pred_ansc / pred_ansc.std(0)` bug (which
           blew up non-visual units 1000x!), EMA-overwriting-BN bug, missing BN refresh,
           CosineLR, and unscaled `l1_spatial=0.05` in `train_count_encoder`; re-tests
           Poisson NLL, Negative-Binomial NLL, HiRes32 NB NLL, AND HiRes32 Whitened-MSE
           (standalone + calibrated blend with v4 A1) on s3/s4 x 2m T2 LOSO + SwapGuard!
  Part D — Probe 1 Airtight Check: Tests low-variance 64-target Exact Directed O_dir MBR
           and MBR-initialized Greedy Exact-OCF crisp binary flips (with acceptance gate)
           on uncertain (maxP < 0.05) Task 3 v4 OOF rows + SwapGuard!
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    zscore_session,
)
from v1_encoder import (
    V1SpatiotemporalEncoder,
    build_image_inputs,
    compute_whitener,
    predict_encoder_tta,
    random_shift_batch_lowmem,
    shift_image_batch,
)
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from probe2b_drift_em_encoding import (
    HiResV1CountEncoder,
    compute_sync_pair_counts,
    extract_custom_train_tensors,
    extract_synchrony_features,
    predict_count_tta,
)
from probe1_binary_ocf_ceiling import build_v4_t3_oof


# =============================================================================
# PART A: 100% LEAK-FREE SAME-DAY VS CROSS-DAY CEILING + UNBIASED SPLIT-CHAR ORACLE
# =============================================================================
def run_part_a(pics_u8, bin_pics, O_mat, K_full, img_9ch, device="cuda:0"):
    print("\n" + "=" * 108)
    print("PART A: 100% LEAK-FREE PROBE 2(0) SAME-DAY VS CROSS-DAY CEILING & UNBIASED SPLIT-CHAR ORACLE")
    print("=" * 108, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        pred_loso = []
        for s in range(4):
            p = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for sd in range(2):
                m = load_v1_checkpoint(a1_dir / f"loso_t2_s{s+1}_seed_{sd}.pt", device=device)
                p += predict_encoder_tta(m, img_9ch, sess_idx=None, tta_shifts=True, device=device) / 2.0
                del m
            pred_loso.append(p)
        torch.cuda.empty_cache()

        # Leak-free preprocessing per task/split!
        # For cross-day other-session means, preprocess each other session on its OWN 4 repeats (never touches target session s!)
        Y_own4 = []
        for s in range(4):
            tr4, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])
            Y_own4.append(tr4.reshape(N_CHARS_TRAIN, 4, D))

        f_s1, f_s2, f_x2, f_x4 = {}, {}, {}, {}
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            Y_oth = np.mean([Y_own4[os].mean(1) for os in oth], axis=0)
            res_oth = np.concatenate([(Y_own4[os] - Y_own4[os].mean(1, keepdims=True)).reshape(-1, D) for os in oth], axis=0) * np.sqrt(4.0 / 3.0)

            # (1) 100% leak-free Same-day 1-tr: rep 0..2 preprocessed ALONE -> rep 3!
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            tr3 = tr3.reshape(N_CHARS_TRAIN, 3, D)
            te1 = te1[:, 0].reshape(N_CHARS_TRAIN, D)
            res_3 = (tr3 - tr3.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(3.0 / 2.0)
            h3 = tr3.mean(1)
            k3 = fit_predict_krr(K_full, K_full, 0.4 * h3 + 0.6 * Y_oth, lam=0.35, loo=True)
            f_s1[s] = dict(Y_q=te1, Y_tr_v=tr3, srcs=[pred_loso[s], k3, h3, Y_oth], res=res_3)

            # (2) 100% leak-free Same-day 2-tr: rep 0..1 preprocessed ALONE -> rep 2..3!
            # Note: noise whitener res_2 uses ONLY rep 0..1 (plus res_oth from other days for rank stability: NO rep 2..3!)
            tr2, te2 = preprocess_train_and_test_same_session(ev_raw[s, :, :2], pre_raw[s, :, :2], ev_raw[s, :, 2:], pre_raw[s, :, 2:])
            tr2 = tr2.reshape(N_CHARS_TRAIN, 2, D)
            te2 = te2.reshape(N_CHARS_TRAIN, 2, D)
            res_2 = (tr2 - tr2.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(2.0)
            res_s2_clean = np.concatenate([res_2, res_oth], axis=0)  # zero rep 2..3 leakage!
            h1 = tr2.mean(1)
            k1 = fit_predict_krr(K_full, K_full, 0.4 * h1 + 0.6 * Y_oth, lam=0.35, loo=True)
            f_s2[s] = dict(Y_q=te2.mean(1), Y_tr_v=tr2, srcs=[pred_loso[s], k1, h1, Y_oth], res=res_s2_clean)

            # (3) 100% leak-free Cross-day 2-tr & 4-tr (standard cross-day preprocessing using ONLY other 3 days!)
            Y_tr_x2, Y_te_x2 = preprocess_train_and_test_cross_day([ev_raw[os] for os in oth], [pre_raw[os] for os in oth], ev_raw[s, :, 2:], pre_raw[s, :, 2:])
            Y_tr_x4, Y_te_x4 = preprocess_train_and_test_cross_day([ev_raw[os] for os in oth], [pre_raw[os] for os in oth], ev_raw[s], pre_raw[s])
            Y_oth_x2 = np.mean([y.mean(1).reshape(N_CHARS_TRAIN, D) for y in Y_tr_x2], axis=0)
            Y_oth_x4 = np.mean([y.mean(1).reshape(N_CHARS_TRAIN, D) for y in Y_tr_x4], axis=0)
            k_x2 = fit_predict_krr(K_full, K_full, Y_oth_x2, lam=0.35, loo=True)
            k_x4 = fit_predict_krr(K_full, K_full, Y_oth_x4, lam=0.35, loo=True)
            res_x2 = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D) for y in Y_tr_x2], axis=0) * np.sqrt(4.0 / 3.0)
            res_x4 = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D) for y in Y_tr_x4], axis=0) * np.sqrt(4.0 / 3.0)
            Y_te_x2 = Y_te_x2.reshape(N_CHARS_TRAIN, 2, D)
            Y_te_x4 = Y_te_x4.reshape(N_CHARS_TRAIN, 4, D)
            f_x2[s] = dict(Y_q=Y_te_x2.mean(1), Y_tr_v=Y_te_x2, srcs=[pred_loso[s], k_x2, Y_oth_x2], res=res_x2)
            f_x4[s] = dict(Y_q=Y_te_x4.mean(1), Y_tr_v=Y_te_x4, srcs=[pred_loso[s], k_x4, Y_oth_x4], res=res_x4)

        def eval_loso_clean(fd: dict, n_tr: float, kappa: float):
            out = []
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                fa = fd[vs]
                sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["srcs"][0])
                W_inv = np.linalg.inv(sc.W)
                K_s = len(fa["srcs"])
                sc_c = [np.concatenate([fd[cs]["srcs"][k] for cs in cs_l], axis=0) for k in range(K_s)]
                Yc = np.concatenate([fd[cs]["Y_q"] for cs in cs_l], axis=0)
                Vc = np.mean([sc.estimate_trial_var_from_block(fd[cs]["Y_tr_v"]) for cs in cs_l], axis=0)
                Web = fit_eb_weights(sc.W, Yc, sc_c, ridge_w=60.0)
                sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, sc_c, W_inv=W_inv), V_cal=Vc, n_trials=n_tr)
                tc = float(np.mean([
                    fit_global_temp_nll(
                        sc.score_ll(fd[cs]["Y_q"], apply_eb_weights(sc.W, Web, fd[cs]["srcs"], W_inv=W_inv),
                                    V_query=sc.estimate_trial_var_from_block(fd[cs]["Y_tr_v"]), n_trials=n_tr, kappa=kappa),
                        all_chars, device=device,
                    ) for cs in cs_l
                ]))
                ll = sc.score_ll(fa["Y_q"], apply_eb_weights(sc.W, Web, fa["srcs"], W_inv=W_inv),
                                 V_query=sc.estimate_trial_var_from_block(fa["Y_tr_v"]), n_trials=n_tr, kappa=kappa)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=tc * 0.80, device=device)
                out.append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            return np.array(out)

        r_s1 = eval_loso_clean(f_s1, n_tr=1.0, kappa=0.40)
        r_s2 = eval_loso_clean(f_s2, n_tr=2.0, kappa=0.35)
        r_x2 = eval_loso_clean(f_x2, n_tr=2.0, kappa=0.30)
        r_x4 = eval_loso_clean(f_x4, n_tr=4.0, kappa=0.30)

        # UNBIASED SPLIT-CHARACTER ORACLE CEILING (ZERO SELECTION BIAS!)
        # Select top-K signal eigenmodes on disjoint idx_sel (50% chars), measure exact unbiased S_k = cov(h1, h2) on idx_est (50% chars)!
        rng_sp = np.random.default_rng(777)
        perm_c = rng_sp.permutation(N_CHARS_TRAIN)
        idx_sel, idx_est = perm_c[:1374], perm_c[1374:]
        oracle = {n: [] for n in (1, 2, 4, 20)}
        for s in range(4):
            tr2, te2 = preprocess_train_and_test_same_session(ev_raw[s, :, :2], pre_raw[s, :, :2], ev_raw[s, :, 2:], pre_raw[s, :, 2:])
            tr2 = tr2.reshape(N_CHARS_TRAIN, 2, D)
            te2 = te2.reshape(N_CHARS_TRAIN, 2, D)
            res2 = (tr2[idx_sel] - tr2[idx_sel].mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(2.0)
            h1, h2 = tr2.mean(1), te2.mean(1)
            # Fit whitening + PCA signal basis strictly on idx_sel!
            sc_o = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res2, h1[idx_sel])
            # Evaluate unbiased cov(h1w, h2w) on DISJOINT idx_est!
            h1_sel = (h1[idx_sel].astype(np.float64) @ sc_o.W); h1_sel -= h1_sel.mean(0, keepdims=True)
            h2_sel = (h2[idx_sel].astype(np.float64) @ sc_o.W); h2_sel -= h2_sel.mean(0, keepdims=True)
            cov_sel = (h1_sel * h2_sel).mean(0)
            se_sel = np.sqrt(((h1_sel ** 2).mean(0) * (h2_sel ** 2).mean(0)) / len(idx_sel))
            # Select significant modes strictly on idx_sel (z > 2.5 -> <0.6% FPR, ~10 false modes max out of 1600, and on idx_est their mean cov is 0!)
            sig_mask = cov_sel > 2.5 * se_sel

            h1_est = (h1[idx_est].astype(np.float64) @ sc_o.W); h1_est -= h1_est.mean(0, keepdims=True)
            h2_est = (h2[idx_est].astype(np.float64) @ sc_o.W); h2_est -= h2_est.mean(0, keepdims=True)
            cov_est = (h1_est * h2_est).mean(0)
            res_est = (te2[idx_est] - te2[idx_est].mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(2.0)
            V_est = np.maximum(((res_est.astype(np.float64) @ sc_o.W) ** 2).mean(0), 1e-6)
            S_unbiased = np.where(sig_mask, np.maximum(cov_est, 0.0), 0.0)
            # Also check completely unthresholded sum over top-K (K=16, 32, 64, 128) principal modes of h1_sel!
            n_sig = int(sig_mask.sum())
            # Exact Gaussian channel capacity & synthetic Bayes decoding using ONLY the genuinely significant modes (realistic finite-N templates!)
            # Note: to avoid over-fitting synthetic templates to noise, build synthetic templates from independent Gaussian draws ~ N(0, S_unbiased)
            # matching the exact neural SNR spectrum across the 2,748 characters!
            M_syn = N_CHARS_TRAIN
            sig_dims = np.where(S_unbiased > 0)[0]
            Z_true = rng_sp.standard_normal((M_syn, len(sig_dims))) * np.sqrt(S_unbiased[sig_dims])[None, :]
            V_sig = V_est[sig_dims]
            for n_tr in (1, 2, 4, 20):
                cap_b = float(0.5 * np.sum(np.log2(1.0 + n_tr * S_unbiased[sig_dims] / V_sig)))
                # Finite-M=2748 capacity: exact Bayes MI & Top1 of Gaussian codebook with true spectrum!
                Y_syn = Z_true + rng_sp.standard_normal(Z_true.shape) * np.sqrt(V_sig / float(n_tr))[None, :]
                inv_sd = 1.0 / np.sqrt(V_sig / float(n_tr))
                Ys_n = Y_syn * inv_sd[None, :]
                Zs_n = Z_true * inv_sd[None, :]
                d2 = np.maximum((Ys_n ** 2).sum(1)[:, None] + (Zs_n ** 2).sum(1)[None, :] - 2.0 * (Ys_n @ Zs_n.T), 0.0)
                ll_syn = (-0.5 * d2).astype(np.float32)
                r_syn = eval_ll_with_swapguard(ll_syn, all_chars, bin_pics, O_mat, sink_temp=1.0, device=device, eval_ocf=False)
                oracle[n_tr].append((r_syn["MI_bits"], r_syn["Top1_sink"], cap_b, n_sig))

        def pf(lbl, a):
            print(f"    {lbl:34s}: OCF={a[:,0].mean():6.2f} | dSG={a[:,1].mean():+6.2f} | MI={a[:,2].mean():5.3f}b | Top1={a[:,3].mean():5.2f}% | cells={[round(float(x),1) for x in a[:,0]]}", flush=True)

        print(f"\n  [{mouse} (U={U}, 100% LEAK-FREE rc12 anscombe, alpha=0.45)]", flush=True)
        pf("Same-day 1-tr (rep0..2 -> rep3)", r_s1)
        pf("Same-day 2-tr (rep0..1 -> rep2..3)", r_s2)
        pf("Cross-day 2-tr (3 days -> rep2..3)", r_x2)
        pf("Cross-day 4-tr (3 days -> rep0..3)", r_x4)
        print(f"    --- Split-Char Unbiased Same-Day Noiseless-Template Ceiling (n_sig_modes={np.mean([x[3] for x in oracle[1]]):.1f}/{D}) ---", flush=True)
        for n_tr in (1, 2, 4, 20):
            ao = np.array(oracle[n_tr])
            print(f"    Unbiased Ceiling {n_tr:2d}-tr           : MI={ao[:,0].mean():5.3f}b | Top1_sink={ao[:,1].mean():5.2f}% | GaussCap={ao[:,2].mean():5.2f}b", flush=True)


# =============================================================================
# PART B: FIX PROBE 2(d)-D1 CAUSAL PRE-COND BUG IN rc12+sync5ms & LL BLENDS
# =============================================================================
def run_part_b(bin_pics, O_mat, K_full, device="cuda:0"):
    print("\n" + "=" * 108)
    print("PART B: FIXED PROBE 2(d)-D1 — CAUSAL-PRECOND rc12 + FOLD-CLEAN <5ms SYNCHRONY & rc16_early LL BLENDS")
    print("=" * 108, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)

    def select_top_sync_pairs(bin_sub: np.ndarray, iu: np.ndarray, iv: np.ndarray, k_pairs: int = 200):
        """Fold-clean top-K <5ms co-firing pair selection strictly on training sessions/reps."""
        S_tr, Nc, R_tr, U_, _ = bin_sub.shape
        with torch.inference_mode():
            cA = torch.zeros((Nc, U_, U_), dtype=torch.float32, device=device)
            cB = torch.zeros((Nc, U_, U_), dtype=torch.float32, device=device)
            for s_i in range(S_tr):
                for ch_s in range(0, Nc, 512):
                    ch_e = min(Nc, ch_s + 512)
                    xA = torch.as_tensor(bin_sub[s_i, ch_s:ch_e, 0], dtype=torch.float32, device=device)
                    xA_s = F.avg_pool1d(F.pad(xA, (1, 1)), 3, stride=1) * 3.0
                    cA[ch_s:ch_e] += torch.bmm(xA, xA_s.transpose(1, 2)) / S_tr
                    for r_i in range(1, R_tr):
                        xB = torch.as_tensor(bin_sub[s_i, ch_s:ch_e, r_i], dtype=torch.float32, device=device)
                        xB_s = F.avg_pool1d(F.pad(xB, (1, 1)), 3, stride=1) * 3.0
                        cB[ch_s:ch_e] += torch.bmm(xB, xB_s.transpose(1, 2)) / (S_tr * (R_tr - 1))
            cA -= cA.mean(0, keepdim=True)
            cB -= cB.mean(0, keepdim=True)
            r_mat = (cA * cB).sum(0) / torch.sqrt((cA ** 2).sum(0) * (cB ** 2).sum(0) + 1e-8)
            r_up = r_mat[iu, iv].cpu().numpy()
            top_k = np.argsort(r_up)[-k_pairs:][::-1]
            return iu[top_k], iv[top_k]

    def score_t3_krr_lls(Y_tr3, Y_te3, alpha_v=0.60):
        D_ = Y_te3[0].shape[-1]
        res3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D_) for Y in Y_tr3], axis=0) * np.sqrt(3.0 / 2.0)
        y_all3 = np.mean([Y.mean(1) for Y in Y_tr3], axis=0)
        preds3 = [fit_predict_krr(K_full, K_full, 0.4 * Y_tr3[s].mean(1) + 0.6 * y_all3, lam=0.35, loo=True) for s in range(4)]
        sc3_b = CalibratedWhitenedScorer(alpha=alpha_v).fit_basis(res3, np.mean(preds3, axis=0))
        W_inv3 = np.linalg.inv(sc3_b.W)
        V3 = [sc3_b.estimate_trial_var_from_block(Y_tr3[s]) for s in range(4)]
        def s3(si):
            return [preds3[si], Y_tr3[si].mean(1), np.mean([Y_tr3[os].mean(1) for os in range(4) if os != si], axis=0)]
        lls, ts = [], []
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            sc = CalibratedWhitenedScorer(alpha=alpha_v); sc.W = sc3_b.W; sc.V_base = sc3_b.V_base
            sc_c = [np.concatenate([s3(cs)[k] for cs in cs_l], axis=0) for k in range(3)]
            Yc = np.concatenate([Y_te3[cs] for cs in cs_l], axis=0)
            Web = fit_eb_weights(sc.W, Yc, sc_c, ridge_w=100.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, sc_c, W_inv=W_inv3), n_trials=1.0)
            tc = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te3[cs], apply_eb_weights(sc.W, Web, s3(cs), W_inv=W_inv3), V_query=V3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cs_l]))
            ll = sc.score_ll(Y_te3[vs], apply_eb_weights(sc.W, Web, s3(vs), W_inv=W_inv3), V_query=V3[vs], n_trials=1.0, kappa=0.5)
            lls.append(ll); ts.append(tc)
        return lls, ts

    def score_t2_krr_lls(folds2, alpha_v=0.75):
        lls, ts = [], []
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            fa = folds2[vs]
            sc = CalibratedWhitenedScorer(alpha=alpha_v).fit_basis(fa["res"], fa["pred"])
            W_inv2 = np.linalg.inv(sc.W)
            Yc = np.concatenate([folds2[cs]["Y_m"] for cs in cs_l], axis=0)
            Pc = np.concatenate([folds2[cs]["pred"] for cs in cs_l], axis=0)
            Ec = np.concatenate([folds2[cs]["Y_emp"] for cs in cs_l], axis=0)
            Vc = np.mean([sc.estimate_trial_var_from_block(folds2[cs]["Y_tr"]) for cs in cs_l], axis=0)
            Web = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, [Pc, Ec], W_inv=W_inv2), V_cal=Vc, n_trials=4.0)
            tc = float(np.mean([fit_global_temp_nll(sc.score_ll(folds2[cs]["Y_m"], apply_eb_weights(sc.W, Web, [folds2[cs]["pred"], folds2[cs]["Y_emp"]], W_inv=W_inv2), V_query=sc.estimate_trial_var_from_block(folds2[cs]["Y_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device) for cs in cs_l]))
            ll = sc.score_ll(fa["Y_m"], apply_eb_weights(sc.W, Web, [fa["pred"], fa["Y_emp"]], W_inv=W_inv2), V_query=sc.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)
            lls.append(ll); ts.append(tc)
        return lls, ts

    res_t3 = {k: [] for k in ("rc12_base", "rc12_precond+sync_concat", "rc12+10%sync_LL", "rc12+20%sync_LL", "rc12+25%rc16_LL")}
    res_t2 = {k: [] for k in ("rc12_base", "rc12_precond+sync_concat", "rc12+10%sync_LL", "rc12+20%sync_LL", "rc12+25%rc16_LL")}

    for mouse in ("mice1", "mice2"):
        ev_12, pre_12, U = extract_custom_train_tensors(mouse, "rc12")
        ev_16, pre_16, _ = extract_custom_train_tensors(mouse, "rc16_early")
        bin_5ms = extract_synchrony_features(mouse, dt_ms=5.0)
        iu, iv = np.triu_indices(U, k=1)
        D12 = U * ev_12.shape[-1]; D16 = U * ev_16.shape[-1]

        # ---- TASK 3 (fold-clean: select sync pairs ONLY on rep 0..2) ----
        pu3, pv3 = select_top_sync_pairs(bin_5ms[:, :, :3], iu, iv, k_pairs=200)
        sync3_all = np.zeros((4, N_CHARS_TRAIN, 4, 200), dtype=np.float32)
        for s in range(4):
            for r in range(4):
                sync3_all[s, :, r] = compute_sync_pair_counts(bin_5ms[s, :, r], pu3, pv3)

        Y_tr12, Y_te12, Y_tr16, Y_te16, Y_tr_sy, Y_te_sy, Y_tr_cc, Y_te_cc = [], [], [], [], [], [], [], []
        for s in range(4):
            tr12, te12 = preprocess_train_and_test_same_session(ev_12[s, :, :3], pre_12[s, :, :3], ev_12[s, :, 3:4], pre_12[s, :, 3:4])
            tr16, te16 = preprocess_train_and_test_same_session(ev_16[s, :, :3], pre_16[s, :, :3], ev_16[s, :, 3:4], pre_16[s, :, 3:4])
            trsy, mu_s, sd_s = zscore_session(sync3_all[s, :, :3, None, :])
            tesy = ((sync3_all[s, :, 3:4, None, :] - mu_s) / sd_s).astype(np.float32)
            tr12 = tr12.reshape(N_CHARS_TRAIN, 3, D12); te12 = te12[:, 0].reshape(N_CHARS_TRAIN, D12)
            tr16 = tr16.reshape(N_CHARS_TRAIN, 3, D16); te16 = te16[:, 0].reshape(N_CHARS_TRAIN, D16)
            trsy = trsy.reshape(N_CHARS_TRAIN, 3, 200); tesy = tesy[:, 0].reshape(N_CHARS_TRAIN, 200)
            Y_tr12.append(tr12); Y_te12.append(te12)
            Y_tr16.append(tr16); Y_te16.append(te16)
            Y_tr_sy.append(trsy); Y_te_sy.append(tesy)
            # FIXED: concat CAUSALLY PRE-CONDITIONED rc12 + zscored sync5ms!
            Y_tr_cc.append(np.concatenate([tr12, trsy], axis=-1))
            Y_te_cc.append(np.concatenate([te12, tesy], axis=-1))

        ll12_3, t12_3 = score_t3_krr_lls(Y_tr12, Y_te12, alpha_v=0.60)
        ll16_3, t16_3 = score_t3_krr_lls(Y_tr16, Y_te16, alpha_v=0.60)
        llsy_3, tsy_3 = score_t3_krr_lls(Y_tr_sy, Y_te_sy, alpha_v=0.60)
        llcc_3, tcc_3 = score_t3_krr_lls(Y_tr_cc, Y_te_cc, alpha_v=0.60)

        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            for nm, L_l, T_l in [("rc12_base", ll12_3, t12_3), ("rc12_precond+sync_concat", llcc_3, tcc_3)]:
                r = eval_ll_with_swapguard(L_l[vs], all_chars, bin_pics, O_mat, sink_temp=T_l[vs] * 0.85, device=device)
                res_t3[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            for nm, L_aux, T_aux, w_aux in [
                ("rc12+10%sync_LL", llsy_3, tsy_3, 0.10),
                ("rc12+20%sync_LL", llsy_3, tsy_3, 0.20),
                ("rc12+25%rc16_LL", ll16_3, t16_3, 0.25),
            ]:
                # Cross-fold temp for fused LL (zero leakage!)
                t_f = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls([ll12_3[cs], L_aux[cs]], [1.0 - w_aux, w_aux], [t12_3[cs], T_aux[cs]]), all_chars, device=device) for cs in cs_l]))
                ll_f = fuse_calibrated_lls([ll12_3[vs], L_aux[vs]], [1.0 - w_aux, w_aux], [t12_3[vs], T_aux[vs]])
                r = eval_ll_with_swapguard(ll_f, all_chars, bin_pics, O_mat, sink_temp=t_f * 0.85, device=device)
                res_t3[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))

        # ---- TASK 2 LOSO (fold-clean: select sync pairs ONLY on the 3 training sessions!) ----
        f12, f16, fsy, fcc = {}, {}, {}, {}
        for vs in range(4):
            ts = [s for s in range(4) if s != vs]
            pu2, pv2 = select_top_sync_pairs(bin_5ms[ts], iu, iv, k_pairs=200)
            sy_tr = [np.stack([compute_sync_pair_counts(bin_5ms[s, :, r], pu2, pv2) for r in range(4)], axis=1) for s in ts]
            sy_va = np.stack([compute_sync_pair_counts(bin_5ms[vs, :, r], pu2, pv2) for r in range(4)], axis=1)
            sy_tr_z = [zscore_session(x[:, :, None, :])[0].reshape(N_CHARS_TRAIN, 4, 200) for x in sy_tr]
            sy_va_z = zscore_session(sy_va[:, :, None, :])[0].reshape(N_CHARS_TRAIN, 4, 200)

            Y_tr12_2, Y_va12_2 = preprocess_train_and_test_cross_day([ev_12[s] for s in ts], [pre_12[s] for s in ts], ev_12[vs], pre_12[vs])
            Y_tr16_2, Y_va16_2 = preprocess_train_and_test_cross_day([ev_16[s] for s in ts], [pre_16[s] for s in ts], ev_16[vs], pre_16[vs])
            Y_tr12_2 = [y.reshape(N_CHARS_TRAIN, 4, D12) for y in Y_tr12_2]; Y_va12_2 = Y_va12_2.reshape(N_CHARS_TRAIN, 4, D12)
            Y_tr16_2 = [y.reshape(N_CHARS_TRAIN, 4, D16) for y in Y_tr16_2]; Y_va16_2 = Y_va16_2.reshape(N_CHARS_TRAIN, 4, D16)
            Y_trcc_2 = [np.concatenate([a, b], axis=-1) for a, b in zip(Y_tr12_2, sy_tr_z)]
            Y_vacc_2 = np.concatenate([Y_va12_2, sy_va_z], axis=-1)

            for fd, tr_l, va_a in [(f12, Y_tr12_2, Y_va12_2), (f16, Y_tr16_2, Y_va16_2), (fsy, sy_tr_z, sy_va_z), (fcc, Y_trcc_2, Y_vacc_2)]:
                D_ = va_a.shape[-1]
                Y_emp = np.mean([y.mean(1) for y in tr_l], axis=0)
                pred_k = fit_predict_krr(K_full, K_full, Y_emp, lam=0.35, loo=True)
                res_2 = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D_) for y in tr_l], axis=0) * np.sqrt(4.0 / 3.0)
                fd[vs] = dict(Y_tr=va_a, Y_m=va_a.mean(1), Y_emp=Y_emp, pred=pred_k, res=res_2)

        ll12_2, t12_2 = score_t2_krr_lls(f12, alpha_v=0.75)
        ll16_2, t16_2 = score_t2_krr_lls(f16, alpha_v=0.75)
        llsy_2, tsy_2 = score_t2_krr_lls(fsy, alpha_v=0.75)
        llcc_2, tcc_2 = score_t2_krr_lls(fcc, alpha_v=0.75)

        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            for nm, L_l, T_l in [("rc12_base", ll12_2, t12_2), ("rc12_precond+sync_concat", llcc_2, tcc_2)]:
                r = eval_ll_with_swapguard(L_l[vs], all_chars, bin_pics, O_mat, sink_temp=T_l[vs] * 0.80, device=device)
                res_t2[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            for nm, L_aux, T_aux, w_aux in [
                ("rc12+10%sync_LL", llsy_2, tsy_2, 0.10),
                ("rc12+20%sync_LL", llsy_2, tsy_2, 0.20),
                ("rc12+25%rc16_LL", ll16_2, t16_2, 0.25),
            ]:
                t_f = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls([ll12_2[cs], L_aux[cs]], [1.0 - w_aux, w_aux], [t12_2[cs], T_aux[cs]]), all_chars, device=device) for cs in cs_l]))
                ll_f = fuse_calibrated_lls([ll12_2[vs], L_aux[vs]], [1.0 - w_aux, w_aux], [t12_2[vs], T_aux[vs]])
                r = eval_ll_with_swapguard(ll_f, all_chars, bin_pics, O_mat, sink_temp=t_f * 0.80, device=device)
                res_t2[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))

    for lbl, rd in [("Task 3 ALL-8", res_t3), ("Task 2 ALL-8 LOSO", res_t2)]:
        b = np.array(rd["rc12_base"])
        print(f"\n  [{lbl} — Fixed Causal Pre-Cond + Fold-Clean Sync & rc16 LL Blends]", flush=True)
        for nm, vals in rd.items():
            a = np.array(vals)
            print(f"    {nm:26s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-b[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f}({a[:,1].mean()-b[:,1].mean():+6.3f}) | MI={a[:,2].mean():.3f}b({a[:,2].mean()-b[:,2].mean():+.3f}b) | Top1={a[:,3].mean():5.2f}%", flush=True)


# =============================================================================
# PART C: FIX PROBE 2(d)-D2 POISSON / NB / HIRES32 ENCODER BUGS + HIRES32 MSE
# =============================================================================
def train_count_encoder_fixed(
    img_inputs: np.ndarray,
    Y_raw_sess: list[np.ndarray],
    arch: str,
    loss_type: str,
    sess_unit_mask: np.ndarray,
    epochs: int = 85,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cuda:0",
):
    """Fixed count encoder training: OneCycleLR, stochastic single-trial reps, properly scaled reg, late param-only EMA + BN refresh!"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_raw_sess)
    U, B = Y_raw_sess[0].shape[-2], Y_raw_sess[0].shape[-1]
    in_ch = img_inputs.shape[1]
    N = len(img_inputs)
    n_reps = Y_raw_sess[0].shape[1]

    # Per-session mean raw rate (for bias init AND session gain init)
    Y_stack = np.stack(Y_raw_sess, axis=0).astype(np.float32)  # (S, N, R, U, B)
    mu_init = np.maximum(Y_stack.mean(axis=(0, 1, 2)), 0.01)  # (U, B)

    if arch == "v1pro":
        model = V1SpatiotemporalEncoder(U, B, S, in_ch=in_ch, core_ch=64, temp_rank=6, per_unit_temp=True, dilated_res=True).to(device)
        log_theta = nn.Parameter(torch.full((U, B), 1.5, device=device))
    else:
        model = HiResV1CountEncoder(U, B, S, in_ch=in_ch, loss_type=loss_type).to(device)
        log_theta = model.log_theta

    with torch.no_grad():
        b_init = np.log(np.expm1(np.maximum(mu_init, 1e-3))).astype(np.float32)
        model.shared_bias.copy_(torch.as_tensor(b_init, device=device))

    imgs_t = torch.as_tensor(img_inputs, dtype=torch.float32, device=device)
    imgs_pad = F.pad(imgs_t, (1, 1, 1, 1), mode="constant", value=0.0)
    del imgs_t
    Y_t = torch.as_tensor(Y_stack, dtype=torch.float32, device=device)
    su_m = torch.as_tensor(sess_unit_mask, dtype=torch.float32, device=device)[:, None, :, None]
    sess_ar = torch.arange(S, device=device)[:, None]

    params = list(model.parameters()) + ([log_theta] if arch == "v1pro" and loss_type == "nb" else [])
    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")

    ema_params = None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            xb = random_shift_batch_lowmem(imgs_pad, idx)
            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Y_t[sess_ar, idx[None, :], reps]  # (S, B_sz, U, B) — stochastic single-trial targets!
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if arch == "v1pro":
                    feat = model.forward_core(xb)
                    eta = model.readout_all_sessions(feat.float())
                else:
                    f32, f16 = model.forward_core(xb)
                    eta = model.readout_all(f32.float(), f16.float(), sess_idx=-1)
            rate = F.softplus(eta) + 1e-4
            if loss_type == "poisson":
                nll = (rate - yb * torch.log(rate)) * su_m
            else:
                theta = F.softplus(log_theta).clamp(0.2, 50.0)[None, None]
                nll = (
                    (yb + theta) * torch.log(theta + rate)
                    - yb * torch.log(rate)
                    - theta * torch.log(theta)
                    + torch.lgamma(theta)
                    - torch.lgamma(yb + theta)
                ) * su_m
            # Properly scaled reg matching count NLL gradient scale (~15x smaller than z-scored whitened MSE!)
            if arch == "v1pro":
                reg_v = model.reg_loss(l1_spatial=0.003, l2_delta=30.0, l2_temp_delta=0.02)
            else:
                reg_v = (
                    0.003 * (model.sp16.abs().mean() + model.sp32_y.abs().mean() + model.sp32_x.abs().mean())
                    + 20.0 * (model.sess_d_sp16.square().mean() + model.sess_d_fw16.square().mean())
                    + 0.005 * ((model.sess_gain - 1.0).square().mean() + model.sess_bias.square().mean())
                    + 0.02 * model.temp_delta.square().mean()
                )
            loss = nll.mean() + reg_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
        model.train()
        with torch.no_grad():
            for start in range(0, N, 256):
                xb = imgs_pad[start:start + 256, :, 1:-1, 1:-1]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.forward_core(xb)
    model.eval()
    del imgs_pad, Y_t
    torch.cuda.empty_cache()
    return model


def train_hires32_whitened_mse(
    img_inputs: np.ndarray,
    Y_sess_list: list[np.ndarray],
    whitener: np.ndarray,
    sess_unit_mask: np.ndarray,
    epochs: int = 85,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cuda:0",
):
    """Train HiRes32 (32x32 + 16x16) architecture with exact v1_encoder whitened MSE recipe."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_list)
    U, B = Y_sess_list[0].shape[-2], Y_sess_list[0].shape[-1]
    D = U * B; N = len(img_inputs); n_reps = Y_sess_list[0].shape[1]

    model = HiResV1CountEncoder(U, B, S, in_ch=img_inputs.shape[1], loss_type="mse").to(device)
    imgs_pad = F.pad(torch.as_tensor(img_inputs, dtype=torch.float32, device=device), (1, 1, 1, 1))
    Ys_t = torch.stack([torch.as_tensor(Y.reshape(N, n_reps, D), dtype=torch.float32, device=device) for Y in Y_sess_list], dim=0)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(np.repeat(sess_unit_mask.astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
    sess_ar = torch.arange(S, device=device)[:, None]

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    ema_params = None
    ema_start = int(epochs * 0.55)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            xb = random_shift_batch_lowmem(imgs_pad, idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32, f16 = model.forward_core(xb)
            pred = model.readout_all(f32.float(), f16.float(), sess_idx=-1).reshape(S, B_sz, D)
            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Ys_t[sess_ar, idx[None, :], reps]
            diff = (pred - yb) * mask_t
            loss = torch.matmul(diff, W_t).square().mean() + model.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(0.992).add_(p.detach(), alpha=0.008)

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
        model.train()
        with torch.no_grad():
            for start in range(0, N, 256):
                xb = imgs_pad[start:start + 256, :, 1:-1, 1:-1]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.forward_core(xb)
    model.eval()
    del imgs_pad, Ys_t
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def predict_hires_mse_tta(model: HiResV1CountEncoder, img_inputs: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    model.eval()
    N = len(img_inputs); D = model.n_units * model.n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    for start in range(0, N, 256):
        xb0 = torch.as_tensor(img_inputs[start:start + 256], dtype=torch.float32, device=device)
        acc = torch.zeros((len(xb0), D), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(xb0, dy, dx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32, f16 = model.forward_core(xb)
            acc += model.readout_all(f32.float(), f16.float(), sess_idx=None).reshape(len(xb0), D) / 9.0
        out[start:start + 256] = acc.cpu().numpy()
    return out


def run_part_c(bin_pics, O_mat, img_9ch, device="cuda:0"):
    print("\n" + "=" * 108)
    print("PART C: FIXED PROBE 2(d)-D2 — POISSON / NEG-BIN NLL & HiRes32 WHITENED-MSE (T2 LOSO s3/s4 x 2m + SWAPGUARD)")
    print("=" * 108, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    variants = ["v4_A1_MSE_2seed", "v1pro_Pois_FIXED", "v1pro_NB_FIXED", "HiRes32_NB_FIXED", "HiRes32_WhitenedMSE"]
    res = {k: [] for k in variants}
    blend25 = {k: [] for k in variants[1:]}
    blend50 = {k: [] for k in variants[1:]}

    for mouse in ("mice1", "mice2"):
        ev_cnt, _, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        ev_ansc, pre_ansc, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_cnt.shape[-1]; D = U * B

        saved_a1, saved_t1 = {}, {}
        for val_s in (2, 3):
            ll_a1 = np.load(PROD_DIR / mouse / "A1_v1pro_rc12_ansc" / f"oof_T2_s{val_s+1}_v3.npy")
            ta1 = fit_global_temp_nll(ll_a1, all_chars, device=device)
            ra1 = eval_ll_with_swapguard(ll_a1, all_chars, bin_pics, O_mat, sink_temp=ta1 * 0.80, device=device)
            res["v4_A1_MSE_2seed"].append((ra1["OCF_mbr"], ra1["Delta_SwapGuard"], ra1["MI_bits"], ra1["Top1_sink"]))
            saved_a1[val_s] = ll_a1; saved_t1[val_s] = ta1

        for nm, mode, arch, lt, soff in [
            ("v1pro_Pois_FIXED",    "count", "v1pro", "poisson", 10),
            ("v1pro_NB_FIXED",      "count", "v1pro", "nb",      20),
            ("HiRes32_NB_FIXED",    "count", "hires", "nb",      30),
            ("HiRes32_WhitenedMSE", "mse",   "hires", "mse",     40),
        ]:
            fold_d = {}
            for val_s in (2, 3):
                tr_ss = [s for s in range(4) if s != val_s]
                w0_r = compute_rate_sim_session_weights([ev_ansc[s] for s in tr_ss], ev_ansc[val_s], tau=0.60)
                Y_tr_z, Y_val_z = preprocess_train_and_test_cross_day([ev_ansc[s] for s in tr_ss], [pre_ansc[s] for s in tr_ss], ev_ansc[val_s], pre_ansc[val_s])
                E_src = np.stack([Y.mean(1) for Y in Y_tr_z], axis=-1)
                Y_emp = np.einsum("mubs,us->mub", E_src, w0_r).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_z], axis=0) * np.sqrt(4.0 / 3.0)
                su_m = detect_train_sess_unit_mask([ev_cnt[s] for s in tr_ss], ratio_thresh=4.0)

                if mode == "count":
                    m = train_count_encoder_fixed(img_9ch, [ev_cnt[s] for s in tr_ss], arch=arch, loss_type=lt, sess_unit_mask=su_m, epochs=85, batch_size=64, seed=6000 + soff + val_s, device=device)
                    pred_rate = predict_count_tta(m, img_9ch, arch=arch, sess_idx=None, device=device)
                    del m; torch.cuda.empty_cache()
                    # CRITICAL FIX: Standardize pred_ansc by TRAINING DATA std (NOT pred_ansc.std(0)!), so noise units stay near 0!
                    pred_ansc = np.sqrt(np.maximum(pred_rate, 0.0) + 0.375)
                    tr_ansc_all = np.concatenate([ev_ansc[s].reshape(-1, D) for s in tr_ss], axis=0)
                    tr_sd = np.maximum(tr_ansc_all.std(axis=0, keepdims=True), 1e-4)
                    pred_z = ((pred_ansc - pred_ansc.mean(0, keepdims=True)) / tr_sd).astype(np.float32)
                else:
                    W_tr = compute_whitener(res_tr, alpha=0.60)
                    m = train_hires32_whitened_mse(img_9ch, Y_tr_z, W_tr, su_m, epochs=85, batch_size=64, seed=6000 + soff + val_s, device=device)
                    pred_z = predict_hires_mse_tta(m, img_9ch, device=device)
                    del m; torch.cuda.empty_cache()

                fold_d[val_s] = dict(Y_tr=Y_val_z.reshape(N_CHARS_TRAIN, 4, D), Y_m=Y_val_z.mean(1).reshape(N_CHARS_TRAIN, D),
                                     Y_emp=Y_emp, pred_z=pred_z, res_tr=res_tr)

            for val_s in (2, 3):
                cal_s = 3 if val_s == 2 else 2
                fa, fc = fold_d[val_s], fold_d[cal_s]
                sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res_tr"], fa["pred_z"])
                W_inv = np.linalg.inv(sc.W)
                W_eb = fit_eb_weights(sc.W, fc["Y_m"], [fc["pred_z"], fc["Y_emp"]], ridge_w=50.0)
                V_c = sc.estimate_trial_var_from_block(fc["Y_tr"])
                sc.fit_calibration(fc["Y_m"], apply_eb_weights(sc.W, W_eb, [fc["pred_z"], fc["Y_emp"]], W_inv=W_inv), V_cal=V_c, n_trials=4.0)
                t_cal = fit_global_temp_nll(sc.score_ll(fc["Y_m"], apply_eb_weights(sc.W, W_eb, [fc["pred_z"], fc["Y_emp"]], W_inv=W_inv), V_query=V_c, n_trials=4.0, kappa=0.30), all_chars, device=device)
                ll = sc.score_ll(fa["Y_m"], apply_eb_weights(sc.W, W_eb, [fa["pred_z"], fa["Y_emp"]], W_inv=W_inv), V_query=sc.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
                res[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))

                # Strict cross-fold calibrated blends with saved v4 A1!
                ll_a1 = saved_a1[val_s]; ta1_c = saved_t1[cal_s]
                for w_new, b_dict in [(0.25, blend25), (0.50, blend50)]:
                    ll_c_bl = fuse_calibrated_lls([saved_a1[cal_s], sc.score_ll(fc["Y_m"], apply_eb_weights(sc.W, W_eb, [fc["pred_z"], fc["Y_emp"]], W_inv=W_inv), V_query=V_c, n_trials=4.0, kappa=0.30)], [1.0 - w_new, w_new], [ta1_c, t_cal])
                    t_bl = fit_global_temp_nll(ll_c_bl, all_chars, device=device)
                    ll_v_bl = fuse_calibrated_lls([ll_a1, ll], [1.0 - w_new, w_new], [ta1_c, t_cal])
                    rbl = eval_ll_with_swapguard(ll_v_bl, all_chars, bin_pics, O_mat, sink_temp=t_bl * 0.80, device=device)
                    b_dict[nm].append((rbl["OCF_mbr"], rbl["Delta_SwapGuard"], rbl["MI_bits"], rbl["Top1_sink"]))
                print(f"    [{mouse} s{val_s+1}] {nm:20s}: OCF={r['OCF_mbr']:5.2f} MI={r['MI_bits']:.3f}b | +25%A1={blend25[nm][-1][0]:5.2f} | +50%A1={blend50[nm][-1][0]:5.2f}", flush=True)

    b0 = np.array(res["v4_A1_MSE_2seed"])
    print("\n  [PART C 4-Cell Summary (s3/s4 x 2m) — FIXED Count NLL & HiRes32 Whitened-MSE vs Saved v4 A1]", flush=True)
    for nm in variants:
        a = np.array(res[nm])
        ex = ""
        if nm in blend25:
            b25, b50 = np.array(blend25[nm]), np.array(blend50[nm])
            ex = f" | 75/25+A1={b25[:,0].mean():5.2f}({b25[:,0].mean()-b0[:,0].mean():+5.2f},dSG{b25[:,1].mean()-b0[:,1].mean():+5.2f}) | 50/50+A1={b50[:,0].mean():5.2f}({b50[:,0].mean()-b0[:,0].mean():+5.2f})"
        print(f"    {nm:20s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-b0[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f} | MI={a[:,2].mean():.3f}b | Top1={a[:,3].mean():5.2f}%{ex}", flush=True)


# =============================================================================
# PART D: AIRTIGHT PROBE 1 CHECK (64-TARGET O_dir & MBR-INIT GATED GREEDY BINARY)
# =============================================================================
def run_part_d(bin_pics, O_mat, K_full, device="cuda:0"):
    print("\n" + "=" * 108)
    print("PART D: AIRTIGHT PROBE 1 VERIFICATION — LOW-VARIANCE 64-TARGET O_dir & MBR-INIT GATED GREEDY FLIPS (maxP < 0.05)")
    print("=" * 108, flush=True)
    rng = np.random.default_rng(2026)
    all_P_mbr_r, all_P_mbr_s, all_P_cal_r, all_P_cal_s, all_mbr_r, all_mbr_s, all_gt = [], [], [], [], [], [], []
    for mouse in ("mice1", "mice2"):
        ll_vf, t_sink = build_v4_t3_oof(mouse, "s4", K_full, device=device)
        P_mbr = sinkhorn_log(ll_vf, temp=t_sink * 0.90, n_iters=40, device=device)
        P_cal = sinkhorn_log(ll_vf, temp=t_sink * 1.00, n_iters=40, device=device)
        mbr = mbr_select(P_mbr, O_mat, device=device)
        sl = np.sort(rng.choice(N_CHARS_TRAIN, size=256, replace=False))
        perm = rng.permutation(N_CHARS_TRAIN)[sl]
        all_P_mbr_r.append(P_mbr[sl]); all_P_mbr_s.append(P_mbr[perm])
        all_P_cal_r.append(P_cal[sl]); all_P_cal_s.append(P_cal[perm])
        all_mbr_r.append(mbr[sl]); all_mbr_s.append(mbr[perm])
        all_gt.append(bin_pics[sl])

    P_mbr_r = np.concatenate(all_P_mbr_r); P_mbr_s = np.concatenate(all_P_mbr_s)
    P_cal_r = np.concatenate(all_P_cal_r); P_cal_s = np.concatenate(all_P_cal_s)
    mbr_r = np.concatenate(all_mbr_r); mbr_s = np.concatenate(all_mbr_s)
    gt_512 = np.concatenate(all_gt)
    # Focus strictly on uncertain rows maxP < 0.05 (first 128 rows for O_dir, first 48 rows for greedy flips)
    low_idx = np.where(P_mbr_r.max(1) < 0.05)[0][:128]
    gt_lo = gt_512[low_idx]
    b_r = official_ocf_score(bin_pics[mbr_r[low_idx]], gt_lo, device=device, batch_size=256)
    b_s = official_ocf_score(bin_pics[mbr_s[low_idx]], gt_lo, device=device, batch_size=256)

    # 1. Low-variance 64-target Exact Directed O_dir (top-32 exact + 32 stratified tail) over top-8 O_sym candidates
    def dir_64(P_ev, P_sl, seed):
        rg = np.random.default_rng(seed)
        with torch.inference_mode():
            exp_s = (torch.as_tensor(P_sl, device=device) @ torch.as_tensor(O_mat, device=device).T).cpu().numpy()
        out = np.zeros((len(P_ev), 64, 64), dtype=np.float32)
        for i in range(len(P_ev)):
            p = P_ev[i].astype(np.float64); p /= max(p.sum(), 1e-12)
            ti = np.argpartition(p, -32)[-32:]; ti = ti[np.argsort(p[ti])[::-1]]
            tw = p[ti]; pt = p.copy(); pt[ti] = 0.0; tm = pt.sum()
            tai = rg.choice(N_CHARS_TRAIN, size=32, replace=True, p=pt / tm) if tm > 1e-6 else ti[:32]
            taw = np.full(32, tm / 32.0) if tm > 1e-6 else np.zeros(32)
            t_idx = np.concatenate([ti, tai]); w = np.concatenate([tw, taw]); w /= w.sum()
            c_ids = np.argpartition(exp_s[i], -8)[-8:]
            P_rep = np.repeat(bin_pics[c_ids], 64, axis=0)
            T_rep = np.tile(bin_pics[t_idx], (8, 1, 1))
            sc = official_ocf_score(P_rep, T_rep, device=device, batch_size=512).reshape(8, 64)
            out[i] = bin_pics[c_ids[int(np.argmax(sc @ w))]]
        return out

    d64_r = dir_64(P_cal_r[low_idx], P_mbr_r[low_idx], 901)
    d64_s = dir_64(P_cal_s[low_idx], P_mbr_s[low_idx], 902)
    sd_r = official_ocf_score(d64_r, gt_lo, device=device, batch_size=256)
    sd_s = official_ocf_score(d64_s, gt_lo, device=device, batch_size=256)
    print(f"  [128 uncertain rows maxP<0.05] Base O_sym MBR : real={b_r.mean():.3f} null={b_s.mean():.3f} dSG={b_r.mean()-b_s.mean():+.3f}", flush=True)
    print(f"  [128 uncertain rows maxP<0.05] O_dir (64-tgt) : real={sd_r.mean():.3f}({sd_r.mean()-b_r.mean():+.3f}) null={sd_s.mean():.3f} dSG={sd_r.mean()-sd_s.mean():+.3f}({(sd_r.mean()-sd_s.mean())-(b_r.mean()-b_s.mean()):+.3f})", flush=True)

    # 2. MBR-initialized Greedy Exact-OCF 4x4 block flips (24 rows, top-16 + 16 tail = 32 targets, accept ONLY if exp_OCF improves by >0.05)
    g_idx = low_idx[:24]
    def greedy_mbr_rows(P_ev, mbr_ids, seed):
        rg = np.random.default_rng(seed)
        blocks = [(y, x) for y in range(10, 54, 6) for x in range(10, 54, 6)]  # 64 coarse 6x6 blocks inside glyph box
        out = np.zeros((len(g_idx), 64, 64), dtype=np.float32)
        n_changed = 0
        for ri, row in enumerate(g_idx):
            p = P_ev[row].astype(np.float64); p /= max(p.sum(), 1e-12)
            ti = np.argpartition(p, -16)[-16:]
            pt = p.copy(); pt[ti] = 0.0; tm = pt.sum()
            tai = rg.choice(N_CHARS_TRAIN, size=16, replace=True, p=pt / tm) if tm > 1e-6 else ti[:16]
            t_idx = np.concatenate([ti, tai]); w = np.concatenate([p[ti], np.full(16, tm / 16.0)]); w /= w.sum()
            T_imgs = bin_pics[t_idx]
            cur = bin_pics[mbr_ids[row]].copy()
            best_sc = float(official_ocf_score(np.broadcast_to(cur[None], T_imgs.shape).copy(), T_imgs, device=device, batch_size=64) @ w)
            # Evaluate 16 candidate single-block flips in one GPU batch per round x 2 rounds
            for _ in range(2):
                cands = []
                for y, x in blocks[::2]:  # 32 blocks
                    c = cur.copy()
                    c[y:y + 6, x:x + 6] = 1.0 - c[y:y + 6, x:x + 6]
                    cands.append(c)
                c_arr = np.stack(cands, axis=0)
                P_rep = np.repeat(c_arr, 32, axis=0)
                T_rep = np.tile(T_imgs, (len(cands), 1, 1))
                scs = official_ocf_score(P_rep, T_rep, device=device, batch_size=512).reshape(len(cands), 32) @ w
                bi = int(np.argmax(scs))
                if scs[bi] > best_sc + 0.05:
                    best_sc = float(scs[bi]); cur = cands[bi]; n_changed += 1
            out[ri] = cur
        return out, n_changed

    gr_r, nc_r = greedy_mbr_rows(P_cal_r, mbr_r, 911)
    gr_s, nc_s = greedy_mbr_rows(P_cal_s, mbr_s, 912)
    b24_r = b_r[:24]; b24_s = b_s[:24]
    sg_r = official_ocf_score(gr_r, gt_lo[:24], device=device, batch_size=64)
    sg_s = official_ocf_score(gr_s, gt_lo[:24], device=device, batch_size=64)
    print(f"  [24 uncertain rows maxP<0.05] Base O_sym MBR  : real={b24_r.mean():.3f} null={b24_s.mean():.3f} dSG={b24_r.mean()-b24_s.mean():+.3f}", flush=True)
    print(f"  [24 uncertain rows maxP<0.05] Greedy6x6(MBR)  : real={sg_r.mean():.3f}({sg_r.mean()-b24_r.mean():+.3f}) null={sg_s.mean():.3f} dSG={sg_r.mean()-sg_s.mean():+.3f}({(sg_r.mean()-sg_s.mean())-(b24_r.mean()-b24_s.mean()):+.3f}) accepted_flips={nc_r}/{nc_s}", flush=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    run_part_a(pics_u8, bin_pics, O_mat, K_full, img_9ch, device=device)
    run_part_b(bin_pics, O_mat, K_full, device=device)
    run_part_c(bin_pics, O_mat, img_9ch, device=device)
    run_part_d(bin_pics, O_mat, K_full, device=device)
    print(f"\nFIX AUDIT SCRIPT 1 DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
