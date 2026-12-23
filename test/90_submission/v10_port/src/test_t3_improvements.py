"""Full 8-Block (s1,s2,s3,s4 x mice1,mice2) Task 3 Single-Trial Zero-Leakage Benchmark + SwapGuard.

Tests 4 concrete principled hypotheses on single-trial (rep=0..2 -> rep=3) decoding:
  1. Exact per-session noise variance V_s (instead of 4-session average V_base)
  2. Per-unit rate-similarity weighted `oth_s` (rejecting corrupted mice2 s4 u56/u23 when predicting s1..s3!)
  3. Exact Bayesian marginalized multiplicative trial-gain (`gain_sigma > 0`) & Student-t (`robust_df`)
  4. Orthogonal 4th Paradigm: Gain-Invariant Poisson Likelihood on raw single-trial spike counts
     (zero extra training! Uses predicted + empirical non-negative firing rates in 12 raised-cosine bins
      AND 6 physiological windows [40-60, 60-80, 80-100, 100-130, 130-170, 170-250ms]!).
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from v1_encoder import build_image_inputs, compute_whitener, predict_encoder_tta, train_v1_encoder
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)


def gain_invariant_poisson_ll(counts: np.ndarray, rates: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact Gain-Invariant Multinomial/Poisson Log-Likelihood:
        LL(x, mu) = sum_j w_j x_j log(mu_j) - (sum_j w_j x_j) * log(sum_j w_j mu_j)
    Invariantly maximizes out per-trial global arousal gain g > 0 in closed form!
    """
    x = np.maximum(counts.astype(np.float64), 0.0)
    mu = np.maximum(rates.astype(np.float64), 1e-3)
    w = np.maximum(weights.astype(np.float64), 0.0)[None, :]
    xw = x * w
    muw = mu * w
    t1 = xw @ np.log(mu).T
    t2 = xw.sum(axis=1, keepdims=True) * np.log(np.maximum(muw.sum(axis=1), 1e-8))[None, :]
    return (t1 - t2).astype(np.float32)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    print("=" * 96)
    print("FULL 8-BLOCK TASK 3 SINGLE-TRIAL BENCHMARK (rep=0..2 -> rep=3) + GAIN-INV POISSON + SWAPGUARD")
    print("=" * 96, flush=True)

    totals = {}

    for mouse in ["mice1", "mice2"]:
        ev_ansc, pre_ansc, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_raw, pre_raw, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        B = ev_ansc.shape[-1]
        D = U * B
        su_mask = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)

        # Preprocess Anscombe (A1) & Raw (A2) strictly leak-free (fit on rep=0..2 -> apply to rep=3)
        Y_tr_a, Y_te_a = [], []
        Y_tr_r, Y_te_r = [], []
        for s in range(4):
            tra, tea = preprocess_train_and_test_same_session(ev_ansc[s, :, :3], pre_ansc[s, :, :3], ev_ansc[s, :, 3:4], pre_ansc[s, :, 3:4])
            Y_tr_a.append(tra); Y_te_a.append(tea[:, 0].reshape(N_CHARS_TRAIN, D))
            trr, ter = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_r.append(trr); Y_te_r.append(ter[:, 0].reshape(N_CHARS_TRAIN, D))

        res_a = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_a], axis=0) * np.sqrt(3.0 / 2.0)
        W_a = compute_whitener(res_a, alpha=0.60)
        res_r = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_r], axis=0) * np.sqrt(3.0 / 2.0)
        W_r = compute_whitener(res_r, alpha=0.60)

        # Train 2-seed A1 (Anscombe) + 2-seed A2 (Raw counts!)
        preds_a = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_r = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(2):
            ma = train_v1_encoder(img_9ch, Y_tr_a, all_chars, W_a, U, B, epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True, sess_unit_mask=su_mask, seed=7100 + sd, device=device)
            for s in range(4):
                preds_a[s] += predict_encoder_tta(ma, img_9ch, sess_idx=s, tta_shifts=True, device=device) / 2.0
            del ma; torch.cuda.empty_cache()

            mr = train_v1_encoder(img_9ch, Y_tr_r, all_chars, W_r, U, B, epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True, sess_unit_mask=su_mask, seed=7200 + sd, device=device)
            for s in range(4):
                preds_r[s] += predict_encoder_tta(mr, img_9ch, sess_idx=s, tta_shifts=True, device=device) / 2.0
            del mr; torch.cuda.empty_cache()

        # Precompute per-session exact within-session noise variance V_s and rate-sim weights for oth_s!
        sc_a = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_a, preds_a.mean(axis=0))
        V_sess_a = [sc_a.estimate_trial_var_from_block(Y_tr_a[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

        # Also convert raw-count predictions preds_r back into NON-NEGATIVE physical firing-rate space for Gain-Invariant Poisson!
        # Map z-scored raw preds back via each session's raw mean & std!
        rates_pred_phys = []
        emp_raw_phys = []
        w_pois = []
        for s in range(4):
            tr_raw_3 = ev_raw[s, :, :3]  # (2748, 3, U, B)
            mu_raw = tr_raw_3.mean(axis=(0, 1)).reshape(1, D)
            sd_raw = np.maximum(tr_raw_3.std(axis=(0, 1)).reshape(1, D), 1e-6)
            # Combine predicted physical rate + same-sess + other-sess empirical rates (all strictly from rep=0..2!)
            r_enc = np.maximum(preds_r[s] * sd_raw + mu_raw, 0.005)
            r_same = tr_raw_3.mean(axis=1).reshape(N_CHARS_TRAIN, D)
            # Rate-sim weighted other sessions in physical units (scaled to session s mean rate!)
            oth_ss = [os for os in range(4) if os != s]
            w_rs = compute_rate_sim_session_weights([ev_raw[os, :, :3] for os in oth_ss], ev_raw[s, :, :3], tau=0.60)  # (U, 3)
            E_oth_raw = np.stack([
                (ev_raw[os, :, :3].mean(axis=1) / np.maximum(ev_raw[os, :, :3].mean(axis=(0, 1))[None, :, :], 0.02)) * np.maximum(ev_raw[s, :, :3].mean(axis=(0, 1))[None, :, :], 0.02)
                for os in oth_ss
            ], axis=-1)  # (2748, U, B, 3)
            r_oth = np.einsum("mubs,us->mub", E_oth_raw, w_rs).reshape(N_CHARS_TRAIN, D)
            r_comb = np.maximum(0.60 * r_enc + 0.25 * r_same + 0.15 * r_oth, 0.005)
            rates_pred_phys.append(r_comb)
            emp_raw_phys.append(ev_raw[s, :, 3].reshape(N_CHARS_TRAIN, D))
            # Feature reliability weight (strictly from rep=0..2 correlation between r_enc and r_same -> zero leakage onto rep=3!)
            pc = r_enc - r_enc.mean(axis=0, keepdims=True)
            oc = r_same - r_same.mean(axis=0, keepdims=True)
            corr = (pc * oc).sum(axis=0) / np.sqrt(np.maximum((pc ** 2).sum(axis=0) * (oc ** 2).sum(axis=0), 1e-8))
            w_pois.append(np.power(np.clip(corr, 0.0, 1.0), 0.5).astype(np.float32))

        # Leave-one-session-out calibration across ALL 4 sessions (cal on 3 sessions -> eval on 4th)!
        print(f"\n=== {mouse.upper()} (ALL 4 SESSIONS s1..s4, ZERO LEAKAGE) ===", flush=True)
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            # Build uniform oth_s vs rate-sim oth_s
            def get_sources(s_idx, use_rate_oth: bool):
                same_s = Y_tr_a[s_idx].mean(axis=1).reshape(N_CHARS_TRAIN, D)
                oth_ss = [os for os in range(4) if os != s_idx]
                if not use_rate_oth:
                    oth_s = np.mean([Y_tr_a[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in oth_ss], axis=0)
                else:
                    w_rs = compute_rate_sim_session_weights([ev_raw[os, :, :3] for os in oth_ss], ev_raw[s_idx, :, :3], tau=0.60)
                    E_s = np.stack([Y_tr_a[os].mean(axis=1) for os in oth_ss], axis=-1)
                    oth_s = np.einsum("mubs,us->mub", E_s, w_rs).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                return [preds_a[s_idx], same_s, oth_s]

            # Fit calibration for uniform oth_s (baseline) and rate-sim oth_s!
            res_variants = {}
            for use_rs in [False, True]:
                sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_a, preds_a.mean(axis=0))
                Y_c = np.concatenate([Y_te_a[cs] for cs in cal_ss], axis=0)
                srcs_c = [np.concatenate([get_sources(cs, use_rs)[k] for cs in cal_ss], axis=0) for k in range(3)]
                W_eb = fit_eb_weights(sc.W, Y_c, srcs_c, ridge_w=100.0)
                Mu_c = apply_eb_weights(sc.W, W_eb, srcs_c)
                sc.fit_calibration(Y_c, Mu_c, n_trials=1.0)
                Mu_v = apply_eb_weights(sc.W, W_eb, get_sources(val_s, use_rs))

                if not use_rs:
                    # 0. Baseline (V_base, uniform oth, gain=0)
                    t_c = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te_a[cs], apply_eb_weights(sc.W, W_eb, get_sources(cs, False)), n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                    ll0 = sc.score_ll(Y_te_a[val_s], Mu_v, n_trials=1.0, kappa=0.5)
                    res_variants["0_Base(Vbase,unifOth)"] = (ll0, t_c)
                    # 1. Exact per-session V_s!
                    t_vs = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te_a[cs], apply_eb_weights(sc.W, W_eb, get_sources(cs, False)), V_query=V_sess_a[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                    ll_vs = sc.score_ll(Y_te_a[val_s], Mu_v, V_query=V_sess_a[val_s], n_trials=1.0, kappa=0.5)
                    res_variants["1_+ExactSessVar(V_s)"] = (ll_vs, t_vs)
                else:
                    # 2. +RateSim oth_s + Exact V_s
                    t_rs = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te_a[cs], apply_eb_weights(sc.W, W_eb, get_sources(cs, True)), V_query=V_sess_a[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                    ll_rs = sc.score_ll(Y_te_a[val_s], Mu_v, V_query=V_sess_a[val_s], n_trials=1.0, kappa=0.5)
                    res_variants["2_+RateSimOth+V_s"] = (ll_rs, t_rs)
                    # 3. +Bayesian Gain Marginalization (sigma_g = 0.25, 0.40) & Student-t (df=30)
                    for lbl, gs, df in [
                        ("3a_+BayGain(0.25)", 0.25, None),
                        ("3b_+BayGain(0.40)", 0.40, None),
                        ("3c_+BayGain(0.30)+t30", 0.30, 30.0),
                    ]:
                        t_g = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te_a[cs], apply_eb_weights(sc.W, W_eb, get_sources(cs, True)), V_query=V_sess_a[cs], n_trials=1.0, kappa=0.5, gain_sigma=gs, robust_df=df), all_chars, device=device) for cs in cal_ss]))
                        ll_g = sc.score_ll(Y_te_a[val_s], Mu_v, V_query=V_sess_a[val_s], n_trials=1.0, kappa=0.5, gain_sigma=gs, robust_df=df)
                        res_variants[lbl] = (ll_g, t_g)
                    # 4. Orthogonal Gain-Invariant Poisson alone & fused with Gaussian (0.80 Gauss + 0.20 Pois)!
                    t_p = float(np.mean([fit_global_temp_nll(gain_invariant_poisson_ll(emp_raw_phys[cs], rates_pred_phys[cs], w_pois[cs]), all_chars, device=device) for cs in cal_ss]))
                    ll_p = gain_invariant_poisson_ll(emp_raw_phys[val_s], rates_pred_phys[val_s], w_pois[val_s])
                    res_variants["4a_GainInvPois_Only"] = (ll_p, t_p)
                    # Fuse calibrated Gaussian + GainInvPois (fit post-temp on cal_ss!)
                    cal_f_ts = []
                    for cs in cal_ss:
                        lg_c = sc.score_ll(Y_te_a[cs], apply_eb_weights(sc.W, W_eb, get_sources(cs, True)), V_query=V_sess_a[cs], n_trials=1.0, kappa=0.5)
                        lp_c = gain_invariant_poisson_ll(emp_raw_phys[cs], rates_pred_phys[cs], w_pois[cs])
                        cal_f_ts.append(fit_global_temp_nll(fuse_calibrated_lls([lg_c, lp_c], [0.80, 0.20], [t_rs, t_p]), all_chars, device=device))
                    ll_fp = fuse_calibrated_lls([ll_rs, ll_p], [0.80, 0.20], [t_rs, t_p])
                    res_variants["4b_Gauss+20%GainPois"] = (ll_fp, float(np.mean(cal_f_ts)))

            print(f"  [{mouse} s{val_s+1}]", flush=True)
            for vn, (ll_v, tv) in res_variants.items():
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=tv * 0.90, device=device)
                totals.setdefault(vn, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))
                print(f"    {vn:23s}: MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:5.1f}% OCF={r['OCF_mbr']:5.2f} (dSG={r['Delta_SwapGuard']:+5.2f})", flush=True)

    print("\n" + "=" * 96)
    print("8-BLOCK TASK 3 SUMMARY (s1..s4 x mice1,mice2)")
    print("=" * 96)
    for vn, rows in totals.items():
        ocfs = [x[0] for x in rows]; dsgs = [x[1] for x in rows]; mis = [x[2] for x in rows]
        print(f"  {vn:23s}: ALL-8 OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | "
              f"m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}")
    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
