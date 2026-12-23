"""Strict Zero-Leakage Validation of:
1. Exact Bayesian Marginalized Trial-Gain Likelihood (Sherman-Morrison, gain_sigma > 0)
2. Per-Trial vs Mean-Trial Likelihood + Heavy-Tail Student-t (Task 2 & Task 3)
3. Label-Free Global Retinotopic Shift Search + Soft-Sinkhorn EM Cross-Day Adaptation (Task 2 LOSO s3 & s4)
4. Mandatory SwapGuard Verification of EM Adaptation (shuffled spikes MUST NOT hallucinate OCF!).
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
    zscore_session,
)
from v1_encoder import (
    build_image_inputs,
    compute_whitener,
    optimal_eb_templates,
    predict_encoder_tta,
    train_v1_encoder,
)
from session_adapt import run_soft_sinkhorn_em_adapt
from run_wave1_clean import detect_anomalous_units_mask, search_label_free_shift


def main():
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    img_inputs = build_image_inputs(pics_u8, use_gabor=True)
    all_chars = np.arange(N_CHARS_TRAIN)

    for mouse in ["mice1", "mice2"]:
        print(f"\n{'='*90}\nWAVE-2 DEEP PHYSICS BENCHMARK: {mouse.upper()} (rc12+Gabor+PreCond, 2 seeds)\n{'='*90}", flush=True)
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        ev_z = np.stack([zscore_session(ev_raw[s])[0] for s in range(4)], axis=0)
        pre_z = np.stack([zscore_session(pre_raw[s])[0] for s in range(4)], axis=0)

        # ---- PART A: TASK 2 LOSO (s3 & s4) — Shift Search + Bayesian Gain + Soft-Sinkhorn EM ----
        from siclink_core import fit_apply_causal_pre_cond
        folds = {}
        for val_s in [2, 3]:
            tr_ss = [s for s in range(4) if s != val_s]
            res_pc = np.concatenate([(ev_z[s] - ev_z[s].mean(axis=1, keepdims=True)).reshape(-1, U, B) for s in tr_ss], axis=0)
            pre_pc = np.concatenate([pre_z[s].reshape(-1, U, 2) for s in tr_ss], axis=0)
            Y_tr = [zscore_session(fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[s].reshape(-1, U, B), pre_z[s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B))[0] for s in tr_ss]
            Y_val = zscore_session(fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[val_s].reshape(-1, U, B), pre_z[val_s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B))[0]
            u_w = detect_anomalous_units_mask([ev_raw[s] for s in tr_ss], ev_raw[val_s])
            u_mask_d = np.repeat(u_w, B).astype(np.float32)
            res_t2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_t2 = compute_whitener(res_t2, alpha=0.60)

            models = [
                train_v1_encoder(
                    img_inputs, Y_tr, all_chars, W_t2, U, B,
                    epochs=90, batch_size=64, temp_rank=6, per_unit_temp=True,
                    l1_spatial=0.05, l2_delta=500.0, seed=700 + val_s * 10 + sd, device=device,
                )
                for sd in range(2)
            ]
            Y_val_trials = Y_val.reshape(N_CHARS_TRAIN, 4, D) * u_mask_d[None, None, :]
            Y_val_mean = Y_val_trials.mean(axis=1)
            Y_emp_tr = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr], axis=0) * u_mask_d[None, :]
            pred_sh0 = sum(predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, device=device) for m in models) / len(models)
            pred_sh0 *= u_mask_d[None, :]

            # Label-free global shift search on {-4..4}^2
            sc_tmp = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t2 * u_mask_d[None, :], pred_sh0)
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_trials)
            sh = search_label_free_shift(models, img_inputs, Y_val_mean, sc_tmp, V_tmp, n_trials=4.0, max_shift=4, device=device)
            pred_sh = sum(predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, global_shift=sh, device=device) for m in models) / len(models)
            pred_sh *= u_mask_d[None, :]

            folds[val_s] = {
                "models": models, "Y_val_trials": Y_val_trials, "Y_val_mean": Y_val_mean,
                "Y_emp_tr": Y_emp_tr, "pred_sh0": pred_sh0, "pred_sh": pred_sh,
                "res_t2": res_t2 * u_mask_d[None, :], "W_t2": W_t2, "u_mask_d": u_mask_d, "shift": sh,
            }

        for val_s, cal_s in [(2, 3), (3, 2)]:
            fa, ca = folds[val_s], folds[cal_s]
            sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(fa["res_t2"], fa["pred_sh"])

            def make_eb(pred_arr):
                return optimal_eb_templates(pred_arr, [fa["Y_emp_tr"]], sc, ca["Y_val_mean"], ca["pred_sh"], [ca["Y_emp_tr"]], ridge_w=50.0)

            Mu_cal = optimal_eb_templates(ca["pred_sh"], [ca["Y_emp_tr"]], sc, ca["Y_val_mean"], ca["pred_sh"], [ca["Y_emp_tr"]], ridge_w=50.0)
            sc.fit_calibration(ca["Y_val_mean"], Mu_cal, V_cal=sc.estimate_trial_var_from_block(ca["Y_val_trials"]), n_trials=4.0)
            V_val = sc.estimate_trial_var_from_block(fa["Y_val_trials"])

            # 1) Baseline (no shift, no gain, no EM)
            Mu0 = make_eb(fa["pred_sh0"])
            ll0 = sc.score_ll(fa["Y_val_mean"], Mu0, V_query=V_val, n_trials=4.0, kappa=0.5)
            r0 = eval_ll_with_swapguard(ll0, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] 0. Base (sh=(0,0)):    MI={r0['MI_bits']:.3f}b Top1={r0['Top1_sink']:.1f}% OCF={r0['OCF_mbr']:.2f} (dSG={r0['Delta_SwapGuard']:+.2f})", flush=True)

            # 2) + Label-free shift search
            Mu_sh = make_eb(fa["pred_sh"])
            ll_sh = sc.score_ll(fa["Y_val_mean"], Mu_sh, V_query=V_val, n_trials=4.0, kappa=0.5)
            r_sh = eval_ll_with_swapguard(ll_sh, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] 1. +Shift {fa['shift']}:    MI={r_sh['MI_bits']:.3f}b Top1={r_sh['Top1_sink']:.1f}% OCF={r_sh['OCF_mbr']:.2f} (dSG={r_sh['Delta_SwapGuard']:+.2f})", flush=True)

            # 3) + Exact Bayesian Marginalized Trial-Gain (Sherman-Morrison, sigma_g=0.35, mean-trial & per-trial!)
            for sg in [0.25, 0.40]:
                ll_g = sc.score_ll(fa["Y_val_mean"], Mu_sh, V_query=V_val, n_trials=4.0, kappa=0.5, gain_sigma=sg)
                rg = eval_ll_with_swapguard(ll_g, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
                ll_ptg = sum(sc.score_ll(fa["Y_val_trials"][:, k], Mu_sh, V_query=V_val, n_trials=1.0, kappa=0.5, gain_sigma=sg) for k in range(4))
                rpt = eval_ll_with_swapguard(ll_ptg, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
                print(f"  [{mouse} T2 s{val_s+1}] 2. +Gain(sg={sg:.2f}):   mean: MI={rg['MI_bits']:.3f}b OCF={rg['OCF_mbr']:.2f} | per-tr: MI={rpt['MI_bits']:.3f}b OCF={rpt['OCF_mbr']:.2f}", flush=True)

            # 4) + Soft-Sinkhorn EM Session Adaptation (rounds = 2, 5, 8; l2_pull = 15.0 & 30.0)
            for l2p, n_rd in [(30.0, 2), (20.0, 4), (15.0, 6)]:
                t_em = time.time()
                ll_em, _ = run_soft_sinkhorn_em_adapt(
                    fa["models"], img_inputs, fa["Y_val_trials"], fa["Y_emp_tr"],
                    sc, make_eb, fa["W_t2"], global_shift=fa["shift"], u_mask_d=fa["u_mask_d"],
                    n_rounds=n_rd, temp_em=4.0, l2_pull=l2p, kappa=0.5, device=device,
                )
                rem = eval_ll_with_swapguard(ll_em, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
                print(f"  [{mouse} T2 s{val_s+1}] 3. +EM(r={n_rd},l2={l2p:.0f}): MI={rem['MI_bits']:.3f}b Top1={rem['Top1_sink']:.1f}% OCF={rem['OCF_mbr']:.2f} (dSG={rem['Delta_SwapGuard']:+.2f}) [{time.time()-t_em:.1f}s]", flush=True)

            # 5) MANDATORY SWAPGUARD AUDIT ON EM ADAPTATION (run EM on shuffled target trials -> must stay at chance!)
            rng = np.random.default_rng(999)
            Y_shuf = fa["Y_val_trials"][rng.permutation(N_CHARS_TRAIN)]
            ll_em_swap, _ = run_soft_sinkhorn_em_adapt(
                fa["models"], img_inputs, Y_shuf, fa["Y_emp_tr"],
                sc, make_eb, fa["W_t2"], global_shift=fa["shift"], u_mask_d=fa["u_mask_d"],
                n_rounds=4, temp_em=4.0, l2_pull=20.0, kappa=0.5, device=device,
            )
            r_ems = eval_ll_with_swapguard(ll_em_swap, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] 4. EM-SwapGuard NULL: MI={r_ems['MI_bits']:.3f}b Top1={r_ems['Top1_sink']:.2f}% OCF={r_ems['OCF_mbr']:.2f} (expect ~12.0, MI~0.0!)", flush=True)

        for val_s in [2, 3]:
            for m in folds[val_s]["models"]:
                del m
        torch.cuda.empty_cache()

        # ---- PART B: TASK 3 (1-trial rep=3) — Exact Bayesian Marginalized Trial-Gain & Student-t! ----
        Y_tr_t3, Y_val_t3 = [], []
        for s in range(4):
            tr_z3, mu_z3, sd_z3 = zscore_session(ev_raw[s, :, :3])
            te_z1 = ((ev_raw[s, :, 3:4] - mu_z3) / sd_z3).astype(np.float32)
            Y_tr_t3.append(tr_z3)
            Y_val_t3.append(te_z1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_t3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t3], axis=0) * np.sqrt(3.0 / 2.0)
        W_t3 = compute_whitener(res_t3, alpha=0.60)
        preds_t3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(2):
            m = train_v1_encoder(img_inputs, Y_tr_t3, all_chars, W_t3, U, B, epochs=90, batch_size=64, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, seed=800 + sd, device=device)
            for s in range(4):
                preds_t3[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / 2.0
            del m
            torch.cuda.empty_cache()
        sc3 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t3, preds_t3.mean(axis=0))
        same_cal = np.concatenate([Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D) for s in (0, 1)], axis=0)
        oth_cal = np.concatenate([np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0) for s in (0, 1)], axis=0)
        enc_cal = np.concatenate([preds_t3[0], preds_t3[1]], axis=0)
        Y_cal3 = np.concatenate([Y_val_t3[0], Y_val_t3[1]], axis=0)
        Mu_cal3 = optimal_eb_templates(enc_cal, [same_cal, oth_cal], sc3, Y_cal3, enc_cal, [same_cal, oth_cal], ridge_w=100.0)
        sc3.fit_calibration(Y_cal3, Mu_cal3, n_trials=1.0)
        for s in [2, 3]:
            same_s = Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
            oth_s = np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0)
            Mu_s = optimal_eb_templates(preds_t3[s], [same_s, oth_s], sc3, Y_cal3, enc_cal, [same_cal, oth_cal], ridge_w=100.0)
            for lbl, gs, df in [("Base(g=0)", 0.0, None), ("BayGain(0.30)", 0.30, None), ("BayGain(0.45)", 0.45, None), ("BayGain(0.60)", 0.60, None), ("BayGain(0.45)+t20", 0.45, 20.0)]:
                ll = sc3.score_ll(Y_val_t3[s], Mu_s, n_trials=1.0, kappa=0.5, use_calibration=True, gain_sigma=gs, robust_df=df)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=1.5, device=device)
                print(f"  [{mouse} T3 s{s+1}] {lbl:18s}: MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:.1f}% OCF={r['OCF_mbr']:.2f} (dSG={r['Delta_SwapGuard']:+.2f})", flush=True)


if __name__ == "__main__":
    main()
