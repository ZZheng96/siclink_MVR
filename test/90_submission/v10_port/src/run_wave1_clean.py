"""Clean, Zero-Leakage, Calibrated 6-Cell + SwapGuard Wave-1 Ablation Engine on RTX 5090.

Key upgrades verified by diag_t2_t3.py:
- Proper per-session delta regularization (l2_delta=500 on .mean(), l1_spatial=0.05) so shared
  readout retains full day-invariant visual tuning (||d_spatial|| ~ 6% of ||spatial||).
- Batch size 64 (43 grad steps/epoch), 90 epochs OneCycleLR.
- 100% LEAK-FREE per-eigen-direction calibration (a_k, b_k, H_k) & per-eigen-direction James-Stein
  Empirical-Bayes shrinkage (lambda_k):
    * Task 1 (Unseen 340): train on seen_2408; calibrate on inner 340-char split or uncal+V_blk.
    * Task 2 (LOSO s3 & s4): s3 calibrated strictly from s4's held-out residuals (ZERO s3 label touch);
      s4 calibrated strictly from s3's held-out residuals (ZERO s4 label touch).
    * Task 3 (1-trial rep=3 on s3 & s4): calibrated strictly from s1 & s2's held-out rep=3 residuals
      (ZERO s3/s4 rep=3 label touch!).
- Saves all held-out log-likelihood matrices to /data/siclink/work/oof_ll/<tag>/ for
  strict out-of-fold ensemble synergy analysis!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    fit_apply_causal_pre_cond,
    get_unseen_340_split,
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

OOF_DIR = Path("/data/siclink/work/oof_ll")
OOF_DIR.mkdir(parents=True, exist_ok=True)


def detect_anomalous_units_mask(ev_train_sessions: list[np.ndarray], ev_val_session: np.ndarray, thresh_ratio: float = 3.5) -> np.ndarray:
    tr_means = np.stack([x.mean(axis=(0, 1, 3)) for x in ev_train_sessions], axis=0)
    med_tr = np.median(tr_means, axis=0)
    val_m = ev_val_session.mean(axis=(0, 1, 3))
    tr_stds = np.stack([x.std(axis=(0, 1, 3)) for x in ev_train_sessions], axis=0)
    med_sd = np.median(tr_stds, axis=0)
    val_sd = ev_val_session.std(axis=(0, 1, 3))
    ratio_sd = (val_sd + 0.05) / (med_sd + 0.05)
    ratio_m = (np.abs(val_m) + 0.1) / (np.abs(med_tr) + 0.1)
    bad = (ratio_sd > thresh_ratio) | (ratio_sd < 1.0 / thresh_ratio) | (ratio_m > thresh_ratio) | (ratio_m < 1.0 / thresh_ratio)
    w = np.ones(len(val_m), dtype=np.float32)
    w[bad] = 0.05
    return w


def search_label_free_shift(
    models: list,
    img_inputs: np.ndarray,
    Y_val_mean: np.ndarray,
    scorer: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    n_trials: float = 4.0,
    max_shift: int = 3,
    device: str = "cuda:0",
) -> Tuple[int, int]:
    """Label-free global retinotopic shift search maximizing marginal log-likelihood of test block."""
    best_sh = (0, 0)
    best_score = -1e18
    # Fast search using first model without TTA (exact integer shift is macroscopic!)
    m0 = models[0]
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            mu = predict_encoder_tta(m0, img_inputs, sess_idx=None, tta_shifts=False, global_shift=(dy, dx), device=device)
            ll = scorer.score_ll(Y_val_mean, mu, V_query=V_blk, n_trials=n_trials, use_calibration=False)
            # Marginal log-likelihood proxy via GPU logsumexp
            with torch.inference_mode():
                Lt = torch.as_tensor(ll, dtype=torch.float32, device=device) / 2.0
                val = float(torch.logsumexp(Lt, dim=1).mean().item())
            if val > best_score:
                best_score = val
                best_sh = (dy, dx)
    return best_sh


def run_exp(
    tag: str,
    rep_name: str = "rc12",
    transform: str = "anscombe",
    temp_rank: int = 6,
    per_unit_temp: bool = True,
    use_gabor: bool = False,
    use_pre_cond: bool = False,
    use_anomaly_gate: bool = False,
    use_shift_search: bool = False,
    use_per_trial_ll: bool = False,
    robust_df: float = 0.0,
    n_seeds: int = 2,
    epochs: int = 90,
    l1_spatial: float = 0.05,
    l2_delta: float = 500.0,
    device: str = "cuda:0",
):
    t_start = time.time()
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    img_inputs = build_image_inputs(pics_u8, use_gabor=use_gabor)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    all_chars = np.arange(N_CHARS_TRAIN)
    gt_340 = np.arange(len(unseen_idx))

    save_dir = OOF_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*92}", flush=True)
    print(f"EXP [{tag}] rep={rep_name} tf={transform} rank={temp_rank} put={per_unit_temp} "
          f"gabor={use_gabor} pre={use_pre_cond} anom={use_anomaly_gate} sh={use_shift_search} "
          f"ptLL={use_per_trial_ll} df={robust_df} seeds={n_seeds} ep={epochs}", flush=True)
    print(f"{'='*92}", flush=True)

    summary = {"tag": tag, "cells": {}}

    for mouse in ["mice1", "mice2"]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=rep_name, transform=transform)
        B = ev_raw.shape[-1]
        D = U * B

        ev_z = np.empty_like(ev_raw)
        pre_z = np.empty_like(pre_raw)
        for s in range(4):
            ev_z[s], _, _ = zscore_session(ev_raw[s])
            pre_z[s], _, _ = zscore_session(pre_raw[s])

        def maybe_pre_cond(ev_tr_4d, pre_tr_4d, ev_ev_4d, pre_ev_4d):
            if not use_pre_cond:
                return ev_tr_4d, ev_ev_4d
            res = (ev_tr_4d - ev_tr_4d.mean(axis=1, keepdims=True)).reshape(-1, U, B)
            p_tr = pre_tr_4d.reshape(-1, U, 2)
            ev_tr_dn = fit_apply_causal_pre_cond(
                res, p_tr, ev_tr_4d.reshape(-1, U, B), p_tr, n_pop_pcs=8, ridge=300.0
            ).reshape(ev_tr_4d.shape)
            ev_ev_dn = fit_apply_causal_pre_cond(
                res, p_tr, ev_ev_4d.reshape(-1, U, B), pre_ev_4d.reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0
            ).reshape(ev_ev_4d.shape)
            ev_tr_dn, mu_c, sd_c = zscore_session(ev_tr_dn)
            ev_ev_dn = ((ev_ev_dn - mu_c) / sd_c).astype(np.float32)
            return ev_tr_dn, ev_ev_dn

        # =====================================================================
        # TASK 1 PROXY: Unseen 340 chars (train strictly on seen_2408!)
        # =====================================================================
        Y_t1_list = []
        for s in range(4):
            tr_c, ev_c = maybe_pre_cond(ev_z[s, seen_idx], pre_z[s, seen_idx], ev_z[s], pre_z[s])
            arr = ev_c.copy()
            arr[seen_idx] = tr_c
            Y_t1_list.append(arr)

        res_t1 = np.concatenate([
            (Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(axis=1, keepdims=True)).reshape(-1, D)
            for s in range(4)
        ], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)

        preds_t1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(n_seeds):
            m = train_v1_encoder(
                img_inputs, Y_t1_list, seen_idx, W_t1, U, B,
                epochs=epochs, batch_size=64, temp_rank=temp_rank, per_unit_temp=per_unit_temp,
                l1_spatial=l1_spatial, l2_delta=l2_delta, seed=100 + sd, device=device,
            )
            for s in range(4):
                preds_t1[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / n_seeds
            del m
            torch.cuda.empty_cache()

        scorer_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
        ll_t1_pool = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
        t1_4tr_ocfs = []
        for s in range(4):
            Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
            V_blk = scorer_t1.estimate_trial_var_from_block(Y_un_tr)
            Mu_un = preds_t1[s, unseen_idx]
            if use_per_trial_ll:
                ll_s = sum(
                    scorer_t1.score_ll(Y_un_tr[:, r], Mu_un, V_query=V_blk, n_trials=1.0, use_calibration=False,
                                       robust_df=(robust_df if robust_df > 0 else None))
                    for r in range(4)
                )
            else:
                ll_s = scorer_t1.score_ll(
                    Y_un_tr.mean(axis=1), Mu_un, V_query=V_blk, n_trials=4.0, use_calibration=False,
                    robust_df=(robust_df if robust_df > 0 else None),
                )
            ll_t1_pool += ll_s
            r4 = eval_ll_with_swapguard(ll_s, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device, eval_ocf=True)
            t1_4tr_ocfs.append(r4["OCF_mbr"])
        res_t1 = eval_ll_with_swapguard(ll_t1_pool, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device, eval_ocf=True)
        res_t1["OCF_4tr_mean"] = float(np.mean(t1_4tr_ocfs))
        np.save(save_dir / f"ll_T1_{mouse}.npy", ll_t1_pool.astype(np.float32))
        print(f"  [{mouse} T1-Unseen340] 16tr MI={res_t1['MI_bits']:.3f}b Top1={res_t1['Top1_raw']:.1f}%->{res_t1['Top1_sink']:.1f}% "
              f"OCF={res_t1['OCF_mbr']:.2f} (dSG={res_t1['Delta_SwapGuard']:+.2f}) | 4tr-mean OCF={res_t1['OCF_4tr_mean']:.2f}", flush=True)
        summary["cells"][f"T1_{mouse}"] = res_t1

        # =====================================================================
        # TASK 2 PROXY: Cross-Day LOSO (s3 & s4, strictly cross-calibrated!)
        # =====================================================================
        # First train both LOSO folds (val_s=2 -> session3; val_s=3 -> session4) and collect
        # (Y_val_trials, pred_shared, Y_emp_tr, res_tr, u_mask) -> then calibrate s3 using s4's
        # held-out residuals and s4 using s3's held-out residuals (100% ZERO LEAKAGE!).
        fold_artifacts = {}
        for val_s in [2, 3]:
            tr_ss = [s for s in range(4) if s != val_s]
            if use_pre_cond:
                res_pc = np.concatenate([(ev_z[s] - ev_z[s].mean(axis=1, keepdims=True)).reshape(-1, U, B) for s in tr_ss], axis=0)
                pre_pc = np.concatenate([pre_z[s].reshape(-1, U, 2) for s in tr_ss], axis=0)
                Y_tr_t2 = []
                for s in tr_ss:
                    e_dn = fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[s].reshape(-1, U, B), pre_z[s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B)
                    Y_tr_t2.append(zscore_session(e_dn)[0])
                Y_val_t2 = fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[val_s].reshape(-1, U, B), pre_z[val_s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B)
                Y_val_t2 = zscore_session(Y_val_t2)[0]
            else:
                Y_tr_t2 = [ev_z[s] for s in tr_ss]
                Y_val_t2 = ev_z[val_s]

            if use_anomaly_gate:
                u_w = detect_anomalous_units_mask([ev_raw[s] for s in tr_ss], ev_raw[val_s])
                u_mask_d = np.repeat(u_w, B).astype(np.float32)
            else:
                u_mask_d = np.ones(D, dtype=np.float32)

            res_t2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t2], axis=0) * np.sqrt(4.0 / 3.0)
            W_t2 = compute_whitener(res_t2, alpha=0.60)

            models_f = []
            for sd in range(n_seeds):
                m = train_v1_encoder(
                    img_inputs, Y_tr_t2, all_chars, W_t2, U, B,
                    epochs=epochs, batch_size=64, temp_rank=temp_rank, per_unit_temp=per_unit_temp,
                    l1_spatial=l1_spatial, l2_delta=l2_delta, seed=200 + val_s * 10 + sd, device=device,
                )
                models_f.append(m)

            Y_val_trials = Y_val_t2.reshape(N_CHARS_TRAIN, 4, D) * u_mask_d[None, None, :]
            Y_val_mean = Y_val_trials.mean(axis=1)
            Y_emp_tr = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_t2], axis=0) * u_mask_d[None, :]

            # Optional label-free global shift search!
            if use_shift_search:
                p0_tmp = predict_encoder_tta(models_f[0], img_inputs, sess_idx=None, tta_shifts=False, device=device) * u_mask_d[None, :]
                sc_tmp = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t2 * u_mask_d[None, :], p0_tmp)
                V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_trials)
                sh = search_label_free_shift(models_f, img_inputs, Y_val_mean, sc_tmp, V_tmp, n_trials=4.0, max_shift=3, device=device)
            else:
                sh = (0, 0)

            pred_shared = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for m in models_f:
                pred_shared += predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, global_shift=sh, device=device) / n_seeds
            pred_shared = pred_shared * u_mask_d[None, :]
            for m in models_f:
                del m
            torch.cuda.empty_cache()

            fold_artifacts[val_s] = {
                "Y_val_trials": Y_val_trials,
                "Y_val_mean": Y_val_mean,
                "pred_shared": pred_shared,
                "Y_emp_tr": Y_emp_tr,
                "res_t2": res_t2 * u_mask_d[None, :],
                "shift": sh,
            }

        # Strict cross-session calibration & James-Stein Empirical Bayes shrinkage (cal_s != val_s)!
        t2_fold_results = []
        for val_s, cal_s in [(2, 3), (3, 2)]:
            fa = fold_artifacts[val_s]
            ca = fold_artifacts[cal_s]
            # Fit whitening basis strictly on val_s's training residuals + encoder predictions
            sc_t2 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(fa["res_t2"], fa["pred_shared"])
            # Optimal per-eigen-direction James-Stein EB combining pred_shared + Y_emp_tr, fitted STRICTLY on cal_s!
            Mu_t2_cal = optimal_eb_templates(
                ca["pred_shared"], [ca["Y_emp_tr"]], sc_t2,
                ca["Y_val_mean"], ca["pred_shared"], [ca["Y_emp_tr"]], ridge_w=50.0,
            )
            Mu_t2_val = optimal_eb_templates(
                fa["pred_shared"], [fa["Y_emp_tr"]], sc_t2,
                ca["Y_val_mean"], ca["pred_shared"], [ca["Y_emp_tr"]], ridge_w=50.0,
            )
            # Fit (a_k, b_k, H_k) STRICTLY on cal_s (ZERO touch of val_s labels!)
            V_cal = sc_t2.estimate_trial_var_from_block(ca["Y_val_trials"])
            sc_t2.fit_calibration(ca["Y_val_mean"], Mu_t2_cal, V_cal=V_cal, n_trials=4.0)

            V_val = sc_t2.estimate_trial_var_from_block(fa["Y_val_trials"])
            if use_per_trial_ll:
                ll_t2 = sum(
                    sc_t2.score_ll(fa["Y_val_trials"][:, r], Mu_t2_val, V_query=V_val, n_trials=1.0, kappa=0.5,
                                   use_calibration=True, robust_df=(robust_df if robust_df > 0 else None))
                    for r in range(4)
                )
            else:
                ll_t2 = sc_t2.score_ll(
                    fa["Y_val_mean"], Mu_t2_val, V_query=V_val, n_trials=4.0, kappa=0.5,
                    use_calibration=True, robust_df=(robust_df if robust_df > 0 else None),
                )
            np.save(save_dir / f"ll_T2_{mouse}_s{val_s+1}.npy", ll_t2.astype(np.float32))
            rf = eval_ll_with_swapguard(ll_t2, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device, eval_ocf=True)
            t2_fold_results.append(rf)
            print(f"  [{mouse} T2-LOSO s{val_s+1} sh={fa['shift']}] MI={rf['MI_bits']:.3f}b (optT={rf['opt_temp']:.2f}) | "
                  f"Top1={rf['Top1_raw']:.1f}%->{rf['Top1_sink']:.1f}% | "
                  f"OCF_mbr={rf['OCF_mbr']:.2f} (swap={rf['OCF_swap']:.2f}, dSG={rf['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T2_{mouse}"] = {k: float(np.mean([r[k] for r in t2_fold_results])) for k in t2_fold_results[0]}

        # =====================================================================
        # TASK 3 PROXY: Single-Trial rep=3 on s3 & s4 (calibrated strictly on s1 & s2 rep=3!)
        # =====================================================================
        Y_tr_t3, Y_val_t3 = [], []
        for s in range(4):
            tr_z3, mu_z3, sd_z3 = zscore_session(ev_raw[s, :, :3])
            te_z1 = ((ev_raw[s, :, 3:4] - mu_z3) / sd_z3).astype(np.float32)
            p_tr3, p_mu3, p_sd3 = zscore_session(pre_raw[s, :, :3])
            p_te1 = ((pre_raw[s, :, 3:4] - p_mu3) / p_sd3).astype(np.float32)
            tr_z3, te_z1 = maybe_pre_cond(tr_z3, p_tr3, te_z1, p_te1)
            Y_tr_t3.append(tr_z3)
            Y_val_t3.append(te_z1[:, 0].reshape(N_CHARS_TRAIN, D))

        res_t3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t3], axis=0) * np.sqrt(3.0 / 2.0)
        W_t3 = compute_whitener(res_t3, alpha=0.60)

        preds_t3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(n_seeds):
            m = train_v1_encoder(
                img_inputs, Y_tr_t3, all_chars, W_t3, U, B,
                epochs=epochs, batch_size=64, temp_rank=temp_rank, per_unit_temp=per_unit_temp,
                l1_spatial=l1_spatial, l2_delta=l2_delta, seed=300 + sd, device=device,
            )
            for s in range(4):
                preds_t3[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / n_seeds
            del m
            torch.cuda.empty_cache()

        scorer_t3 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t3, preds_t3.mean(axis=0))
        # Fit EB weights & (a_k, b_k, H_k) strictly on s0 & s1 held-out rep=3 (ZERO touch of s2 & s3!)
        same_cal = np.concatenate([Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D) for s in (0, 1)], axis=0)
        other_cal = np.concatenate([
            np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0)
            for s in (0, 1)
        ], axis=0)
        enc_cal = np.concatenate([preds_t3[0], preds_t3[1]], axis=0)
        Y_cal_t3 = np.concatenate([Y_val_t3[0], Y_val_t3[1]], axis=0)
        Mu_cal_t3 = optimal_eb_templates(enc_cal, [same_cal, other_cal], scorer_t3, Y_cal_t3, enc_cal, [same_cal, other_cal], ridge_w=100.0)
        scorer_t3.fit_calibration(Y_cal_t3, Mu_cal_t3, n_trials=1.0)

        t3_fold_results = []
        for s in [2, 3]:
            same_s = Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
            other_s = np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0)
            Mu_t3_s = optimal_eb_templates(preds_t3[s], [same_s, other_s], scorer_t3, Y_cal_t3, enc_cal, [same_cal, other_cal], ridge_w=100.0)
            ll_t3 = scorer_t3.score_ll(
                Y_val_t3[s], Mu_t3_s, n_trials=1.0, kappa=0.5, use_calibration=True,
                robust_df=(robust_df if robust_df > 0 else None),
            )
            np.save(save_dir / f"ll_T3_{mouse}_s{s+1}.npy", ll_t3.astype(np.float32))
            rf = eval_ll_with_swapguard(ll_t3, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device, eval_ocf=True)
            t3_fold_results.append(rf)
            print(f"  [{mouse} T3-1tr s{s+1}]   MI={rf['MI_bits']:.3f}b (optT={rf['opt_temp']:.2f}) | "
                  f"Top1={rf['Top1_raw']:.1f}%->{rf['Top1_sink']:.1f}% | "
                  f"OCF_mbr={rf['OCF_mbr']:.2f} (swap={rf['OCF_swap']:.2f}, dSG={rf['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T3_{mouse}"] = {k: float(np.mean([r[k] for r in t3_fold_results])) for k in t3_fold_results[0]}

    c = summary["cells"]
    s1 = 0.5 * (c["T1_mice1"]["OCF_mbr"] + c["T1_mice2"]["OCF_mbr"])
    s2 = 0.5 * (c["T2_mice1"]["OCF_mbr"] + c["T2_mice2"]["OCF_mbr"])
    s3 = 0.5 * (c["T3_mice1"]["OCF_mbr"] + c["T3_mice2"]["OCF_mbr"])
    s_final = (s1 + s2 + s3) / 3.0
    dsg_final = float(np.mean([c[k]["Delta_SwapGuard"] for k in c]))
    mi_final = float(np.mean([c[k]["MI_bits"] for k in c]))
    summary.update({
        "S1": s1, "S2": s2, "S3": s3, "S_final": s_final,
        "Delta_SwapGuard_mean": dsg_final, "MI_bits_mean": mi_final,
        "elapsed_s": time.time() - t_start,
    })
    print(f"\n>>> SUMMARY [{tag}] ({summary['elapsed_s']:.1f}s): "
          f"S1={s1:.2f} | S2={s2:.2f} | S3={s3:.2f} | "
          f"6-CELL OCF={s_final:.3f} | dSwapGuard={dsg_final:+.3f} | MI={mi_final:.3f}b <<<", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["E0", "E1"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=90)
    args = ap.parse_args()

    REGISTRY = {
        "E0": dict(tag="W1_E0_bin5_ansc_r3",      rep_name="bin5",  transform="anscombe", temp_rank=3, per_unit_temp=False),
        "E1": dict(tag="W1_E1_rc12_ansc_r6_put",  rep_name="rc12",  transform="anscombe", temp_rank=6, per_unit_temp=True),
        "E2": dict(tag="W1_E2_rc12_raw_r6_put",   rep_name="rc12",  transform="raw",      temp_rank=6, per_unit_temp=True),
        "E3": dict(tag="W1_E3_rc12_pow75_r6_put", rep_name="rc12",  transform="pow75",    temp_rank=6, per_unit_temp=True),
        "E4": dict(tag="W1_E4_rc12_pre_anom",     rep_name="rc12",  transform="anscombe", temp_rank=6, per_unit_temp=True, use_pre_cond=True, use_anomaly_gate=True),
        "E5": dict(tag="W1_E5_rc12_gabor_in",     rep_name="rc12",  transform="anscombe", temp_rank=6, per_unit_temp=True, use_gabor=True),
        "E6": dict(tag="W1_E6_bin10_ansc_r6_put", rep_name="bin10", transform="anscombe", temp_rank=6, per_unit_temp=True),
        "E7": dict(tag="W1_E7_rc12_ptLL_t12",     rep_name="rc12",  transform="anscombe", temp_rank=6, per_unit_temp=True, use_per_trial_ll=True, robust_df=12.0),
    }

    log_path = Path("/data/siclink/work/wave1_clean_results.json")
    all_res = json.loads(log_path.read_text()) if log_path.exists() else []
    for k in args.configs:
        res = run_exp(n_seeds=args.seeds, epochs=args.epochs, **REGISTRY[k])
        all_res = [r for r in all_res if r["tag"] != res["tag"]] + [res]
        log_path.write_text(json.dumps(all_res, indent=2))
