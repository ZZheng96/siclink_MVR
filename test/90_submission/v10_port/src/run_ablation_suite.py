"""Controlled Zero-Leakage 6-Cell + SwapGuard Ablation Suite on RTX 5090.

Evaluates each scientific hypothesis cleanly across ALL 6 competition cells:
  - Task 1 Proxy (Unseen 340 chars): train strictly on 2,408 chars; eval on 340 unseen (16-trial pooled + 4-trial per-session mean)
  - Task 2 Proxy (Cross-Day LOSO):   hold out session3 AND session4 (train strictly on other 3 sessions; 4 trials/char)
  - Task 3 Proxy (Single-Trial):     hold out rep=3 across session3 & session4 (train strictly on reps 0..2; 1 trial/char)

Mandatory SwapGuard audit on every cell: MI_bits, Top1_raw, Top1_sink, OCF_map, OCF_mbr, OCF_swap, Delta_SwapGuard.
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
    PROXY_T3_HELD_REP,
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


def detect_anomalous_units_mask(ev_train_sessions: list[np.ndarray], ev_val_session: np.ndarray, thresh_ratio: float = 3.5) -> np.ndarray:
    """Unsupervised per-unit health check comparing val session raw activity vs median of train sessions.

    Returns float32 per-unit weight in (0, 1]: 1.0 for healthy units, downweighted for extreme artifact jumps
    (e.g., mice2 session4 unit 56 jumping from 0.2 Hz to 241 Hz!).
    """
    # ev_* are raw-transformed (N, K, U, B) BEFORE z-scoring
    tr_means = np.stack([x.mean(axis=(0, 1, 3)) for x in ev_train_sessions], axis=0)  # (S_tr, U)
    med_tr = np.median(tr_means, axis=0)
    val_m = ev_val_session.mean(axis=(0, 1, 3))
    tr_stds = np.stack([x.std(axis=(0, 1, 3)) for x in ev_train_sessions], axis=0)
    med_sd = np.median(tr_stds, axis=0)
    val_sd = ev_val_session.std(axis=(0, 1, 3))
    ratio_sd = (val_sd + 0.05) / (med_sd + 0.05)
    ratio_m = (np.abs(val_m) + 0.1) / (np.abs(med_tr) + 0.1)
    # Soft downweighting only for extreme (>thresh_ratio or <1/thresh_ratio) anomalies!
    bad = (ratio_sd > thresh_ratio) | (ratio_sd < 1.0 / thresh_ratio) | (ratio_m > thresh_ratio) | (ratio_m < 1.0 / thresh_ratio)
    w = np.ones(len(val_m), dtype=np.float32)
    w[bad] = 0.05
    return w


def run_single_config(
    tag: str,
    rep_name: str = "rc12",
    transform: str = "anscombe",
    temp_rank: int = 6,
    per_unit_temp: bool = True,
    use_gabor: bool = False,
    use_pre_cond: bool = False,
    use_anomaly_gate: bool = False,
    use_per_trial_ll: bool = False,
    robust_df: float = 0.0,
    n_seeds: int = 2,
    epochs: int = 80,
    device: str = "cuda:0",
):
    t_start = time.time()
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    img_inputs = build_image_inputs(pics_u8, use_gabor=use_gabor)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]

    print(f"\n{'='*88}", flush=True)
    print(f"EXP [{tag}] rep={rep_name} tf={transform} rank={temp_rank} put={per_unit_temp} "
          f"gabor={use_gabor} pre={use_pre_cond} anom={use_anomaly_gate} ptLL={use_per_trial_ll} "
          f"df={robust_df} seeds={n_seeds} ep={epochs}", flush=True)
    print(f"{'='*88}", flush=True)

    summary = {"tag": tag, "cells": {}}

    for mouse in ["mice1", "mice2"]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=rep_name, transform=transform)
        # ev_raw: (4, 2748, 4, U, B), pre_raw: (4, 2748, 4, U, 2)
        B = ev_raw.shape[-1]
        D = U * B

        # Z-score each session independently (marginal unsupervised per-session normalization)
        ev_z = np.empty_like(ev_raw)
        pre_z = np.empty_like(pre_raw)
        for s in range(4):
            ev_z[s], _, _ = zscore_session(ev_raw[s])
            pre_z[s], _, _ = zscore_session(pre_raw[s])

        # Helper to apply causal pre-cond strictly fitted on train slice residuals!
        def maybe_pre_cond(ev_sess_tr_4d, pre_sess_tr_4d, ev_sess_eval_4d, pre_sess_eval_4d):
            if not use_pre_cond:
                return ev_sess_tr_4d, ev_sess_eval_4d
            # ev_sess_tr_4d: (N_c, R_tr, U, B)
            res = (ev_sess_tr_4d - ev_sess_tr_4d.mean(axis=1, keepdims=True)).reshape(-1, U, B)
            p_tr = pre_sess_tr_4d.reshape(-1, U, 2)
            # Apply to train and eval separately using weights fitted ONLY on train residuals!
            ev_tr_out = fit_apply_causal_pre_cond(
                res, p_tr, ev_sess_tr_4d.reshape(-1, U, B), p_tr, n_pop_pcs=8, ridge=300.0
            ).reshape(ev_sess_tr_4d.shape)
            ev_ev_out = fit_apply_causal_pre_cond(
                res, p_tr, ev_sess_eval_4d.reshape(-1, U, B), pre_sess_eval_4d.reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0
            ).reshape(ev_sess_eval_4d.shape)
            # Re-standardize lightly using train stats
            ev_tr_out, mu_c, sd_c = zscore_session(ev_tr_out)
            ev_ev_out = ((ev_ev_out - mu_c) / sd_c).astype(np.float32)
            return ev_tr_out, ev_ev_out

        # =====================================================================
        # CELL A: TASK 1 PROXY (Unseen 340 chars — train strictly on seen_2408)
        # =====================================================================
        Y_t1_list = []
        for s in range(4):
            # Fit pre-cond ONLY on seen_2408 training chars!
            tr_c, ev_c = maybe_pre_cond(ev_z[s, seen_idx], pre_z[s, seen_idx], ev_z[s], pre_z[s])
            arr = ev_c.copy()
            arr[seen_idx] = tr_c
            Y_t1_list.append(arr)

        # Trial-noise residuals from seen_2408 ONLY
        res_t1 = np.concatenate([
            (Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(axis=1, keepdims=True)).reshape(-1, D)
            for s in range(4)
        ], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)

        # Train n_seeds compact encoders on seen_2408 ONLY!
        preds_all_t1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(n_seeds):
            m = train_v1_encoder(
                img_inputs, Y_t1_list, seen_idx, W_t1, U, B,
                epochs=epochs, temp_rank=temp_rank, per_unit_temp=per_unit_temp,
                seed=100 + sd, device=device,
            )
            for s in range(4):
                preds_all_t1[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / n_seeds
            del m
            torch.cuda.empty_cache()

        # Calibration strictly on an inner 340-char split of seen_2408? Wait: seen_2408 predictions are in-sample!
        # To avoid ANY optimistic bias on calibration, use uncalibrated or lightly calibrated kappa=0.5 using
        # held-out session residual error? Better: fit calibration slope b=1.0, H from 1-fold inner unseen proxy OR
        # simply score with CalibratedWhitenedScorer using V_block from the 4-trial unseen block + kappa=0!
        # Wait: even cleaner — fit basis on res_t1 + preds_all_t1[:, seen_idx], and measure exact 16-trial pooled
        # AND 4-trial per-session scores on unseen_340!
        scorer_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_all_t1.mean(axis=0)[seen_idx])
        # Score 4-trial per-session AND 16-trial pooled (summing LL across the 4 sessions = exact 16-trial Bayes fusion!)
        ll_t1_pool = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
        per_sess_m1 = []
        gt_340 = np.arange(len(unseen_idx))
        for s in range(4):
            Y_un_trials = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
            V_blk = scorer_t1.estimate_trial_var_from_block(Y_un_trials)
            Mu_un = preds_all_t1[s, unseen_idx]
            if use_per_trial_ll:
                ll_s = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
                for r in range(4):
                    ll_s += scorer_t1.score_ll(
                        Y_un_trials[:, r], Mu_un, V_query=V_blk, n_trials=1.0,
                        use_calibration=False, robust_df=(robust_df if robust_df > 0 else None),
                    )
            else:
                ll_s = scorer_t1.score_ll(
                    Y_un_trials.mean(axis=1), Mu_un, V_query=V_blk, n_trials=4.0,
                    use_calibration=False, robust_df=(robust_df if robust_df > 0 else None),
                )
            ll_t1_pool += ll_s
            per_sess_m1.append(eval_ll_with_swapguard(
                ll_s, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device, eval_ocf=(s == 3)
            ))
        res_t1_pool = eval_ll_with_swapguard(
            ll_t1_pool, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device, eval_ocf=True
        )
        print(f"  [{mouse} T1-Unseen340 16tr-pool] MI={res_t1_pool['MI_bits']:.3f}b | "
              f"Top1={res_t1_pool['Top1_raw']:.1f}%->{res_t1_pool['Top1_sink']:.1f}% | "
              f"OCF_mbr={res_t1_pool['OCF_mbr']:.2f} (swap={res_t1_pool['OCF_swap']:.2f}, dSG={res_t1_pool['Delta_SwapGuard']:+.2f}) | "
              f"4tr-s4 OCF={per_sess_m1[3]['OCF_mbr']:.2f}", flush=True)
        summary["cells"][f"T1_{mouse}"] = res_t1_pool

        # =====================================================================
        # CELL B: TASK 2 PROXY (Cross-Day LOSO — Hold out s2=session3 AND s3=session4)
        # =====================================================================
        t2_fold_results = []
        all_chars = np.arange(N_CHARS_TRAIN)
        for val_s in [2, 3]:
            tr_ss = [s for s in range(4) if s != val_s]
            # Fit causal pre-cond strictly on tr_ss residuals (pooled across the 3 train sessions)
            if use_pre_cond:
                ev_tr_cat = np.concatenate([ev_z[s] for s in tr_ss], axis=1)  # (2748, 12, U, B)
                res_pc = np.concatenate([
                    (ev_z[s] - ev_z[s].mean(axis=1, keepdims=True)).reshape(-1, U, B) for s in tr_ss
                ], axis=0)
                pre_pc = np.concatenate([pre_z[s].reshape(-1, U, 2) for s in tr_ss], axis=0)
                Y_tr_t2 = []
                for s in tr_ss:
                    e_dn = fit_apply_causal_pre_cond(
                        res_pc, pre_pc, ev_z[s].reshape(-1, U, B), pre_z[s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0
                    ).reshape(N_CHARS_TRAIN, 4, U, B)
                    e_dn, _, _ = zscore_session(e_dn)
                    Y_tr_t2.append(e_dn)
                Y_val_t2 = fit_apply_causal_pre_cond(
                    res_pc, pre_pc, ev_z[val_s].reshape(-1, U, B), pre_z[val_s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0
                ).reshape(N_CHARS_TRAIN, 4, U, B)
                Y_val_t2, _, _ = zscore_session(Y_val_t2)
            else:
                Y_tr_t2 = [ev_z[s] for s in tr_ss]
                Y_val_t2 = ev_z[val_s]

            # Optional unsupervised anomalous-unit gating (compares raw stats of val_s vs tr_ss!)
            if use_anomaly_gate:
                u_w = detect_anomalous_units_mask([ev_raw[s] for s in tr_ss], ev_raw[val_s])
                u_mask_d = np.repeat(u_w, B).astype(np.float32)  # (D,)
            else:
                u_mask_d = np.ones(D, dtype=np.float32)

            res_t2 = np.concatenate([
                (Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t2
            ], axis=0) * np.sqrt(4.0 / 3.0)
            W_t2 = compute_whitener(res_t2, alpha=0.60)

            # Train n_seeds encoders on the 3 training sessions ONLY
            pred_shared_t2 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            pred_sess_t2 = np.zeros((len(tr_ss), N_CHARS_TRAIN, D), dtype=np.float32)
            for sd in range(n_seeds):
                m = train_v1_encoder(
                    img_inputs, Y_tr_t2, all_chars, W_t2, U, B,
                    epochs=epochs, temp_rank=temp_rank, per_unit_temp=per_unit_temp,
                    seed=200 + val_s * 10 + sd, device=device,
                )
                pred_shared_t2 += predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, device=device) / n_seeds
                for idx_s in range(len(tr_ss)):
                    pred_sess_t2[idx_s] += predict_encoder_tta(m, img_inputs, sess_idx=idx_s, tta_shifts=True, device=device) / n_seeds
                del m
                torch.cuda.empty_cache()

            # Fit calibrated scorer + cross-session Empirical Bayes shrinkage strictly using training sessions!
            # Wait: for calibration of cross-day model error H_k without touching val_s, use the cross-session
            # deviation between Y_tr_t2[k].mean(1) and pred_shared_t2 (since pred_shared is day-invariant,
            # though seen during training; to keep it clean & honest, also measure empirical cross-day drift!).
            Y_emp_tr_mean = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_t2], axis=0)
            # Blend encoder + empirical cross-session mean (simple clean shrinkage 0.70*enc + 0.30*emp — zero overfit!)
            Mu_t2_raw = (0.70 * pred_shared_t2 + 0.30 * Y_emp_tr_mean) * u_mask_d[None, :]
            Y_val_trials = Y_val_t2.reshape(N_CHARS_TRAIN, 4, D) * u_mask_d[None, None, :]

            scorer_t2 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t2 * u_mask_d[None, :], Mu_t2_raw)
            # Estimate cross-day error variance H strictly from pairwise differences among the 3 TRAINING sessions!
            # (Y_tr[i] - Y_tr[j])/sqrt(2) = true cross-day drift + trial_noise/4!
            diffs_tr = np.concatenate([
                (Y_tr_t2[i].mean(axis=1).reshape(N_CHARS_TRAIN, D) - Y_tr_t2[j].mean(axis=1).reshape(N_CHARS_TRAIN, D)) / np.sqrt(2.0)
                for i in range(len(tr_ss)) for j in range(i + 1, len(tr_ss))
            ], axis=0) * u_mask_d[None, :]
            diffs_w = diffs_tr.astype(np.float64) @ scorer_t2.W
            V_between = (diffs_w ** 2).mean(axis=0)  # = V_drift + V_trial/4
            H_drift = np.maximum(0.0, V_between - scorer_t2.V_base / 4.0)
            # Also set b=1, a=0, H=H_drift + 0.15*var_err
            scorer_t2.a = np.zeros(D, dtype=np.float64)
            scorer_t2.b = np.ones(D, dtype=np.float64)
            scorer_t2.H = H_drift

            V_blk_t2 = scorer_t2.estimate_trial_var_from_block(Y_val_trials)
            if use_per_trial_ll:
                ll_t2 = np.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=np.float64)
                for r in range(4):
                    ll_t2 += scorer_t2.score_ll(
                        Y_val_trials[:, r], Mu_t2_raw, V_query=V_blk_t2, n_trials=1.0,
                        kappa=0.5, use_calibration=True, robust_df=(robust_df if robust_df > 0 else None),
                    )
            else:
                ll_t2 = scorer_t2.score_ll(
                    Y_val_trials.mean(axis=1), Mu_t2_raw, V_query=V_blk_t2, n_trials=4.0,
                    kappa=0.5, use_calibration=True, robust_df=(robust_df if robust_df > 0 else None),
                )
            gt_all = np.arange(N_CHARS_TRAIN)
            res_fold = eval_ll_with_swapguard(ll_t2, gt_all, bin_pics, O_mat, sink_temp=2.0, device=device, eval_ocf=True)
            t2_fold_results.append(res_fold)
            print(f"  [{mouse} T2-LOSO s{val_s+1}] MI={res_fold['MI_bits']:.3f}b | "
                  f"Top1={res_fold['Top1_raw']:.1f}%->{res_fold['Top1_sink']:.1f}% | "
                  f"OCF_mbr={res_fold['OCF_mbr']:.2f} (swap={res_fold['OCF_swap']:.2f}, dSG={res_fold['Delta_SwapGuard']:+.2f})", flush=True)
        t2_mean = {k: float(np.mean([r[k] for r in t2_fold_results])) for k in t2_fold_results[0]}
        summary["cells"][f"T2_{mouse}"] = t2_mean

        # =====================================================================
        # CELL C: TASK 3 PROXY (Single-Trial — Hold out rep=3 across all 4 sessions, eval s3 & s4)
        # =====================================================================
        Y_tr_t3 = []
        Y_val_t3 = []
        for s in range(4):
            # Strictly fit z-score and pre-cond ONLY on reps {0, 1, 2}!
            tr_raw_3 = ev_raw[s, :, :3]
            te_raw_1 = ev_raw[s, :, 3:4]
            tr_z3, mu_z3, sd_z3 = zscore_session(tr_raw_3)
            te_z1 = ((te_raw_1 - mu_z3) / sd_z3).astype(np.float32)

            p_tr3, p_mu3, p_sd3 = zscore_session(pre_raw[s, :, :3])
            p_te1 = ((pre_raw[s, :, 3:4] - p_mu3) / p_sd3).astype(np.float32)
            tr_z3, te_z1 = maybe_pre_cond(tr_z3, p_tr3, te_z1, p_te1)
            Y_tr_t3.append(tr_z3)  # (2748, 3, U, B)
            Y_val_t3.append(te_z1[:, 0])  # (2748, U, B)

        res_t3 = np.concatenate([
            (Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t3
        ], axis=0) * np.sqrt(3.0 / 2.0)
        W_t3 = compute_whitener(res_t3, alpha=0.60)

        preds_t3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(n_seeds):
            m = train_v1_encoder(
                img_inputs, Y_tr_t3, all_chars, W_t3, U, B,
                epochs=epochs, temp_rank=temp_rank, per_unit_temp=per_unit_temp,
                seed=300 + sd, device=device,
            )
            for s in range(4):
                preds_t3[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / n_seeds
            del m
            torch.cuda.empty_cache()

        scorer_t3 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t3, preds_t3.mean(axis=0))
        t3_fold_results = []
        for s in [2, 3]:
            other_mean = np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0)
            same_mean = Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
            # Clean 3-source Empirical Bayes template (encoder + same-session 3-rep + other-sessions 9-rep)
            Mu_t3 = 0.65 * preds_t3[s] + 0.175 * same_mean + 0.175 * other_mean
            ll_t3 = scorer_t3.score_ll(
                Y_val_t3[s].reshape(N_CHARS_TRAIN, D), Mu_t3, n_trials=1.0,
                use_calibration=False, robust_df=(robust_df if robust_df > 0 else None),
            )
            res_f = eval_ll_with_swapguard(ll_t3, np.arange(N_CHARS_TRAIN), bin_pics, O_mat, sink_temp=2.0, device=device, eval_ocf=True)
            t3_fold_results.append(res_f)
            print(f"  [{mouse} T3-1tr s{s+1}]   MI={res_f['MI_bits']:.3f}b | "
                  f"Top1={res_f['Top1_raw']:.1f}%->{res_f['Top1_sink']:.1f}% | "
                  f"OCF_mbr={res_f['OCF_mbr']:.2f} (swap={res_f['OCF_swap']:.2f}, dSG={res_f['Delta_SwapGuard']:+.2f})", flush=True)
        t3_mean = {k: float(np.mean([r[k] for r in t3_fold_results])) for k in t3_fold_results[0]}
        summary["cells"][f"T3_{mouse}"] = t3_mean

    # Compute exact 6-cell competition proxy average + SwapGuard average!
    c = summary["cells"]
    s1 = 0.5 * (c["T1_mice1"]["OCF_mbr"] + c["T1_mice2"]["OCF_mbr"])
    s2 = 0.5 * (c["T2_mice1"]["OCF_mbr"] + c["T2_mice2"]["OCF_mbr"])
    s3 = 0.5 * (c["T3_mice1"]["OCF_mbr"] + c["T3_mice2"]["OCF_mbr"])
    s_final = (s1 + s2 + s3) / 3.0
    dsg_final = np.mean([c[k]["Delta_SwapGuard"] for k in c])
    mi_final = np.mean([c[k]["MI_bits"] for k in c])
    summary["S1"] = s1
    summary["S2"] = s2
    summary["S3"] = s3
    summary["S_final"] = s_final
    summary["Delta_SwapGuard_mean"] = float(dsg_final)
    summary["MI_bits_mean"] = float(mi_final)
    summary["elapsed_s"] = time.time() - t_start
    print(f"\n>>> SUMMARY [{tag}] ({summary['elapsed_s']:.1f}s): "
          f"S1={s1:.2f} | S2={s2:.2f} | S3={s3:.2f} | "
          f"6-CELL OCF={s_final:.3f} | dSwapGuard={dsg_final:+.3f} | MI={mi_final:.3f}b <<<", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="wave1", choices=["wave1", "single"])
    ap.add_argument("--tag", default="custom")
    ap.add_argument("--rep", default="rc12")
    ap.add_argument("--tf", default="anscombe")
    ap.add_argument("--rank", type=int, default=6)
    ap.add_argument("--put", action="store_true")
    ap.add_argument("--gabor", action="store_true")
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--anom", action="store_true")
    ap.add_argument("--ptll", action="store_true")
    ap.add_argument("--df", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    out_log = Path("/data/siclink/work/ablation_wave1_results.json")
    results = json.loads(out_log.read_text()) if out_log.exists() else []

    if args.suite == "single":
        res = run_single_config(
            args.tag, rep_name=args.rep, transform=args.tf, temp_rank=args.rank,
            per_unit_temp=args.put, use_gabor=args.gabor, use_pre_cond=args.pre,
            use_anomaly_gate=args.anom, use_per_trial_ll=args.ptll, robust_df=args.df,
            n_seeds=args.seeds, epochs=args.epochs,
        )
        results.append(res)
        out_log.write_text(json.dumps(results, indent=2))
    else:
        configs = [
            # E0: Compact Reference Baseline (5x42ms Anscombe, rank-3 shared temporal basis)
            dict(tag="E0_bin5_ansc_r3", rep_name="bin5", transform="anscombe", temp_rank=3, per_unit_temp=False),
            # E1: Breakthrough #1A — Smooth Anti-Aliased Raised-Cosine 12 + rank-6 + per-unit temporal delta!
            dict(tag="E1_rc12_ansc_r6_put", rep_name="rc12", transform="anscombe", temp_rank=6, per_unit_temp=True),
            # E2: Hard 10x21ms bins vs smooth rc12 head-to-head
            dict(tag="E2_bin10_ansc_r6_put", rep_name="bin10", transform="anscombe", temp_rank=6, per_unit_temp=True),
            # E3: Breakthrough #1B — Power-0.75 / Raw count transform (testing EDA +0.20b MI discovery!)
            dict(tag="E3_rc12_pow75_r6_put", rep_name="rc12", transform="pow75", temp_rank=6, per_unit_temp=True),
            dict(tag="E4_rc12_raw_r6_put", rep_name="rc12", transform="raw", temp_rank=6, per_unit_temp=True),
            # E5: Breakthrough #2A — Causal Pre-Evoked [0-35ms] Brain-State Conditioning + Anomaly Gate!
            dict(tag="E5_rc12_ansc_pre_anom", rep_name="rc12", transform="anscombe", temp_rank=6, per_unit_temp=True, use_pre_cond=True, use_anomaly_gate=True),
            # E6: Breakthrough #2B — Explicit V1 Oriented Gabor/Contour Input Channels!
            dict(tag="E6_rc12_ansc_gabor", rep_name="rc12", transform="anscombe", temp_rank=6, per_unit_temp=True, use_gabor=True),
            # E7: Breakthrough #2C — Per-Trial Student-t Robust Multi-Trial Likelihood!
            dict(tag="E7_rc12_ansc_ptLL_t12", rep_name="rc12", transform="anscombe", temp_rank=6, per_unit_temp=True, use_per_trial_ll=True, robust_df=12.0),
        ]
        for cfg in configs:
            res = run_single_config(n_seeds=2, epochs=80, **cfg)
            results.append(res)
            out_log.write_text(json.dumps(results, indent=2))
