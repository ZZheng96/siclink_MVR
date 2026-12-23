"""Stage 1 Production Training & Zero-Leakage Calibration Suite (RTX 5090).

Trains and checkpoints to /data/siclink/work/prod_v1/:
  1. Family A (4 diverse V1_Pro CNN views x 20 full-data seeds/mouse = 40 production encoders)
     with causal [0-35ms] pre-evoked conditioning & unsupervised anomalous-(session,unit) loss mask.
  2. Strict zero-leakage calibration proxies per view & mouse:
     - Task 1 (unseen-340 proxy) -> calib_t1.npz (W, a, b, H, T_opt)
     - Task 2 (LOSO s3 & s4 cross-day proxy) -> calib_t2.npz (W, a, b, H, W_eb, T_opt) + OOF LOSO LLs
     - Task 3 (rep=0..2 -> rep=3 single-trial proxy) -> calib_t3.npz (W, a, b, H, W_eb, T_opt)
  3. Family C (Nonlinear Spatiotemporal Contrastive Fine24 Decoder, 4 full-data seeds/mouse)
     with exact OOF global temperatures imported from zero-leakage F3_contrastive_fine24 CV!

Fully restartable per (mouse, view): skips completed checkpoints automatically.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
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
    predict_encoder_tta,
    train_v1_encoder,
)
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from neural_decoder import (
    NeuralVisualContrastiveNet,
    load_mouse_fine_train,
    train_contrastive_decoder,
)
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
    save_v1_checkpoint,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")


def train_one_cnn_view(
    mouse: str,
    vcfg: dict,
    pics_u8: np.ndarray,
    bin_pics: np.ndarray,
    O_mat: np.ndarray,
    recalib_v3: bool = False,
    device: str = "cuda:0",
):
    vname = vcfg["name"]
    out_dir = PROD_DIR / mouse / vname
    done_flag = out_dir / "done_v3_4sess.json"
    if done_flag.exists() and not recalib_v3:
        print(f"  [SKIP] {mouse}/{vname} v3 4-sess already complete ({done_flag})", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*90}\nTRAIN / 4-SESS CALIB PRODUCTION VIEW: {mouse.upper()} / {vname} (full_seeds={vcfg['n_full_seeds']})\n{'='*90}", flush=True)

    img_inputs = build_image_inputs(pics_u8, use_gabor=vcfg["use_gabor"], gabor_scales=vcfg["gabor_scales"])
    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
    B = ev_raw.shape[-1]
    D = U * B
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))

    # Unsupervised anomalous (session, unit) artifact mask across all 4 train sessions
    su_mask_full = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
    n_masked = int((su_mask_full < 0.5).sum())
    print(f"  [{mouse}/{vname}] U={U}, B={B}, D={D}, in_ch={img_inputs.shape[1]}, masked_artifact_pairs={n_masked}", flush=True)
    np.save(out_dir / "sess_unit_mask.npy", su_mask_full)

    # ---- PART 1: FULL-DATA PRODUCTION MODELS (ALL 4 SESSIONS x 2748 CHARS x 4 REPEATS) ----
    Y_full_list = []
    for s in range(4):
        tr_s, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])
        Y_full_list.append(tr_s)
    res_full = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_full_list], axis=0) * np.sqrt(4.0 / 3.0)
    W_full = compute_whitener(res_full, alpha=0.60)
    np.save(out_dir / "whitener_full.npy", W_full)

    t_full = time.time()
    n_trained_full = 0
    for sd in range(vcfg["n_full_seeds"]):
        ckpt_p = out_dir / f"full_seed_{sd}.pt"
        if ckpt_p.exists():
            continue
        m = train_v1_encoder(
            img_inputs, Y_full_list, all_chars, W_full, U, B,
            epochs=vcfg["epochs"], batch_size=64, temp_rank=vcfg["temp_rank"],
            per_unit_temp=vcfg["per_unit_temp"], l1_spatial=0.05, l2_delta=500.0,
            dilated_res=vcfg["dilated_res"], use_ema=vcfg["use_ema"],
            sess_unit_mask=su_mask_full, seed=1000 + sd * 17, device=device,
        )
        save_v1_checkpoint(ckpt_p, m, vcfg)
        n_trained_full += 1
        del m
        torch.cuda.empty_cache()
    if n_trained_full > 0:
        print(f"  [{mouse}/{vname}] Trained {n_trained_full}/{vcfg['n_full_seeds']} FULL seeds in {time.time()-t_full:.1f}s", flush=True)
    else:
        print(f"  [{mouse}/{vname}] Reused all {vcfg['n_full_seeds']} existing FULL checkpoints", flush=True)

    # ---- PART 2: ZERO-LEAKAGE TASK 1 UNSEEN-340 CALIBRATION (reuse if already calibrated at alpha=0.30!) ----
    t1_ocf_val = 0.0
    if (out_dir / "calib_t1.npz").exists() and (out_dir / "done.json").exists():
        old_meta = json.loads((out_dir / "done.json").read_text())
        t1_ocf_val = float(old_meta.get("T1_ocf", 0.0))
        t_opt_t1_sess = float(old_meta.get("T_opt_t1_sess", 1.4))
        print(f"  [{mouse}/{vname}] Reused existing T1 calib (alpha=0.30, T1_ocf={t1_ocf_val:.2f}, T_sess={t_opt_t1_sess:.3f})", flush=True)
    else:
        t_c1 = time.time()
        Y_t1_list = []
        for s in range(4):
            tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = ev_s.copy(); arr[seen_idx] = tr_s
            Y_t1_list.append(arr)
        res_t1 = np.concatenate([(Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(axis=1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)
        n_c1 = 2 if vcfg["n_full_seeds"] >= 6 else 1
        preds_t1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(n_c1):
            m = train_v1_encoder(
                img_inputs, Y_t1_list, seen_idx, W_t1, U, B,
                epochs=85, batch_size=64, temp_rank=vcfg["temp_rank"],
                per_unit_temp=vcfg["per_unit_temp"], l1_spatial=0.05, l2_delta=500.0,
                dilated_res=vcfg["dilated_res"], use_ema=vcfg["use_ema"],
                sess_unit_mask=su_mask_full, seed=2100 + sd, device=device,
            )
            for s in range(4):
                preds_t1[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / n_c1
            del m
            torch.cuda.empty_cache()

        sc_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
        ll_t1_uncal = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
        for s in range(4):
            Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
            V_blk = sc_t1.estimate_trial_var_from_block(Y_un_tr)
            ll_t1_uncal += sc_t1.score_ll(Y_un_tr.mean(axis=1), preds_t1[s, unseen_idx], V_query=V_blk, n_trials=4.0, use_calibration=False)
        r_t1 = eval_ll_with_swapguard(ll_t1_uncal, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device)
        t1_ocf_val = float(r_t1["OCF_mbr"])

        Y_un_cal = np.concatenate([Y_t1_list[s][unseen_idx].mean(axis=1).reshape(len(unseen_idx), D) for s in range(4)], axis=0)
        Mu_un_cal = np.concatenate([preds_t1[s, unseen_idx] for s in range(4)], axis=0)
        V_un_cal = np.mean([sc_t1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)], axis=0)
        sc_t1.fit_calibration(Y_un_cal, Mu_un_cal, V_cal=V_un_cal, n_trials=4.0)
        sc_t1_cv = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
        sc_t1_cv.fit_calibration(
            np.concatenate([Y_t1_list[s][unseen_idx].mean(axis=1).reshape(len(unseen_idx), D) for s in (0, 1)], axis=0),
            np.concatenate([preds_t1[s, unseen_idx] for s in (0, 1)], axis=0),
            V_cal=0.5 * (sc_t1_cv.estimate_trial_var_from_block(Y_t1_list[0][unseen_idx].reshape(len(unseen_idx), 4, D))
                         + sc_t1_cv.estimate_trial_var_from_block(Y_t1_list[1][unseen_idx].reshape(len(unseen_idx), 4, D))),
            n_trials=4.0,
        )
        t_sess_list = []
        for s in (2, 3):
            Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
            V_blk = sc_t1_cv.estimate_trial_var_from_block(Y_un_tr)
            ll_s = sc_t1_cv.score_ll(Y_un_tr.mean(axis=1), preds_t1[s, unseen_idx], V_query=V_blk, n_trials=4.0, kappa=0.5, use_calibration=True)
            t_sess_list.append(fit_global_temp_nll(ll_s, gt_340, device=device))
        t_opt_t1_sess = float(np.mean(t_sess_list))
        save_scorer(out_dir / "calib_t1.npz", sc_t1, extra={"T_opt_sess": np.array(t_opt_t1_sess, dtype=np.float64)})
        print(f"  [{mouse}/{vname}] T1 Calib ({time.time()-t_c1:.1f}s): Uncal-CV OCF={t1_ocf_val:.2f} T_sess={t_opt_t1_sess:.3f}", flush=True)

    # ---- PART 3: FULL 4-SESSION ZERO-LEAKAGE TASK 2 LOSO (s1..s4) CALIBRATION (alpha=0.45!) ----
    t_c2 = time.time()
    n_c2 = 2 if vcfg["n_full_seeds"] >= 6 else 1
    folds_t2 = {}
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
        Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day(
            [ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s]
        )
        su_m2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
        res_2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
        W_2 = compute_whitener(res_2, alpha=0.60)
        pred_2 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(n_c2):
            loso_ckpt = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if loso_ckpt.exists():
                m = load_v1_checkpoint(loso_ckpt, device=device)
            else:
                m = train_v1_encoder(
                    img_inputs, Y_tr_2, all_chars, W_2, U, B,
                    epochs=85, batch_size=64, temp_rank=vcfg["temp_rank"],
                    per_unit_temp=vcfg["per_unit_temp"], l1_spatial=0.05, l2_delta=500.0,
                    dilated_res=vcfg["dilated_res"], use_ema=vcfg["use_ema"],
                    sess_unit_mask=su_m2, seed=2200 + val_s * 10 + sd, device=device,
                )
                save_v1_checkpoint(loso_ckpt, m, vcfg)
            pred_2 += predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, device=device) / n_c2
            del m
            torch.cuda.empty_cache()
        E_src = np.stack([Y.mean(axis=1) for Y in Y_tr_2], axis=-1)
        Y_emp_w0 = np.einsum("mubs,us->mub", E_src, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        folds_t2[val_s] = {
            "Y_val_trials": Y_val_2.reshape(N_CHARS_TRAIN, 4, D),
            "Y_val_mean": Y_val_2.mean(axis=1).reshape(N_CHARS_TRAIN, D),
            "Y_emp_tr": Y_emp_w0,
            "pred": pred_2,
            "res": res_2,
            "W_tr": W_2,
        }

    # Strict Leave-One-Fold-Out (cal on OTHER 3 folds -> eval on val_s) across ALL 4 sessions!
    t2_oof_ts, t2_ocfs = [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds_t2[val_s]
        sc_cv = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["pred"])
        Y_c = np.concatenate([folds_t2[cs]["Y_val_mean"] for cs in cal_ss], axis=0)
        P_c = np.concatenate([folds_t2[cs]["pred"] for cs in cal_ss], axis=0)
        E_c = np.concatenate([folds_t2[cs]["Y_emp_tr"] for cs in cal_ss], axis=0)
        V_c = np.mean([sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]) for cs in cal_ss], axis=0)
        W_eb_cv = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
        sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb_cv, [P_c, E_c]), V_cal=V_c, n_trials=4.0)
        # Strict OOS T_opt fitted on cal_ss (NOT val_s!) for zero-leakage EM verification
        t_cal_fold = float(np.mean([
            fit_global_temp_nll(
                sc_cv.score_ll(folds_t2[cs]["Y_val_mean"], apply_eb_weights(sc_cv.W, W_eb_cv, [folds_t2[cs]["pred"], folds_t2[cs]["Y_emp_tr"]]),
                               V_query=sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]), n_trials=4.0, kappa=0.30),
                all_chars, device=device,
            )
            for cs in cal_ss
        ]))
        Mu_val_cv = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp_tr"]])
        ll_cv = sc_cv.score_ll(fa["Y_val_mean"], Mu_val_cv, V_query=sc_cv.estimate_trial_var_from_block(fa["Y_val_trials"]), n_trials=4.0, kappa=0.30)
        t_cv = fit_global_temp_nll(ll_cv, all_chars, device=device)
        t2_oof_ts.append(t_cv)
        r_cv = eval_ll_with_swapguard(ll_cv, all_chars, bin_pics, O_mat, sink_temp=t_cal_fold * 0.80, device=device)
        t2_ocfs.append(r_cv["OCF_mbr"])
        np.save(out_dir / f"oof_T2_s{val_s+1}_v3.npy", ll_cv)
        save_scorer(
            out_dir / f"loso_t2_calib_s{val_s+1}.npz",
            sc_cv,
            extra={"W_eb": W_eb_cv, "T_opt_cal": np.array(t_cal_fold, dtype=np.float64), "W_full_fold": fa["W_tr"]},
        )
        print(f"    [{mouse}/{vname} LOSO T2 s{val_s+1} a=0.45] MI={r_cv['MI_bits']:.3f}b Top1={r_cv['Top1_sink']:.1f}% OCF={r_cv['OCF_mbr']:.2f} (dSG={r_cv['Delta_SwapGuard']:+.2f}) T_opt={t_cv:.3f}", flush=True)

    # Pooled final T2 calibrator for session5 fitted across ALL 4 LOSO folds (10,992 cross-day blocks, zero s3 bias!)
    pred_all_ref = np.mean([folds_t2[s]["pred"] for s in range(4)], axis=0)
    sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, pred_all_ref)
    Y_cal_t2 = np.concatenate([folds_t2[s]["Y_val_mean"] for s in range(4)], axis=0)
    P_cal_t2 = np.concatenate([folds_t2[s]["pred"] for s in range(4)], axis=0)
    E_cal_t2 = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in range(4)], axis=0)
    W_eb_t2 = fit_eb_weights(sc_t2.W, Y_cal_t2, [P_cal_t2, E_cal_t2], ridge_w=50.0)
    Mu_cal_t2 = apply_eb_weights(sc_t2.W, W_eb_t2, [P_cal_t2, E_cal_t2])
    V_cal_t2 = np.mean([sc_t2.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in range(4)], axis=0)
    sc_t2.fit_calibration(Y_cal_t2, Mu_cal_t2, V_cal=V_cal_t2, n_trials=4.0)
    t_opt_t2 = float(np.mean(t2_oof_ts))
    save_scorer(out_dir / "calib_t2_v3.npz", sc_t2, extra={"W_eb": W_eb_t2, "T_opt": np.array(t_opt_t2, dtype=np.float64)})
    print(f"  [{mouse}/{vname}] T2 4-Sess Calib saved ({time.time()-t_c2:.1f}s): ALL-4 LOSO OCF={np.mean(t2_ocfs):.2f}, T_opt={t_opt_t2:.3f}", flush=True)

    # ---- PART 4: FULL 4-SESSION ZERO-LEAKAGE TASK 3 SINGLE-TRIAL (rep=0..2 -> rep=3) CALIBRATION (alpha=0.45!) ----
    t_c3 = time.time()
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3)
        Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
    W_3 = compute_whitener(res_3, alpha=0.60)
    su_mask_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
    n_c3 = 2 if vcfg["n_full_seeds"] >= 6 else 1
    preds_3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    for sd in range(n_c3):
        m = train_v1_encoder(
            img_inputs, Y_tr_3, all_chars, W_3, U, B,
            epochs=85, batch_size=64, temp_rank=vcfg["temp_rank"],
            per_unit_temp=vcfg["per_unit_temp"], l1_spatial=0.05, l2_delta=500.0,
            dilated_res=vcfg["dilated_res"], use_ema=vcfg["use_ema"],
            sess_unit_mask=su_mask_3, seed=2300 + sd, device=device,
        )
        for s in range(4):
            preds_3[s] += predict_encoder_tta(m, img_inputs, sess_idx=s, tta_shifts=True, device=device) / n_c3
        del m
        torch.cuda.empty_cache()

    def get_t3_srcs(s_idx: int):
        same_s = Y_tr_3[s_idx].mean(axis=1).reshape(N_CHARS_TRAIN, D)
        oth_s = np.mean([Y_tr_3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s_idx], axis=0)
        return [preds_3[s_idx], same_s, oth_s]

    sc_t3_base = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3.mean(axis=0))
    V_s3_list = [sc_t3_base.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
    t3_ts, t3_ocfs = [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_cv3 = CalibratedWhitenedScorer(alpha=0.45)
        sc_cv3.W = sc_t3_base.W.copy(); sc_cv3.V_base = sc_t3_base.V_base.copy()
        srcs_cal = [np.concatenate([get_t3_srcs(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
        Y_cal = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
        W_eb_3cv = fit_eb_weights(sc_cv3.W, Y_cal, srcs_cal, ridge_w=100.0)
        sc_cv3.fit_calibration(Y_cal, apply_eb_weights(sc_cv3.W, W_eb_3cv, srcs_cal), n_trials=1.0)
        t_cal3 = float(np.mean([
            fit_global_temp_nll(sc_cv3.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv3.W, W_eb_3cv, get_t3_srcs(cs)), V_query=V_s3_list[cs], n_trials=1.0, kappa=0.5), all_chars, device=device)
            for cs in cal_ss
        ]))
        Mu_s = apply_eb_weights(sc_cv3.W, W_eb_3cv, get_t3_srcs(val_s))
        ll_s = sc_cv3.score_ll(Y_val_3[val_s], Mu_s, V_query=V_s3_list[val_s], n_trials=1.0, kappa=0.5, use_calibration=True)
        ts = fit_global_temp_nll(ll_s, all_chars, device=device)
        t3_ts.append(ts)
        r3 = eval_ll_with_swapguard(ll_s, all_chars, bin_pics, O_mat, sink_temp=t_cal3 * 0.85, device=device)
        t3_ocfs.append(r3["OCF_mbr"])
        np.save(out_dir / f"oof_T3_s{val_s+1}_v3.npy", ll_s)
        print(f"    [{mouse}/{vname} T3 s{val_s+1} a=0.45] MI={r3['MI_bits']:.3f}b Top1={r3['Top1_sink']:.1f}% OCF={r3['OCF_mbr']:.2f} (dSG={r3['Delta_SwapGuard']:+.2f}) T_opt={ts:.3f}", flush=True)

    # Final T3 calibrator for test/task3 fitted across ALL 4 sessions' held-out rep=3 (10,992 single trials!)
    sc_t3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, preds_3.mean(axis=0))
    srcs_all = [np.concatenate([get_t3_srcs(s)[k] for s in range(4)], axis=0) for k in range(3)]
    Y_all3 = np.concatenate([Y_val_3[s] for s in range(4)], axis=0)
    W_eb_t3 = fit_eb_weights(sc_t3.W, Y_all3, srcs_all, ridge_w=100.0)
    sc_t3.fit_calibration(Y_all3, apply_eb_weights(sc_t3.W, W_eb_t3, srcs_all), n_trials=1.0)
    t_opt_t3 = float(np.mean(t3_ts))
    save_scorer(out_dir / "calib_t3_v3.npz", sc_t3, extra={"W_eb": W_eb_t3, "T_opt": np.array(t_opt_t3, dtype=np.float64)})
    print(f"  [{mouse}/{vname}] T3 4-Sess Calib saved ({time.time()-t_c3:.1f}s): ALL-4 T3 OCF={np.mean(t3_ocfs):.2f}, T_opt={t_opt_t3:.3f}", flush=True)

    meta = {
        "mouse": mouse,
        "view": vcfg,
        "alpha_t2_t3": 0.45,
        "T1_ocf": t1_ocf_val,
        "T2_loso_all4_ocf": float(np.mean(t2_ocfs)),
        "T3_rep3_all4_ocf": float(np.mean(t3_ocfs)),
        "T_opt_t1_sess": t_opt_t1_sess,
        "T_opt_t2": t_opt_t2,
        "T_opt_t3": t_opt_t3,
        "elapsed_s": float(time.time() - t0),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f">>> FINISHED v3 4-SESS {mouse}/{vname} in {time.time()-t0:.1f}s | T1={meta['T1_ocf']:.2f} T2(all4)={meta['T2_loso_all4_ocf']:.2f} T3(all4)={meta['T3_rep3_all4_ocf']:.2f} <<<", flush=True)


def train_contrastive_full(mouse: str, pics_u8: np.ndarray, n_seeds: int = 4, epochs: int = 85, v2_gabor: bool = True, device: str = "cuda:0"):
    dir_name = "C_contrastive_fine24_v2" if v2_gabor else "C_contrastive_fine24"
    oof_name = "F3_contrastive_fine24_v2" if v2_gabor else "F3_contrastive_fine24"
    out_dir = PROD_DIR / mouse / dir_name
    done_flag = out_dir / "done.json"
    if done_flag.exists():
        print(f"  [SKIP] {mouse}/{dir_name} already complete", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*90}\nTRAIN FAMILY C FULL ({dir_name}): {mouse.upper()} ({n_seeds} seeds x {epochs} ep, gabor={v2_gabor})\n{'='*90}", flush=True)

    img_inputs = build_image_inputs(pics_u8, use_gabor=v2_gabor, gabor_scales=(2 if v2_gabor else 1))
    b24_raw, aux_raw, U = load_mouse_fine_train(mouse)
    b24_cnt = np.maximum(b24_raw.astype(np.float64) ** 2 - 0.375, 0.0).astype(np.float32)
    su_mask = detect_train_sess_unit_mask([b24_cnt[s] for s in range(4)], ratio_thresh=4.0) if v2_gabor else None
    b24_z, aux_z = [], []
    for s in range(4):
        bz, _, _ = zscore_session(b24_raw[s])
        az, _, _ = zscore_session(aux_raw[s])
        b24_z.append(bz)
        aux_z.append(az)
    all_chars = np.arange(N_CHARS_TRAIN)

    for sd in range(n_seeds):
        ckpt_p = out_dir / f"full_seed_{sd}.pt"
        if ckpt_p.exists():
            continue
        m = train_contrastive_decoder(
            img_inputs, b24_z, aux_z, all_chars, U, epochs=epochs,
            sess_unit_mask=su_mask, use_ema=v2_gabor, seed=3000 + sd * 13, device=device,
        )
        torch.save({
            "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
            "n_units": U,
            "n_sessions": 4,
            "emb_dim": 256,
            "in_ch": img_inputs.shape[1],
        }, ckpt_p)
        del m
        torch.cuda.empty_cache()

    # Compute exact 4-session OOF global temperatures from saved F3_contrastive_fine24_v2 OOF LLs!
    oof_c = OOF_DIR / oof_name
    _, unseen_idx = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_idx))
    t2_tags = ["s1", "s2", "s3", "s4"] if (oof_c / f"ll_T2_{mouse}_s1.npy").exists() else ["s3", "s4"]
    t3_tags = ["s1", "s2", "s3", "s4"] if (oof_c / f"ll_T3_{mouse}_s1.npy").exists() else ["s3", "s4"]
    t_t2 = float(np.mean([fit_global_temp_nll(np.load(oof_c / f"ll_T2_{mouse}_{st}.npy"), all_chars, device=device) for st in t2_tags]))
    t_t3 = float(np.mean([fit_global_temp_nll(np.load(oof_c / f"ll_T3_{mouse}_{st}.npy"), all_chars, device=device) for st in t3_tags]))
    if (oof_c / f"ll_T1_{mouse}_s1.npy").exists():
        t_t1 = float(np.mean([
            fit_global_temp_nll(np.load(oof_c / f"ll_T1_{mouse}_s{s+1}.npy"), gt_340, device=device)
            for s in range(4)
        ]))
    else:
        # Fallback to single-session T2 temp rather than buggy t_sum / 4.0 (which underestimates single-session T by ~2.4x!)
        t_t1 = t_t2
    meta = {
        "mouse": mouse, "n_seeds": n_seeds, "epochs": epochs, "n_units": U, "in_ch": int(img_inputs.shape[1]),
        "T_opt_t1_sess": float(t_t1), "T_opt_t2": float(t_t2), "T_opt_t3": float(t_t3),
        "t2_tags": t2_tags, "t3_tags": t3_tags,
        "elapsed_s": float(time.time() - t0),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f">>> FINISHED {mouse}/{dir_name} in {time.time()-t0:.1f}s | T1_s={t_t1:.3f} T2={t_t2:.3f} T3={t_t3:.3f} <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    ap.add_argument("--views", nargs="+", default=[v["name"] for v in CNN_VIEWS] + ["C_contrastive_fine24_v2"])
    ap.add_argument("--recalib-v3", action="store_true")
    args = ap.parse_args()

    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    view_map = {v["name"]: v for v in CNN_VIEWS}

    for mouse in args.mice:
        for vn in args.views:
            if vn == "C_contrastive_fine24_v2":
                train_contrastive_full(mouse, pics_u8, n_seeds=4, epochs=85, v2_gabor=True, device="cuda:0")
            elif vn == "C_contrastive_fine24":
                train_contrastive_full(mouse, pics_u8, n_seeds=4, epochs=85, v2_gabor=False, device="cuda:0")
            elif vn in view_map:
                train_one_cnn_view(mouse, view_map[vn], pics_u8, bin_pics, O_mat, recalib_v3=args.recalib_v3, device="cuda:0")
            else:
                raise ValueError(f"Unknown view {vn}")


if __name__ == "__main__":
    main()
