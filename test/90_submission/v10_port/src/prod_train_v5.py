"""Production v5 Training & Zero-Leakage Calibration Suite (`/data/siclink/work/prod_v5/`).

Leaves `prod_v1/` and `v4` submission 100% UNTOUCHED!
Trains & checkpoints ALL v5 model families in the sharp 2-DOF SessionSTN_v2 canonical retinotopic frame:
  1. Shared zero-leakage coarse `init_shifts` per (mouse, split) computed once on A1 (rc12 anscombe).
  2. ALL 5 CNN Views (A1..A4 V1SpatiotemporalEncoder [9-ch & 5-ch] + A5 V1PyramidSEEncoder [32x32+16x16 SE]):
     - Full-data 4-session SessionSTN_v2 checkpoints (with per-seed learned canonical shifts)
     - Zero-leakage Task 1 unseen-340 calibration (alpha=0.30, cross-session T_opt_sess)
     - Zero-leakage Task 2 ALL-4 LOSO s1..s4 checkpoints + SwapGuard-clean `find_day_shift_v5` + ShiftProxEB
       + Leave-One-Fold-Out calibration (alpha=0.45, both standard & ptGain gs=0.20)
     - Zero-leakage Task 3 ALL-4 rep=0..2 -> rep=3 calibration (alpha=0.45, shift-proximity oth_s)
  3. Shift-Aligned Family B (Exact Woodbury-LOO Multi-Session Gabor KRR) OOF LLs + calibrators.
  4. Shift-Aligned Family C (`C_contrastive_fine24_v5`: 9-ch Gabor + mask + EMA aligned to canonical shifts).

100% restartable per (mouse, view, split, seed). Respects RTX 5090 <= 4 GB VRAM budget.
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
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)
from v1_encoder import build_image_inputs, compute_whitener
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from probe2c_aligned_training_poc import estimate_train_v1_shifts
from gabor_krr import build_mixed_kernel, fit_predict_krr
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    load_o_dir_matrix,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_v1_pyramid_features_warped,
    find_day_shift_v5,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    save_v5_pyramid_checkpoint,
    save_v5_v1_checkpoint,
    score_contrastive_block_warped,
    train_contrastive_decoder_aligned,
    train_session_stn_pyramid_se,
    train_session_stn_v1pro,
)

V5_CNN_VIEWS = [
    dict(name="A1_v1pro_rc12_ansc", rep="rc12", tf="anscombe", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True, is_pyramid=False, n_full=4, n_t1=2, n_t2=2, n_t3=2, epochs_full=90, epochs_cal=85),
    dict(name="A2_v1pro_rc12_raw", rep="rc12", tf="raw", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True, is_pyramid=False, n_full=4, n_t1=1, n_t2=2, n_t3=2, epochs_full=90, epochs_cal=85),
    dict(name="A3_v1pro_rc12ns_ansc", rep="rc12_ns", tf="anscombe", gabor_scales=1, dilated_res=True, temp_rank=6, per_unit_temp=True, is_pyramid=False, n_full=3, n_t1=1, n_t2=1, n_t3=1, epochs_full=90, epochs_cal=85),
    dict(name="A4_v1pro_bin5_ansc", rep="bin5", tf="anscombe", gabor_scales=1, dilated_res=False, temp_rank=3, per_unit_temp=True, is_pyramid=False, n_full=3, n_t1=1, n_t2=1, n_t3=1, epochs_full=90, epochs_cal=85),
    dict(name=A5_NAME, rep="rc12", tf="pow75", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True, is_pyramid=True, n_full=4, n_t1=2, n_t2=2, n_t3=2, epochs_full=90, epochs_cal=85),
]


def ensure_init_shifts(mouse: str, pics_u8: np.ndarray, device: str = "cuda:0") -> dict[str, np.ndarray]:
    """Compute & cache strictly zero-leakage coarse init_shifts per (mouse, split) ONCE on A1 rc12 anscombe."""
    sh_dir = PROD_V5_DIR / mouse / "init_shifts"
    sh_dir.mkdir(parents=True, exist_ok=True)
    keys = ["full", "t1", "t3"] + [f"t2_s{s+1}" for s in range(4)]
    if all((sh_dir / f"init_{k}.npy").exists() for k in keys):
        return {k: np.load(sh_dir / f"init_{k}.npy") for k in keys}

    print(f"\n[InitShifts] Computing zero-leakage coarse init_shifts for {mouse} (reused across all A1..A5)...", flush=True)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    B = ev_raw.shape[-1]; D = U * B
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, _ = get_unseen_340_split()
    out = {}

    # 1. Full 4-session
    p_full = sh_dir / "init_full.npy"
    if not p_full.exists():
        Y_f = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
        res_f = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_f], axis=0) * np.sqrt(4.0 / 3.0)
        W_f = compute_whitener(res_f, alpha=0.60)
        su_f = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
        sh_f = estimate_train_v1_shifts(img_9ch, Y_f, all_chars, W_f, U, B, su_f, device=device, seed=5100)
        np.save(p_full, sh_f)
    out["full"] = np.load(p_full)

    # 2. T1 seen_idx (2,408 chars)
    p_t1 = sh_dir / "init_t1.npy"
    if not p_t1.exists():
        Y_1 = []
        for s in range(4):
            tr, ev = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = ev.copy(); arr[seen_idx] = tr; Y_1.append(arr)
        res_1 = np.concatenate([(Y[seen_idx] - Y[seen_idx].mean(1, keepdims=True)).reshape(-1, D) for Y in Y_1], axis=0) * np.sqrt(4.0 / 3.0)
        W_1 = compute_whitener(res_1, alpha=0.60)
        su_1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)
        sh_1 = estimate_train_v1_shifts(img_9ch, Y_1, seen_idx, W_1, U, B, su_1, device=device, seed=5200)
        np.save(p_t1, sh_1)
    out["t1"] = np.load(p_t1)

    # 3. T2 LOSO s1..s4 (strictly 3 training sessions!)
    for val_s in range(4):
        k = f"t2_s{val_s+1}"
        pk = sh_dir / f"init_{k}.npy"
        if not pk.exists():
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr2, _ = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[tr_ss[0], :1], pre_raw[tr_ss[0], :1])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr2], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            su_2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
            sh_2 = estimate_train_v1_shifts(img_9ch, Y_tr2, all_chars, W_2, U, B, su_2, device=device, seed=5300 + val_s)
            np.save(pk, sh_2)
        out[k] = np.load(pk)

    # 4. T3 rep=0..2 (strictly 3 repeats!)
    p_t3 = sh_dir / "init_t3.npy"
    if not p_t3.exists():
        Y_3 = [preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :1, :1], pre_raw[s, :1, :1])[0] for s in range(4)]
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        sh_3 = estimate_train_v1_shifts(img_9ch, Y_3, all_chars, W_3, U, B, su_3, device=device, seed=5400)
        np.save(p_t3, sh_3)
    out["t3"] = np.load(p_t3)

    print(f"  [{mouse} InitShifts] full={np.round(out['full'],2).tolist()} | t3={np.round(out['t3'],2).tolist()}", flush=True)
    return out


def _train_one_model(vcfg, raw_1ch, Y_list, char_idx, W, init_sh, U, B, su_mask, gabor_mod, epochs, seed, device, batch_size=64):
    if vcfg["is_pyramid"]:
        return train_session_stn_pyramid_se(
            raw_1ch, Y_list, char_idx, W, init_sh, U, B, su_mask, gabor_mod,
            epochs=epochs, batch_size=batch_size, lr=2.8e-3, seed=seed, device=device,
        )
    return train_session_stn_v1pro(
        raw_1ch, Y_list, char_idx, W, init_sh, U, B, su_mask, gabor_mod,
        temp_rank=vcfg["temp_rank"], per_unit_temp=vcfg["per_unit_temp"], dilated_res=vcfg["dilated_res"],
        epochs=epochs, batch_size=batch_size, lr=3e-3, seed=seed, device=device,
    )


def _save_ckpt(vcfg, path, model, sh):
    if vcfg["is_pyramid"]:
        save_v5_pyramid_checkpoint(path, model, sh)
    else:
        save_v5_v1_checkpoint(path, model, vcfg, sh)


def _load_ckpt(vcfg, path, device):
    if vcfg["is_pyramid"]:
        return load_v5_pyramid_checkpoint(path, device=device)
    return load_v5_v1_checkpoint(path, device=device)


def train_cnn_view_v5(
    mouse: str,
    vcfg: dict,
    raw_1ch: np.ndarray,
    bin_pics: np.ndarray,
    O_mat: np.ndarray,
    init_shifts_map: dict[str, np.ndarray],
    device: str = "cuda:0",
):
    vname = vcfg["name"]
    out_dir = PROD_V5_DIR / mouse / vname
    done_flag = out_dir / "done_v5.json"
    if done_flag.exists():
        print(f"  [SKIP] {mouse}/{vname} v5 already complete ({done_flag})", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    is_pyr = vcfg["is_pyramid"]
    gabor_mod = DifferentiableGabor(gabor_scales=vcfg["gabor_scales"]).to(device)
    print(f"\n{'='*96}\nTRAIN V5 SessionSTN_v2: {mouse.upper()} / {vname} (scales={vcfg['gabor_scales']}, pyr={is_pyr}, full={vcfg['n_full']}, t2={vcfg['n_t2']})\n{'='*96}", flush=True)

    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
    B = ev_raw.shape[-1]; D = U * B
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))

    su_mask_full = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
    np.save(out_dir / "sess_unit_mask.npy", su_mask_full)

    # ---- PART 1: FULL-DATA PRODUCTION MODELS (4 SESSIONS) ----
    Y_full_list = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
    res_full = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full_list], axis=0) * np.sqrt(4.0 / 3.0)
    W_full = compute_whitener(res_full, alpha=0.60)
    np.save(out_dir / "whitener_full.npy", W_full)

    t_f = time.time()
    full_shs = []
    n_tr_f = 0
    for sd in range(vcfg["n_full"]):
        ckpt_p = out_dir / f"full_seed_{sd}.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            full_shs.append(ck["sess_shifts"].astype(np.float32))
            continue
        m, sh = _train_one_model(vcfg, raw_1ch, Y_full_list, all_chars, W_full, init_shifts_map["full"], U, B, su_mask_full, gabor_mod, vcfg["epochs_full"], 6000 + sd * 17, device)
        _save_ckpt(vcfg, ckpt_p, m, sh)
        full_shs.append(sh)
        n_tr_f += 1
        del m; torch.cuda.empty_cache()
    full_sh_mean = np.mean(full_shs, axis=0).astype(np.float32)
    np.save(out_dir / "full_shifts.npy", full_sh_mean)
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  [{mouse}/{vname}] FULL ({n_tr_f}/{vcfg['n_full']} trained in {time.time()-t_f:.1f}s, peakVRAM={vram_gb:.2f}GB) | shifts={np.round(full_sh_mean,2).tolist()}", flush=True)

    # ---- PART 2: ZERO-LEAKAGE TASK 1 UNSEEN-340 CALIBRATION ----
    t_c1 = time.time()
    Y_t1_list = []
    for s in range(4):
        tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
        arr = ev_s.copy(); arr[seen_idx] = tr_s; Y_t1_list.append(arr)
    res_t1 = np.concatenate([(Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
    W_t1 = compute_whitener(res_t1, alpha=0.60)
    su_mask_t1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)

    preds_t1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    t1_shs = []
    for sd in range(vcfg["n_t1"]):
        ck_t1 = out_dir / f"t1_cal_seed_{sd}.pt"
        if ck_t1.exists():
            m, sh = _load_ckpt(vcfg, ck_t1, device)
        else:
            m, sh = _train_one_model(vcfg, raw_1ch, Y_t1_list, seen_idx, W_t1, init_shifts_map["t1"], U, B, su_mask_t1, gabor_mod, vcfg["epochs_cal"], 6100 + sd * 13, device)
            _save_ckpt(vcfg, ck_t1, m, sh)
        t1_shs.append(sh)
        for s in range(4):
            preds_t1[s] += predict_stn_tta([m], raw_1ch, gabor_mod, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, is_pyramid=is_pyr, device=device) / vcfg["n_t1"]
        del m; torch.cuda.empty_cache()
    t1_sh_mean = np.mean(t1_shs, axis=0).astype(np.float32)
    np.save(out_dir / "t1_shifts.npy", t1_sh_mean)

    sc_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
    ll_t1_uncal = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
    for s in range(4):
        Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
        V_blk = sc_t1.estimate_trial_var_from_block(Y_un_tr)
        ll_s_u = sc_t1.score_ll(Y_un_tr.mean(1), preds_t1[s, unseen_idx], V_query=V_blk, n_trials=4.0, use_calibration=False)
        ll_t1_uncal += ll_s_u
    r_t1 = eval_ll_with_swapguard(ll_t1_uncal, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device)
    t1_ocf_val = float(r_t1["OCF_mbr"]); t1_mi_val = float(r_t1["MI_bits"])

    Y_un_cal = np.concatenate([Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)], axis=0)
    Mu_un_cal = np.concatenate([preds_t1[s, unseen_idx] for s in range(4)], axis=0)
    V_un_cal = np.mean([sc_t1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)], axis=0)
    sc_t1.fit_calibration(Y_un_cal, Mu_un_cal, V_cal=V_un_cal, n_trials=4.0)

    # Strictly cross-session single-session T_opt_sess (fit calib on s0,s1 -> eval temp on s2,s3; AND vice versa for all 4 OOF!)
    t_sess_list = []
    for fit_pair, eval_pair in [((0, 1), (2, 3)), ((2, 3), (0, 1))]:
        sc_cv1 = CalibratedWhitenedScorer(alpha=0.30)
        sc_cv1.W = sc_t1.W.copy(); sc_cv1.V_base = sc_t1.V_base.copy()
        sc_cv1.fit_calibration(
            np.concatenate([Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in fit_pair], axis=0),
            np.concatenate([preds_t1[s, unseen_idx] for s in fit_pair], axis=0),
            V_cal=0.5 * sum(sc_cv1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in fit_pair),
            n_trials=4.0,
        )
        for s in eval_pair:
            Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
            V_blk = sc_cv1.estimate_trial_var_from_block(Y_un_tr)
            ll_s = sc_cv1.score_ll(Y_un_tr.mean(1), preds_t1[s, unseen_idx], V_query=V_blk, n_trials=4.0, kappa=0.5, use_calibration=True)
            np.save(out_dir / f"oof_T1_unseen_s{s+1}.npy", ll_s)
            t_sess_list.append(fit_global_temp_nll(ll_s, gt_340, device=device))
    t_opt_t1_sess = float(np.mean(t_sess_list))
    save_scorer(out_dir / "calib_t1.npz", sc_t1, extra={"T_opt_sess": np.array(t_opt_t1_sess, dtype=np.float64)})
    print(f"  [{mouse}/{vname}] T1 Calib ({time.time()-t_c1:.1f}s): OCF={t1_ocf_val:.2f} MI={t1_mi_val:.3f}b Top1={r_t1['Top1_sink']:.1f}% T_sess={t_opt_t1_sess:.3f}", flush=True)

    # ---- PART 3: FULL 4-SESSION ZERO-LEAKAGE TASK 2 LOSO (s1..s4) + SWAPGUARD-CLEAN SHIFT FINDER ----
    t_c2 = time.time()
    folds_t2 = {}
    shift_sg_log = []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
        Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        su_m2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
        res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
        W_2 = compute_whitener(res_2, alpha=0.60)

        ms, sh_list = [], []
        for sd in range(vcfg["n_t2"]):
            loso_ck = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if loso_ck.exists():
                m, sh = _load_ckpt(vcfg, loso_ck, device)
            else:
                m, sh = _train_one_model(vcfg, raw_1ch, Y_tr_2, all_chars, W_2, init_shifts_map[f"t2_s{val_s+1}"], U, B, su_m2, gabor_mod, vcfg["epochs_cal"], 6200 + val_s * 10 + sd, device)
                _save_ckpt(vcfg, loso_ck, m, sh)
            ms.append(m); sh_list.append(sh)
        sh_tr = np.mean(sh_list, axis=0).astype(np.float32)

        Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); Y_m = Y_val_tr.mean(1)
        p_ref = predict_stn_tta(ms, raw_1ch, gabor_mod, 0.0, 0.0, tta=False, is_pyramid=is_pyr, batch_size=512, device=device)
        sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p_ref)
        V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
        inv_std_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
        dy_v, dx_v, sh_gain = find_day_shift_v5(ms, raw_1ch, gabor_mod, Y_m, sc_tmp.W, inv_std_tmp, b_cal=None, max_shift=7, is_pyramid=is_pyr, device=device)

        # Mandatory Unit-Perm Shift SwapGuard on A1 (all 4 folds!) to prove 0 false shifts on sharp SessionSTN_v2!
        if vname == "A1_v1pro_rc12_ansc":
            up = np.random.default_rng(7900 + val_s + (0 if mouse == "mice1" else 50)).permutation(U)
            Y_up_tr = Y_val_2[:, :, up, :].reshape(N_CHARS_TRAIN, 4, D)
            V_up = sc_tmp.estimate_trial_var_from_block(Y_up_tr)
            isd_up = 1.0 / np.sqrt(np.maximum(V_up / 4.0, 1e-5))
            ny_n, nx_n, ng_n = find_day_shift_v5(ms[:1], raw_1ch, gabor_mod, Y_up_tr.mean(1), sc_tmp.W, isd_up, b_cal=None, max_shift=7, is_pyramid=is_pyr, device=device)
            shift_sg_log.append((f"{mouse}_s{val_s+1}", (dy_v, dx_v), round(sh_gain, 5), (ny_n, nx_n), round(ng_n, 5)))
            print(f"    [A1 Shift-SG {mouse} s{val_s+1}] REAL=({dy_v:+.1f},{dx_v:+.1f}) g={sh_gain:+.5f} | UNIT-PERM NULL=({ny_n:+.1f},{nx_n:+.1f}) g={ng_n:+.5f}", flush=True)

        pred_al = predict_stn_tta(ms, raw_1ch, gabor_mod, dy_v, dx_v, sess_idx=None, tta=True, is_pyramid=is_pyr, device=device)
        w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, (dy_v, dx_v), sigma_px=2.5)
        E_src = np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1)
        Y_emp_prox = np.einsum("mubs,us->mub", E_src, w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

        np.savez(
            out_dir / f"loso_t2_meta_s{val_s+1}.npz",
            tr_shifts=sh_tr,
            val_shift=np.array([dy_v, dx_v], dtype=np.float32),
            shift_gain=np.array(sh_gain, dtype=np.float32),
            w0_prox=w0_prox,
            pred_al=pred_al,
        )
        folds_t2[val_s] = {
            "Y_val_trials": Y_val_tr, "Y_val_mean": Y_m, "Y_emp_tr": Y_emp_prox,
            "pred": pred_al, "res": res_2, "W_tr": W_2, "sh_tr": sh_tr, "val_shift": (dy_v, dx_v),
        }
        for m in ms:
            del m
        torch.cuda.empty_cache()

    # Leave-One-Fold-Out T2 calibration across s1..s4 (both standard AND ptGain gs=0.20!)
    t2_oof_ts, t2_oof_ts_g, t2_ocfs, t2_ocfs_g = [], [], [], []
    ll_t2_g_cache = {}
    sc_t2_fold_cache = {}
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds_t2[val_s]
        sc_cv = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["pred"])
        W_inv = np.linalg.inv(sc_cv.W)
        Y_c = np.concatenate([folds_t2[cs]["Y_val_mean"] for cs in cal_ss], axis=0)
        P_c = np.concatenate([folds_t2[cs]["pred"] for cs in cal_ss], axis=0)
        E_c = np.concatenate([folds_t2[cs]["Y_emp_tr"] for cs in cal_ss], axis=0)
        V_c = np.mean([sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]) for cs in cal_ss], axis=0)
        W_eb_cv = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
        sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb_cv, [P_c, E_c], W_inv=W_inv), V_cal=V_c, n_trials=4.0)

        t_cal_fold = float(np.mean([
            fit_global_temp_nll(
                sc_cv.score_ll(folds_t2[cs]["Y_val_mean"], apply_eb_weights(sc_cv.W, W_eb_cv, [folds_t2[cs]["pred"], folds_t2[cs]["Y_emp_tr"]], W_inv=W_inv),
                               V_query=sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]), n_trials=4.0, kappa=0.30),
                all_chars, device=device,
            )
            for cs in cal_ss
        ]))
        V_val = sc_cv.estimate_trial_var_from_block(fa["Y_val_trials"])
        Mu_val = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp_tr"]], W_inv=W_inv)
        ll_cv = sc_cv.score_ll(fa["Y_val_mean"], Mu_val, V_query=V_val, n_trials=4.0, kappa=0.30)
        ll_cv_g = sum(sc_cv.score_ll(fa["Y_val_trials"][:, k], Mu_val, V_query=V_val, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
        ll_t2_g_cache[val_s] = ll_cv_g
        sc_t2_fold_cache[val_s] = (sc_cv, W_eb_cv, t_cal_fold, ll_cv)

    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds_t2[val_s]
        sc_cv, W_eb_cv, t_cal_fold, ll_cv = sc_t2_fold_cache[val_s]
        ll_cv_g = ll_t2_g_cache[val_s]
        t_cv = fit_global_temp_nll(ll_cv, all_chars, device=device)
        t_cv_g = fit_global_temp_nll(ll_cv_g, all_chars, device=device)
        t_cal_g = float(np.mean([fit_global_temp_nll(ll_t2_g_cache[cs], all_chars, device=device) for cs in cal_ss]))
        t2_oof_ts.append(t_cv); t2_oof_ts_g.append(t_cv_g)
        r_cv = eval_ll_with_swapguard(ll_cv, all_chars, bin_pics, O_mat, sink_temp=t_cal_fold * 0.80, device=device)
        r_cvg = eval_ll_with_swapguard(ll_cv_g, all_chars, bin_pics, O_mat, sink_temp=t_cal_g * 0.80, device=device)
        t2_ocfs.append(r_cv["OCF_mbr"]); t2_ocfs_g.append(r_cvg["OCF_mbr"])
        np.save(out_dir / f"oof_T2_s{val_s+1}.npy", ll_cv)
        np.save(out_dir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_cv_g)
        save_scorer(
            out_dir / f"loso_t2_calib_s{val_s+1}.npz", sc_cv,
            extra={
                "W_eb": W_eb_cv, "T_opt_cal": np.array(t_cal_fold, dtype=np.float64),
                "T_opt_ptgain_cal": np.array(t_cal_g, dtype=np.float64),
                "W_full_fold": fa["W_tr"], "tr_shifts": fa["sh_tr"],
                "val_shift": np.array(fa["val_shift"], dtype=np.float32),
            },
        )
        print(f"    [{mouse}/{vname} LOSO T2 s{val_s+1}] sh={fa['val_shift']} | OCF={r_cv['OCF_mbr']:5.2f} (+ptG={r_cvg['OCF_mbr']:5.2f}) dSG={r_cv['Delta_SwapGuard']:+5.2f} MI={r_cv['MI_bits']:.3f}b Top1={r_cv['Top1_sink']:.1f}%", flush=True)

    # Pooled final T2 calibrator across all 4 LOSO folds
    sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, np.mean([folds_t2[s]["pred"] for s in range(4)], axis=0))
    W_inv_t2 = np.linalg.inv(sc_t2.W)
    Y_c2 = np.concatenate([folds_t2[s]["Y_val_mean"] for s in range(4)], axis=0)
    P_c2 = np.concatenate([folds_t2[s]["pred"] for s in range(4)], axis=0)
    E_c2 = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in range(4)], axis=0)
    W_eb_t2 = fit_eb_weights(sc_t2.W, Y_c2, [P_c2, E_c2], ridge_w=50.0)
    V_c2 = np.mean([sc_t2.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in range(4)], axis=0)
    sc_t2.fit_calibration(Y_c2, apply_eb_weights(sc_t2.W, W_eb_t2, [P_c2, E_c2], W_inv=W_inv_t2), V_cal=V_c2, n_trials=4.0)
    t_opt_t2 = float(np.mean(t2_oof_ts)); t_opt_t2_g = float(np.mean(t2_oof_ts_g))
    save_scorer(out_dir / "calib_t2.npz", sc_t2, extra={"W_eb": W_eb_t2, "T_opt": np.array(t_opt_t2, dtype=np.float64), "T_opt_ptgain": np.array(t_opt_t2_g, dtype=np.float64)})
    print(f"  [{mouse}/{vname}] T2 4-Sess Calib ({time.time()-t_c2:.1f}s): ALL-4 OCF={np.mean(t2_ocfs):.2f} (+ptG={np.mean(t2_ocfs_g):.2f}), T_opt={t_opt_t2:.3f}", flush=True)

    # ---- PART 4: FULL 4-SESSION ZERO-LEAKAGE TASK 3 (rep=0..2 -> rep=3) ----
    t_c3 = time.time()
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
    W_3 = compute_whitener(res_3, alpha=0.60)
    su_mask_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)

    preds_3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    t3_shs = []
    for sd in range(vcfg["n_t3"]):
        ck_t3 = out_dir / f"t3_cal_seed_{sd}.pt"
        if ck_t3.exists():
            m, sh = _load_ckpt(vcfg, ck_t3, device)
        else:
            m, sh = _train_one_model(vcfg, raw_1ch, Y_tr_3, all_chars, W_3, init_shifts_map["t3"], U, B, su_mask_3, gabor_mod, vcfg["epochs_cal"], 6300 + sd * 13, device)
            _save_ckpt(vcfg, ck_t3, m, sh)
        t3_shs.append(sh)
        for s in range(4):
            preds_3[s] += predict_stn_tta([m], raw_1ch, gabor_mod, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, is_pyramid=is_pyr, device=device) / vcfg["n_t3"]
        del m; torch.cuda.empty_cache()
    sh3 = np.mean(t3_shs, axis=0).astype(np.float32)
    np.save(out_dir / "t3_shifts.npy", sh3)
    if vname == "A2_v1pro_rc12_raw":
        np.save(out_dir / "t3_oof_preds_a2.npy", preds_3)

    def get_t3_srcs(s_idx: int):
        same_s = Y_tr_3[s_idx].mean(1).reshape(N_CHARS_TRAIN, D)
        oths = [os for os in range(4) if os != s_idx]
        ds = np.sqrt((sh3[oths, 0] - sh3[s_idx, 0]) ** 2 + (sh3[oths, 1] - sh3[s_idx, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
        oth_s = sum(wp[k] * Y_tr_3[os].mean(1).reshape(N_CHARS_TRAIN, D) for k, os in enumerate(oths))
        return [preds_3[s_idx], same_s, oth_s]

    sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3.mean(0))
    W_inv3 = np.linalg.inv(sc3_b.W)
    V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
    t3_ts, t3_ocfs = [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_cv3 = CalibratedWhitenedScorer(alpha=0.45); sc_cv3.W = sc3_b.W.copy(); sc_cv3.V_base = sc3_b.V_base.copy()
        srcs_c = [np.concatenate([get_t3_srcs(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
        Y_c = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
        W_eb3 = fit_eb_weights(sc_cv3.W, Y_c, srcs_c, ridge_w=100.0)
        sc_cv3.fit_calibration(Y_c, apply_eb_weights(sc_cv3.W, W_eb3, srcs_c, W_inv=W_inv3), n_trials=1.0)
        t_cal3 = float(np.mean([fit_global_temp_nll(sc_cv3.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv3.W, W_eb3, get_t3_srcs(cs), W_inv=W_inv3), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
        ll_s = sc_cv3.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv3.W, W_eb3, get_t3_srcs(val_s), W_inv=W_inv3), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
        ts = fit_global_temp_nll(ll_s, all_chars, device=device)
        t3_ts.append(ts)
        r3 = eval_ll_with_swapguard(ll_s, all_chars, bin_pics, O_mat, sink_temp=t_cal3 * 0.85, device=device)
        t3_ocfs.append(r3["OCF_mbr"])
        np.save(out_dir / f"oof_T3_s{val_s+1}.npy", ll_s)
        print(f"    [{mouse}/{vname} T3 s{val_s+1}] OCF={r3['OCF_mbr']:5.2f} dSG={r3['Delta_SwapGuard']:+5.2f} MI={r3['MI_bits']:.3f}b Top1={r3['Top1_sink']:.1f}%", flush=True)

    sc_t3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, preds_3.mean(0))
    W_inv_t3 = np.linalg.inv(sc_t3.W)
    srcs_all = [np.concatenate([get_t3_srcs(s)[k] for s in range(4)], axis=0) for k in range(3)]
    Y_all3 = np.concatenate([Y_val_3[s] for s in range(4)], axis=0)
    W_eb_t3 = fit_eb_weights(sc_t3.W, Y_all3, srcs_all, ridge_w=100.0)
    sc_t3.fit_calibration(Y_all3, apply_eb_weights(sc_t3.W, W_eb_t3, srcs_all, W_inv=W_inv_t3), n_trials=1.0)
    t_opt_t3 = float(np.mean(t3_ts))
    save_scorer(out_dir / "calib_t3.npz", sc_t3, extra={"W_eb": W_eb_t3, "T_opt": np.array(t_opt_t3, dtype=np.float64)})
    print(f"  [{mouse}/{vname}] T3 4-Sess Calib ({time.time()-t_c3:.1f}s): ALL-4 OCF={np.mean(t3_ocfs):.2f}, T_opt={t_opt_t3:.3f}", flush=True)

    meta = {
        "mouse": mouse, "view": vcfg, "T1_ocf": t1_ocf_val, "T1_mi": t1_mi_val,
        "T2_loso_all4_ocf": float(np.mean(t2_ocfs)), "T2_loso_all4_ptgain_ocf": float(np.mean(t2_ocfs_g)),
        "T3_rep3_all4_ocf": float(np.mean(t3_ocfs)),
        "T_opt_t1_sess": t_opt_t1_sess, "T_opt_t2": t_opt_t2, "T_opt_t2_ptgain": t_opt_t2_g, "T_opt_t3": t_opt_t3,
        "full_shifts": full_sh_mean.tolist(), "t1_shifts": t1_sh_mean.tolist(), "t3_shifts": sh3.tolist(),
        "shift_sg_log": shift_sg_log, "elapsed_s": float(time.time() - t0),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f">>> FINISHED V5 {mouse}/{vname} in {time.time()-t0:.1f}s | T1={t1_ocf_val:.2f} T2={meta['T2_loso_all4_ocf']:.2f}(+G={meta['T2_loso_all4_ptgain_ocf']:.2f}) T3={meta['T3_rep3_all4_ocf']:.2f} <<<", flush=True)


def build_aligned_krr_v5(mouse: str, raw_1ch: np.ndarray, bin_pics: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0"):
    """Build Shift-Aligned Woodbury-LOO Gabor KRR OOF LLs (T1, T2 ALL-4, T3 ALL-4) strictly in A1 canonical frame!"""
    out_dir = PROD_V5_DIR / mouse / "KRR_v5"
    done_flag = out_dir / "done_v5.json"
    if done_flag.exists():
        print(f"  [SKIP] {mouse}/KRR_v5 already complete", flush=True)
        return
    a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
    assert (a1_dir / "done_v5.json").exists(), f"Run A1_v1pro_rc12_ansc for {mouse} before KRR_v5!"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*96}\nBUILD SHIFT-ALIGNED FAMILY B (Woodbury-LOO Gabor KRR_v5): {mouse.upper()}\n{'='*96}", flush=True)

    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    B = ev_raw.shape[-1]; D = U * B
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, unseen_idx = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_idx))
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    # 1. Task 2 ALL-4 LOSO (aligned to A1's zero-leakage per-fold tr_shifts & val_shift!)
    folds = {}
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        with np.load(a1_dir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
            tr_sh = z["tr_shifts"].astype(np.float32)
            val_sh = tuple(float(x) for x in z["val_shift"])
            w0_prox = z["w0_prox"].astype(np.float32)
        Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
        Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
        Y_emp_p = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        pred_k = predict_shift_aligned_krr_loo(raw_1ch, Y_emp_s, tr_sh, val_sh, w0_prox, U, B, ref_stats, lam=0.35, device=device)
        folds[val_s] = {
            "Y_tr": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_m": Y_val.mean(1).reshape(N_CHARS_TRAIN, D),
            "Y_emp": Y_emp_p, "pred": pred_k, "res": res_2,
        }
    t2_ocfs, t2_ts, t2_ts_g = [], [], []
    krr_t2_g_cache = {}
    krr_t2_sc_cache = {}
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds[val_s]
        sc = CalibratedWhitenedScorer(alpha=0.75).fit_basis(fa["res"], fa["pred"])
        W_inv = np.linalg.inv(sc.W)
        Yc = np.concatenate([folds[cs]["Y_m"] for cs in cal_ss], axis=0)
        Pc = np.concatenate([folds[cs]["pred"] for cs in cal_ss], axis=0)
        Ec = np.concatenate([folds[cs]["Y_emp"] for cs in cal_ss], axis=0)
        Vc = np.mean([sc.estimate_trial_var_from_block(folds[cs]["Y_tr"]) for cs in cal_ss], axis=0)
        Web = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
        sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)
        t_c = float(np.mean([fit_global_temp_nll(sc.score_ll(folds[cs]["Y_m"], apply_eb_weights(sc.W, Web, [folds[cs]["pred"], folds[cs]["Y_emp"]], W_inv=W_inv), V_query=sc.estimate_trial_var_from_block(folds[cs]["Y_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device) for cs in cal_ss]))
        V_val = sc.estimate_trial_var_from_block(fa["Y_tr"])
        Mu_val = apply_eb_weights(sc.W, Web, [fa["pred"], fa["Y_emp"]], W_inv=W_inv)
        ll = sc.score_ll(fa["Y_m"], Mu_val, V_query=V_val, n_trials=4.0, kappa=0.30)
        ll_g = sum(sc.score_ll(fa["Y_tr"][:, k], Mu_val, V_query=V_val, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
        krr_t2_g_cache[val_s] = ll_g
        krr_t2_sc_cache[val_s] = (sc, Web, t_c, ll)

    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds[val_s]
        sc, Web, t_c, ll = krr_t2_sc_cache[val_s]
        ll_g = krr_t2_g_cache[val_s]
        t_cg = float(np.mean([fit_global_temp_nll(krr_t2_g_cache[cs], all_chars, device=device) for cs in cal_ss]))
        t2_ts.append(fit_global_temp_nll(ll, all_chars, device=device))
        t2_ts_g.append(fit_global_temp_nll(ll_g, all_chars, device=device))
        r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.80, device=device)
        t2_ocfs.append(r["OCF_mbr"])
        np.save(out_dir / f"oof_T2_s{val_s+1}.npy", ll)
        np.save(out_dir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_g)
        np.save(out_dir / f"pred_krr_T2_s{val_s+1}.npy", fa["pred"])
        save_scorer(out_dir / f"loso_t2_calib_s{val_s+1}.npz", sc, extra={"W_eb": Web, "T_opt_cal": np.array(t_c, dtype=np.float64), "T_opt_ptgain_cal": np.array(t_cg, dtype=np.float64)})
        print(f"    [{mouse}/KRR_v5 T2 s{val_s+1}] OCF={r['OCF_mbr']:5.2f} dSG={r['Delta_SwapGuard']:+5.2f} MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:.1f}%", flush=True)

    # 2. Task 3 ALL-4 (aligned to A1/t3_shifts.npy!)
    sh3 = np.load(a1_dir / "t3_shifts.npy")
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
    Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
    preds_3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    for s in range(4):
        ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
        w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
        preds_3[s] = predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device)

    def get_k3_srcs(si):
        oths = [os for os in range(4) if os != si]
        ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
        oth_s = sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths))
        return [preds_3[si], Y_s3_m[si], oth_s]

    sc3_b = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_3.mean(0))
    W_inv3 = np.linalg.inv(sc3_b.W)
    V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
    t3_ocfs, t3_ts = [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc = CalibratedWhitenedScorer(alpha=0.60); sc.W = sc3_b.W.copy(); sc.V_base = sc3_b.V_base.copy()
        srcs_c = [np.concatenate([get_k3_srcs(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
        Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
        Web = fit_eb_weights(sc.W, Yc, srcs_c, ridge_w=100.0)
        sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, srcs_c, W_inv=W_inv3), n_trials=1.0)
        t_c = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_val_3[cs], apply_eb_weights(sc.W, Web, get_k3_srcs(cs), W_inv=W_inv3), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
        ll = sc.score_ll(Y_val_3[val_s], apply_eb_weights(sc.W, Web, get_k3_srcs(val_s), W_inv=W_inv3), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
        t3_ts.append(fit_global_temp_nll(ll, all_chars, device=device))
        r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.85, device=device)
        t3_ocfs.append(r["OCF_mbr"])
        np.save(out_dir / f"oof_T3_s{val_s+1}.npy", ll)
        print(f"    [{mouse}/KRR_v5 T3 s{val_s+1}] OCF={r['OCF_mbr']:5.2f} dSG={r['Delta_SwapGuard']:+5.2f} MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:.1f}%", flush=True)

    # 3. Task 1 unseen_340 (aligned to A1/t1_shifts.npy!)
    sh1 = np.load(a1_dir / "t1_shifts.npy")
    Y_k_tr1, Y_k_ev1 = [], []
    for s in range(4):
        tr_k, ev_k = preprocess_train_and_test_same_session(
            ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s, unseen_idx], pre_raw[s, unseen_idx], zscore_test_by_train=False,
        )
        Y_k_tr1.append(tr_k); Y_k_ev1.append(ev_k.reshape(len(unseen_idx), 4, D))
    res_k1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_k_tr1], axis=0) * np.sqrt(4.0 / 3.0)
    # Extract shift-aligned V1 pyramid features for each training session s on seen_idx & unseen_idx
    X_seen_s, X_un_s = [], []
    for s in range(4):
        xs_all, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh1[s, 0]), float(sh1[s, 1]), ref_stats=ref_stats, device=device)
        X_seen_s.append(xs_all[seen_idx]); X_un_s.append(xs_all[unseen_idx])
    pk_un = []
    for s in range(4):
        ds = np.sqrt((sh1[:, 0] - sh1[s, 0]) ** 2 + (sh1[:, 1] - sh1[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
        p_s = np.zeros((len(unseen_idx), D), dtype=np.float32)
        for os in range(4):
            K_ss, _, _ = build_mixed_kernel(X_seen_s[os], X_seen_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
            K_us, _, _ = build_mixed_kernel(X_un_s[s], X_seen_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
            p_s += float(wp[os]) * fit_predict_krr(K_ss, K_us, Y_k_tr1[os].mean(1).reshape(len(seen_idx), D), lam=0.35, loo=False)
        pk_un.append(p_s - p_s.mean(0, keepdims=True))
    sc_k1 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_k1, np.mean(pk_un, axis=0))
    t1_ts = []
    for fit_pair, eval_pair in [((0, 1), (2, 3)), ((2, 3), (0, 1))]:
        sc_cv1 = CalibratedWhitenedScorer(alpha=0.45); sc_cv1.W = sc_k1.W.copy(); sc_cv1.V_base = sc_k1.V_base.copy()
        sc_cv1.fit_calibration(
            np.concatenate([Y_k_ev1[s].mean(1) - Y_k_ev1[s].mean(1).mean(0, keepdims=True) for s in fit_pair], axis=0),
            np.concatenate([pk_un[s] for s in fit_pair], axis=0),
            V_cal=0.5 * sum(sc_cv1.estimate_trial_var_from_block(Y_k_ev1[s]) for s in fit_pair), n_trials=4.0,
        )
        for s in eval_pair:
            ll_s = sc_cv1.score_ll(Y_k_ev1[s].mean(1) - Y_k_ev1[s].mean(1).mean(0, keepdims=True), pk_un[s], V_query=sc_cv1.estimate_trial_var_from_block(Y_k_ev1[s]), n_trials=4.0, kappa=0.30, use_calibration=True)
            np.save(out_dir / f"oof_T1_unseen_s{s+1}.npy", ll_s)
            t1_ts.append(fit_global_temp_nll(ll_s, gt_340, device=device))
    sc_k1.fit_calibration(
        np.concatenate([Y_k_ev1[s].mean(1) - Y_k_ev1[s].mean(1).mean(0, keepdims=True) for s in range(4)], axis=0),
        np.concatenate(pk_un, axis=0),
        V_cal=np.mean([sc_k1.estimate_trial_var_from_block(Y_k_ev1[s]) for s in range(4)], axis=0), n_trials=4.0,
    )
    save_scorer(out_dir / "calib_t1.npz", sc_k1, extra={"T_opt_sess": np.array(float(np.mean(t1_ts)), dtype=np.float64)})
    r1_k = eval_ll_with_swapguard(sum(np.load(out_dir / f"oof_T1_unseen_s{s+1}.npy") for s in range(4)), gt_340, bin_pics[unseen_idx], O_mat[np.ix_(unseen_idx, unseen_idx)], sink_temp=float(np.mean(t1_ts)) * 0.80, device=device)
    print(f"    [{mouse}/KRR_v5 T1] OCF={r1_k['OCF_mbr']:.2f} MI={r1_k['MI_bits']:.3f}b Top1={r1_k['Top1_sink']:.1f}% T1_s={np.mean(t1_ts):.3f}", flush=True)

    meta = {
        "mouse": mouse, "T1_ocf": float(r1_k["OCF_mbr"]), "T2_all4_ocf": float(np.mean(t2_ocfs)), "T3_all4_ocf": float(np.mean(t3_ocfs)),
        "T_opt_t1_sess": float(np.mean(t1_ts)), "T_opt_t2": float(np.mean(t2_ts)), "T_opt_t2_ptgain": float(np.mean(t2_ts_g)), "T_opt_t3": float(np.mean(t3_ts)), "elapsed_s": float(time.time() - t0),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f">>> FINISHED {mouse}/KRR_v5 ({time.time()-t0:.1f}s) | T2_all4={meta['T2_all4_ocf']:.2f} T3_all4={meta['T3_all4_ocf']:.2f} <<<", flush=True)


def train_contrastive_v5(mouse: str, raw_1ch: np.ndarray, bin_pics: np.ndarray, O_mat: np.ndarray, n_full: int = 3, epochs: int = 85, device: str = "cuda:0"):
    """Train Shift-Aligned Family C_v2 (`C_contrastive_fine24_v5`) strictly in A1 canonical retinotopic frame!"""
    out_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
    done_flag = out_dir / "done_v5.json"
    if done_flag.exists():
        print(f"  [SKIP] {mouse}/C_contrastive_fine24_v5 already complete", flush=True)
        return
    a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
    assert (a1_dir / "done_v5.json").exists(), f"Run A1_v1pro_rc12_ansc for {mouse} before C_v5!"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*96}\nTRAIN SHIFT-ALIGNED FAMILY C_v5 (Contrastive Fine24): {mouse.upper()} (full={n_full}, ep={epochs})\n{'='*96}", flush=True)

    g9 = DifferentiableGabor(gabor_scales=2).to(device)
    b24_raw, aux_raw, U = load_mouse_fine_train(mouse)
    b24_cnt = np.maximum(b24_raw.astype(np.float64) ** 2 - 0.375, 0.0).astype(np.float32)
    b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
    aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
    su_full = detect_train_sess_unit_mask([b24_cnt[s] for s in range(4)], ratio_thresh=4.0)
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, unseen_idx = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_idx))
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]

    def save_c(path, m, sh):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "n_units": U, "n_sessions": m.n_sessions, "emb_dim": 256, "in_ch": 9, "sess_shifts": sh.astype(np.float32)}, path)

    def load_c(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
        m.load_state_dict(ck["state_dict"]); m.eval()
        return m, ck["sess_shifts"].astype(np.float32)

    # 1. Full 4-session models
    sh_full = np.load(a1_dir / "full_shifts.npy")
    for sd in range(n_full):
        ckp = out_dir / f"full_seed_{sd}.pt"
        if ckp.exists():
            continue
        m = train_contrastive_decoder_aligned(raw_1ch, b24_z, aux_z, all_chars, sh_full, g9, U, epochs=epochs, batch_size=192, sess_unit_mask=su_full, use_ema=True, seed=7000 + sd * 13, device=device)
        save_c(ckp, m, sh_full)
        del m; torch.cuda.empty_cache()

    # 2. T1 unseen_340 OOF
    sh_t1 = np.load(a1_dir / "t1_shifts.npy")
    ck1 = out_dir / "t1_cal_seed_0.pt"
    if ck1.exists():
        m1, _ = load_c(ck1)
    else:
        m1 = train_contrastive_decoder_aligned(raw_1ch, b24_z, aux_z, seen_idx, sh_t1, g9, U, epochs=epochs, batch_size=192, sess_unit_mask=su_full, use_ema=True, seed=7100, device=device)
        save_c(ck1, m1, sh_t1)
    ll_t1_sum = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
    t1_ts = []
    for s in range(4):
        ll_s = score_contrastive_block_warped([m1], raw_1ch[unseen_idx], g9, b24_z[s][unseen_idx], aux_z[s][unseen_idx], dy=float(sh_t1[s, 0]), dx=float(sh_t1[s, 1]), sess_idx=s, device=device)
        np.save(out_dir / f"oof_T1_unseen_s{s+1}.npy", ll_s)
        t1_ts.append(fit_global_temp_nll(ll_s, gt_340, device=device))
        ll_t1_sum += ll_s
    r1 = eval_ll_with_swapguard(ll_t1_sum, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device)
    del m1; torch.cuda.empty_cache()
    print(f"    [{mouse}/C_v5 T1] OCF={r1['OCF_mbr']:.2f} MI={r1['MI_bits']:.3f}b T1_s={np.mean(t1_ts):.3f}", flush=True)

    # 3. T2 ALL-4 LOSO (aligned to A1's zero-leakage per-fold tr_shifts & val_shift!)
    t2_ocfs, t2_ts = [], []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        with np.load(a1_dir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
            tr_sh = z["tr_shifts"].astype(np.float32)
            val_sh = tuple(float(x) for x in z["val_shift"])
        su_2 = detect_train_sess_unit_mask([b24_cnt[s] for s in tr_ss], ratio_thresh=4.0)
        ck2 = out_dir / f"loso_t2_s{val_s+1}_seed_0.pt"
        if ck2.exists():
            m2, _ = load_c(ck2)
        else:
            m2 = train_contrastive_decoder_aligned(raw_1ch, [b24_z[s] for s in tr_ss], [aux_z[s] for s in tr_ss], all_chars, tr_sh, g9, U, epochs=epochs, batch_size=192, sess_unit_mask=su_2, use_ema=True, seed=7200 + val_s * 10, device=device)
            save_c(ck2, m2, tr_sh)
        ll2 = score_contrastive_block_warped([m2], raw_1ch, g9, b24_z[val_s], aux_z[val_s], dy=val_sh[0], dx=val_sh[1], sess_idx=None, device=device)
        np.save(out_dir / f"oof_T2_s{val_s+1}.npy", ll2)
        t2_ts.append(fit_global_temp_nll(ll2, all_chars, device=device))
        r2 = eval_ll_with_swapguard(ll2, all_chars, bin_pics, O_mat, sink_temp=1.5, device=device)
        t2_ocfs.append(r2["OCF_mbr"])
        del m2; torch.cuda.empty_cache()
        print(f"    [{mouse}/C_v5 T2 s{val_s+1}] sh={val_sh} | OCF={r2['OCF_mbr']:5.2f} dSG={r2['Delta_SwapGuard']:+5.2f} MI={r2['MI_bits']:.3f}b Top1={r2['Top1_sink']:.1f}%", flush=True)

    # 4. T3 ALL-4 (rep=0..2 -> rep=3 aligned to A1/t3_shifts.npy!)
    sh_t3 = np.load(a1_dir / "t3_shifts.npy")
    b_tr3, b_te3, a_tr3, a_te3 = [], [], [], []
    for s in range(4):
        bz, bmu, bsd = zscore_session(b24_raw[s, :, :3])
        az, amu, asd = zscore_session(aux_raw[s, :, :3])
        b_tr3.append(bz); b_te3.append(((b24_raw[s, :, 3:4] - bmu) / bsd).astype(np.float32))
        a_tr3.append(az); a_te3.append(((aux_raw[s, :, 3:4] - amu) / asd).astype(np.float32))
    su_3 = detect_train_sess_unit_mask([b24_cnt[s, :, :3] for s in range(4)], ratio_thresh=4.0)
    ck3 = out_dir / "t3_cal_seed_0.pt"
    if ck3.exists():
        m3, _ = load_c(ck3)
    else:
        m3 = train_contrastive_decoder_aligned(raw_1ch, b_tr3, a_tr3, all_chars, sh_t3, g9, U, epochs=epochs, batch_size=192, sess_unit_mask=su_3, use_ema=True, seed=7300, device=device)
        save_c(ck3, m3, sh_t3)
    t3_ocfs, t3_ts = [], []
    for s in range(4):
        ll3 = score_contrastive_block_warped([m3], raw_1ch, g9, b_te3[s], a_te3[s], dy=float(sh_t3[s, 0]), dx=float(sh_t3[s, 1]), sess_idx=s, device=device)
        np.save(out_dir / f"oof_T3_s{s+1}.npy", ll3)
        t3_ts.append(fit_global_temp_nll(ll3, all_chars, device=device))
        r3 = eval_ll_with_swapguard(ll3, all_chars, bin_pics, O_mat, sink_temp=1.5, device=device)
        t3_ocfs.append(r3["OCF_mbr"])
        print(f"    [{mouse}/C_v5 T3 s{s+1}] OCF={r3['OCF_mbr']:5.2f} dSG={r3['Delta_SwapGuard']:+5.2f} MI={r3['MI_bits']:.3f}b", flush=True)
    del m3; torch.cuda.empty_cache()

    meta = {
        "mouse": mouse, "n_full": n_full, "epochs": epochs, "n_units": U, "in_ch": 9,
        "T1_ocf": float(r1["OCF_mbr"]), "T2_all4_ocf": float(np.mean(t2_ocfs)), "T3_all4_ocf": float(np.mean(t3_ocfs)),
        "T_opt_t1_sess": float(np.mean(t1_ts)), "T_opt_t2": float(np.mean(t2_ts)), "T_opt_t3": float(np.mean(t3_ts)),
        "elapsed_s": float(time.time() - t0),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f">>> FINISHED {mouse}/C_v5 ({time.time()-t0:.1f}s) | T1={meta['T1_ocf']:.2f} T2={meta['T2_all4_ocf']:.2f} T3={meta['T3_all4_ocf']:.2f} <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    ap.add_argument("--views", nargs="+", default=[v["name"] for v in V5_CNN_VIEWS] + ["KRR_v5", "C_v5"])
    ap.add_argument("--c-epochs", type=int, default=85)
    args = ap.parse_args()

    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_mat = load_o_dir_matrix()
    view_map = {v["name"]: v for v in V5_CNN_VIEWS}

    for mouse in args.mice:
        init_map = ensure_init_shifts(mouse, pics_u8, device=device)
        for vn in args.views:
            if vn == "KRR_v5":
                build_aligned_krr_v5(mouse, raw_1ch, bin_pics, O_mat, device=device)
            elif vn == "C_v5":
                train_contrastive_v5(mouse, raw_1ch, bin_pics, O_mat, epochs=args.c_epochs, device=device)
            elif vn in view_map:
                train_cnn_view_v5(mouse, view_map[vn], raw_1ch, bin_pics, O_mat, init_map, device=device)
            else:
                raise ValueError(f"Unknown view: {vn}")


if __name__ == "__main__":
    main()
