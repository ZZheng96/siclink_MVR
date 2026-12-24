"""Production v6 Training & Zero-Leakage Calibration Suite (`/data/siclink/work/prod_v6/`).

Leaves `prod_v1/`, `prod_v5/`, `best_tasks/`, and all prior archives 100% UNTOUCHED!
Trains & calibrates ONLY the strictly Round-6 CV + SwapGuard-proven new/upgraded v6 families:
  1. `A1_v6_eocf` (V1_Pro rc12 anscombe + `/ D`-norm `eocf_t6 lam=50`): 4 full + 2x4 LOSO T2 + 2 T3 cal/mouse
  2. `A5_v6_eocf` (V1PyramidSE rc12 pow75 + `/ D`-norm `eocf_t6 lam=50`): 4 full + 2x4 LOSO T2 + 2 T3 cal/mouse
  3. `V6_CrossMouse` (SharedVisualCoreV6 core_ch=128 + DoG + 2-Lobe Signed Gaussian2D RF + `eocf_t6 lam=50`,
     trained JOINTLY across BOTH mice): 4 full + 2x4 joint LOSO T2 + 2 joint T3 cal (reuses track2b_bench ckpts!)
  4. `D_white_gated_v6` (Whitened-Subspace Nonlinear SwiGLU `vis_K192_aux` + Trial Mixup + Coord-Group Dropout
     + Additive White Noise + OCF-Soft-Label CE + shift-warped V1 Gabor pyramid head): 5 full + 5x4 LOSO T2 + 5 T3 cal/mouse

100% restartable per checkpoint. Co-tenant safe (`<= 2.2 GB` peak VRAM).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r6_track2a_eocf_all3 import train_stn_encoder_eocf
from exp_r6_track3a_dwhite_gated import (
    WhitenedSwiGLUDecoder,
    build_whitened_subspace_features,
    score_dwhite_models,
    train_dwhite_gated,
)
from neural_decoder import load_mouse_fine_train
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    load_o_dir_matrix,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    zscore_session,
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
    predict_stn_tta,
    save_v5_pyramid_checkpoint,
    save_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v1_encoder import compute_whitener
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
    save_v6_crossmouse_ckpt,
    train_v6_cross_mouse,
)

V6_EOCF_VIEWS = [
    dict(
        name="A1_v6_eocf", v5_ref="A1_v1pro_rc12_ansc", arch="v1pro", is_pyramid=False,
        rep="rc12", tf="anscombe", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True,
        lam_aux=50.0, n_full=4, n_t2=2, n_t3=2, epochs_full=90, epochs_cal=85,
    ),
    dict(
        name="A5_v6_eocf", v5_ref=A5_NAME, arch="pyramid", is_pyramid=True,
        rep="rc12", tf="pow75", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True,
        lam_aux=50.0, n_full=4, n_t2=2, n_t3=2, epochs_full=90, epochs_cal=85,
    ),
]


def _save_eocf_ckpt(vcfg: dict, path: Path, model, sh: np.ndarray):
    if vcfg["is_pyramid"]:
        save_v5_pyramid_checkpoint(path, model, sh)
    else:
        save_v5_v1_checkpoint(path, model, vcfg, sh)


def _load_eocf_ckpt(vcfg: dict, path: Path, device: str):
    if vcfg["is_pyramid"]:
        return load_v5_pyramid_checkpoint(path, device=device)
    return load_v5_v1_checkpoint(path, device=device)


# =============================================================================
# 1) TRAIN & CALIBRATE A1_v6_eocf AND A5_v6_eocf (lam_aux=50.0)
# =============================================================================
def train_eocf_view_v6(mouse: str, vcfg: dict, raw_1ch: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0", recalib_t2: bool = False, t2_only: bool = False, epochs_full=None, epochs_cal=None, batch_size: int = 64):
    vname = vcfg["name"]
    ep_f = int(epochs_full) if epochs_full is not None else vcfg["epochs_full"]
    ep_c = int(epochs_cal) if epochs_cal is not None else vcfg["epochs_cal"]
    out_dir = PROD_V6_DIR / mouse / vname
    done_p = out_dir / "done_v6.json"
    if done_p.exists() and not recalib_t2:
        print(f"  [SKIP] {mouse}/{vname} already complete ({done_p})", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    is_pyr = vcfg["is_pyramid"]
    g9 = DifferentiableGabor(2).to(device)
    all_chars = np.arange(N_CHARS_TRAIN)
    init_dir = PROD_V5_DIR / mouse / "init_shifts"
    v5_dir = PROD_V5_DIR / mouse / vcfg["v5_ref"]
    peer_name = "A5_v6_eocf" if vname == "A1_v6_eocf" else "A1_v6_eocf"
    peer_dir = PROD_V6_DIR / mouse / peer_name

    print(f"\n{'='*100}\nTRAIN V6 EOCF ({vcfg['lam_aux']}): {mouse.upper()} / {vname}\n{'='*100}", flush=True)
    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
    B = ev_raw.shape[-1]; D = U * B

    su_full = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
    np.save(out_dir / "sess_unit_mask.npy", su_full)

    # --- PART A: FULL 4-SESSION PRODUCTION MODELS ---
    Y_full = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
    res_full = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full], axis=0) * np.sqrt(4.0 / 3.0)
    W_full = compute_whitener(res_full, alpha=0.60)
    np.save(out_dir / "whitener_full.npy", W_full)

    full_shs = []
    init_full = np.load(init_dir / "init_full.npy")
    for sd in range(vcfg["n_full"]):
        ck = out_dir / f"full_seed_{sd}.pt"
        if ck.exists():
            full_shs.append(torch.load(ck, map_location="cpu", weights_only=False)["sess_shifts"].astype(np.float32))
            continue
        wait_for_free_vram(1.8)
        m, sh = train_stn_encoder_eocf(
            vcfg["arch"], raw_1ch, Y_full, all_chars, W_full, init_full, U, B, su_full, g9,
            O_dir=O_dir, lam_aux=vcfg["lam_aux"], tau_m=6.0,
            temp_rank=vcfg["temp_rank"], per_unit_temp=vcfg["per_unit_temp"], dilated_res=vcfg["dilated_res"],
            epochs=ep_f, batch_size=batch_size, seed=6500 + sd * 17, device=device,
        )
        _save_eocf_ckpt(vcfg, ck, m, sh)
        full_shs.append(sh)
        del m; torch.cuda.empty_cache()
    full_sh_mean = np.mean(full_shs, axis=0).astype(np.float32)
    np.save(out_dir / "full_shifts.npy", full_sh_mean)
    print(f"  [{mouse}/{vname}] FULL ({vcfg['n_full']} seeds) shifts={np.round(full_sh_mean, 2).tolist()}", flush=True)

    # --- PART B: ZERO-LEAKAGE TASK 2 ALL-4 LOSO ---
    t2_folds = []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
        W_2 = compute_whitener(res_2, alpha=0.60)
        su_2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
        init_2 = np.load(init_dir / f"init_t2_s{val_s+1}.npy")

        ms, shs = [], []
        for sd in range(vcfg["n_t2"]):
            ck = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if ck.exists():
                m, sh = _load_eocf_ckpt(vcfg, ck, device)
            else:
                wait_for_free_vram(1.8)
                m, sh = train_stn_encoder_eocf(
                    vcfg["arch"], raw_1ch, Y_tr, all_chars, W_2, init_2, U, B, su_2, g9,
                    O_dir=O_dir, lam_aux=vcfg["lam_aux"], tau_m=6.0,
                    temp_rank=vcfg["temp_rank"], per_unit_temp=vcfg["per_unit_temp"], dilated_res=vcfg["dilated_res"],
                    epochs=ep_c, batch_size=batch_size, seed=6600 + val_s * 30 + sd * 11, device=device,
                )
                _save_eocf_ckpt(vcfg, ck, m, sh)
            ms.append(m); shs.append(sh)
        sh_tr = np.mean(shs, axis=0).astype(np.float32)

        # Unsupervised shift via SwapGuard-clean find_day_shift_v5 + cross-view consensus fallback (before calib!)
        meta_p = out_dir / f"loso_t2_meta_s{val_s+1}.npz"
        if meta_p.exists():
            with np.load(meta_p, allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
                vg = float(zm["shift_gain"]) if "shift_gain" in zm else (1.0 if val_sh != (0.0, 0.0) else 0.0)
                w0_prox = zm["w0_prox"].astype(np.float32)
                pred_al = zm["pred_al"].astype(np.float32)
        else:
            p0 = predict_stn_tta(ms, raw_1ch, g9, 0.0, 0.0, sess_idx=None, tta=False, is_pyramid=is_pyr, device=device)
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p0)
            Y_val_tr_tmp = Y_val.reshape(N_CHARS_TRAIN, 4, D)
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr_tmp)
            isd_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
            vy, vx, vg = find_day_shift_v5(ms, raw_1ch, g9, Y_val_tr_tmp.mean(1), sc_tmp.W, isd_tmp, max_shift=7, is_pyramid=is_pyr, device=device)
            val_sh = (float(vy), float(vx))
            w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
            w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, val_sh, sigma_px=2.5)
            pred_al = predict_stn_tta(ms, raw_1ch, g9, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=is_pyr, device=device)
            np.savez(meta_p, val_shift=np.array(val_sh, dtype=np.float32), shift_gain=np.array(vg, dtype=np.float32), w0_prox=w0_prox, pred_al=pred_al, tr_shifts=sh_tr)
            print(f"  [{mouse}/{vname} T2 s{val_s+1}] shift=({val_sh[0]:+.1f},{val_sh[1]:+.1f}) g={vg:.5f}", flush=True)

        # If this view hit borderline (0,0) while peer 9-ch view passed z-gate, apply SwapGuard-clean consensus fallback BEFORE calibration!
        peer_meta_p = peer_dir / f"loso_t2_meta_s{val_s+1}.npz"
        if vg == 0.0 and val_sh == (0.0, 0.0) and peer_meta_p.exists():
            with np.load(peer_meta_p, allow_pickle=False) as zp:
                pg = float(zp["shift_gain"]) if "shift_gain" in zp else 0.0
                psh = tuple(float(x) for x in zp["val_shift"])
            if pg > 0.0 and psh != (0.0, 0.0):
                val_sh = psh
                w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
                w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, val_sh, sigma_px=2.5)
                pred_al = predict_stn_tta(ms, raw_1ch, g9, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=is_pyr, device=device)
                np.savez(
                    meta_p, val_shift=np.array(val_sh, dtype=np.float32),
                    shift_gain=np.array(pg, dtype=np.float32), w0_prox=w0_prox, pred_al=pred_al, tr_shifts=sh_tr,
                    consensus_fallback=np.array(1, dtype=np.int32),
                )
                print(f"  [{mouse}/{vname} T2 s{val_s+1}] CONSENSUS FALLBACK (0,0) -> {val_sh} (from {peer_name} g={pg:.5f})", flush=True)

        Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        t2_folds.append({
            "val_s": val_s, "res_2": res_2, "W_2": W_2, "pred_al": pred_al, "Y_emp0": Y_emp0,
            "Y_val_m": Y_val.mean(1).reshape(N_CHARS_TRAIN, D), "Y_val_tr": Y_val.reshape(N_CHARS_TRAIN, 4, D),
        })
        for m in ms:
            del m
        torch.cuda.empty_cache()

    # Strict 2-pass LOFO calibration per fold (100% OOF T_opt_cal & T_opt_ptgain_cal -> exact 1.000 train-serve parity!)
    t2_ocfs, t2_ts, t2_ts_g = [], [], []
    fold_cal_objs = {}
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fp = t2_folds[val_s]
        sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred_al"])
        W_inv = np.linalg.inv(sc_f.W)
        Yc = np.concatenate([t2_folds[cs]["Y_val_m"] for cs in cal_ss], 0)
        Pc = np.concatenate([t2_folds[cs]["pred_al"] for cs in cal_ss], 0)
        Ec = np.concatenate([t2_folds[cs]["Y_emp0"] for cs in cal_ss], 0)
        Vc = np.mean([sc_f.estimate_trial_var_from_block(t2_folds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
        W_eb = fit_eb_weights(sc_f.W, Yc, [Pc, Ec], ridge_w=50.0)
        sc_f.fit_calibration(Yc, apply_eb_weights(sc_f.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)

        V_blk = sc_f.estimate_trial_var_from_block(fp["Y_val_tr"])
        mu_v = apply_eb_weights(sc_f.W, W_eb, [fp["pred_al"], fp["Y_emp0"]], W_inv=W_inv)
        ll_v = sc_f.score_ll(fp["Y_val_m"], mu_v, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
        ll_v_g = sum(sc_f.score_ll(fp["Y_val_tr"][:, k], mu_v, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
        np.save(out_dir / f"oof_T2_s{val_s+1}.npy", ll_v)
        np.save(out_dir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_v_g)
        t2_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
        t2_ts_g.append(fit_global_temp_nll(ll_v_g, all_chars, device=device))
        fold_cal_objs[val_s] = (sc_f, W_eb, fp["W_2"], ll_v)

    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_f, W_eb, W_2_f, ll_v = fold_cal_objs[val_s]
        t_oof_cal = float(np.mean([t2_ts[cs] for cs in cal_ss]))
        tg_oof_cal = float(np.mean([t2_ts_g[cs] for cs in cal_ss]))
        save_scorer(out_dir / f"loso_t2_calib_s{val_s+1}.npz", sc_f, extra={
            "W_eb": W_eb, "W_full_fold": W_2_f,
            "T_opt_cal": np.array(t_oof_cal, dtype=np.float64),
            "T_opt_ptgain_cal": np.array(tg_oof_cal, dtype=np.float64),
        })
        r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t_oof_cal * 0.65, device=device)
        t2_ocfs.append(r["OCF"])

    # Pooled 4-session production calib_t2.npz (strictly from s1..s4 LOSO!)
    sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, np.mean([fp["pred_al"] for fp in t2_folds], axis=0))
    W_inv_t2 = np.linalg.inv(sc_t2.W)
    Yc_all = np.concatenate([fp["Y_val_m"] for fp in t2_folds], 0)
    Pc_all = np.concatenate([fp["pred_al"] for fp in t2_folds], 0)
    Ec_all = np.concatenate([fp["Y_emp0"] for fp in t2_folds], 0)
    Vc_all = np.mean([sc_t2.estimate_trial_var_from_block(fp["Y_val_tr"]) for fp in t2_folds], 0)
    W_eb_t2 = fit_eb_weights(sc_t2.W, Yc_all, [Pc_all, Ec_all], ridge_w=50.0)
    sc_t2.fit_calibration(Yc_all, apply_eb_weights(sc_t2.W, W_eb_t2, [Pc_all, Ec_all], W_inv=W_inv_t2), V_cal=Vc_all, n_trials=4.0)
    save_scorer(out_dir / "calib_t2.npz", sc_t2, extra={
        "W_eb": W_eb_t2, "T_opt": np.array(float(np.mean(t2_ts)), dtype=np.float64),
        "T_opt_ptgain": np.array(float(np.mean(t2_ts_g)), dtype=np.float64),
    })
    print(f"  [{mouse}/{vname}] T2 ALL-4 Pre-EM OCF={np.mean(t2_ocfs):.2f} {[round(x,2) for x in t2_ocfs]} | T_opt={np.mean(t2_ts):.3f}, T_g={np.mean(t2_ts_g):.3f}", flush=True)

    if t2_only:
        done_p.write_text(json.dumps({"n_full": vcfg["n_full"], "t2_ocfs": t2_ocfs, "t2_only": True, "elapsed_s": time.time() - t0}, indent=2), encoding="utf-8")
        print(f"  >>> [{mouse}/{vname}] T2-ONLY DONE in {time.time()-t0:.1f}s | T2={np.mean(t2_ocfs):.2f} <<<", flush=True)
        return

    if recalib_t2 and done_p.exists():
        old_meta = json.loads(done_p.read_text(encoding="utf-8"))
        old_meta["t2_ocfs"] = t2_ocfs
        old_meta["recalib_t2_s"] = time.time() - t0
        done_p.write_text(json.dumps(old_meta, indent=2), encoding="utf-8")
        print(f"  >>> [{mouse}/{vname}] T2 RECALIB DONE in {time.time()-t0:.1f}s | T2={np.mean(t2_ocfs):.2f} <<<", flush=True)
        return

    # --- PART C: ZERO-LEAKAGE TASK 3 ALL-4 (rep=0..2 -> rep=3) ---
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
    W_3 = compute_whitener(res_3, alpha=0.60)
    su_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
    init_3 = np.load(init_dir / "init_t3.npy")

    ms3, sh3_l = [], []
    for sd in range(vcfg["n_t3"]):
        ck = out_dir / f"t3_cal_seed_{sd}.pt"
        if ck.exists():
            m, sh = _load_eocf_ckpt(vcfg, ck, device)
        else:
            wait_for_free_vram(1.8)
            m, sh = train_stn_encoder_eocf(
                vcfg["arch"], raw_1ch, Y_tr_3, all_chars, W_3, init_3, U, B, su_3, g9,
                O_dir=O_dir, lam_aux=vcfg["lam_aux"], tau_m=6.0,
                temp_rank=vcfg["temp_rank"], per_unit_temp=vcfg["per_unit_temp"], dilated_res=vcfg["dilated_res"],
                epochs=vcfg["epochs_cal"], batch_size=64, seed=6700 + sd * 13, device=device,
            )
            _save_eocf_ckpt(vcfg, ck, m, sh)
        ms3.append(m); sh3_l.append(sh)
    sh3 = np.mean(sh3_l, axis=0).astype(np.float32)
    np.save(out_dir / "t3_shifts.npy", sh3)

    preds3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    for s in range(4):
        pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh3_l]
        preds3[s] = predict_stn_tta(ms3, raw_1ch, g9, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, is_pyramid=is_pyr, device=device)
    for m in ms3:
        del m
    torch.cuda.empty_cache()

    same_l = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
    oth_l = []
    for s in range(4):
        oths = [os for os in range(4) if os != s]
        ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
        oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

    sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds3.mean(0))
    W_inv3 = np.linalg.inv(sc3.W)
    V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
    t3_ocfs, t3_ts = [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
        srcs_c = [np.concatenate([preds3[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
        Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
        Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
        sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv3), n_trials=1.0)
        ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds3[val_s], same_l[val_s], oth_l[val_s]], W_inv=W_inv3), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
        np.save(out_dir / f"oof_T3_s{val_s+1}.npy", ll_v)
        t3_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
        r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t3_ts[-1] * 0.90, device=device)
        t3_ocfs.append(r["OCF"])

    # Pooled calib_t3.npz
    sc3_full = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, preds3.mean(0))
    W_inv3f = np.linalg.inv(sc3_full.W)
    srcs_all = [np.concatenate([preds3[s] for s in range(4)], 0), np.concatenate([same_l[s] for s in range(4)], 0), np.concatenate([oth_l[s] for s in range(4)], 0)]
    Y3_all = np.concatenate([Y_val_3[s] for s in range(4)], 0)
    Web3 = fit_eb_weights(sc3_full.W, Y3_all, srcs_all, ridge_w=100.0)
    sc3_full.fit_calibration(Y3_all, apply_eb_weights(sc3_full.W, Web3, srcs_all, W_inv=W_inv3f), n_trials=1.0)
    save_scorer(out_dir / "calib_t3.npz", sc3_full, extra={"W_eb": Web3, "T_opt": np.array(float(np.mean(t3_ts)), dtype=np.float64)})

    meta = {"mouse": mouse, "view": vname, "t2_ocfs": t2_ocfs, "t3_ocfs": t3_ocfs, "elapsed_s": time.time() - t0}
    done_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  >>> [{mouse}/{vname}] DONE in {(time.time()-t0)/60.0:.1f}m | T2={np.mean(t2_ocfs):.2f} T3={np.mean(t3_ocfs):.2f} <<<", flush=True)


# =============================================================================
# 2) TRAIN & CALIBRATE V6_CrossMouse (4 FULL + REUSE 2x4 LOSO T2 + 2 T3 CAL)
# =============================================================================
def train_crossmouse_v6(raw_1ch: np.ndarray, O_dir: np.ndarray, n_full: int = 4, device: str = "cuda:0", recalib_t2: bool = False, t2_only: bool = False, epochs_full: int = 90, batch_size: int = 64):
    cm_dir = PROD_V6_DIR / "V6_CrossMouse"
    done_p = cm_dir / "done_v6.json"
    if done_p.exists() and not recalib_t2:
        print(f"  [SKIP] V6_CrossMouse already complete ({done_p})", flush=True)
        return
    cm_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    fe = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    bench_dir = PROD_V6_DIR / "track2b_bench"

    print(f"\n{'='*100}\nTRAIN V6_CrossMouse (4 Full Joint Seeds + Calibrate LOSO T2 & T3)\n{'='*100}", flush=True)

    # Copy verified track2b_bench LOSO T2 & T3 checkpoints into prod_v6/V6_CrossMouse/ cleanly
    for fname in ([f"t3_joint_seed_{sd}.pt" for sd in range(2)] + [f"loso_t2_s{s+1}_seed_{sd}.pt" for s in range(4) for sd in range(2)]):
        src = bench_dir / fname
        dst = cm_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    # --- PART A: 4 FULL-DATA JOINT SEEDS (BOTH MICE) ---
    packs_full = {}
    res_full_m = {}
    raw_by_m = {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        raw_by_m[mouse] = (ev_raw, pre_raw, U, B, D)
        Y_f = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
        res_f = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_f], axis=0) * np.sqrt(4.0 / 3.0)
        W_f = compute_whitener(res_f, alpha=0.60)
        su_f = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
        init_f = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_full.npy")
        packs_full[mouse] = {"Y_list": Y_f, "W": W_f, "init_shifts": init_f, "su_mask": su_f, "U": U, "B": B}
        res_full_m[mouse] = res_f
        (cm_dir / mouse).mkdir(parents=True, exist_ok=True)
        np.save(cm_dir / mouse / "whitener_full.npy", W_f)

    full_shs = {"mice1": [], "mice2": []}
    for sd in range(n_full):
        ck = cm_dir / f"full_seed_{sd}.pt"
        if ck.exists():
            sh_map = torch.load(ck, map_location="cpu", weights_only=False)["shifts_by_mouse"]
        else:
            wait_for_free_vram(1.4)
            mj, sh_map = train_v6_cross_mouse(
                raw_1ch, packs_full, all_chars, fe, O_dir=O_dir, lam_aux=50.0, tau_m=6.0,
                epochs=epochs_full, batch_size=batch_size, lr=2.5e-3, seed=8500 + sd * 17, device=device,
            )
            save_v6_crossmouse_ckpt(ck, mj, sh_map, use_dog=True)
            del mj; torch.cuda.empty_cache()
        for mouse in ("mice1", "mice2"):
            full_shs[mouse].append(sh_map[mouse])
        print(f"  [V6_CrossMouse] full_seed_{sd} ready ({(time.time()-t0)/60.0:.1f}m)", flush=True)

    for mouse in ("mice1", "mice2"):
        np.save(cm_dir / mouse / "full_shifts.npy", np.mean(full_shs[mouse], axis=0).astype(np.float32))

    # --- PART B: CALIBRATE T2 LOSO (REUSING VERIFIED 2x4 JOINT LOSO CKPTS!) ---
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U, B, D = raw_by_m[mouse]
        mdir = cm_dir / mouse
        t2_folds = []
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            ms, shs = [], []
            for sd in range(2):
                mj, sh_map, _ = load_v6_crossmouse_ckpt(cm_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)
                ms.append(mj); shs.append(sh_map[mouse])
            sh_tr = np.mean(shs, axis=0).astype(np.float32)
            a5_meta_p = PROD_V5_DIR / mouse / A5_NAME / f"loso_t2_meta_s{val_s+1}.npz"
            ref_meta_p = a5_meta_p if a5_meta_p.exists() else (PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / f"loso_t2_meta_s{val_s+1}.npz")
            print(f"  [V6_CrossMouse/{mouse}] LOSO val_sh reference meta: {ref_meta_p}", flush=True)
            with np.load(ref_meta_p, allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
            w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
            w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, val_sh, sigma_px=2.5)
            pred_al = predict_v6_tta(ms, mouse, raw_1ch, fe, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            np.savez(mdir / f"loso_t2_meta_s{val_s+1}.npz", val_shift=np.array(val_sh, dtype=np.float32), w0_prox=w0_prox, pred_al=pred_al, tr_shifts=sh_tr)
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            t2_folds.append({"val_s": val_s, "res_2": res_2, "W_2": W_2, "pred_al": pred_al, "Y_emp0": Y_emp0, "Y_val_m": Y_val.mean(1).reshape(N_CHARS_TRAIN, D), "Y_val_tr": Y_val.reshape(N_CHARS_TRAIN, 4, D)})
            for m in ms:
                del m
            torch.cuda.empty_cache()

        # Strict 2-pass LOFO calibration (100% OOF T_opt_cal & T_opt_ptgain_cal -> exact 1.000 train-serve parity!)
        t2_ts, t2_ts_g = [], []
        fold_cal_objs = {}
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fp = t2_folds[val_s]
            sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred_al"])
            W_inv = np.linalg.inv(sc_f.W)
            Yc = np.concatenate([t2_folds[cs]["Y_val_m"] for cs in cal_ss], 0)
            Pc = np.concatenate([t2_folds[cs]["pred_al"] for cs in cal_ss], 0)
            Ec = np.concatenate([t2_folds[cs]["Y_emp0"] for cs in cal_ss], 0)
            Vc = np.mean([sc_f.estimate_trial_var_from_block(t2_folds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
            W_eb = fit_eb_weights(sc_f.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc_f.fit_calibration(Yc, apply_eb_weights(sc_f.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)

            V_blk = sc_f.estimate_trial_var_from_block(fp["Y_val_tr"])
            mu_v = apply_eb_weights(sc_f.W, W_eb, [fp["pred_al"], fp["Y_emp0"]], W_inv=W_inv)
            ll_v = sc_f.score_ll(fp["Y_val_m"], mu_v, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
            ll_v_g = sum(sc_f.score_ll(fp["Y_val_tr"][:, k], mu_v, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
            np.save(mdir / f"oof_T2_s{val_s+1}.npy", ll_v)
            np.save(mdir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_v_g)
            t2_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
            t2_ts_g.append(fit_global_temp_nll(ll_v_g, all_chars, device=device))
            fold_cal_objs[val_s] = (sc_f, W_eb, fp["W_2"])

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_f, W_eb, W_2_f = fold_cal_objs[val_s]
            save_scorer(mdir / f"loso_t2_calib_s{val_s+1}.npz", sc_f, extra={
                "W_eb": W_eb, "W_full_fold": W_2_f,
                "T_opt_cal": np.array(float(np.mean([t2_ts[cs] for cs in cal_ss])), dtype=np.float64),
                "T_opt_ptgain_cal": np.array(float(np.mean([t2_ts_g[cs] for cs in cal_ss])), dtype=np.float64),
            })

        sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full_m[mouse], np.mean([fp["pred_al"] for fp in t2_folds], axis=0))
        W_inv_t2 = np.linalg.inv(sc_t2.W)
        Yc_all = np.concatenate([fp["Y_val_m"] for fp in t2_folds], 0)
        Pc_all = np.concatenate([fp["pred_al"] for fp in t2_folds], 0)
        Ec_all = np.concatenate([fp["Y_emp0"] for fp in t2_folds], 0)
        Vc_all = np.mean([sc_t2.estimate_trial_var_from_block(fp["Y_val_tr"]) for fp in t2_folds], 0)
        W_eb_t2 = fit_eb_weights(sc_t2.W, Yc_all, [Pc_all, Ec_all], ridge_w=50.0)
        sc_t2.fit_calibration(Yc_all, apply_eb_weights(sc_t2.W, W_eb_t2, [Pc_all, Ec_all], W_inv=W_inv_t2), V_cal=Vc_all, n_trials=4.0)
        save_scorer(mdir / "calib_t2.npz", sc_t2, extra={
            "W_eb": W_eb_t2, "T_opt": np.array(float(np.mean(t2_ts)), dtype=np.float64),
            "T_opt_ptgain": np.array(float(np.mean(t2_ts_g)), dtype=np.float64),
        })
        print(f"  [V6_CrossMouse/{mouse}] T2 calibrated (T_opt={np.mean(t2_ts):.3f}, T_g={np.mean(t2_ts_g):.3f})", flush=True)

    if recalib_t2 and done_p.exists():
        print(f"  >>> V6_CrossMouse T2 RECALIB DONE in {time.time()-t0:.1f}s! <<<", flush=True)
        return
    if t2_only:
        done_p.write_text(json.dumps({"n_full": n_full, "t2_only": True, "elapsed_s": time.time() - t0}, indent=2), encoding="utf-8")
        print(f"  >>> V6_CrossMouse T2-ONLY DONE in {(time.time()-t0)/60.0:.1f}m! <<<", flush=True)
        return

    # --- PART C: CALIBRATE T3 (REUSING VERIFIED 2-SEED JOINT T3 CKPTS!) ---
    ms3_cm, sh3_cm_l = [], []
    for sd in range(2):
        mj, sh_map, _ = load_v6_crossmouse_ckpt(cm_dir / f"t3_joint_seed_{sd}.pt", device=device)
        ms3_cm.append(mj); sh3_cm_l.append(sh_map)
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U, B, D = raw_by_m[mouse]
        mdir = cm_dir / mouse
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        sh3 = np.mean([sm[mouse] for sm in sh3_cm_l], axis=0).astype(np.float32)
        np.save(mdir / "t3_shifts.npy", sh3)
        preds3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pms = [(float(sm[mouse][s, 0]), float(sm[mouse][s, 1])) for sm in sh3_cm_l]
            preds3[s] = predict_v6_tta(ms3_cm, mouse, raw_1ch, fe, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)
        same_l = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
        oth_l = []
        for s in range(4):
            oths = [os for os in range(4) if os != s]
            ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
            oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))
        sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds3.mean(0))
        W_inv3 = np.linalg.inv(sc3.W)
        V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        t3_ts = []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
            srcs_c = [np.concatenate([preds3[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
            Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv3), n_trials=1.0)
            ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds3[val_s], same_l[val_s], oth_l[val_s]], W_inv=W_inv3), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
            np.save(mdir / f"oof_T3_s{val_s+1}.npy", ll_v)
            t3_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
        sc3_full = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full_m[mouse], preds3.mean(0))
        W_inv3f = np.linalg.inv(sc3_full.W)
        srcs_all = [np.concatenate([preds3[s] for s in range(4)], 0), np.concatenate([same_l[s] for s in range(4)], 0), np.concatenate([oth_l[s] for s in range(4)], 0)]
        Y3_all = np.concatenate([Y_val_3[s] for s in range(4)], 0)
        Web3 = fit_eb_weights(sc3_full.W, Y3_all, srcs_all, ridge_w=100.0)
        sc3_full.fit_calibration(Y3_all, apply_eb_weights(sc3_full.W, Web3, srcs_all, W_inv=W_inv3f), n_trials=1.0)
        save_scorer(mdir / "calib_t3.npz", sc3_full, extra={"W_eb": Web3, "T_opt": np.array(float(np.mean(t3_ts)), dtype=np.float64)})
        print(f"  [V6_CrossMouse/{mouse}] T3 calibrated (T_opt={np.mean(t3_ts):.3f})", flush=True)
    for m in ms3_cm:
        del m
    torch.cuda.empty_cache()

    done_p.write_text(json.dumps({"n_full": n_full, "elapsed_s": time.time() - t0}, indent=2), encoding="utf-8")
    print(f"  >>> V6_CrossMouse COMPLETE in {(time.time()-t0)/60.0:.1f}m! <<<", flush=True)


# =============================================================================
# 3) TRAIN & SAVE D_white_gated_v6 (vis_K192_aux, 5 FULL + 5x4 LOSO T2 + 5 T3 CAL)
# =============================================================================
def _save_dwhite_ckpt(path: Path, model: WhitenedSwiGLUDecoder, proj_y: np.ndarray, proj_a: np.ndarray):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "in_dim": model.in_dim, "n_sessions": model.n_sessions,
        "head_mode": model.head_mode, "vis_in_dim": model.v_proj[0].in_features,
        "emb_dim": model.emb_dim, "proj_y": proj_y.astype(np.float32), "proj_a": proj_a.astype(np.float32),
    }, path)


def _fit_subspace_mats(Y_tr_list, A_tr_list, K_sub=192, k_aux=48):
    N, R, U, B = Y_tr_list[0].shape
    D = U * B
    bessel = float(R) / max(float(R) - 1.0, 1.0)
    res = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_list], axis=0) * math.sqrt(bessel)
    tmpl = np.mean([Y.mean(1).reshape(N, D) for Y in Y_tr_list], axis=0)
    sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res, tmpl)
    K_eff = min(int(K_sub), D)
    P_y = (sc.W[:, :K_eff] / np.sqrt(np.maximum(sc.V_base[:K_eff], 1e-4))[None, :]).astype(np.float32)

    Da = U * 2
    res_a = np.concatenate([(A - A.mean(1, keepdims=True)).reshape(-1, Da) for A in A_tr_list], axis=0) * math.sqrt(bessel)
    tmpl_a = np.mean([A.mean(1).reshape(N, Da) for A in A_tr_list], axis=0)
    sc_a = CalibratedWhitenedScorer(alpha=0.50).fit_basis(res_a, tmpl_a)
    Ka_eff = min(int(k_aux), Da)
    P_a = (sc_a.W[:, :Ka_eff] / np.sqrt(np.maximum(sc_a.V_base[:Ka_eff], 1e-4))[None, :]).astype(np.float32)
    return P_y, P_a


def project_dwhite_features(Y_4d: np.ndarray, A_4d: np.ndarray, P_y: np.ndarray, P_a: np.ndarray) -> np.ndarray:
    N, R = Y_4d.shape[0], Y_4d.shape[1]
    xy = np.matmul(Y_4d.reshape(N, R, -1), P_y)
    xa = np.matmul(A_4d.reshape(N, R, -1), P_a)
    return np.concatenate([xy, xa], axis=-1).astype(np.float32)


def train_dwhite_v6(mouse: str, raw_1ch: np.ndarray, O_dir: np.ndarray, ref_stats: dict, n_seeds: int = 5, device: str = "cuda:0", t2_only: bool = False):
    dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
    done_p = dw_dir / "done_v6.json"
    if done_p.exists():
        print(f"  [SKIP] {mouse}/D_white_gated_v6 already complete ({done_p})", flush=True)
        return
    dw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*100}\nTRAIN D_white_gated_v6 (vis_K192_aux, {n_seeds} seeds): {mouse.upper()}\n{'='*100}", flush=True)

    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    _, aux_raw, _ = load_mouse_fine_train(mouse)
    aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
    a1_v5_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
    full_sh = np.load(a1_v5_dir / "full_shifts.npy")

    # --- PART A: 5 FULL-DATA PRODUCTION MODELS (for Task 2 session5 & Task 3!) ---
    Y_f_t2, _ = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], ev_raw[0, :1], pre_raw[0, :1])
    P_y_f, P_a_f = _fit_subspace_mats(Y_f_t2, aux_z, K_sub=192, k_aux=48)
    X_f = [project_dwhite_features(Y_f_t2[s], aux_z[s], P_y_f, P_a_f) for s in range(4)]
    V_f = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(full_sh[s, 0]), float(full_sh[s, 1]), ref_stats=ref_stats, device=device)[0] for s in range(4)]
    for sd in range(n_seeds):
        ck = dw_dir / f"full_t2_seed_{sd}.pt"
        if not ck.exists():
            wait_for_free_vram(1.2)
            m = train_dwhite_gated(X_f, O_dir, head_mode="visual_aligned", V_sess_list=V_f, sess_drop_prob=0.40, epochs=90, batch_size=192, lr=2.0e-3, seed=9600 + sd * 17, device=device)
            _save_dwhite_ckpt(ck, m, P_y_f, P_a_f)
            del m; torch.cuda.empty_cache()

    # --- PART B: 5-SEED x 4 LOSO T2 CHECKPOINTS + OOF ---
    t2_ts = []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        P_y, P_a = _fit_subspace_mats(Y_tr, [aux_z[s] for s in tr_ss], K_sub=192, k_aux=48)
        X_tr = [project_dwhite_features(Y_tr[k], aux_z[os], P_y, P_a) for k, os in enumerate(tr_ss)]
        X_val = project_dwhite_features(Y_val, aux_z[val_s], P_y, P_a)
        with np.load(a1_v5_dir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
            val_sh = tuple(float(x) for x in zm["val_shift"])
        sh_tr = np.mean([torch.load(a1_v5_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)["sess_shifts"] for sd in range(2)], axis=0)
        V_tr = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh_tr[k, 0]), float(sh_tr[k, 1]), ref_stats=ref_stats, device=device)[0] for k in range(3)]
        V_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, val_sh[0], val_sh[1], ref_stats=ref_stats, device=device)

        ms = []
        for sd in range(n_seeds):
            ck = dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if ck.exists():
                d_ck = torch.load(ck, map_location="cpu", weights_only=False)
                m = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                m.load_state_dict(d_ck["state_dict"]); m.eval()
            else:
                wait_for_free_vram(1.2)
                m = train_dwhite_gated(X_tr, O_dir, head_mode="visual_aligned", V_sess_list=V_tr, sess_drop_prob=0.40, epochs=90, batch_size=192, lr=2.0e-3, seed=9700 + val_s * 30 + sd * 13, device=device)
                _save_dwhite_ckpt(ck, m, P_y, P_a)
            ms.append(m)
        ll_v = score_dwhite_models(ms, X_val, sess_idx=None, V_query=V_val, device=device)
        np.save(dw_dir / f"oof_T2_s{val_s+1}.npy", ll_v)
        t2_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
        for m in ms:
            del m
        torch.cuda.empty_cache()

    if t2_only:
        meta = {"mouse": mouse, "n_seeds": n_seeds, "T_opt_t2": float(np.mean(t2_ts)), "t2_only": True, "elapsed_s": time.time() - t0}
        done_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"  >>> [{mouse}/D_white_gated_v6] T2-ONLY DONE in {(time.time()-t0)/60.0:.1f}m | T2_T={np.mean(t2_ts):.3f} <<<", flush=True)
        return

    # --- PART C: 5-SEED T3 CAL & FULL MODELS (same-session pre-cond!) ---
    Y_tr_3, Y_val_3, A_tr_3, A_val_3 = [], [], [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1)
        atr, mu_a, sd_a = zscore_session(aux_raw[s, :, :3])
        A_tr_3.append(atr); A_val_3.append(((aux_raw[s, :, 3:4] - mu_a) / sd_a).astype(np.float32))
    sh3 = np.load(a1_v5_dir / "t3_shifts.npy")
    V_s3 = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh3[s, 0]), float(sh3[s, 1]), ref_stats=ref_stats, device=device)[0] for s in range(4)]
    P_y3, P_a3 = _fit_subspace_mats(Y_tr_3, A_tr_3, K_sub=192, k_aux=48)
    X_tr3 = [project_dwhite_features(Y_tr_3[s], A_tr_3[s], P_y3, P_a3) for s in range(4)]
    X_val3 = [project_dwhite_features(Y_val_3[s], A_val_3[s], P_y3, P_a3) for s in range(4)]

    ms3 = []
    for sd in range(n_seeds):
        ck = dw_dir / f"t3_cal_seed_{sd}.pt"
        if ck.exists():
            d_ck = torch.load(ck, map_location="cpu", weights_only=False)
            m = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
            m.load_state_dict(d_ck["state_dict"]); m.eval()
        else:
            wait_for_free_vram(1.2)
            m = train_dwhite_gated(X_tr3, O_dir, head_mode="visual_aligned", V_sess_list=V_s3, sess_drop_prob=0.15, epochs=90, batch_size=192, lr=2.0e-3, seed=9800 + sd * 19, device=device)
            _save_dwhite_ckpt(ck, m, P_y3, P_a3)
        ms3.append(m)
    t3_ts = []
    for s in range(4):
        ll_s = score_dwhite_models(ms3, X_val3[s], sess_idx=s, V_query=V_s3[s], device=device)
        np.save(dw_dir / f"oof_T3_s{s+1}.npy", ll_s)
        t3_ts.append(fit_global_temp_nll(ll_s, all_chars, device=device))
    for m in ms3:
        del m
    torch.cuda.empty_cache()

    # Full same-session T3 models (for Day-6 T3 production!)
    Y_f_t3 = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
    P_yf3, P_af3 = _fit_subspace_mats(Y_f_t3, aux_z, K_sub=192, k_aux=48)
    X_f3 = [project_dwhite_features(Y_f_t3[s], aux_z[s], P_yf3, P_af3) for s in range(4)]
    for sd in range(n_seeds):
        ck = dw_dir / f"full_t3_seed_{sd}.pt"
        if not ck.exists():
            wait_for_free_vram(1.2)
            m = train_dwhite_gated(X_f3, O_dir, head_mode="visual_aligned", V_sess_list=V_f, sess_drop_prob=0.15, epochs=90, batch_size=192, lr=2.0e-3, seed=9850 + sd * 19, device=device)
            _save_dwhite_ckpt(ck, m, P_yf3, P_af3)
            del m; torch.cuda.empty_cache()

    meta = {"mouse": mouse, "n_seeds": n_seeds, "T_opt_t2": float(np.mean(t2_ts)), "T_opt_t3": float(np.mean(t3_ts)), "elapsed_s": time.time() - t0}
    done_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  >>> [{mouse}/D_white_gated_v6] DONE in {(time.time()-t0)/60.0:.1f}m | T2_T={np.mean(t2_ts):.3f} T3_T={np.mean(t3_ts):.3f} <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="dwhite,crossmouse,eocf")
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    ap.add_argument("--t2-only", action="store_true")
    ap.add_argument("--epochs-full", type=int, default=None)
    ap.add_argument("--epochs-cal", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eocf-views", nargs="+", default=None)
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda:0"
    PROD_V6_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = load_o_dir_matrix()
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    eocf_views = [v for v in V6_EOCF_VIEWS if args.eocf_views is None or v["name"] in args.eocf_views]
    cm_ep_full = int(args.epochs_full) if args.epochs_full is not None else 90
    parts = [x.strip() for x in args.parts.split(",")]
    for part in parts:
        if part == "recalib_t2":
            train_crossmouse_v6(raw_1ch, O_dir, n_full=4, device=device, recalib_t2=True, t2_only=args.t2_only, epochs_full=cm_ep_full, batch_size=args.batch_size)
            for mouse in args.mice:
                for vcfg in reversed(eocf_views):
                    train_eocf_view_v6(mouse, vcfg, raw_1ch, O_dir, device=device, recalib_t2=True, t2_only=args.t2_only, epochs_full=args.epochs_full, epochs_cal=args.epochs_cal, batch_size=args.batch_size)
        elif part == "dwhite":
            for mouse in args.mice:
                train_dwhite_v6(mouse, raw_1ch, O_dir, ref_stats, n_seeds=5, device=device, t2_only=args.t2_only)
        elif part == "crossmouse":
            train_crossmouse_v6(raw_1ch, O_dir, n_full=4, device=device, t2_only=args.t2_only, epochs_full=cm_ep_full, batch_size=args.batch_size)
        elif part == "eocf":
            for mouse in args.mice:
                for vcfg in eocf_views:
                    train_eocf_view_v6(mouse, vcfg, raw_1ch, O_dir, device=device, t2_only=args.t2_only, epochs_full=args.epochs_full, epochs_cal=args.epochs_cal, batch_size=args.batch_size)
        else:
            raise ValueError(f"Unknown part: {part}")

    print(f"\n>>> PROD TRAIN V6 ({args.parts}) COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
