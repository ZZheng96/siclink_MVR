"""Round 6 — Track 2B Benchmark (`exp_r6_track2b_cross_mouse.py`):
Cross-Mouse Shared Higher-Capacity Multi-Scale Visual Backbone (`core_ch=128`, ConvNeXt-SE + Gabor+DoG)
+ Parametric `Gaussian2D` Spatial RF Readout trained jointly across BOTH mice (`134+78=212` units x 4 days = `848` targets!).

Strict Zero-Leakage Evaluation + Exact Analytical E[OCF_null]:
  1. Task 3 ALL-8 (`s1..s4 x 2m`, `rep=0..2 -> rep=3`):
     - Ablation: single-mouse `mice2` vs joint cross-mouse `mice1+mice2` (with & without DoG)!
     - Standalone AND fused with `prod_v5/` `W_CLEAN` (strictly LOFO-calibrated `w_v6 in {0.0, 0.10, 0.15, 0.20, 0.25, 0.30}`).
  2. Task 1 `unseen_340` (`s1..s4 x 2m`, both mice trained strictly on `seen_2408`):
     - Standalone AND fused with `prod_v5/` `W_CLEAN`.
  3. Task 2 ALL-8 LOSO (`s1..s4 x 2m`, holding out `val_s` from BOTH mice simultaneously!):
     - Standalone Pre-EM & Post-EM (`fit_v6_gaussian_slot_c1b_em` + `ptGain`),
     - Fused Pre-EM on top of `prod_v5/` `W_CLEAN`,
     - Fused Post-EM on top of `v5.1` ALL-8 Post-EM cache (`t2_v5_1_cv_cache`)!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, W_CLEAN, eval_ll_exact_analytical
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_train_v5 import V5_CNN_VIEWS
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    compute_shift_prox_weights,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
)
from v1_encoder import compute_whitener
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    extract_v6_features_tta,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
    save_v6_crossmouse_ckpt,
    train_v6_cross_mouse,
)

VIEWS7 = [v["name"] for v in V5_CNN_VIEWS] + ["KRR_v5", "C_contrastive_fine24_v5"]
W_CLEAN_7 = [0.20, 0.00, 0.14, 0.10, 0.28, 0.06, 0.22]


def _load_v5_t3_oof(mouse: str, s: int) -> List[np.ndarray]:
    return [np.load(PROD_V5_DIR / mouse / vn / f"oof_T3_s{s+1}.npy") for vn in VIEWS7]


def _load_v5_t2_oof(mouse: str, s: int) -> List[np.ndarray]:
    return [np.load(PROD_V5_DIR / mouse / vn / f"oof_T2_s{s+1}.npy") for vn in VIEWS7]


def run_t3_crossmouse(raw_1ch: np.ndarray, O_dir: np.ndarray, lam_aux: float, use_dog: bool, run_ablation: bool, device: str) -> dict:
    print("\n" + "=" * 124)
    print(f"TRACK 2B-T3: CROSS-MOUSE V6 (core_ch=128 + Gaussian2D RF + DoG={use_dog} + eocf_lam={lam_aux}) — ALL-8 T3 + FUSION")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    fe = DifferentiableGaborDoG(gabor_scales=2, use_dog=use_dog).to(device)
    out_dir = PROD_V6_DIR / "track2b_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    packs, data_m = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t3.npy")
        packs[mouse] = {"Y_list": Y_tr_3, "W": W_3, "init_shifts": init_sh3, "su_mask": su_3, "U": U, "B": B}
        data_m[mouse] = {"Y_tr_3": Y_tr_3, "Y_val_3": Y_val_3, "res_3": res_3, "U": U, "B": B, "D": D}

    def eval_t3_models(tag: str, models_list, sh_by_m_list, mice_eval):
        oof_v6 = {}
        res_st = {}
        for mouse in mice_eval:
            dm = data_m[mouse]
            D = dm["D"]
            Y_tr_3, Y_val_3, res_3 = dm["Y_tr_3"], dm["Y_val_3"], dm["res_3"]
            Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
            sh_mean = np.mean([sm[mouse] for sm in sh_by_m_list], axis=0).astype(np.float32)
            preds = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                pms = [(float(sm[mouse][s, 0]), float(sm[mouse][s, 1])) for sm in sh_by_m_list]
                preds[s] = predict_v6_tta(models_list, mouse, raw_1ch, fe, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)

            oth_l = []
            for si in range(4):
                oths = [os for os in range(4) if os != si]
                ds = np.sqrt((sh_mean[oths, 0] - sh_mean[si, 0]) ** 2 + (sh_mean[oths, 1] - sh_mean[si, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                oth_l.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))

            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds.mean(0))
            W_inv = np.linalg.inv(sc3.W)
            V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

            ocfs, dsgs, mis, t1s = [], [], [], []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
                srcs_c = [np.concatenate([preds[cs] for cs in cal_ss], 0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
                Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                t_c = float(np.mean([
                    fit_sinkhorn_temp_nll(sc_cv.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv.W, Web, [preds[cs], Y_s3_m[cs], oth_l[cs]], W_inv=W_inv), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, n_iters=40, device=device)
                    for cs in cal_ss
                ]))
                ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds[val_s], Y_s3_m[val_s], oth_l[val_s]], W_inv=W_inv), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
                oof_v6[(mouse, val_s)] = ll_v
                r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t_c * 0.90, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
            res_st[mouse] = {"OCF": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)), "folds": [round(x, 2) for x in ocfs]}
            print(f"  [{tag:20s} {mouse}] STANDALONE OCF={res_st[mouse]['OCF']:6.3f} ex_dSG={res_st[mouse]['ex_dSG']:+6.3f} MI={res_st[mouse]['MI']:.3f}b T1={res_st[mouse]['Top1']:4.2f}% | {res_st[mouse]['folds']}", flush=True)
        return res_st, oof_v6

    results = {}
    # Optional clean ablation: single-mouse mice2 vs cross-mouse joint!
    if run_ablation:
        wait_for_free_vram(1.4)
        t_a = time.time()
        m_s2, sh_s2 = train_v6_cross_mouse(
            raw_1ch, {"mice2": packs["mice2"]}, all_chars, fe,
            O_dir=O_dir, lam_aux=lam_aux, tau_m=6.0, epochs=90, batch_size=64, lr=2.5e-3, seed=8100, device=device,
        )
        res_s2, _ = eval_t3_models("single_mice2_v6", [m_s2], [sh_s2], ["mice2"])
        results["ablation_single_mice2"] = res_s2["mice2"]
        print(f"  [Ablation single_mice2 done in {(time.time()-t_a)/60.0:.2f}m]", flush=True)
        del m_s2; torch.cuda.empty_cache()

    # Joint cross-mouse 2-seed T3 (matches prod_v5 A1/A5 n_t3=2!)
    joint_models, joint_shs = [], []
    t_j = time.time()
    for sd in range(2):
        wait_for_free_vram(1.4)
        mj, shj = train_v6_cross_mouse(
            raw_1ch, packs, all_chars, fe,
            O_dir=O_dir, lam_aux=lam_aux, tau_m=6.0, epochs=90, batch_size=64, lr=2.5e-3, seed=8200 + sd * 17, device=device,
        )
        save_v6_crossmouse_ckpt(out_dir / f"t3_joint_seed_{sd}.pt", mj, shj, use_dog=use_dog)
        joint_models.append(mj); joint_shs.append(shj)
        print(f"  [Joint T3 seed {sd} trained in {(time.time()-t_j)/60.0:.2f}m] m1_sh={np.round(shj['mice1'],2).tolist()} m2_sh={np.round(shj['mice2'],2).tolist()}", flush=True)

    # Evaluate 1-seed AND 2-seed standalone
    res_1sd, _ = eval_t3_models("joint_v6_1sd", joint_models[:1], joint_shs[:1], ["mice1", "mice2"])
    res_2sd, oof_v6 = eval_t3_models("joint_v6_2sd", joint_models, joint_shs, ["mice1", "mice2"])
    for mj in joint_models:
        del mj
    torch.cuda.empty_cache()

    for (mouse, s), ll in oof_v6.items():
        np.save(out_dir / f"oof_T3_{mouse}_s{s+1}.npy", ll)

    # Fuse onto prod_v5 W_CLEAN ALL-8 T3 (strictly LOFO temps!)
    print("\n  --- FUSION ONTO prod_v5 W_CLEAN ALL-8 T3 (O_dir, T_sink*0.90, EXACT ANALYTICAL E[null]) ---", flush=True)
    v5_lls = {(m, s): _load_v5_t3_oof(m, s) for m in ("mice1", "mice2") for s in range(4)}
    t_v5 = {(m, vi, s): fit_global_temp_nll(v5_lls[(m, s)][vi], all_chars, device=device) for m in ("mice1", "mice2") for vi in range(len(VIEWS7)) for s in range(4)}
    t_v6 = {(m, s): fit_global_temp_nll(oof_v6[(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}

    fusion_res = {}
    base_o = None
    for w_v6 in (0.00, 0.10, 0.15, 0.20, 0.25, 0.30):
        ocfs, dsgs, mis, t1s = [], [], [], []
        for m in ("mice1", "mice2"):
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                ts_v5 = [float(np.mean([t_v5[(m, vi, cs)] for cs in cs_l])) for vi in range(len(VIEWS7))]
                ts_v6 = float(np.mean([t_v6[(m, cs)] for cs in cs_l]))
                ws = [w * (1.0 - w_v6) for w in W_CLEAN_7] + [w_v6]
                ts = ts_v5 + [ts_v6]
                cal_f = [fuse_calibrated_lls(v5_lls[(m, cs)] + [oof_v6[(m, cs)]], ws, ts) for cs in cs_l]
                t_post = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_f]))
                ll_v = fuse_calibrated_lls(v5_lls[(m, vs)] + [oof_v6[(m, vs)]], ws, ts)
                r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t_post * 0.90, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
        mo = float(np.mean(ocfs))
        if base_o is None:
            base_o = mo
        fusion_res[f"{w_v6:.2f}"] = {
            "ALL8": mo, "delta": mo - base_o, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
            "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 3) for x in ocfs],
        }
        print(
            f"    w_v6={w_v6:.2f}: ALL8={mo:6.3f} ({mo-base_o:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):4.2f}% "
            f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
            flush=True,
        )

    results.update({"standalone_1sd": res_1sd, "standalone_2sd": res_2sd, "fusion_t3": fusion_res})
    return results


def run_t1_crossmouse(raw_1ch: np.ndarray, O_dir: np.ndarray, lam_aux: float, use_dog: bool, device: str) -> dict:
    print("\n" + "=" * 124)
    print(f"TRACK 2B-T1: CROSS-MOUSE V6 ON UNSEEN-340 (strictly trained on seen_2408 of BOTH mice, ZERO leakage!)")
    print("=" * 124, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    gt_un = np.arange(len(unseen_idx))
    fe = DifferentiableGaborDoG(gabor_scales=2, use_dog=use_dog).to(device)

    packs, data_m = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_t1 = []
        for s in range(4):
            tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = ev_s.copy(); arr[seen_idx] = tr_s; Y_t1.append(arr)
        res_t1 = np.concatenate([(Y_t1[s][seen_idx] - Y_t1[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)
        su_1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)
        init_sh1 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy")
        packs[mouse] = {"Y_list": Y_t1, "W": W_t1, "init_shifts": init_sh1, "su_mask": su_1, "U": U, "B": B}
        data_m[mouse] = {"Y_t1": Y_t1, "res_t1": res_t1, "D": D}

    wait_for_free_vram(1.4)
    mj, shj = train_v6_cross_mouse(
        raw_1ch, packs, seen_idx, fe, O_dir=O_dir, lam_aux=lam_aux, tau_m=6.0, epochs=90, batch_size=64, lr=2.5e-3, seed=8300, device=device,
    )
    out = {}
    for mouse in ("mice1", "mice2"):
        dm = data_m[mouse]; D = dm["D"]; Y_t1 = dm["Y_t1"]; sh = shj[mouse]
        preds = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            preds[s] = predict_v6_tta([mj], mouse, raw_1ch, fe, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, device=device)
        sc1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(dm["res_t1"], preds[:, seen_idx].mean(0))
        Y_un_m = [Y_t1[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)]
        V_un = [sc1.estimate_trial_var_from_block(Y_t1[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)]
        ocfs, dsgs, mis, t1s = [], [], [], []
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            sc_cv = CalibratedWhitenedScorer(alpha=0.30); sc_cv.W = sc1.W.copy(); sc_cv.V_base = sc1.V_base.copy()
            sc_cv.fit_calibration(
                np.concatenate([Y_un_m[cs] for cs in cs_l], 0),
                np.concatenate([preds[cs, unseen_idx] for cs in cs_l], 0),
                V_cal=np.mean([V_un[cs] for cs in cs_l], 0), n_trials=4.0,
            )
            t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_un_m[cs], preds[cs, unseen_idx], V_query=V_un[cs], n_trials=4.0, kappa=0.30), gt_un, device=device) for cs in cs_l]))
            ll_v = sc_cv.score_ll(Y_un_m[vs], preds[vs, unseen_idx], V_query=V_un[vs], n_trials=4.0, kappa=0.30)
            r = eval_ll_exact_analytical(ll_v, gt_un, O_un, sink_temp=t_c * 0.85, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
        out[mouse] = {"OCF": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s))}
        print(f"  [T1 CrossMouse V6 {mouse}] OCF={out[mouse]['OCF']:6.3f} ex_dSG={out[mouse]['ex_dSG']:+6.3f} MI={out[mouse]['MI']:.3f}b T1={out[mouse]['Top1']:5.2f}%", flush=True)
    del mj; torch.cuda.empty_cache()
    return out


def run_t2_crossmouse(raw_1ch: np.ndarray, O_dir: np.ndarray, lam_aux: float, use_dog: bool, device: str) -> dict:
    print("\n" + "=" * 124)
    print(f"TRACK 2B-T2: CROSS-MOUSE V6 ALL-8 LOSO (HOLDING OUT val_s FROM BOTH MICE SIMULTANEOUSLY! Pre-EM, Post-EM, & v5.1 Fusion)")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    fe = DifferentiableGaborDoG(gabor_scales=2, use_dog=use_dog).to(device)
    out_dir = PROD_V6_DIR / "track2b_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_by_m = {m: load_mouse_train_tensors(m, rep_name="rc12", transform="pow75") for m in ("mice1", "mice2")}
    fold_packs = {"mice1": [], "mice2": []}

    # Only 4 joint LOSO folds cover ALL-8 (val_s held out from BOTH mice simultaneously — exact mirror of session5!)
    for val_s in range(4):
        t_f = time.time()
        tr_ss = [s for s in range(4) if s != val_s]
        packs_f = {}
        tmp_f = {}
        for mouse in ("mice1", "mice2"):
            ev_raw, pre_raw, U = raw_by_m[mouse]
            B = ev_raw.shape[-1]; D = U * B
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            su_2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
            init_sh2 = np.load(PROD_V5_DIR / mouse / "init_shifts" / f"init_t2_s{val_s+1}.npy")
            packs_f[mouse] = {"Y_list": Y_tr, "W": W_2, "init_shifts": init_sh2, "su_mask": su_2, "U": U, "B": B}
            tmp_f[mouse] = {"Y_tr": Y_tr, "Y_val": Y_val, "res_2": res_2, "W_2": W_2, "U": U, "B": B, "D": D}

        # Train 2-seed joint LOSO (matching prod_v5 A1/A5 n_t2=2; 100% restartable!)
        ms_f, shs_f = [], []
        for sd in range(2):
            ck_p = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if ck_p.exists():
                mj, shj, _ = load_v6_crossmouse_ckpt(ck_p, device=device)
            else:
                wait_for_free_vram(1.4)
                mj, shj = train_v6_cross_mouse(
                    raw_1ch, packs_f, all_chars, fe, O_dir=O_dir, lam_aux=lam_aux, tau_m=6.0,
                    epochs=85, batch_size=64, lr=2.5e-3, seed=8400 + val_s * 30 + sd * 11, device=device,
                )
                save_v6_crossmouse_ckpt(ck_p, mj, shj, use_dog=use_dog)
            ms_f.append(mj); shs_f.append(shj)

        for mouse in ("mice1", "mice2"):
            tf = tmp_f[mouse]; U, B, D = tf["U"], tf["B"], tf["D"]
            ev_raw = raw_by_m[mouse][0]
            with np.load(PROD_V5_DIR / mouse / A5_NAME / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
            sh_m = np.mean([x[mouse] for x in shs_f], axis=0).astype(np.float32)
            w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
            w0_prox = compute_shift_prox_weights(w0_rate, sh_m, val_sh, sigma_px=2.5)
            Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in tf["Y_tr"]]
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in tf["Y_tr"]], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

            hf_cpu, f16_cpu = [], []
            pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for mj in ms_f:
                hfg, f16g = extract_v6_features_tta(mj, mouse, raw_1ch, fe, val_sh[0], val_sh[1], tta=True, device=device)
                with torch.inference_mode():
                    ro = mj.readouts[mouse]
                    _, sp16 = ro.build_spatial_masks(sess_idx=None)
                    hc = torch.einsum("ncp,up->nuc", f16g, sp16)
                    z = torch.einsum("nuc,ucr->nur", hc, ro.feat_w) + torch.einsum("nuc,ucr->nur", hfg, ro.fine_w)
                    y = torch.einsum("nur,urb->nub", z, ro.temp_basis[None] + ro.temp_delta) + ro.shared_bias[None]
                    pred0 += y.reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(ms_f)
                hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
            fold_packs[mouse].append({
                "val_s": val_s, "models_cpu": None, "W_2": tf["W_2"], "res_2": tf["res_2"],
                "w0_prox": w0_prox, "U": U, "B": B, "D": D,
                "Y_val_tr": tf["Y_val"].reshape(N_CHARS_TRAIN, 4, D), "Y_val_m": tf["Y_val"].mean(1).reshape(N_CHARS_TRAIN, D),
                "Y_emp_s": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "hf_cpu": hf_cpu, "f16_cpu": f16_cpu,
            })
        ms_cpu = [m.cpu() for m in ms_f]
        for mouse in ("mice1", "mice2"):
            fold_packs[mouse][-1]["models_cpu"] = ms_cpu
        del ms_f; torch.cuda.empty_cache()
        print(f"  [Joint T2 LOSO fold s{val_s+1} (2 seeds) trained & extracted in {(time.time()-t_f)/60.0:.2f}m]", flush=True)

    # Strict LOFO calibration + Pre-EM + Post-EM (standalone AND seeded by v5.1 Post-EM P_ens!)
    pre_v6, em_v6_st, em_v6_ens = {}, {}, {}
    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        for val_s in range(4):
            fp = fold_packs[mouse][val_s]
            U, B, D = fp["U"], fp["B"], fp["D"]
            cal_ss = [s for s in range(4) if s != val_s]
            sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred0"])
            W_inv = np.linalg.inv(sc.W)
            Yc = np.concatenate([fold_packs[mouse][cs]["Y_val_m"] for cs in cal_ss], 0)
            Pc = np.concatenate([fold_packs[mouse][cs]["pred0"] for cs in cal_ss], 0)
            Ec = np.concatenate([fold_packs[mouse][cs]["Y_emp0"] for cs in cal_ss], 0)
            Vc = np.mean([sc.estimate_trial_var_from_block(fold_packs[mouse][cs]["Y_val_tr"]) for cs in cal_ss], 0)
            W_eb = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)

            t_cal = float(np.mean([
                fit_global_temp_nll(sc.score_ll(fold_packs[mouse][cs]["Y_val_m"], apply_eb_weights(sc.W, W_eb, [fold_packs[mouse][cs]["pred0"], fold_packs[mouse][cs]["Y_emp0"]], W_inv=W_inv), V_query=sc.estimate_trial_var_from_block(fold_packs[mouse][cs]["Y_val_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device)
                for cs in cal_ss
            ]))
            V_blk = sc.estimate_trial_var_from_block(fp["Y_val_tr"])
            mu0 = apply_eb_weights(sc.W, W_eb, [fp["pred0"], fp["Y_emp0"]], W_inv=W_inv)
            ll_pre = sc.score_ll(fp["Y_val_m"], mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
            pre_v6[(mouse, val_s)] = ll_pre
            np.save(out_dir / f"oof_T2_pre_{mouse}_s{val_s+1}.npy", ll_pre)

            # Standalone 3-round c1b EM + ptGain
            ll_cur = ll_pre
            es_list = [None] * len(fp["models_cpu"])
            for mult in (2.2, 1.5, 1.0):
                P_s = sinkhorn_log(ll_cur, temp=t_cal * mult, n_iters=35, device=device)
                p_rd = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                for i, (m_c, hf_c, f16_c) in enumerate(zip(fp["models_cpu"], fp["hf_cpu"], fp["f16_cpu"])):
                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                    pi, es_list[i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, fp["Y_val_m"], P_s, fp["W_2"], l2_pull=5.0, steps=70, lr=2e-2, init_state=es_list[i], device=device)
                    p_rd += pi / len(fp["models_cpu"])
                    mg.cpu(); del hfg, f16g
                Y_emp_rd, _ = _fit_per_unit_session_weights(fp["Y_emp_s"], fp["Y_val_m"], P_s, U, B, ridge_w=500.0, prior_w=fp["w0_prox"])
                mu_eb = apply_eb_weights(sc.W, W_eb, [p_rd, Y_emp_rd], W_inv=W_inv)
                mw = mu_eb.astype(np.float64) @ sc.W
                mu_cal0 = ((sc.a[None] + sc.b[None] * mw) @ W_inv).astype(np.float32)
                mu_al = _fit_bilinear_drift_map(mu_cal0, fp["Y_val_m"], P_s, U, B, lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)
                ll_cur = _score_calibrated_mu_direct(sc, fp["Y_val_m"], mu_al, V_blk, n_trials=4.0, kappa=0.30)
            ll_em_g = score_calibrated_mu_ptgain(sc, fp["Y_val_tr"], mu_al, V_blk, kappa=0.30, gain_sigma=0.20)
            em_v6_st[(mouse, val_s)] = ll_em_g
            np.save(out_dir / f"oof_T2_em_st_{mouse}_s{val_s+1}.npy", ll_em_g)

    del fold_packs; torch.cuda.empty_cache()

    # Summarize Standalone Pre-EM & Post-EM, plus Pre-EM Fusion onto prod_v5 W_CLEAN AND Post-EM Fusion onto v5.1 cache!
    summary = {}
    for tag, lld in (("standalone_preEM", pre_v6), ("standalone_postEM_g", em_v6_st)):
        lls8 = [lld[(m, s)] for m in ("mice1", "mice2") for s in range(4)]
        t_l = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls8]
        ocfs, dsgs, mis, t1s = [], [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([t_l[j] for j in range(bm, bm + 4) if j != fi]))
            r = eval_ll_exact_analytical(lls8[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
        summary[tag] = {"ALL8": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)), "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs]}
        print(f"  [T2 V6 {tag:20s}] ALL8={np.mean(ocfs):6.3f} ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)

    # Pre-EM Fusion onto prod_v5 W_CLEAN
    print("\n  --- PRE-EM FUSION ONTO prod_v5 W_CLEAN ALL-8 T2 ---", flush=True)
    v5_lls = {(m, s): _load_v5_t2_oof(m, s) for m in ("mice1", "mice2") for s in range(4)}
    t_v5 = {(m, vi, s): fit_global_temp_nll(v5_lls[(m, s)][vi], all_chars, device=device) for m in ("mice1", "mice2") for vi in range(len(VIEWS7)) for s in range(4)}
    t_v6 = {(m, s): fit_global_temp_nll(pre_v6[(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}
    summary["fusion_preEM"] = {}
    b0 = None
    for w_v6 in (0.00, 0.15, 0.25, 0.35):
        fused8 = []
        for m in ("mice1", "mice2"):
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                ts_v5 = [float(np.mean([t_v5[(m, vi, cs)] for cs in cs_l])) for vi in range(len(VIEWS7))]
                ts_v6 = float(np.mean([t_v6[(m, cs)] for cs in cs_l]))
                ws = [w * (1.0 - w_v6) for w in W_CLEAN_7] + [w_v6]
                fused8.append(fuse_calibrated_lls(v5_lls[(m, vs)] + [pre_v6[(m, vs)]], ws, ts_v5 + [ts_v6]))
        t_l = [fit_global_temp_nll(ll, all_chars, device=device) for ll in fused8]
        ocfs, dsgs, mis = [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([t_l[j] for j in range(bm, bm + 4) if j != fi]))
            r = eval_ll_exact_analytical(fused8[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"])
        mo = float(np.mean(ocfs))
        if b0 is None:
            b0 = mo
        summary["fusion_preEM"][f"{w_v6:.2f}"] = {"ALL8": mo, "delta": mo - b0, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:]))}
        print(f"    Pre-EM w_v6={w_v6:.2f}: ALL8={mo:6.3f} ({mo-b0:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)

    # Post-EM Blend onto cached v5.1 Post-EM ALL-8 AND Track 1A mg49_au_t065_p15 (48.797)!
    au_dir = PROD_V6_DIR / "track1a_au_cache_au"
    targets_post = [
        ("v51_em", {(m, s): np.load(PROD_V5_DIR / "t2_v5_1_cv_cache" / f"{m}_s{s+1}.npz", allow_pickle=False)["em5_mg_qp08"] for m in ("mice1", "mice2") for s in range(4)}),
    ]
    if (au_dir / "mice2_s4.npz").exists():
        targets_post.append(
            ("t1a_mg49_au", {(m, s): np.load(au_dir / f"{m}_s{s+1}.npz", allow_pickle=False)["mg49_au_t065_p15"] for m in ("mice1", "mice2") for s in range(4)})
        )
    t_6e = {(m, s): fit_global_temp_nll(em_v6_st[(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}
    for tname, base_em in targets_post:
        print(f"\n  --- POST-EM BLEND ONTO {tname} ALL-8 T2 CACHE ---", flush=True)
        t_b = {(m, s): fit_global_temp_nll(base_em[(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}
        summary[f"fusion_postEM_{tname}"] = {}
        b1 = None
        for w_v6 in (0.00, 0.08, 0.12, 0.16, 0.20):
            fused8 = []
            for m in ("mice1", "mice2"):
                for vs in range(4):
                    cs_l = [s for s in range(4) if s != vs]
                    tb_c = float(np.mean([t_b[(m, cs)] for cs in cs_l]))
                    t6_c = float(np.mean([t_6e[(m, cs)] for cs in cs_l]))
                    fused8.append(fuse_calibrated_lls([base_em[(m, vs)], em_v6_st[(m, vs)]], [1.0 - w_v6, w_v6], [tb_c, t6_c]))
            t_l = [fit_global_temp_nll(ll, all_chars, device=device) for ll in fused8]
            ocfs, dsgs, mis, t1s = [], [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([t_l[j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(fused8[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
            mo = float(np.mean(ocfs))
            if b1 is None:
                b1 = mo
            summary[f"fusion_postEM_{tname}"][f"{w_v6:.2f}"] = {"ALL8": mo, "delta": mo - b1, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)), "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs]}
            print(f"    {tname} + w_v6={w_v6:.2f}: ALL8={mo:6.3f} ({mo-b1:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default="t3,t1,t2")
    ap.add_argument("--lam-aux", type=float, default=50.0)
    ap.add_argument("--no-dog", action="store_true", default=False)
    ap.add_argument("--no-ablation", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    PROD_V6_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    tasks = [x.strip() for x in args.tasks.split(",")]
    out_path = PROD_V6_DIR / "track2b_cross_mouse.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}

    if "t3" in tasks:
        out["t3"] = run_t3_crossmouse(raw_1ch, O_dir, args.lam_aux, not args.no_dog, not args.no_ablation, device)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "t1" in tasks:
        out["t1"] = run_t1_crossmouse(raw_1ch, O_dir, args.lam_aux, not args.no_dog, device)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "t2" in tasks:
        out["t2"] = run_t2_crossmouse(raw_1ch, O_dir, args.lam_aux, not args.no_dog, device)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n>>> TRACK 2B ({args.tasks}) COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_path} <<<", flush=True)


if __name__ == "__main__":
    main()
