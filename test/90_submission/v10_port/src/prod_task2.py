"""Stage 3 Production Pipeline (v4 — 8-View 4-Paradigm + 4-Session Unbiased Calib + Matched 8% FanoQP-EM + Exact O_mat).

Verified across ALL 8 post-EM LOSO folds (s1..s4 x mice1,mice2) with mandatory EM-SwapGuard NULL = 11.70-11.79 (Top1 0.00-0.07%):
  1. Full 4-session (s1..s4 = 10,992 cross-day blocks/mouse) zero-leakage calibration (`calib_t2_v3.npz`,
     `alpha=0.45` for CNNs A1..A5, `alpha=0.75` for LOO Gabor KRR).
  2. Upgraded Family C (`C_contrastive_fine24_v2`: 9-ch Gabor + anomalous (session, unit) masking + EMA)
     + closed-form Regularized Orthogonal Procrustes embedding adaptation during EM (`lam=150`).
  3. Family D Cross-Day Fano-Weighted Gain-Invariant Quasi-Poisson (`8%` weight, updated with `W_u` & `A2` EM rates),
     with `t_qp` calibrated strictly on OOF LOSO with `pred_a2_raw_z` from saved A2 LOSO models (fixes v3's 2.3x-4.0x
     `pred_a2_raw_z=None` scale mismatch: `2.412 -> 1.042` mice1, `3.273 -> 0.813` mice2!).
  4. Exact 8-fold LOSO winning Joint Multi-View Soft-Sinkhorn EM schedules (ALL-8 OCF = 40.571, +0.296 over v3!):
     - `mice1`: 7-round `T_post * (2.2..0.75)` + `A_U (2500)` + `A_B` + `KRR-EM` + `C_Procrustes` + `8% FanoQP-EM` (44.23-44.29 ALL-4, s4=56.49!)
     - `mice2`: 5-round `T_post * (2.2..0.90)` + `A_U (3500)` + `C_Procrustes` + `8% FanoQP-EM` (36.65-36.91 ALL-4!)
  5. 100% Exact 2,748x2,748 official OCF matrix (`ocf_exact_2748.npy`, proven +0.15..+0.19 OCF & higher dSG over `O_hybrid`
     across ALL 8 post-EM LOSO folds!) with final Sinkhorn decoding `T_post * 0.75` crisp binary MBR.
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
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from v1_encoder import build_image_inputs
from v1_pyramid_se import extract_pyramid_features_tta, fit_pyramid_session_slot_from_posterior
from prod_train_a5 import load_pyramid_checkpoint
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    extract_core_features_tta,
    fit_new_session_slot_from_posterior,
    search_label_free_shift_mi,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    extract_contrastive_embeddings,
)
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"
ALL_CNN_NAMES = [v["name"] for v in CNN_VIEWS] + [A5_NAME]


def fit_pooled_krr_t2_scorer(
    ev_a1_raw: np.ndarray,
    pre_a1_raw: np.ndarray,
    K_full: np.ndarray,
    res_full_a1: np.ndarray,
    alpha_krr: float = 0.75,
) -> tuple[CalibratedWhitenedScorer, np.ndarray, np.ndarray]:
    """Fit zero-leakage pooled 4-session LOSO KRR scorer (alpha=0.75) strictly on training sessions s1..s4."""
    U, B = ev_a1_raw.shape[-2], ev_a1_raw.shape[-1]
    D = U * B
    Y_c_list, P_c_list, E_c_list, V_c_list = [], [], [], []
    preds_ref = []
    # First build a temporary scorer on res_full to compute V_c consistently
    fold_cache = []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        w0 = compute_rate_sim_session_weights([ev_a1_raw[os] for os in tr_ss], ev_a1_raw[val_s], tau=0.60)
        Y_tr, Y_val = preprocess_train_and_test_cross_day(
            [ev_a1_raw[os] for os in tr_ss], [pre_a1_raw[os] for os in tr_ss], ev_a1_raw[val_s], pre_a1_raw[val_s]
        )
        Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        pred_k = fit_predict_krr(K_full, K_full, Y_emp0, lam=0.35, loo=True)
        preds_ref.append(pred_k)
        fold_cache.append((Y_val.reshape(N_CHARS_TRAIN, 4, D), Y_val.mean(1).reshape(N_CHARS_TRAIN, D), pred_k, Y_emp0))

    sc_k = CalibratedWhitenedScorer(alpha=alpha_krr).fit_basis(res_full_a1, np.mean(preds_ref, axis=0))
    for Y_tr_v, Y_m_v, pk, ye in fold_cache:
        Y_c_list.append(Y_m_v); P_c_list.append(pk); E_c_list.append(ye)
        V_c_list.append(sc_k.estimate_trial_var_from_block(Y_tr_v))
    Y_c = np.concatenate(Y_c_list, axis=0)
    P_c = np.concatenate(P_c_list, axis=0)
    E_c = np.concatenate(E_c_list, axis=0)
    W_eb_k = fit_eb_weights(sc_k.W, Y_c, [P_c, E_c], ridge_w=50.0)
    sc_k.fit_calibration(Y_c, apply_eb_weights(sc_k.W, W_eb_k, [P_c, E_c]), V_cal=np.mean(V_c_list, axis=0), n_trials=4.0)
    return sc_k, W_eb_k, np.linalg.inv(sc_k.W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gray-ocf", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)

    img_cache = {
        (False, 1): build_image_inputs(pics_u8, use_gabor=False, gabor_scales=1),
        (True, 1): build_image_inputs(pics_u8, use_gabor=True, gabor_scales=1),
        (True, 2): build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2),
    }

    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    w_qp = 0.08
    mbr_mult = 0.75
    sc_main = 1.0 - w_qp
    w_base = {
        "A1_v1pro_rc12_ansc": 0.21,
        "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13,
        "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20,
        "KRR": 0.05,
        "C_contrastive_fine24_v2": 0.12,
    }
    oof_k_dir = OOF_DIR / "F2_gabor_krr_rc12_loo_v3"
    oof_c_dir = OOF_DIR / "F3_contrastive_fine24_v2"
    all_tags = ("s1", "s2", "s3", "s4")

    task2_preds_u8 = {}
    t2_diag = {}

    for mouse in ["mice1", "mice2"]:
        t_m = time.time()
        print(f"\n{'='*96}\nTASK 2 V4 PRODUCTION: {mouse.upper()} SESSION 5 (8-View 4-Sess Calib + Matched 8% FanoQP-EM + Exact OCF)\n{'='*96}", flush=True)

        # ---- 0) Compute EXACT 4-SESSION (s1..s4) OOF NLL temps across ALL 8 views (with test-matched A2 LOSO pred for t_qp!) ----
        t_krr = float(np.mean([fit_global_temp_nll(np.load(oof_k_dir / f"ll_T2_{mouse}_{st}.npy"), all_chars, device=device) for st in all_tags]))
        cdir = PROD_DIR / mouse / "C_contrastive_fine24_v2"
        cmeta = json.loads((cdir / "done.json").read_text())
        t_contr = float(cmeta["T_opt_t2"])

        ev_raw_a2, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        D_a2 = ev_raw_a2.shape[-2] * ev_raw_a2.shape[-1]
        a2_dir = PROD_DIR / mouse / "A2_v1pro_rc12_raw"
        qp_oof_ts = []
        qp_oof_map = {}
        for s_i, st in enumerate(all_tags):
            tr_ss = [os for os in range(4) if os != s_i]
            w0 = compute_rate_sim_session_weights([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s_i], tau=0.60)
            # Use strictly zero-leakage A2 LOSO predictions so OOF t_qp matches test-time pred_a2_raw_z scale!
            a2_ms = [load_v1_checkpoint(a2_dir / f"loso_t2_s{s_i+1}_seed_{sd}.pt", device=device) for sd in range(2)]
            pred_a2_loso = np.zeros((N_CHARS_TRAIN, D_a2), dtype=np.float32)
            for m_a2 in a2_ms:
                cf_a2 = extract_core_features_tta(m_a2, img_cache[(True, 2)], tta_shifts=True, device=device)
                with torch.inference_mode():
                    pred_a2_loso += m_a2.readout_from_feat(cf_a2, sess_idx=None).reshape(N_CHARS_TRAIN, D_a2).cpu().numpy() / len(a2_ms)
                del m_a2, cf_a2
            torch.cuda.empty_cache()
            ll_qp_s = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s_i], w0, pred_a2_raw_z=pred_a2_loso)
            qp_oof_map[st] = ll_qp_s
            qp_oof_ts.append(fit_global_temp_nll(ll_qp_s, all_chars, device=device))
        t_qp = float(np.mean(qp_oof_ts))

        t_post_list = []
        for st in all_tags:
            oof_lls, oof_ws, oof_ts = [], [], []
            for vn in ALL_CNN_NAMES:
                vdir = PROD_DIR / mouse / vn
                _, extra = load_scorer(vdir / "calib_t2_v3.npz")
                oof_lls.append(np.load(vdir / f"oof_T2_{st}_v3.npy"))
                oof_ws.append(w_base[vn] * sc_main)
                oof_ts.append(float(extra["T_opt"]))
            oof_lls.append(np.load(oof_k_dir / f"ll_T2_{mouse}_{st}.npy")); oof_ws.append(w_base["KRR"] * sc_main); oof_ts.append(t_krr)
            oof_lls.append(np.load(oof_c_dir / f"ll_T2_{mouse}_{st}.npy")); oof_ws.append(w_base["C_contrastive_fine24_v2"] * sc_main); oof_ts.append(t_contr)
            oof_lls.append(qp_oof_map[st]); oof_ws.append(w_qp); oof_ts.append(t_qp)
            t_post_list.append(fit_global_temp_nll(fuse_calibrated_lls(oof_lls, oof_ws, oof_ts), all_chars, device=device))
        t_post_oof = float(np.mean(t_post_list))
        print(f"  [{mouse}] Strict 4-Sess OOF post-fusion NLL temp (8 views): T_post_oof={t_post_oof:.3f} (s1..s4={[round(x,3) for x in t_post_list]}, T_krr={t_krr:.3f}, T_c={t_contr:.3f}, T_qp={t_qp:.3f})", flush=True)

        # ---- 1) Prepare A1..A4 & A5 session5 state with 4-session unbiased calib_t2_v3.npz (alpha=0.45!) ----
        views_state = {}
        s5_sample_ids = None
        global_shift = (0, 0)
        a1_raw_bundle = None
        s5_raw_a2 = None

        for vcfg in CNN_VIEWS:
            vname = vcfg["name"]
            vdir = PROD_DIR / mouse / vname
            sc_t2, extra = load_scorer(vdir / "calib_t2_v3.npz")
            W_eb = extra["W_eb"]
            t_opt = float(extra["T_opt"])
            W_full = np.load(vdir / "whitener_full.npy")

            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name=vcfg["rep"], transform=vcfg["tf"])[0]
            s5_sample_ids = s5_blk["sample_ids"]
            if vname == "A2_v1pro_rc12_raw":
                s5_raw_a2 = s5_blk["ev"]
            w0_rate = compute_rate_sim_session_weights([ev_tr_raw[s] for s in range(4)], s5_blk["ev"], tau=0.60)
            if vname == "A1_v1pro_rc12_ansc":
                print(f"  [{mouse}] Unsupervised rate-sim prior mean weights [s1..s4]: {np.round(w0_rate.mean(axis=0), 3).tolist()}", flush=True)

            Y_tr_list, Y_s5 = preprocess_train_and_test_cross_day(
                [ev_tr_raw[s] for s in range(4)], [pre_tr_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"]
            )
            Y_s5_trials = Y_s5.reshape(N_CHARS_TRAIN, -1, D)
            Y_s5_mean = Y_s5_trials.mean(axis=1)
            V_blk = sc_t2.estimate_trial_var_from_block(Y_s5_trials)
            n_trials = float(Y_s5_trials.shape[1])
            if vname == "A1_v1pro_rc12_ansc":
                res_full_a1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_list], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_full_a1, Y_s5_trials)

            Y_emp_sessions = [Y.mean(axis=1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_list]
            E_src = np.stack([E.reshape(N_CHARS_TRAIN, U, B) for E in Y_emp_sessions], axis=-1)
            Y_emp_init = np.einsum("mubs,us->mub", E_src, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)

            models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(vcfg["n_full_seeds"])]
            img_in = img_cache[(vcfg["use_gabor"], vcfg["gabor_scales"])]

            if vname == "A1_v1pro_rc12_ansc":
                global_shift, sc_best, sc_00 = search_label_free_shift_mi(
                    models[:2], img_in, Y_s5_mean, sc_t2, V_blk,
                    n_trials=n_trials, max_shift=5, margin_bits=0.05, device=device,
                )
                print(f"  [{mouse}] Scale-invariant ShiftMI search (max=5): chosen={global_shift} (I_free: {sc_00:.3f} -> {sc_best:.3f} bits)", flush=True)

            core_list_cpu = [
                extract_core_features_tta(m, img_in, global_shift=global_shift, tta_shifts=True, device=device).cpu()
                for m in models
            ]
            pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            with torch.inference_mode():
                for m, cf_cpu in zip(models, core_list_cpu):
                    pred0 += m.readout_from_feat(cf_cpu.to(device), sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)

            W_inv = np.linalg.inv(sc_t2.W)
            mu0 = apply_eb_weights(sc_t2.W, W_eb, [pred0, Y_emp_init], W_inv=W_inv)
            ll0 = sc_t2.score_ll(Y_s5_mean, mu0, V_query=V_blk, n_trials=n_trials, kappa=0.30, use_calibration=True)
            models_cpu = [m.cpu() for m in models]
            torch.cuda.empty_cache()

            views_state[vname] = {
                "is_pyramid": False, "U": U, "B": B, "D": D, "sc": sc_t2, "W_inv": W_inv, "W_eb": W_eb, "W_full": W_full,
                "t_opt": t_opt, "w0_rate": w0_rate, "W_u_cur": w0_rate.copy(),
                "Y_s5_mean": Y_s5_mean, "V_blk": V_blk, "n_trials": n_trials,
                "Y_emp_sessions": Y_emp_sessions, "Y_emp_cur": Y_emp_init, "pred_cur": pred0,
                "models_cpu": models_cpu, "core_list_cpu": core_list_cpu,
                "em_states": [None] * len(models_cpu), "ll_cur": ll0,
            }
            print(f"  [{mouse}] Prepared {vname} ({len(models_cpu)} seeds) Round-0 ready", flush=True)

        # Prepare Family A5 (V1PyramidSE, 6 full-data seeds)
        a5_dir = PROD_DIR / mouse / A5_NAME
        sc_a5, ex_a5 = load_scorer(a5_dir / "calib_t2_v3.npz")
        W_eb_a5 = ex_a5["W_eb"]; t_opt_a5 = float(ex_a5["T_opt"])
        W_full_a5 = np.load(a5_dir / "whitener_full.npy")
        ev_tr5, pre_tr5, U5 = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B5 = ev_tr5.shape[-1]; D5 = U5 * B5
        s5_blk5 = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="pow75")[0]
        w0_rate5 = compute_rate_sim_session_weights([ev_tr5[s] for s in range(4)], s5_blk5["ev"], tau=0.60)
        Y_tr5, Y_s5_5 = preprocess_train_and_test_cross_day([ev_tr5[s] for s in range(4)], [pre_tr5[s] for s in range(4)], s5_blk5["ev"], s5_blk5["pre"])
        Y_s5_tr5 = Y_s5_5.reshape(N_CHARS_TRAIN, -1, D5)
        Y_s5_m5 = Y_s5_tr5.mean(axis=1)
        V_blk5 = sc_a5.estimate_trial_var_from_block(Y_s5_tr5)
        n_tr5 = float(Y_s5_tr5.shape[1])
        Y_emp5_s = [Y.mean(axis=1).reshape(N_CHARS_TRAIN, D5).astype(np.float32) for Y in Y_tr5]
        Y_emp5_0 = np.einsum("mubs,us->mub", np.stack([E.reshape(N_CHARS_TRAIN, U5, B5) for E in Y_emp5_s], axis=-1), w0_rate5).reshape(N_CHARS_TRAIN, D5).astype(np.float32)

        a5_models = [load_pyramid_checkpoint(a5_dir / f"full_seed_{sd}.pt", device=device) for sd in range(6)]
        hf_list_cpu, f16_list_cpu = [], []
        pred0_a5 = np.zeros((N_CHARS_TRAIN, D5), dtype=np.float32)
        for m in a5_models:
            hf_g, f16_g = extract_pyramid_features_tta(m, img_cache[(True, 2)], global_shift=global_shift, tta_shifts=True, device=device)
            with torch.inference_mode():
                hc = torch.einsum("ncp,up->nuc", f16_g, m.spatial)
                z = torch.einsum("nuc,ucr->nur", hc, m.feat_w) + torch.einsum("nuc,ucr->nur", hf_g, m.fine_w)
                T0 = m.temp_basis[None, :, :] + m.temp_delta
                y = torch.einsum("nur,urb->nub", z, T0) + m.shared_bias[None, :, :]
                pred0_a5 += y.reshape(N_CHARS_TRAIN, D5).cpu().numpy() / len(a5_models)
            hf_list_cpu.append(hf_g.cpu()); f16_list_cpu.append(f16_g.cpu())
            del hf_g, f16_g
        W_inv5 = np.linalg.inv(sc_a5.W)
        mu0_a5 = apply_eb_weights(sc_a5.W, W_eb_a5, [pred0_a5, Y_emp5_0], W_inv=W_inv5)
        ll0_a5 = sc_a5.score_ll(Y_s5_m5, mu0_a5, V_query=V_blk5, n_trials=n_tr5, kappa=0.30, use_calibration=True)
        a5_models_cpu = [m.cpu() for m in a5_models]
        torch.cuda.empty_cache()

        views_state[A5_NAME] = {
            "is_pyramid": True, "U": U5, "B": B5, "D": D5, "sc": sc_a5, "W_inv": W_inv5, "W_eb": W_eb_a5, "W_full": W_full_a5,
            "t_opt": t_opt_a5, "w0_rate": w0_rate5, "W_u_cur": w0_rate5.copy(),
            "Y_s5_mean": Y_s5_m5, "V_blk": V_blk5, "n_trials": n_tr5,
            "Y_emp_sessions": Y_emp5_s, "Y_emp_cur": Y_emp5_0, "pred_cur": pred0_a5,
            "models_cpu": a5_models_cpu, "hf_list_cpu": hf_list_cpu, "f16_list_cpu": f16_list_cpu,
            "em_states": [None] * len(a5_models_cpu), "ll_cur": ll0_a5,
        }
        print(f"  [{mouse}] Prepared {A5_NAME} (6 seeds) Round-0 ready", flush=True)

        # ---- 2) Family B Analytical LOO Gabor KRR (dedicated 4-session alpha=0.75 scorer -> +1.62 OCF!) ----
        st_a1 = views_state["A1_v1pro_rc12_ansc"]
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_t2_scorer(a1_raw_bundle[0], a1_raw_bundle[1], K_full, a1_raw_bundle[2], alpha_krr=0.75)
        V_blk_krr = sc_krr.estimate_trial_var_from_block(a1_raw_bundle[3])
        pred_krr = fit_predict_krr(K_full, K_full, st_a1["Y_emp_cur"], lam=0.35, loo=True)
        mu_krr = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_krr, st_a1["Y_emp_cur"]], W_inv=W_inv_krr)
        ll_krr = sc_krr.score_ll(st_a1["Y_s5_mean"], mu_krr, V_query=V_blk_krr, n_trials=st_a1["n_trials"], kappa=0.30, use_calibration=True)
        print(f"  [{mouse}] Scored Family B LOO Gabor KRR (alpha=0.75, T_oof={t_krr:.3f})", flush=True)

        # ---- 3) Family C_v2 Nonlinear Contrastive Fine24 (9-ch Gabor + mask + EMA, embeddings cached for Procrustes EM!) ----
        s5_fine = load_test_fine_blocks(mouse, "task2")[0]
        b24_s5_z, _, _ = zscore_session(s5_fine["b24"])
        aux_s5_z, _, _ = zscore_session(s5_fine["aux"])
        in_ch_c = int(cmeta.get("in_ch", 9))
        img_c_in = img_cache[(True, 2)] if in_ch_c == 9 else img_cache[(False, 1)]
        c_models = []
        for sd in range(cmeta["n_seeds"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(
                n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck.get("in_ch", in_ch_c)
            ).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        zv_list, zn_list, sc_list = extract_contrastive_embeddings(
            c_models, img_c_in, b24_s5_z, aux_s5_z, sess_idx=None, global_shift=global_shift, device=device,
        )
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        ll_contr = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
        print(f"  [{mouse}] Scored Family C_v2 Contrastive Fine24 ({cmeta['n_seeds']} seeds, in_ch={in_ch_c}, T_oof={t_contr:.3f})", flush=True)

        # ---- 4) Family D Cross-Day Fano-Weighted Gain-Invariant Quasi-Poisson (5% weight, EM-updated!) ----
        st_a2 = views_state["A2_v1pro_rc12_raw"]
        ev_raw_tr_list = [ev_raw_a2[s] for s in range(4)]
        ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, st_a2["w0_rate"], pred_a2_raw_z=st_a2["pred_cur"])
        print(f"  [{mouse}] Scored Family D Cross-Day Fano-Weighted Quasi-Poisson (T_qp={t_qp:.3f})", flush=True)

        def fuse_current_ens() -> np.ndarray:
            lls = [views_state[vn]["ll_cur"] for vn in ALL_CNN_NAMES] + [ll_krr, ll_contr, ll_qp]
            ws = [w_base[vn] * sc_main for vn in ALL_CNN_NAMES] + [w_base["KRR"] * sc_main, w_base["C_contrastive_fine24_v2"] * sc_main, w_qp]
            ts = [views_state[vn]["t_opt"] for vn in ALL_CNN_NAMES] + [t_krr, t_contr, t_qp]
            return fuse_calibrated_lls(lls, ws, ts)

        ll_ens = fuse_current_ens()
        P0 = sinkhorn_log(ll_ens, temp=t_post_oof * 0.80, n_iters=40, device=device)
        print(f"  [{mouse}] Round-0 Fused 8-View Ensemble: mean_maxP={P0.max(axis=1).mean():.4f} | maxP>0.5={(P0.max(axis=1)>0.5).sum()} | maxP>0.8={(P0.max(axis=1)>0.8).sum()}", flush=True)

        # ---- 5) FULL 8-VIEW JOINT MULTI-VIEW SOFT-SINKHORN EM (8-FOLD LOSO + EM-SWAPGUARD WINNERS!) ----
        if mouse == "mice1":
            lam_u_mouse = 2500.0
            fit_temp_flag = True
            update_krr_flag = True
            temp_mults = (2.2, 1.7, 1.35, 1.10, 0.90, 0.80, 0.75)  # 6_EM7_8view+AB+KRR+CPr (43.89 ALL-4!)
        else:
            lam_u_mouse = 3500.0
            fit_temp_flag = False
            update_krr_flag = False
            temp_mults = (2.2, 1.7, 1.35, 1.10, 0.90)  # 4_EM5_8view+C_Proc (36.59 ALL-4!)

        temp_schedule = tuple(t_post_oof * x for x in temp_mults)
        print(f"  [{mouse}] Running {len(temp_schedule)}-round Full 8-View EM (T_em={[round(x,3) for x in temp_schedule]}, A_B={fit_temp_flag}, KRR_EM={update_krr_flag}, C_Proc=True, FanoQP_EM=True)", flush=True)

        for rd, t_em in enumerate(temp_schedule, start=1):
            t_r = time.time()
            P_ens = sinkhorn_log(ll_ens, temp=float(t_em), n_iters=35, device=device)

            w_log = None
            for vn in ALL_CNN_NAMES:
                vs = views_state[vn]
                pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                if not vs["is_pyramid"]:
                    for i, (m_cpu, cf_cpu) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                        m_gpu = m_cpu.to(device); cf_gpu = cf_cpu.to(device)
                        p_i, vs["em_states"][i] = fit_new_session_slot_from_posterior(
                            m_gpu, cf_gpu, vs["Y_s5_mean"], P_ens, vs["W_full"],
                            l2_pull=15.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                        )
                        pred_rd += p_i / len(vs["models_cpu"])
                        m_gpu.cpu(); del cf_gpu
                else:
                    for i, (m_cpu, hf_cpu, f16_cpu) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                        m_gpu = m_cpu.to(device); hf_gpu = hf_cpu.to(device); f16_gpu = f16_cpu.to(device)
                        p_i, vs["em_states"][i] = fit_pyramid_session_slot_from_posterior(
                            m_gpu, hf_gpu, f16_gpu, vs["Y_s5_mean"], P_ens, vs["W_full"],
                            l2_pull=15.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                        )
                        pred_rd += p_i / len(vs["models_cpu"])
                        m_gpu.cpu(); del hf_gpu, f16_gpu
                torch.cuda.empty_cache()

                Y_emp_rd, W_u = _fit_per_unit_session_weights(
                    vs["Y_emp_sessions"], vs["Y_s5_mean"], P_ens, vs["U"], vs["B"],
                    ridge_w=500.0, prior_w=vs["w0_rate"],
                )
                vs["Y_emp_cur"] = Y_emp_rd
                vs["pred_cur"] = pred_rd
                vs["W_u_cur"] = W_u
                if vn == "A1_v1pro_rc12_ansc":
                    w_log = np.round(W_u.mean(axis=0), 3).tolist()

                mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                mw = mu_eb.astype(np.float64) @ vs["sc"].W
                mu_cal0 = ((vs["sc"].a[None, :] + vs["sc"].b[None, :] * mw) @ vs["W_inv"]).astype(np.float32)
                mu_aligned = _fit_bilinear_drift_map(
                    mu_cal0, vs["Y_s5_mean"], P_ens, vs["U"], vs["B"],
                    lam_u=lam_u_mouse, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_flag,
                )
                vs["ll_cur"] = _score_calibrated_mu_direct(
                    vs["sc"], vs["Y_s5_mean"], mu_aligned, vs["V_blk"], n_trials=vs["n_trials"], kappa=0.30
                )

            if update_krr_flag:
                sa1 = views_state["A1_v1pro_rc12_ansc"]
                pred_k = fit_predict_krr(K_full, K_full, sa1["Y_emp_cur"], lam=0.35, loo=True)
                mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, sa1["Y_emp_cur"]], W_inv=W_inv_krr)
                mw_k = mu_k.astype(np.float64) @ sc_krr.W
                mu_kc = ((sc_krr.a[None, :] + sc_krr.b[None, :] * mw_k) @ W_inv_krr).astype(np.float32)
                mu_ka = _fit_bilinear_drift_map(
                    mu_kc, sa1["Y_s5_mean"], P_ens, sa1["U"], sa1["B"],
                    lam_u=lam_u_mouse, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_flag,
                )
                ll_krr = _score_calibrated_mu_direct(sc_krr, sa1["Y_s5_mean"], mu_ka, V_blk_krr, n_trials=sa1["n_trials"], kappa=0.30)

            # Lightweight regularized Orthogonal Procrustes embedding adaptation for Family C_v2!
            ll_contr = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, P_ens, mode="procrustes", lam=150.0)
            # Update Cross-Day Fano-Weighted Quasi-Poisson with EM-adapted W_u & A2 rates!
            sa2 = views_state["A2_v1pro_rc12_raw"]
            ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])

            ll_ens = fuse_current_ens()
            P_chk = sinkhorn_log(ll_ens, temp=t_post_oof * 0.80, n_iters=40, device=device)
            print(f"  [{mouse}] EM Round {rd}/{len(temp_schedule)} (T_em={t_em:.3f}, {time.time()-t_r:.1f}s): "
                  f"mean_maxP={P_chk.max(axis=1).mean():.4f} | maxP>0.5={(P_chk.max(axis=1)>0.5).sum()} | "
                  f"maxP>0.8={(P_chk.max(axis=1)>0.8).sum()} | A1_sessW={w_log}", flush=True)

        for vn in list(views_state.keys()):
            del views_state[vn]
        torch.cuda.empty_cache()

        # ---- 6) Final Calibrated Sinkhorn (mult=0.75) + Exact 2,748x2,748 Official OCF Crisp Binary MBR ----
        P_final = sinkhorn_log(ll_ens, temp=t_post_oof * mbr_mult, n_iters=60, device=device)
        mbr_idx = mbr_select(P_final, O_mat, device=device)
        mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)
        np.save(PROD_DIR / f"t2_v4_ll_ens_{mouse}.npy", ll_ens.astype(np.float32))
        np.save(PROD_DIR / f"t2_v4_P_final_{mouse}.npy", P_final.astype(np.float32))

        for r_i, sid in enumerate(s5_sample_ids):
            task2_preds_u8[sid] = mbr_u8[r_i]

        t2_diag[mouse] = {
            "t_post_oof": t_post_oof,
            "mbr_mult": mbr_mult,
            "o_mat": "ocf_exact_2748",
            "t_krr": t_krr,
            "t_contr": t_contr,
            "t_qp": t_qp,
            "global_shift": list(global_shift),
            "temp_schedule": [round(float(x), 4) for x in temp_schedule],
            "fit_temp_AB": fit_temp_flag,
            "update_krr": update_krr_flag,
            "c_adapt": "procrustes_lam150",
            "w_qp": w_qp,
            "mean_maxP_r0": float(P0.max(axis=1).mean()),
            "mean_maxP_final": float(P_final.max(axis=1).mean()),
            "n_gt05_final": int((P_final.max(axis=1) > 0.5).sum()),
            "n_gt08_final": int((P_final.max(axis=1) > 0.8).sum()),
            "unique_mbr": int(len(np.unique(mbr_idx))),
            "elapsed_s": float(time.time() - t_m),
        }

    assert len(task2_preds_u8) == 5496, f"Expected 5496 Task 2 predictions, got {len(task2_preds_u8)}"
    ordered_imgs = np.stack([task2_preds_u8[f"test_task2_pic{i}"] for i in range(5496)], axis=0)
    np.savez_compressed(PROD_DIR / "preds_task2_mbr.npz", images=ordered_imgs)
    np.savez_compressed(PROD_DIR / "preds_task2.npz", images=ordered_imgs)
    (PROD_DIR / "task2_diagnostics_v4.json").write_text(json.dumps(t2_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 2 V4 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved {PROD_DIR / 'preds_task2.npz'} ({ordered_imgs.shape}) <<<", flush=True)


if __name__ == "__main__":
    main()
