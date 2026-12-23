"""Full 8-Fold LOSO (s1..s4 x mice1,mice2) Verification of FULL 8-View Joint Multi-View EM + EM-SwapGuard.

Closes the major v2 verification gap by testing ALL production views together across ALL 8 LOSO folds:
  - Family A1..A4 (`V1_Pro`, saved LOSO models)
  - Family A5 (`V1PyramidSE`, saved LOSO models)
  - Family B (Analytical LOO Gabor KRR, alpha=0.75)
  - Family C_v2 (`C_contrastive_fine24_v2` 9-ch Gabor + mask + EMA, saved LOSO models)
  - Family D (Cross-Day Fano-Weighted Gain-Invariant Quasi-Poisson `T2_FanoQP`)

Tests:
  0. R0 7-view (A1..A5 + KRR + C_v2)
  1. R0 8-view (+5% T2_FanoQP) & (+8% T2_FanoQP)
  2. EM 5-round 7-view (A_U, no A_B/KRR-EM/C-EM)
  3. EM 5-round 8-view (+T2_FanoQP updated with W_u)
  4. EM 5-round 8-view + Family C Procrustes EM (lam=150)
  5. EM 5-round 8-view + Family C Ridge EM (lam=150)
  6. EM 7-round 8-view + A_B + KRR-EM + C Procrustes
  7. Mandatory EM-SwapGuard NULL on shuffled target blocks (must collapse to ~11.7-12.0 OCF, ~0.0% Top1!)
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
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
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    extract_contrastive_embeddings,
    load_mouse_fine_train,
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
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"
ALL_CNN_NAMES = [v["name"] for v in CNN_VIEWS] + [A5_NAME]


def run_em_schedule_on_fold(
    views_state: dict,
    krr_ctx: dict,
    c_ctx: dict,
    qp_ctx: dict,
    w_base: dict,
    w_qp: float,
    t_post_oof: float,
    temp_mults: tuple[float, ...],
    lam_u: float,
    fit_temp_ab: bool = False,
    update_krr: bool = False,
    c_adapt_mode: str = "none",  # "none", "procrustes", "ridge"
    c_lam: float = 150.0,
    update_qp: bool = False,
    shuffle_perm: np.ndarray | None = None,
    device: str = "cuda:0",
) -> np.ndarray:
    """Run full 7/8-view Joint Multi-View EM on one LOSO fold (supports mandatory EM-SwapGuard shuffle_perm!)."""
    # Deep-copy mutable per-view round state cleanly
    st = {}
    for vn in ALL_CNN_NAMES:
        v = views_state[vn]
        Y_val_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
        Y_m = Y_val_tr.mean(axis=1)
        V_blk = v["sc"].estimate_trial_var_from_block(Y_val_tr)
        ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
        st[vn] = {
            **v,
            "Y_m": Y_m, "V_blk": V_blk,
            "Y_emp_cur": v["Y_emp0"].copy(),
            "pred_cur": v["pred0"].copy(),
            "em_states": [None] * len(v["models_cpu"]),
            "ll_cur": ll0,
            "W_u_cur": v["w0_rate"].copy(),
        }

    # Family B KRR (alpha=0.75 scorer fitted strictly on cal_ss!)
    sa1 = st["A1_v1pro_rc12_ansc"]
    sc_k = krr_ctx["sc_k"]
    W_eb_k = krr_ctx["W_eb_k"]
    W_inv_k = krr_ctx["W_inv_k"]
    V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else sa1["Y_val_trials"])
    mu_k0 = apply_eb_weights(sc_k.W, W_eb_k, [krr_ctx["pred_k0"], sa1["Y_emp_cur"]], W_inv=W_inv_k)
    ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)

    # Family C_v2
    zn_list = [z[shuffle_perm] if shuffle_perm is not None else z for z in c_ctx["zn_list"]]
    zv_list = c_ctx["zv_list"]
    sc_list = c_ctx["sc_list"]
    ll_c = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

    # Family D T2_FanoQP
    ev_raw_tg = qp_ctx["ev_raw_tg"][shuffle_perm] if shuffle_perm is not None else qp_ctx["ev_raw_tg"]
    ll_qp = compute_t2_fano_qp_ll(qp_ctx["ev_raw_tr"], ev_raw_tg, st["A2_v1pro_rc12_raw"]["w0_rate"], pred_a2_raw_z=st["A2_v1pro_rc12_raw"]["pred0"]) if w_qp > 0 else None

    def fuse_now() -> np.ndarray:
        scale_main = 1.0 - w_qp
        lls = [st[vn]["ll_cur"] for vn in ALL_CNN_NAMES] + [ll_krr, ll_c]
        ws = [w_base[vn] * scale_main for vn in ALL_CNN_NAMES] + [w_base["KRR"] * scale_main, w_base["C"] * scale_main]
        ts = [st[vn]["t_opt"] for vn in ALL_CNN_NAMES] + [krr_ctx["t_krr"], c_ctx["t_c"]]
        if w_qp > 0 and ll_qp is not None:
            lls.append(ll_qp); ws.append(w_qp); ts.append(qp_ctx["t_qp"])
        return fuse_calibrated_lls(lls, ws, ts)

    ll_ens = fuse_now()
    for mult in temp_mults:
        t_em = t_post_oof * float(mult)
        P_ens = sinkhorn_log(ll_ens, temp=t_em, n_iters=35, device=device)

        for vn in ALL_CNN_NAMES:
            vs = st[vn]
            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
            if not vs["is_pyramid"]:
                for i, (m_cpu, cf_cpu) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                    m_gpu = m_cpu.to(device); cf_gpu = cf_cpu.to(device)
                    p_i, vs["em_states"][i] = fit_new_session_slot_from_posterior(
                        m_gpu, cf_gpu, vs["Y_m"], P_ens, vs["W_full"],
                        l2_pull=15.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                    )
                    pred_rd += p_i / len(vs["models_cpu"])
                    m_gpu.cpu(); del cf_gpu
            else:
                for i, (m_cpu, hf_cpu, f16_cpu) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                    m_gpu = m_cpu.to(device); hf_gpu = hf_cpu.to(device); f16_gpu = f16_cpu.to(device)
                    p_i, vs["em_states"][i] = fit_pyramid_session_slot_from_posterior(
                        m_gpu, hf_gpu, f16_gpu, vs["Y_m"], P_ens, vs["W_full"],
                        l2_pull=15.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                    )
                    pred_rd += p_i / len(vs["models_cpu"])
                    m_gpu.cpu(); del hf_gpu, f16_gpu
            torch.cuda.empty_cache()

            Y_emp_rd, W_u = _fit_per_unit_session_weights(
                vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"],
                ridge_w=500.0, prior_w=vs["w0_rate"],
            )
            vs["Y_emp_cur"] = Y_emp_rd
            vs["pred_cur"] = pred_rd
            vs["W_u_cur"] = W_u

            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
            mw = mu_eb.astype(np.float64) @ vs["sc"].W
            mu_cal0 = ((vs["sc"].a[None, :] + vs["sc"].b[None, :] * mw) @ vs["W_inv"]).astype(np.float32)
            mu_al = _fit_bilinear_drift_map(
                mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"],
                lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_ab,
            )
            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)

        if update_krr:
            pred_k = fit_predict_krr(krr_ctx["K_full"], krr_ctx["K_full"], sa1["Y_emp_cur"], lam=0.35, loo=True)
            mu_k = apply_eb_weights(sc_k.W, W_eb_k, [pred_k, sa1["Y_emp_cur"]], W_inv=W_inv_k)
            mw_k = mu_k.astype(np.float64) @ sc_k.W
            mu_kc = ((sc_k.a[None, :] + sc_k.b[None, :] * mw_k) @ W_inv_k).astype(np.float32)
            mu_ka = _fit_bilinear_drift_map(
                mu_kc, sa1["Y_m"], P_ens, sa1["U"], sa1["B"],
                lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_ab,
            )
            ll_krr = _score_calibrated_mu_direct(sc_k, sa1["Y_m"], mu_ka, V_blk_k, n_trials=4.0, kappa=0.30)

        if c_adapt_mode != "none":
            ll_c = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, P_ens, mode=c_adapt_mode, lam=c_lam)

        if w_qp > 0 and update_qp:
            sa2 = st["A2_v1pro_rc12_raw"]
            ll_qp = compute_t2_fano_qp_ll(qp_ctx["ev_raw_tr"], ev_raw_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])

        ll_ens = fuse_now()
    return ll_ens


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    img_cache = {
        (True, 1): build_image_inputs(pics_u8, use_gabor=True, gabor_scales=1),
        (True, 2): build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2),
    }
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    oof_k_dir = OOF_DIR / "F2_gabor_krr_rc12_loo_v3"
    oof_c_dir = OOF_DIR / "F3_contrastive_fine24_v2"

    print("=" * 100)
    print("FULL 8-FOLD LOSO VERIFICATION: 8-VIEW (A1..A5 + KRR + C_v2 + FanoQP) JOINT MULTI-VIEW EM + SWAPGUARD")
    print("=" * 100, flush=True)

    summary = {}
    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        # Load raw tensors once per mouse for all 5 CNN reps + fine24
        raw_tensors = {}
        for vcfg in CNN_VIEWS:
            raw_tensors[vcfg["name"]] = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
        raw_tensors[A5_NAME] = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        b24_raw, aux_raw, U_c = load_mouse_fine_train(mouse)
        b24_z = np.stack([zscore_session(b24_raw[s])[0] for s in range(4)], axis=0)
        aux_z = np.stack([zscore_session(aux_raw[s])[0] for s in range(4)], axis=0)
        ev_raw_a2 = raw_tensors["A2_v1pro_rc12_raw"][0]

        # Precompute leak-free FanoQP OOF LLs across all 4 folds WITH A2 LOSO pred0 (matches test-time scale!)
        qp_oof_all = {}
        a2_dir = PROD_DIR / mouse / "A2_v1pro_rc12_raw"
        D_a2 = ev_raw_a2.shape[-2] * ev_raw_a2.shape[-1]
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            w0 = compute_rate_sim_session_weights([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], tau=0.60)
            a2_ms = [load_v1_checkpoint(a2_dir / f"loso_t2_s{s+1}_seed_{sd}.pt", device=device) for sd in range(2)]
            p0_a2 = np.zeros((N_CHARS_TRAIN, D_a2), dtype=np.float32)
            for m_a2 in a2_ms:
                cf_a2 = extract_core_features_tta(m_a2, img_cache[(True, 2)], tta_shifts=True, device=device)
                with torch.inference_mode():
                    p0_a2 += m_a2.readout_from_feat(cf_a2, sess_idx=None).reshape(N_CHARS_TRAIN, D_a2).cpu().numpy() / len(a2_ms)
                del m_a2, cf_a2
            torch.cuda.empty_cache()
            qp_oof_all[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], w0, pred_a2_raw_z=p0_a2)

        # Precompute KRR fold artifacts on A1 space for exact leave-one-fold-out alpha=0.75 KRR scorer!
        ev_a1, pre_a1, U_a1 = raw_tensors["A1_v1pro_rc12_ansc"]
        B_a1 = ev_a1.shape[-1]; D_a1 = U_a1 * B_a1
        krr_folds = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            w0 = compute_rate_sim_session_weights([ev_a1[os] for os in tr_ss], ev_a1[s], tau=0.60)
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_a1[os] for os in tr_ss], [pre_a1[os] for os in tr_ss], ev_a1[s], pre_a1[s])
            res_k = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D_a1) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            E_s = np.stack([Y.mean(1) for Y in Y_tr], axis=-1)
            Y_emp0 = np.einsum("mubs,us->mub", E_s, w0).reshape(N_CHARS_TRAIN, D_a1).astype(np.float32)
            pred_k0 = fit_predict_krr(K_full, K_full, Y_emp0, lam=0.35, loo=True)
            krr_folds[s] = {
                "Y_val_tr": Y_val.reshape(N_CHARS_TRAIN, 4, D_a1),
                "Y_val_m": Y_val.mean(1).reshape(N_CHARS_TRAIN, D_a1),
                "Y_emp0": Y_emp0, "pred_k0": pred_k0, "res": res_k,
            }

        for val_s in range(4):
            t_f = time.time()
            cal_ss = [s for s in range(4) if s != val_s]
            tr_ss = cal_ss

            # 1) Load all 5 CNN views' LOSO models & strict cal_ss calibrators
            views_state = {}
            for vcfg in CNN_VIEWS:
                vn = vcfg["name"]
                vdir = PROD_DIR / mouse / vn
                sc_f, ex_f = load_scorer(vdir / f"loso_t2_calib_s{val_s+1}.npz")
                ev_r, pre_r, U = raw_tensors[vn]
                B = ev_r.shape[-1]; D = U * B
                w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp_sessions = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
                E_s = np.stack([Y.mean(1) for Y in Y_tr], axis=-1)
                Y_emp0 = np.einsum("mubs,us->mub", E_s, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                n_sd = 2 if vcfg["n_full_seeds"] >= 6 else 1
                models = [load_v1_checkpoint(vdir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(n_sd)]
                img_in = img_cache[(vcfg["use_gabor"], vcfg["gabor_scales"])]
                core_cpu = [extract_core_features_tta(m, img_in, tta_shifts=True, device=device).cpu() for m in models]
                pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                with torch.inference_mode():
                    for m, cf_c in zip(models, core_cpu):
                        pred0 += m.readout_from_feat(cf_c.to(device), sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                views_state[vn] = {
                    "is_pyramid": False, "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"],
                    "W_full": ex_f["W_full_fold"], "t_opt": float(ex_f["T_opt_cal"]), "w0_rate": w0_rate,
                    "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_emp_sessions": Y_emp_sessions,
                    "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0,
                    "models_cpu": [m.cpu() for m in models], "core_list_cpu": core_cpu,
                }
                torch.cuda.empty_cache()

            # Family A5
            a5_dir = PROD_DIR / mouse / A5_NAME
            sc_a5, ex_a5 = load_scorer(a5_dir / f"loso_t2_calib_s{val_s+1}.npz")
            ev_5, pre_5, U5 = raw_tensors[A5_NAME]
            B5 = ev_5.shape[-1]; D5 = U5 * B5
            w0_5 = compute_rate_sim_session_weights([ev_5[os] for os in tr_ss], ev_5[val_s], tau=0.60)
            Y_tr5, Y_val5 = preprocess_train_and_test_cross_day([ev_5[os] for os in tr_ss], [pre_5[os] for os in tr_ss], ev_5[val_s], pre_5[val_s])
            Y_emp5_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D5).astype(np.float32) for Y in Y_tr5]
            Y_emp5_0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr5], axis=-1), w0_5).reshape(N_CHARS_TRAIN, D5).astype(np.float32)
            a5_models = [load_pyramid_checkpoint(a5_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]
            hf_cpu, f16_cpu = [], []
            pred0_a5 = np.zeros((N_CHARS_TRAIN, D5), dtype=np.float32)
            for m in a5_models:
                hf_g, f16_g = extract_pyramid_features_tta(m, img_cache[(True, 2)], tta_shifts=True, device=device)
                with torch.inference_mode():
                    hc = torch.einsum("ncp,up->nuc", f16_g, m.spatial)
                    z = torch.einsum("nuc,ucr->nur", hc, m.feat_w) + torch.einsum("nuc,ucr->nur", hf_g, m.fine_w)
                    y = torch.einsum("nur,urb->nub", z, m.temp_basis[None, :, :] + m.temp_delta) + m.shared_bias[None, :, :]
                    pred0_a5 += y.reshape(N_CHARS_TRAIN, D5).cpu().numpy() / len(a5_models)
                hf_cpu.append(hf_g.cpu()); f16_cpu.append(f16_g.cpu()); del hf_g, f16_g
            W_inv5 = np.linalg.inv(sc_a5.W)
            mu0_5 = apply_eb_weights(sc_a5.W, ex_a5["W_eb"], [pred0_a5, Y_emp5_0], W_inv=W_inv5)
            views_state[A5_NAME] = {
                "is_pyramid": True, "U": U5, "B": B5, "D": D5, "sc": sc_a5, "W_inv": W_inv5, "W_eb": ex_a5["W_eb"],
                "W_full": ex_a5["W_full_fold"], "t_opt": float(ex_a5["T_opt_cal"]), "w0_rate": w0_5,
                "Y_val_trials": Y_val5.reshape(N_CHARS_TRAIN, 4, D5), "Y_emp_sessions": Y_emp5_s,
                "Y_emp0": Y_emp5_0, "pred0": pred0_a5, "mu0": mu0_5,
                "models_cpu": [m.cpu() for m in a5_models], "hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu,
            }
            torch.cuda.empty_cache()

            # 2) KRR alpha=0.75 calibrator strictly from cal_ss!
            fk = krr_folds[val_s]
            sc_k = CalibratedWhitenedScorer(alpha=0.75).fit_basis(fk["res"], fk["pred_k0"])
            Y_ck = np.concatenate([krr_folds[cs]["Y_val_m"] for cs in cal_ss], axis=0)
            P_ck = np.concatenate([krr_folds[cs]["pred_k0"] for cs in cal_ss], axis=0)
            E_ck = np.concatenate([krr_folds[cs]["Y_emp0"] for cs in cal_ss], axis=0)
            V_ck = np.mean([sc_k.estimate_trial_var_from_block(krr_folds[cs]["Y_val_tr"]) for cs in cal_ss], axis=0)
            W_eb_k = fit_eb_weights(sc_k.W, Y_ck, [P_ck, E_ck], ridge_w=50.0)
            sc_k.fit_calibration(Y_ck, apply_eb_weights(sc_k.W, W_eb_k, [P_ck, E_ck]), V_cal=V_ck, n_trials=4.0)
            t_krr = float(np.mean([fit_global_temp_nll(np.load(oof_k_dir / f"ll_T2_{mouse}_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            krr_ctx = {"sc_k": sc_k, "W_eb_k": W_eb_k, "W_inv_k": np.linalg.inv(sc_k.W), "pred_k0": fk["pred_k0"], "K_full": K_full, "t_krr": t_krr}

            # 3) Family C_v2 LOSO embeddings & strict cal_ss temp
            c_models = []
            for sd in range(2):
                ck = torch.load(oof_c_dir / f"loso_T2_{mouse}_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck.get("in_ch", 9)).to(device)
                cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
            zv_l, zn_l, sc_l = extract_contrastive_embeddings(c_models, img_cache[(True, 2)], b24_z[val_s], aux_z[val_s], sess_idx=None, device=device)
            for cm in c_models:
                del cm
            torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(oof_c_dir / f"ll_T2_{mouse}_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            c_ctx = {"zv_list": zv_l, "zn_list": zn_l, "sc_list": sc_l, "t_c": t_c}

            # 4) Family D T2_FanoQP strict cal_ss temp
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof_all[cs], all_chars, device=device) for cs in cal_ss]))
            qp_ctx = {"ev_raw_tr": [ev_raw_a2[os] for os in tr_ss], "ev_raw_tg": ev_raw_a2[val_s], "t_qp": t_qp}

            # 5) Strict cal_ss post-fusion OOF temperature T_post_oof (8 views, matching prod_task2.py!)
            t_posts = []
            for cs in cal_ss:
                lls_c = [np.load(PROD_DIR / mouse / vn / f"oof_T2_s{cs+1}_v3.npy") for vn in ALL_CNN_NAMES]
                lls_c += [np.load(oof_k_dir / f"ll_T2_{mouse}_s{cs+1}.npy"), np.load(oof_c_dir / f"ll_T2_{mouse}_s{cs+1}.npy"), qp_oof_all[cs]]
                ws_c = [w_base[vn] * 0.92 for vn in ALL_CNN_NAMES] + [w_base["KRR"] * 0.92, w_base["C"] * 0.92, 0.08]
                ts_c = [views_state[vn]["t_opt"] for vn in ALL_CNN_NAMES] + [t_krr, t_c, t_qp]
                t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
            t_post_oof = float(np.mean(t_posts))

            m5 = (2.2, 1.7, 1.35, 1.10, 0.90)
            m7 = (2.2, 1.7, 1.35, 1.10, 0.90, 0.80, 0.75)
            configs = [
                ("0_R0_7view",              dict(w_qp=0.00, temp_mults=(), fit_temp_ab=False, update_krr=False, c_adapt_mode="none",       update_qp=False)),
                ("1a_R0_8view(+5%QP)",      dict(w_qp=0.05, temp_mults=(), fit_temp_ab=False, update_krr=False, c_adapt_mode="none",       update_qp=False)),
                ("1b_R0_8view(+8%QP)",      dict(w_qp=0.08, temp_mults=(), fit_temp_ab=False, update_krr=False, c_adapt_mode="none",       update_qp=False)),
                ("2_EM5_7view(base)",       dict(w_qp=0.00, temp_mults=m5, fit_temp_ab=False, update_krr=False, c_adapt_mode="none",       update_qp=False)),
                ("3_EM5_8view(+8%QP_EM)",   dict(w_qp=0.08, temp_mults=m5, fit_temp_ab=False, update_krr=False, c_adapt_mode="none",       update_qp=True)),
                ("4_EM5_8view+C_Proc(v4)",  dict(w_qp=0.08, temp_mults=m5, fit_temp_ab=False, update_krr=False, c_adapt_mode="procrustes", update_qp=True)),
                ("5_EM5_8view+C_Ridge",     dict(w_qp=0.08, temp_mults=m5, fit_temp_ab=False, update_krr=False, c_adapt_mode="ridge",      update_qp=True)),
                ("6_EM7_8view+AB+KRR+CPr",  dict(w_qp=0.08, temp_mults=m7, fit_temp_ab=True,  update_krr=True,  c_adapt_mode="procrustes", update_qp=True)),
                ("7_EM7_7view+AB+KRR(v2s)", dict(w_qp=0.00, temp_mults=m7, fit_temp_ab=True,  update_krr=True,  c_adapt_mode="none",       update_qp=False)),
            ]
            print(f"\n--- [{mouse.upper()} LOSO s{val_s+1}] (T_post={t_post_oof:.3f}, T_qp={t_qp:.3f}, prep={time.time()-t_f:.1f}s) ---", flush=True)
            for cname, kw in configs:
                ll_out = run_em_schedule_on_fold(views_state, krr_ctx, c_ctx, qp_ctx, w_base, t_post_oof=t_post_oof, lam_u=lam_u, device=device, **kw)
                r = eval_ll_with_swapguard(ll_out, all_chars, bin_pics, O_mat, sink_temp=t_post_oof * 0.75, device=device)
                summary.setdefault(cname, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))
                print(f"  {cname:24s}: MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:5.1f}% maxP={r['mean_maxP']:.3f} OCF={r['OCF_mbr']:5.2f} (dSG={r['Delta_SwapGuard']:+5.2f})", flush=True)

            # Mandatory EM-SwapGuard NULL on s4 for BOTH mice (testing FULL 7rd + AB + KRR + C_Procrustes + 8% FanoQP!)
            if val_s == 3:
                perm = np.random.default_rng(777).permutation(N_CHARS_TRAIN)
                ll_sw = run_em_schedule_on_fold(
                    views_state, krr_ctx, c_ctx, qp_ctx, w_base,
                    w_qp=0.08, t_post_oof=t_post_oof, temp_mults=m7, lam_u=lam_u,
                    fit_temp_ab=True, update_krr=True, c_adapt_mode="procrustes", update_qp=True,
                    shuffle_perm=perm, device=device,
                )
                rsw = eval_ll_with_swapguard(ll_sw, all_chars, bin_pics, O_mat, sink_temp=t_post_oof * 0.75, device=device)
                print(f"  {'EM_SwapGuard_NULL(8v7r)':24s}: MI={rsw['MI_bits']:.3f}b Top1={rsw['Top1_sink']:5.2f}% OCF={rsw['OCF_mbr']:5.2f} (expect ~11.7-12.0!)", flush=True)

            del views_state
            torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    print("FULL 8-FOLD LOSO SUMMARY (ALL 8 FOLDS: s1..s4 x mice1,mice2 — FULL 7/8-VIEW JOINT MULTI-VIEW EM)")
    print("=" * 100)
    for cname, rows in summary.items():
        o = [x[0] for x in rows]; d = [x[1] for x in rows]; m = [x[2] for x in rows]
        print(f"  {cname:24s}: ALL-8 OCF={np.mean(o):6.3f} | dSG={np.mean(d):+6.3f} | MI={np.mean(m):.3f}b | "
              f"m1={np.mean(o[:4]):5.2f} {[round(v,2) for v in o[:4]]} | m2={np.mean(o[4:]):5.2f} {[round(v,2) for v in o[4:]]}")
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
