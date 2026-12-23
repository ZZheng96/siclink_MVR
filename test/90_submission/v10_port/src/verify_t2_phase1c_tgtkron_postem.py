"""Full End-to-End ALL-8 Task 2 LOSO Post-EM Verification + 4-Fold EM-SwapGuard of
Phase 1C Target-Day Own-Residual Kronecker Whitening (`base + tgtKron`, gamma=0.25, alpha_tg=0.25)
stacked directly onto Production v5.1 (`W_CLEAN + 5-rd c1b EM + Post-EM MicroGaze + ptGain + 8% FanoQP`).

Zero leakage:
  - Target-day `K_corr^{(target)}` uses ONLY target day's label-free within-character residuals
    `Y_val_tr - Y_val_tr.mean(1)` (100% invariant to character-row permutation!).
  - `W_eb`, `(a, b, H)`, per-view temps (`t_opt`, `t_opt_g`), and `t_post_oof` are fit strictly on `cal_ss`.
  - Mandatory 4-fold EM-SwapGuard NULL (`m1 s1/s4, m2 s2/s4`) runs through FULL EM + MicroGaze + ptGain!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from phase1c_kronecker_and_nullspace import (
    build_shrinkage_cov,
    fast_eval_ll_exact_omat,
    fit_kronecker_cov,
    fit_scorer_from_cov,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from prod_train_v5 import V5_CNN_VIEWS
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    score_calibrated_mu_ptgain,
    score_post_em_microgaze_gpu,
    wait_for_free_vram,
)

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]
W_CLEAN = {
    "A1_v1pro_rc12_ansc": 0.20, "A2_v1pro_rc12_raw": 0.00,
    "A3_v1pro_rc12ns_ansc": 0.14, "A4_v1pro_bin5_ansc": 0.10,
    A5_NAME: 0.28, "KRR": 0.06, "C": 0.22,
}


def build_tgtkron_scorer(
    res_src: np.ndarray,
    res_tg: np.ndarray,
    pred_al: np.ndarray,
    U: int,
    B: int,
    alpha_src: float,
    gamma_tg: float = 0.25,
    alpha_tg: float = 0.25,
):
    """Build target-day Kronecker-blended whitened scorer (100% label-free)."""
    S_src = (res_src.astype(np.float64).T @ res_src.astype(np.float64)) / max(len(res_src), 1)
    Sigma_src = (1.0 - alpha_src) * S_src + alpha_src * np.diag(np.diag(S_src))
    K_tg, S_tg, _ = fit_kronecker_cov(res_tg, U, B, n_iters=4, match_diag=True)
    Sigma_tg = build_shrinkage_cov(S_tg, K_tg, alpha_tg, 1.0 - alpha_tg)
    Sigma_mix = (1.0 - gamma_tg) * Sigma_src + gamma_tg * Sigma_tg
    return fit_scorer_from_cov(Sigma_mix, res_src, pred_al, alpha_tag=alpha_src)


def verify_t2_tgtkron_all8(gamma_tg: float = 0.25, alpha_tg: float = 0.25, device: str = "cuda:0"):
    print("=" * 116)
    print(f"ALL-8 TASK 2 POST-EM VERIFICATION: v5.1 + Target-Day Kronecker (gamma={gamma_tg:.2f}, alpha_tg={alpha_tg:.2f}) + 4-Fold EM-SG")
    print("=" * 116, flush=True)
    t0 = time.time()
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}

    cache_dir = PROD_V5_DIR / f"t2_v5_2_tgtkron_g{int(round(gamma_tg*100))}_cv_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    m5 = (1.0, 0.90, 0.85, 0.82, 0.80)

    buckets = {"em5_g_qp08": [], "em5_mg_qp08": [], "em5_mg_qp00": []}
    oof_temps = {}
    em_sg_nulls = []

    for mouse in ("mice1", "mice2"):
        lam_u = 3000.0 if mouse == "mice1" else 2000.0
        raw_tensors = {v["name"]: load_mouse_train_tensors(mouse, rep_name=v["rep"], transform=v["tf"]) for v in V5_CNN_VIEWS}
        b24_all, aux_all, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_all[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_all[s])[0] for s in range(4)]
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        ev_raw_a2 = raw_tensors["A2_v1pro_rc12_raw"][0]

        # Precompute FanoQP OOF for cal_ss temp
        qp_oof = {}
        for vs in range(4):
            tr_ss = [s for s in range(4) if s != vs]
            with np.load(PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw" / f"loso_t2_meta_s{vs+1}.npz", allow_pickle=False) as z2:
                qp_oof[vs] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[vs], z2["w0_prox"], pred_a2_raw_z=z2["pred_al"])

        # Pre-prepare per-fold preprocessed data & Target-Day Kronecker scorers ONCE per mouse!
        # That lets us compute strictly leak-free cal_ss W_eb, (a,b,H), and OOF temps!
        fold_prep = {vn: {} for vn in ALL_CNN + ["KRR"]}
        for vcfg in V5_CNN_VIEWS:
            vn = vcfg["name"]
            vd = PROD_V5_DIR / mouse / vn
            ev_r, pre_r, U = raw_tensors[vn]
            B = ev_r.shape[-1]; D = U * B
            for vs in range(4):
                tr_ss = [s for s in range(4) if s != vs]
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[vs], pre_r[vs])
                Y_val_tr = Y_val.reshape(N_CHARS_TRAIN, 4, D)
                Y_m = Y_val_tr.mean(1)
                res_src = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
                res_tg = (Y_val_tr - Y_val_tr.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
                with np.load(vd / f"loso_t2_meta_s{vs+1}.npz", allow_pickle=False) as zm:
                    val_sh = tuple(float(x) for x in zm["val_shift"])
                    w0_prox = zm["w0_prox"].astype(np.float32)
                    pred0 = zm["pred_al"].astype(np.float32)
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                sc_orig, ex_orig = load_scorer(vd / f"loso_t2_calib_s{vs+1}.npz")
                if W_CLEAN[vn] > 0:
                    sc_tg = build_tgtkron_scorer(res_src, res_tg, pred0, U, B, alpha_src=0.45, gamma_tg=gamma_tg, alpha_tg=alpha_tg)
                else:
                    sc_tg = sc_orig
                fold_prep[vn][vs] = {
                    "U": U, "B": B, "D": D, "val_sh": val_sh, "w0_prox": w0_prox, "pred0": pred0,
                    "Y_val_trials": Y_val_tr, "Y_m": Y_m, "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0,
                    "sc_tg": sc_tg, "W_inv": np.linalg.inv(sc_tg.W), "W_full": ex_orig["W_full_fold"],
                }

        # KRR prep (reusing A1 preprocessed tensors & w0_prox)
        for vs in range(4):
            a1p = fold_prep["A1_v1pro_rc12_ansc"][vs]
            tr_ss = [s for s in range(4) if s != vs]
            ev_r, pre_r, U = raw_tensors["A1_v1pro_rc12_ansc"]
            B = ev_r.shape[-1]; D = U * B
            Y_tr, _ = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[vs], pre_r[vs])
            res_src = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            res_tg = (a1p["Y_val_trials"] - a1p["Y_val_trials"].mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{vs+1}.npy").astype(np.float32)
            sc_k_tg = build_tgtkron_scorer(res_src, res_tg, pred_k0, U, B, alpha_src=0.75, gamma_tg=gamma_tg, alpha_tg=alpha_tg)
            fold_prep["KRR"][vs] = {
                "U": U, "B": B, "D": D, "pred0": pred_k0, "Y_val_trials": a1p["Y_val_trials"], "Y_m": a1p["Y_m"],
                "Y_emp0": a1p["Y_emp0"], "sc_tg": sc_k_tg, "W_inv": np.linalg.inv(sc_k_tg.W),
            }

        # Strict leak-free cal_ss calibration of W_eb, (a,b,H), and pre-EM OOF LLs/temps for every view!
        pre_oof = {vn: {} for vn in ALL_CNN + ["KRR"]}
        pre_oof_g = {vn: {} for vn in ALL_CNN + ["KRR"]}
        for vn in [v for v in ALL_CNN if W_CLEAN[v] > 0] + ["KRR"]:
            for vs in range(4):
                cal_ss = [s for s in range(4) if s != vs]
                fp = fold_prep[vn][vs]
                sc_cv = fp["sc_tg"]
                W_inv = fp["W_inv"]
                Y_c = np.concatenate([fold_prep[vn][cs]["Y_m"] for cs in cal_ss], axis=0)
                P_c = np.concatenate([fold_prep[vn][cs]["pred0"] for cs in cal_ss], axis=0)
                E_c = np.concatenate([fold_prep[vn][cs]["Y_emp0"] for cs in cal_ss], axis=0)
                V_c = np.mean([sc_cv.estimate_trial_var_from_block(fold_prep[vn][cs]["Y_val_trials"]) for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
                sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb, [P_c, E_c], W_inv=W_inv), V_cal=V_c, n_trials=4.0)
                fp["W_eb"] = W_eb
                fp["mu0"] = apply_eb_weights(sc_cv.W, W_eb, [fp["pred0"], fp["Y_emp0"]], W_inv=W_inv)
                V_v = sc_cv.estimate_trial_var_from_block(fp["Y_val_trials"])
                pre_oof[vn][vs] = sc_cv.score_ll(fp["Y_m"], fp["mu0"], V_query=V_v, n_trials=4.0, kappa=0.30)
                pre_oof_g[vn][vs] = sum(sc_cv.score_ll(fp["Y_val_trials"][:, k], fp["mu0"], V_query=V_v, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))

        m_ts = {k: [] for k in buckets}
        for val_s in range(4):
            cf = cache_dir / f"{mouse}_s{val_s+1}.npz"
            if cf.exists():
                z = np.load(cf, allow_pickle=False)
                for k in buckets:
                    arr = z[k].astype(np.float32)
                    buckets[k].append(arr)
                    m_ts[k].append(fit_global_temp_nll(arr, all_chars, device=device))
                if "sg_vals" in z.files:
                    sv = z["sg_vals"]
                    em_sg_nulls.append((f"{mouse}_s{val_s+1}", float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3])))
                print(f"  [CACHE HIT {mouse} s{val_s+1}] loaded {cf.name}", flush=True)
                continue

            t_f = time.time()
            tr_ss = [s for s in range(4) if s != val_s]
            cal_ss = tr_ss

            views_state = {}
            for vcfg in V5_CNN_VIEWS:
                vn = vcfg["name"]
                vd = PROD_V5_DIR / mouse / vn
                fp = fold_prep[vn][val_s]
                gmod = g_map[vcfg["gabor_scales"]]
                wait_for_free_vram(1.6)
                if not vcfg["is_pyramid"]:
                    ms = [load_v5_v1_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, fp["val_sh"][0], fp["val_sh"][1], tta=True, device=device).cpu() for m in ms]
                    extra_f = {"core_list_cpu": core_cpu}
                else:
                    ms = [load_v5_pyramid_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    hf_cpu, f16_cpu = [], []
                    for m in ms:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, fp["val_sh"][0], fp["val_sh"][1], tta=True, device=device)
                        hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}
                if W_CLEAN[vn] > 0:
                    t_opt = float(np.mean([fit_global_temp_nll(pre_oof[vn][cs], all_chars, device=device) for cs in cal_ss]))
                    t_opt_g = float(np.mean([fit_global_temp_nll(pre_oof_g[vn][cs], all_chars, device=device) for cs in cal_ss]))
                else:
                    t_opt, t_opt_g = 1.0, 1.0
                views_state[vn] = {
                    "is_pyramid": vcfg["is_pyramid"], "gabor_scales": vcfg["gabor_scales"],
                    "val_sh": fp["val_sh"], "U": fp["U"], "B": fp["B"], "D": fp["D"],
                    "sc": fp["sc_tg"], "W_inv": fp["W_inv"], "W_eb": fp.get("W_eb"), "W_full": fp["W_full"],
                    "t_opt": t_opt, "t_opt_g": t_opt_g, "w0_prox": fp["w0_prox"],
                    "Y_val_trials": fp["Y_val_trials"], "Y_emp_sessions": fp["Y_emp_sessions"],
                    "Y_emp0": fp["Y_emp0"], "pred0": fp["pred0"], "mu0": fp.get("mu0"),
                    "models_cpu": [m.cpu() for m in ms], **extra_f,
                }
                torch.cuda.empty_cache()

            fk = fold_prep["KRR"][val_s]
            sc_k = fk["sc_tg"]
            t_krr = float(np.mean([fit_global_temp_nll(pre_oof["KRR"][cs], all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(pre_oof_g["KRR"][cs], all_chars, device=device) for cs in cal_ss]))

            a1_val_sh = fold_prep["A1_v1pro_rc12_ansc"][val_s]["val_sh"]
            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_l, zn_l, sc_l = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

            t_posts = []
            for cs in cal_ss:
                lls_c = [pre_oof[vn][cs] for vn in ALL_CNN if W_CLEAN[vn] > 0]
                lls_c += [pre_oof["KRR"][cs], np.load(c_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                ws_c = [W_CLEAN[vn] * 0.92 for vn in ALL_CNN if W_CLEAN[vn] > 0] + [W_CLEAN["KRR"] * 0.92, W_CLEAN["C"] * 0.92, 0.08]
                ts_c = [views_state[vn]["t_opt"] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [t_krr, t_c, t_qp]
                t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
            t_post_oof = float(np.mean(t_posts))

            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]

            def run_fold(shuffle_perm=None):
                st = {}
                for vn in ALL_CNN:
                    v = views_state[vn]
                    Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                    Y_m = Y_tr.mean(1)
                    V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                    ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True) if W_CLEAN[vn] > 0 else None
                    st[vn] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy()}
                sa1 = st["A1_v1pro_rc12_ansc"]
                V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                ll_krr = sc_k.score_ll(sa1["Y_m"], fk["mu0"], V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], fk["mu0"], V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                zn_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_l]
                ll_c = adapt_contrastive_embeddings_from_posterior(zv_l, zn_u, sc_l, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                ev_tg = ev_raw_a2[val_s][shuffle_perm] if shuffle_perm is not None else ev_raw_a2[val_s]
                ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v1pro_rc12_raw"]["w0_prox"], pred_a2_raw_z=st["A2_v1pro_rc12_raw"]["pred0"])

                def fuse_v(key="ll_cur", k_ll=ll_krr, use_tg=False, w_qp_use=0.08):
                    sc_m = 1.0 - w_qp_use
                    lls = [st[vn][key] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [k_ll, ll_c]
                    ws = [W_CLEAN[vn] * sc_m for vn in ALL_CNN if W_CLEAN[vn] > 0] + [W_CLEAN["KRR"] * sc_m, W_CLEAN["C"] * sc_m]
                    ts = [st[vn]["t_opt_g" if use_tg else "t_opt"] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [t_krr_g if use_tg else t_krr, t_c]
                    if w_qp_use > 0:
                        lls.append(ll_qp); ws.append(w_qp_use); ts.append(t_qp)
                    return fuse_calibrated_lls(lls, ws, ts)

                ll_ens = fuse_v("ll_cur", ll_krr, False, 0.08)
                for r_idx, mult in enumerate(m5, start=1):
                    P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)
                    for vn in ALL_CNN:
                        vs = st[vn]
                        pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                        if not vs["is_pyramid"]:
                            for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                                wait_for_free_vram(1.5)
                                mg = m_c.to(device); cg = cf_c.to(device)
                                p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del cg
                        else:
                            for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                wait_for_free_vram(1.6)
                                mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del hfg, f16g
                        torch.cuda.empty_cache()

                        Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                        vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                        if W_CLEAN[vn] > 0:
                            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                            mw = mu_eb.astype(np.float64) @ vs["sc"].W
                            mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                            mu_al = _fit_bilinear_drift_map(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)
                            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                            if r_idx == 5:
                                vs["ll_g"] = score_calibrated_mu_ptgain(vs["sc"], vs["Y_tr"], mu_al, vs["V_blk"], kappa=0.30, gain_sigma=0.20)
                                vs["ll_mg"] = score_post_em_microgaze_gpu(
                                    vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["val_sh"],
                                    Y_emp_rd, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["W_inv"], vs["V_blk"],
                                    is_pyramid=vs["is_pyramid"], kappa=0.30, gain_sigma=0.20, device=device,
                                )
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_l, zn_u, sc_l, P_ens, mode="procrustes", lam=150.0)
                    sa2 = st["A2_v1pro_rc12_raw"]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                    ll_ens = fuse_v("ll_cur", ll_krr, False, 0.08)

                return {
                    "em5_g_qp08": fuse_v("ll_g", ll_krr_g, True, 0.08),
                    "em5_mg_qp08": fuse_v("ll_mg", ll_krr_g, True, 0.08),
                    "em5_mg_qp00": fuse_v("ll_mg", ll_krr_g, True, 0.00),
                }

            out_r = run_fold(None)
            save_kw = dict(out_r)
            for k in buckets:
                buckets[k].append(out_r[k])
                m_ts[k].append(fit_global_temp_nll(out_r[k], all_chars, device=device))

            r_g = fast_eval_ll_exact_omat(out_r["em5_g_qp08"], all_chars, O_dir, sink_temp=t_post_oof * 0.70, device=device)
            r_mg = fast_eval_ll_exact_omat(out_r["em5_mg_qp08"], all_chars, O_dir, sink_temp=t_post_oof * 0.70, device=device)
            print(f"  [{mouse} s{val_s+1}] ({time.time()-t_f:.0f}s) tgtKron+EM5+G={r_g['OCF_mbr']:5.2f} | +MicroGaze={r_mg['OCF_mbr']:5.2f} (dSG={r_mg['Delta_SwapGuard']:+5.2f}, MI={r_mg['MI_bits']:.3f}b)", flush=True)

            if (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3)):
                perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                out_n = run_fold(perm_sg)
                rn1 = fast_eval_ll_exact_omat(out_n["em5_g_qp08"], all_chars, O_dir, sink_temp=t_post_oof * 0.70, device=device)
                rn2 = fast_eval_ll_exact_omat(out_n["em5_mg_qp08"], all_chars, O_dir, sink_temp=t_post_oof * 0.70, device=device)
                em_sg_nulls.append((f"{mouse}_s{val_s+1}", round(rn1["OCF_mbr"], 2), round(rn1["Top1_sink"], 2), round(rn2["OCF_mbr"], 2), round(rn2["Top1_sink"], 2)))
                save_kw["sg_vals"] = np.array([round(rn1["OCF_mbr"], 2), round(rn1["Top1_sink"], 2), round(rn2["OCF_mbr"], 2), round(rn2["Top1_sink"], 2)], dtype=np.float32)
                print(f"    [EM-SwapGuard NULL {mouse} s{val_s+1}] EM5+G={rn1['OCF_mbr']:.2f} ({rn1['Top1_sink']:.2f}%) | EM5+MicroGaze={rn2['OCF_mbr']:.2f} ({rn2['Top1_sink']:.2f}%)", flush=True)

            np.savez(cf, **save_kw)
            del views_state
            torch.cuda.empty_cache()

        oof_temps[mouse] = {f"T_{k}_oof": float(np.mean(m_ts[k])) for k in buckets}

    print("\n" + "=" * 116)
    print("FINAL ALL-8 T2 LOSO SUMMARY: v5.1 + Target-Day Kronecker vs v5.1 (47.813) vs v5 (47.338)")
    print("=" * 116, flush=True)
    for k in ("em5_g_qp08", "em5_mg_qp08", "em5_mg_qp00"):
        t_list = [fit_global_temp_nll(ll, all_chars, device=device) for ll in buckets[k]]
        for mult in (0.65, 0.75):
            for oname, Om in [("O_dir", O_dir), ("O_sym", O_sym)]:
                ocfs, dsgs, mis, t1s = [], [], [], []
                for idx_f in range(8):
                    bm = 0 if idx_f < 4 else 4
                    t_cal = float(np.mean([t_list[j] for j in range(bm, bm + 4) if j != idx_f]))
                    r = fast_eval_ll_exact_omat(buckets[k][idx_f], all_chars, Om, sink_temp=t_cal * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"]); t1s.append(r["Top1_sink"])
                print(
                    f"  [{k:14s} m={mult:.2f} {oname}] ALL-8={np.mean(ocfs):6.3f} (vs v5.1 {np.mean(ocfs)-47.813:+6.3f}, vs v5 {np.mean(ocfs)-47.338:+6.3f}) "
                    f"| dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | Top1={np.mean(t1s):5.2f}% "
                    f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
                    flush=True,
                )
    print(f"\n  4-Fold EM-SwapGuard NULL: {em_sg_nulls}", flush=True)
    out_t = PROD_V5_DIR / f"t2_v5_2_tgtkron_g{int(round(gamma_tg*100))}_oof_temps.json"
    out_t.write_text(json.dumps(oof_temps, indent=2), encoding="utf-8")
    print(f"  Saved {out_t} ({(time.time()-t0)/60.0:.2f}m): {oof_temps}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--alpha-tg", type=float, default=0.25)
    args = ap.parse_args()
    verify_t2_tgtkron_all8(gamma_tg=args.gamma, alpha_tg=args.alpha_tg, device="cuda:0")


if __name__ == "__main__":
    main()
