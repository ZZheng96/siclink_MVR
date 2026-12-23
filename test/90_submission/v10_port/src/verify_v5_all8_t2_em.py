"""Full ALL-8 LOSO Verification of Production v5 8-View SessionSTN_v2 + c1b Joint EM + ptGain + O_dir + EM-SwapGuard!

Tests ALL 8 production v5 views together across ALL 8 LOSO folds (s1..s4 x mice1, mice2):
  - A1..A4 (V1_Pro SessionSTN_v2, 9-ch & 5-ch) + SwapGuard-clean find_day_shift_v5 + ProxEB + c1b EM
  - A5 (V1PyramidSE SessionSTN_v2, 32x32+16x16 SE) + find_day_shift_v5 + ProxEB + c1b EM
  - Family B (KRR_v5 Woodbury shift-aligned LOO + KRR-EM)
  - Family C (C_v5 shift-aligned Contrastive Fine24 + Procrustes EM lam=150)
  - Family D (FanoQP_v5 shift-proximity + aligned A2 EM rates)

Compares head-to-head against v4 ALL-8 post-EM (40.571 OCF):
  0. R0_8v_v5 (pre-EM) & R0_8v_v5+ptGain
  1. EM5_8v_c1b (5-rd: 2.2, 1.7, 1.35, 1.10, 0.90) + C_Proc + FanoQP_EM (+ ptGain post-EM)
  2. EM7_8v_c1b+AB+KRR (7-rd: 2.2..0.75 + A_B + KRR-EM + C_Proc + FanoQP_EM) (+ ptGain post-EM)
  3. O_sym vs O_dir across ALL 8 post-EM folds (mbr_mult = 0.65, 0.75, 0.80)
  4. Optional post-EM centered MicroGaze check on 2 representative folds (m1 s1, m2 s2)
  5. Mandatory 4-Fold EM-SwapGuard NULL on big-shift (m1 s1, m2 s2) & small-shift (m1 s4, m2 s4) folds!
Also saves zero-leakage 4-session OOF post-EM temperatures to `prod_v5/t2_v5_oof_temps.json` for prod_task2_v5.py!
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
)
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


def run_v5_em_on_fold(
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
    c_lam: float = 150.0,
    shuffle_perm: np.ndarray | None = None,
    device: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray]:
    """Run full 8-view v5 c1b Joint EM on one LOSO fold, returning (ll_em, ll_em_ptgain)."""
    st = {}
    for vn in ALL_CNN:
        v = views_state[vn]
        Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
        Y_m = Y_tr.mean(1)
        V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
        ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
        ll0_g = sum(v["sc"].score_ll(Y_tr[:, k], v["mu0"], V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
        st[vn] = {
            **v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk,
            "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(),
            "em_states": [None] * len(v["models_cpu"]),
            "ll_cur": ll0, "ll_cur_g": ll0_g, "W_u_cur": v["w0_prox"].copy(),
            "mu_al_cur": None,
        }

    sa1 = st["A1_v1pro_rc12_ansc"]
    sc_k, W_eb_k, W_inv_k = krr_ctx["sc_k"], krr_ctx["W_eb_k"], krr_ctx["W_inv_k"]
    V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
    mu_k0 = apply_eb_weights(sc_k.W, W_eb_k, [krr_ctx["pred_k0"], sa1["Y_emp_cur"]], W_inv=W_inv_k)
    ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
    ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
    mu_k_al = None

    zn_list = [z[shuffle_perm] if shuffle_perm is not None else z for z in c_ctx["zn_list"]]
    zv_list, sc_list = c_ctx["zv_list"], c_ctx["sc_list"]
    ll_c = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

    ev_raw_tg = qp_ctx["ev_raw_tg"][shuffle_perm] if shuffle_perm is not None else qp_ctx["ev_raw_tg"]
    ll_qp = compute_t2_fano_qp_ll(qp_ctx["ev_raw_tr"], ev_raw_tg, st["A2_v1pro_rc12_raw"]["w0_prox"], pred_a2_raw_z=st["A2_v1pro_rc12_raw"]["pred0"]) if w_qp > 0 else None

    def fuse_now(use_g: bool = False) -> np.ndarray:
        sc_main = 1.0 - w_qp
        if not use_g:
            lls = [st[vn]["ll_cur"] for vn in ALL_CNN] + [ll_krr, ll_c]
            ts = [st[vn]["t_opt"] for vn in ALL_CNN] + [krr_ctx["t_krr"], c_ctx["t_c"]]
        else:
            lls = [st[vn]["ll_cur_g"] for vn in ALL_CNN] + [ll_krr_g, ll_c]
            ts = [st[vn]["t_opt_g"] for vn in ALL_CNN] + [krr_ctx["t_krr_g"], c_ctx["t_c"]]
        ws = [w_base[vn] * sc_main for vn in ALL_CNN] + [w_base["KRR"] * sc_main, w_base["C"] * sc_main]
        if w_qp > 0 and ll_qp is not None:
            lls.append(ll_qp); ws.append(w_qp); ts.append(qp_ctx["t_qp"])
        return fuse_calibrated_lls(lls, ws, ts)

    ll_ens = fuse_now(use_g=False)
    for r_idx, mult in enumerate(temp_mults):
        is_last = (r_idx == len(temp_mults) - 1)
        P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)

        for vn in ALL_CNN:
            vs = st[vn]
            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
            if not vs["is_pyramid"]:
                for i, (m_cpu, cf_cpu) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                    wait_for_free_vram(1.5)
                    mg = m_cpu.to(device); cg = cf_cpu.to(device)
                    p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(
                        mg, cg, vs["Y_m"], P_ens, vs["W_full"],
                        l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                    )
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del cg
            else:
                for i, (m_cpu, hf_cpu, f16_cpu) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                    wait_for_free_vram(1.8)
                    mg = m_cpu.to(device); hfg = hf_cpu.to(device); f16g = f16_cpu.to(device)
                    p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(
                        mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"],
                        l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                    )
                    pred_rd += p_i / len(vs["models_cpu"])
                    mg.cpu(); del hfg, f16g
            torch.cuda.empty_cache()

            Y_emp_rd, W_u = _fit_per_unit_session_weights(
                vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"],
                ridge_w=500.0, prior_w=vs["w0_prox"],
            )
            vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
            mw = mu_eb.astype(np.float64) @ vs["sc"].W
            mu_cal0 = ((vs["sc"].a[None, :] + vs["sc"].b[None, :] * mw) @ vs["W_inv"]).astype(np.float32)
            mu_al = _fit_bilinear_drift_map(
                mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"],
                lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_ab,
            )
            vs["mu_al_cur"] = mu_al
            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
            if is_last:
                vs["ll_cur_g"] = score_calibrated_mu_ptgain(vs["sc"], vs["Y_tr"], mu_al, vs["V_blk"], kappa=0.30, gain_sigma=0.20)

        if update_krr:
            # Fast shift-aligned KRR-EM using updated W_u_cur from A1!
            pred_k = predict_shift_aligned_krr_loo(
                krr_ctx["raw_1ch"], sa1["Y_emp_sessions"], krr_ctx["tr_shifts"], krr_ctx["val_shift"],
                sa1["W_u_cur"], sa1["U"], sa1["B"], krr_ctx["ref_stats"], lam=0.35, device=device,
            )
            mu_k = apply_eb_weights(sc_k.W, W_eb_k, [pred_k, sa1["Y_emp_cur"]], W_inv=W_inv_k)
            mw_k = mu_k.astype(np.float64) @ sc_k.W
            mu_kc = ((sc_k.a[None, :] + sc_k.b[None, :] * mw_k) @ W_inv_k).astype(np.float32)
            mu_k_al = _fit_bilinear_drift_map(
                mu_kc, sa1["Y_m"], P_ens, sa1["U"], sa1["B"],
                lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_ab,
            )
            ll_krr = _score_calibrated_mu_direct(sc_k, sa1["Y_m"], mu_k_al, V_blk_k, n_trials=4.0, kappa=0.30)
            if is_last:
                ll_krr_g = score_calibrated_mu_ptgain(sc_k, sa1["Y_tr"], mu_k_al, V_blk_k, kappa=0.30, gain_sigma=0.20)

        ll_c = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, P_ens, mode="procrustes", lam=c_lam)
        if w_qp > 0:
            sa2 = st["A2_v1pro_rc12_raw"]
            ll_qp = compute_t2_fano_qp_ll(qp_ctx["ev_raw_tr"], ev_raw_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
        ll_ens = fuse_now(use_g=False)

    ll_ens_g = fuse_now(use_g=True)
    return ll_ens, ll_ens_g


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy")
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    w_qp = 0.08
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)
    m7 = (2.2, 1.7, 1.35, 1.10, 0.90, 0.80, 0.75)

    print("=" * 112)
    print("FULL ALL-8 LOSO VERIFICATION: PRODUCTION v5 8-VIEW SessionSTN_v2 + c1b JOINT EM + ptGain + O_dir + EM-SG")
    print("=" * 112, flush=True)

    fold_lls = {k: [] for k in ("R0", "R0_g", "EM5", "EM5_g", "EM7", "EM7_g")}
    fold_tposts = []
    em_sg_nulls = []
    oof_temps_out = {}
    cache_dir = PROD_V5_DIR / "t2_em_cv_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {v["name"]: load_mouse_train_tensors(mouse, rep_name=v["rep"], transform=v["tf"]) for v in V5_CNN_VIEWS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors["A2_v1pro_rc12_raw"][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"

        # Precompute aligned FanoQP OOFs across all 4 folds
        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        mouse_em5_ts, mouse_em5g_ts, mouse_em7_ts, mouse_em7g_ts = [], [], [], []
        for val_s in range(4):
            fold_cache_p = cache_dir / f"{mouse}_s{val_s+1}.npz"
            if fold_cache_p.exists():
                with np.load(fold_cache_p, allow_pickle=False) as zc:
                    ll_r0, ll_r0g = zc["R0"], zc["R0_g"]
                    ll_e5, ll_e5g = zc["EM5"], zc["EM5_g"]
                    ll_e7, ll_e7g = zc["EM7"], zc["EM7_g"]
                    t_post_oof = float(zc["t_post_oof"])
                    if "sg_vals" in zc:
                        sv = zc["sg_vals"]
                        em_sg_nulls.append((f"{mouse}_s{val_s+1}", float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3])))
                fold_tposts.append((mouse, val_s, t_post_oof))
                fold_lls["R0"].append(ll_r0); fold_lls["R0_g"].append(ll_r0g)
                fold_lls["EM5"].append(ll_e5); fold_lls["EM5_g"].append(ll_e5g)
                fold_lls["EM7"].append(ll_e7); fold_lls["EM7_g"].append(ll_e7g)
                mouse_em5_ts.append(fit_global_temp_nll(ll_e5, all_chars, device=device))
                mouse_em5g_ts.append(fit_global_temp_nll(ll_e5g, all_chars, device=device))
                mouse_em7_ts.append(fit_global_temp_nll(ll_e7, all_chars, device=device))
                mouse_em7g_ts.append(fit_global_temp_nll(ll_e7g, all_chars, device=device))
                print(f"  [CACHE HIT {mouse} s{val_s+1}] Loaded from {fold_cache_p.name}", flush=True)
                continue
            t_f = time.time()
            cal_ss = [s for s in range(4) if s != val_s]
            tr_ss = cal_ss
            views_state = {}
            for vcfg in V5_CNN_VIEWS:
                vn = vcfg["name"]
                vd = PROD_V5_DIR / mouse / vn
                sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                    val_sh = tuple(float(x) for x in z["val_shift"])
                    w0_prox = z["w0_prox"].astype(np.float32)
                    pred0 = z["pred_al"].astype(np.float32)
                ev_r, pre_r, U = raw_tensors[vn]
                B = ev_r.shape[-1]; D = U * B
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                gmod = g_map[vcfg["gabor_scales"]]

                if not vcfg["is_pyramid"]:
                    ms = [load_v5_v1_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]
                    views_state[vn] = {
                        "is_pyramid": False, "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"],
                        "W_full": ex_f["W_full_fold"], "t_opt": float(ex_f["T_opt_cal"]), "t_opt_g": float(ex_f["T_opt_ptgain_cal"]),
                        "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_emp_sessions": Y_emp_s,
                        "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0, "models_cpu": [m.cpu() for m in ms], "core_list_cpu": core_cpu,
                    }
                else:
                    ms = [load_v5_pyramid_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    hf_cpu, f16_cpu = [], []
                    for m in ms:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                    views_state[vn] = {
                        "is_pyramid": True, "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"],
                        "W_full": ex_f["W_full_fold"], "t_opt": float(ex_f["T_opt_cal"]), "t_opt_g": float(ex_f["T_opt_ptgain_cal"]),
                        "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_emp_sessions": Y_emp_s,
                        "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0, "models_cpu": [m.cpu() for m in ms],
                        "hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu,
                    }
                torch.cuda.empty_cache()

            # KRR_v5 context
            sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
            with np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z1:
                a1_tr_sh = z1["tr_shifts"].astype(np.float32); a1_val_sh = tuple(float(x) for x in z1["val_shift"])
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
            t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))
            krr_ctx = {
                "sc_k": sc_k, "W_eb_k": ex_k["W_eb"], "W_inv_k": np.linalg.inv(sc_k.W), "pred_k0": pred_k0,
                "t_krr": t_krr, "t_krr_g": t_krr_g, "raw_1ch": raw_1ch, "tr_shifts": a1_tr_sh, "val_shift": a1_val_sh, "ref_stats": ref_stats,
            }

            # C_v5 context
            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_l, zn_l, sc_l = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            c_ctx = {"zv_list": zv_l, "zn_list": zn_l, "sc_list": sc_l, "t_c": t_c}

            # FanoQP_v5 context
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))
            qp_ctx = {"ev_raw_tr": [ev_raw_a2[os] for os in tr_ss], "ev_raw_tg": ev_raw_a2[val_s], "t_qp": t_qp}

            # Strict cal_ss T_post_oof
            t_posts = []
            for cs in cal_ss:
                lls_c = [np.load(PROD_V5_DIR / mouse / vn / f"oof_T2_s{cs+1}.npy") for vn in ALL_CNN]
                lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                ws_c = [w_base[vn] * (1.0 - w_qp) for vn in ALL_CNN] + [w_base["KRR"] * (1.0 - w_qp), w_base["C"] * (1.0 - w_qp), w_qp]
                ts_c = [views_state[vn]["t_opt"] for vn in ALL_CNN] + [t_krr, t_c, t_qp]
                t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
            t_post_oof = float(np.mean(t_posts))
            fold_tposts.append((mouse, val_s, t_post_oof))

            # Run R0, EM5, EM7
            ll_r0, ll_r0g = run_v5_em_on_fold(views_state, krr_ctx, c_ctx, qp_ctx, w_base, w_qp, t_post_oof, (), lam_u, False, False, device=device)
            ll_e5, ll_e5g = run_v5_em_on_fold(views_state, krr_ctx, c_ctx, qp_ctx, w_base, w_qp, t_post_oof, m5, lam_u, False, False, device=device)
            ll_e7, ll_e7g = run_v5_em_on_fold(views_state, krr_ctx, c_ctx, qp_ctx, w_base, w_qp, t_post_oof, m7, lam_u, True, True, device=device)

            fold_lls["R0"].append(ll_r0); fold_lls["R0_g"].append(ll_r0g)
            fold_lls["EM5"].append(ll_e5); fold_lls["EM5_g"].append(ll_e5g)
            fold_lls["EM7"].append(ll_e7); fold_lls["EM7_g"].append(ll_e7g)
            mouse_em5_ts.append(fit_global_temp_nll(ll_e5, all_chars, device=device))
            mouse_em5g_ts.append(fit_global_temp_nll(ll_e5g, all_chars, device=device))
            mouse_em7_ts.append(fit_global_temp_nll(ll_e7, all_chars, device=device))
            mouse_em7g_ts.append(fit_global_temp_nll(ll_e7g, all_chars, device=device))

            r0 = eval_ll_with_swapguard(ll_r0, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
            re5 = eval_ll_with_swapguard(ll_e5, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
            re5g = eval_ll_with_swapguard(ll_e5g, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
            re7 = eval_ll_with_swapguard(ll_e7, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
            re7g = eval_ll_with_swapguard(ll_e7g, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
            print(
                f"  [{mouse} s{val_s+1} sh={a1_val_sh}] ({time.time()-t_f:.0f}s) "
                f"R0={r0['OCF_mbr']:5.2f} | EM5={re5['OCF_mbr']:5.2f} (+G={re5g['OCF_mbr']:5.2f}) "
                f"| EM7={re7['OCF_mbr']:5.2f} (+G={re7g['OCF_mbr']:5.2f}, Top1={re7g['Top1_sink']:.1f}%, MI={re7g['MI_bits']:.3f}b)",
                flush=True,
            )

            # Mandatory 4-Fold EM-SwapGuard NULL on BOTH big-shift (m1 s1, m2 s2) AND small-shift (m1 s4, m2 s4)!
            save_kw = dict(R0=ll_r0, R0_g=ll_r0g, EM5=ll_e5, EM5_g=ll_e5g, EM7=ll_e7, EM7_g=ll_e7g, t_post_oof=np.array(t_post_oof, dtype=np.float64))
            if (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3)):
                perm_sg = np.random.default_rng(9500 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                use_m = m7 if mouse == "mice1" else m5
                ll_n, ll_ng = run_v5_em_on_fold(
                    views_state, krr_ctx, c_ctx, qp_ctx, w_base, w_qp, t_post_oof, use_m, lam_u,
                    fit_temp_ab=(mouse == "mice1"), update_krr=(mouse == "mice1"), shuffle_perm=perm_sg, device=device,
                )
                rn = eval_ll_with_swapguard(ll_n, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
                rng_ = eval_ll_with_swapguard(ll_ng, all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.75, device=device)
                em_sg_nulls.append((f"{mouse}_s{val_s+1}", round(rn["OCF_mbr"], 2), round(rn["Top1_sink"], 2), round(rng_["OCF_mbr"], 2), round(rng_["Top1_sink"], 2)))
                save_kw["sg_vals"] = np.array([round(rn["OCF_mbr"], 2), round(rn["Top1_sink"], 2), round(rng_["OCF_mbr"], 2), round(rng_["Top1_sink"], 2)], dtype=np.float32)
                print(f"    [EM-SwapGuard NULL {mouse} s{val_s+1}] EM={rn['OCF_mbr']:.2f} (Top1={rn['Top1_sink']:.2f}%) | EM+ptG={rng_['OCF_mbr']:.2f} (Top1={rng_['Top1_sink']:.2f}%)", flush=True)
            np.savez(fold_cache_p, **save_kw)

            del views_state
            torch.cuda.empty_cache()

        oof_temps_out[mouse] = {
            "T_em5_oof": float(np.mean(mouse_em5_ts)),
            "T_em5_ptgain_oof": float(np.mean(mouse_em5g_ts)),
            "T_em7_oof": float(np.mean(mouse_em7_ts)),
            "T_em7_ptgain_oof": float(np.mean(mouse_em7g_ts)),
        }

    # Strict cross-fold post-EM evaluation comparing O_sym vs O_dir & mbr_mult!
    print("\n" + "=" * 112)
    print("ALL-8 POST-EM SUMMARY (v5 8-VIEW SessionSTN_v2 + c1b EM vs v4 ALL-8 = 40.571 OCF)")
    print("=" * 112, flush=True)
    for k in ("R0", "R0_g", "EM5", "EM5_g", "EM7", "EM7_g"):
        # Compute strictly leave-one-fold-out post-EM temp per mouse!
        t_list = [fit_global_temp_nll(ll, all_chars, device=device) for ll in fold_lls[k]]
        mults_eval = (0.75,) if k in ("R0", "R0_g") else (0.65, 0.75, 0.80)
        for mult in mults_eval:
            for oname, Om in [("O_sym", O_sym), ("O_dir", O_dir)]:
                ocfs, dsgs, mis, t1s = [], [], [], []
                for idx_f in range(8):
                    base_m = 0 if idx_f < 4 else 4
                    cal_ix = [j for j in range(base_m, base_m + 4) if j != idx_f]
                    t_cal = float(np.mean([t_list[j] for j in cal_ix]))
                    r = eval_ll_with_swapguard(fold_lls[k][idx_f], all_chars, bin_pics, Om, sink_temp=t_cal * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"]); t1s.append(r["Top1_sink"])
                print(
                    f"  [{k:5s} m={mult:.2f} {oname}] ALL-8={np.mean(ocfs):6.3f} (vs v4 {np.mean(ocfs)-40.571:+6.3f}) "
                    f"| dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | Top1={np.mean(t1s):5.2f}% "
                    f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
                    flush=True,
                )

    print(f"\n  EM-SwapGuard NULL (4 folds): {em_sg_nulls}", flush=True)
    (PROD_V5_DIR / "t2_v5_oof_temps.json").write_text(json.dumps(oof_temps_out, indent=2), encoding="utf-8")
    print(f"Saved OOF post-EM temps -> {PROD_V5_DIR / 't2_v5_oof_temps.json'}: {oof_temps_out}", flush=True)
    print(f"DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
