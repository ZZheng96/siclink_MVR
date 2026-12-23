"""GPU-Accelerated Step 2 Break-It Audit Part 2 (~6–8 min TOTAL for ALL 8 Folds + Task 1!):
  1. Task 2 ALL-8 LOSO Deep EM Audit:
     - Instrument EVERY EM round (R0, EM1, EM2, EM3, EM4, EM5) across ALL 8 LOSO folds:
       * Disentangle `ptGain` (gain_sigma=0.20) vs the accidental `kappa/4 = 0.075` confound!
       * Track `W_u` drift from `w0_prox` across rounds!
       * Test `ridge_w=500` (v5) vs `ridge_w=3000` vs `fixed w0_prox`!
       * Test `l2_pull=5` (v5) vs `l2_pull=10`!
       * Test `ptGain` (k=0.30, gs=0.20) INSIDE EM rounds vs post-EM only!
       * Test Post-EM Centered 9-shift MicroGaze (requested in original_task, skipped by prior attempt!)
       * Test upgraded ensemble weights (dropping raw-count A2 / lifting C_v5 & A5!) INSIDE EM!
  2. Task 1 v5 Zero-Leakage Synthetic-Drift + 1,700-Pool Discovery & Decoding + SwapGuard
     on ACTUAL saved `prod_v5` T1 checkpoints (all 7 views)!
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
    get_unseen_340_split,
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
from gabor_krr import build_mixed_kernel, fit_predict_krr
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task1 import run_subset_prior_em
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
    predict_stn_tta,
    score_contrastive_block_warped,
    wait_for_free_vram,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


@torch.inference_mode()
def score_direct_gpu(sc: CalibratedWhitenedScorer, Y_q: np.ndarray, mu_al: np.ndarray, V_blk: np.ndarray, n_trials: float, kappa: float, gain_sigma: float = 0.0, device: str = "cuda:0") -> np.ndarray:
    """Exact GPU replica of _score_calibrated_mu_direct / score_calibrated_mu_ptgain (500x faster!)."""
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    var = np.maximum(V_blk / float(n_trials) + float(kappa) * sc.H, 1e-5)
    isd = torch.as_tensor(1.0 / np.sqrt(var), dtype=torch.float32, device=device)
    Pw = (torch.as_tensor(mu_al, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    p_norm2 = Pw.square().sum(dim=1)[None, :]  # (1, M)

    def one(Y_arr):
        Yw = (torch.as_tensor(Y_arr, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        y_norm2 = Yw.square().sum(dim=1)[:, None]
        yp = Yw @ Pw.T
        d2 = (y_norm2 + p_norm2 - 2.0 * yp).clamp_min(0.0)
        if gain_sigma > 0.0:
            sg2 = float(gain_sigma) ** 2
            proj = yp - p_norm2
            denom = 1.0 + sg2 * p_norm2
            d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
            return -0.5 * (d2_m + torch.log(denom))
        return -0.5 * d2

    if Y_q.ndim == 3:
        # Per-trial sum over K trials (Y_q: N, K, D)
        acc = torch.zeros((Y_q.shape[0], mu_al.shape[0]), dtype=torch.float32, device=device)
        for k in range(Y_q.shape[1]):
            acc += one(Y_q[:, k])
        return acc.cpu().numpy()
    return one(Y_q).cpu().numpy()


def eval_all8_lofo(lls_8: list[np.ndarray], all_chars, bin_pics, O_mat, mult: float = 0.65, device: str = "cuda:0"):
    t_list = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_8]
    ocfs, dsgs, mis, t1s = [], [], [], []
    for idx_f in range(8):
        bm = 0 if idx_f < 4 else 4
        t_cal = float(np.mean([t_list[j] for j in range(bm, bm + 4) if j != idx_f]))
        r = eval_ll_with_swapguard(lls_8[idx_f], all_chars, bin_pics, O_mat, sink_temp=t_cal * mult, device=device)
        ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"]); t1s.append(r["Top1_sink"])
    return float(np.mean(ocfs)), float(np.mean(dsgs)), float(np.mean(mis)), float(np.mean(t1s)), ocfs


def part2a_t2_em_deep_audit(raw_1ch: np.ndarray, bin_pics: np.ndarray, O_sym: np.ndarray, device: str):
    print("=" * 112)
    print("PART 2A: GPU-FAST TASK 2 ALL-8 LOSO DEEP EM AUDIT (EM1..5, KAPPA/4 CONFOUND, RIDGE_W, L2_PULL, WEIGHTS, MICROGAZE)")
    print("=" * 112, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    cache_dir = PROD_V5_DIR / "t2_em_cv_cache"
    p2_cache_dir = PROD_V5_DIR / "audit_p2_cache"
    p2_cache_dir.mkdir(parents=True, exist_ok=True)

    w_v5 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    w_clean = {
        "A1_v1pro_rc12_ansc": 0.20, "A2_v1pro_rc12_raw": 0.00,
        "A3_v1pro_rc12ns_ansc": 0.14, "A4_v1pro_bin5_ansc": 0.10,
        A5_NAME: 0.28, "KRR": 0.06, "C": 0.22,
    }
    w_qp = 0.08
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    buckets = {
        k: [] for k in (
            "rd1_d", "rd2_d", "rd3_d", "rd4_d", "rd5_d",
            "rd1_g", "rd2_g", "rd3_g", "rd5_k0075_g00", "rd5_k030_g20", "rd5_k120_g20", "rd5_k000_g20",
            "rd5_gaze_g00", "rd5_gaze_g20",
            "fixW_rd5_g20", "ridge3k_rd5_g20", "l2pull10_rd5_g20", "inEM_ptG_rd5_g20", "cleanW_rd5_g20", "cleanW_fixW_inEM",
        )
    }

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

        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        for val_s in range(4):
            p2_f = p2_cache_dir / f"{mouse}_s{val_s+1}.npz"
            if p2_f.exists():
                with np.load(p2_f, allow_pickle=False) as zp:
                    for k in buckets:
                        buckets[k].append(zp[k])
                print(f"  [CACHE HIT {mouse} s{val_s+1}] Loaded {p2_f.name}", flush=True)
                continue
            t_f = time.time()
            cal_ss = [s for s in range(4) if s != val_s]
            tr_ss = cal_ss
            views_state = {}
            for vcfg in V5_CNN_VIEWS:
                vn = vcfg["name"]; vd = PROD_V5_DIR / mouse / vn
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
                wait_for_free_vram(1.8)
                if not vcfg["is_pyramid"]:
                    ms = [load_v5_v1_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]
                    extra_f = {"core_list_cpu": core_cpu}
                else:
                    ms = [load_v5_pyramid_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    hf_cpu, f16_cpu = [], []
                    for m in ms:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}
                views_state[vn] = {
                    "is_pyramid": vcfg["is_pyramid"], "gabor_scales": vcfg["gabor_scales"], "val_sh": val_sh,
                    "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                    "t_opt": float(ex_f["T_opt_cal"]), "t_opt_g": float(ex_f["T_opt_ptgain_cal"]),
                    "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_emp_sessions": Y_emp_s,
                    "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0, "models_cpu": [m.cpu() for m in ms], **extra_f,
                }
                torch.cuda.empty_cache()

            sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
            with np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z1:
                a1_val_sh = tuple(float(x) for x in z1["val_shift"])
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
            t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_l, zn_l, sc_l = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))
            t_post_oof = float(np.load(cache_dir / f"{mouse}_s{val_s+1}.npz", allow_pickle=False)["t_post_oof"])

            sa1_0 = views_state["A1_v1pro_rc12_ansc"]
            V_blk_k = sc_k.estimate_trial_var_from_block(sa1_0["Y_val_trials"])
            mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1_0["Y_emp0"]], W_inv=np.linalg.inv(sc_k.W))
            ll_krr_0 = sc_k.score_ll(sa1_0["Y_val_trials"].mean(1), mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
            ll_krr_g0 = sum(sc_k.score_ll(sa1_0["Y_val_trials"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
            ll_krr_k0075 = sc_k.score_ll(sa1_0["Y_val_trials"].mean(1), mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.075, use_calibration=True)
            ll_krr_k120g = sum(sc_k.score_ll(sa1_0["Y_val_trials"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=1.20, gain_sigma=0.20) for k in range(4))
            ll_krr_k000g = sum(sc_k.score_ll(sa1_0["Y_val_trials"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.00, gain_sigma=0.20) for k in range(4))
            ll_c_0 = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l, sc_l, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]
            ev_tg_a2 = ev_raw_a2[val_s]

            def run_cfg(w_dict: dict = w_v5, ridge_w: float = 500.0, fix_w: bool = False, l2_pull: float = 5.0, ptg_in_em: bool = False, log_all_rds: bool = False):
                sc_m = 1.0 - w_qp
                active_cnns = [vn for vn in ALL_CNN if w_dict[vn] > 0 or vn == "A2_v1pro_rc12_raw"]
                st = {}
                for vn in ALL_CNN:
                    v = views_state[vn]
                    Y_tr = v["Y_val_trials"]; Y_m = Y_tr.mean(1)
                    V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                    ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    ll0_g = sum(v["sc"].score_ll(Y_tr[:, k], v["mu0"], V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                    st[vn] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None]*len(v["models_cpu"]), "ll_cur": ll0, "ll_cur_g": ll0_g, "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None}
                ll_c = ll_c_0
                ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg_a2, st["A2_v1pro_rc12_raw"]["w0_prox"], pred_a2_raw_z=st["A2_v1pro_rc12_raw"]["pred0"])

                def fuse_d(key="ll_cur", k_ll=ll_krr_0, use_tg=False):
                    lls = [st[vn][key] for vn in ALL_CNN] + [k_ll, ll_c, ll_qp]
                    ts = [st[vn]["t_opt_g" if use_tg else "t_opt"] for vn in ALL_CNN] + [t_krr_g if use_tg else t_krr, t_c, t_qp]
                    ws = [w_dict[vn] * sc_m for vn in ALL_CNN] + [w_dict["KRR"] * sc_m, w_dict["C"] * sc_m, w_qp]
                    return fuse_calibrated_lls(lls, ws, ts)

                ll_ens = fuse_d("ll_cur_g" if ptg_in_em else "ll_cur", ll_krr_g0 if ptg_in_em else ll_krr_0, use_tg=ptg_in_em)
                rd_out = {}
                for r_idx, mult in enumerate(m5, start=1):
                    P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)
                    for vn in active_cnns:
                        vs = st[vn]
                        pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                        if not vs["is_pyramid"]:
                            for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                                wait_for_free_vram(1.5)
                                mg = m_c.to(device); cg = cf_c.to(device)
                                p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=l2_pull, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del cg
                        else:
                            for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                wait_for_free_vram(1.6)
                                mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=l2_pull, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del hfg, f16g
                        torch.cuda.empty_cache()

                        if fix_w:
                            Y_emp_rd, W_u = vs["Y_emp0"], vs["w0_prox"]
                        else:
                            Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=ridge_w, prior_w=vs["w0_prox"])
                        vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                        mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                        mw = mu_eb.astype(np.float64) @ vs["sc"].W
                        mu_cal0 = ((vs["sc"].a[None, :] + vs["sc"].b[None, :] * mw) @ vs["W_inv"]).astype(np.float32)
                        mu_al = _fit_bilinear_drift_map(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)
                        vs["mu_al_cur"] = mu_al
                        vs["ll_cur"] = score_direct_gpu(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30, gain_sigma=0.0, device=device)
                        if ptg_in_em or r_idx == 5 or (log_all_rds and r_idx in (1, 2, 3)):
                            vs["ll_cur_g"] = score_direct_gpu(vs["sc"], vs["Y_tr"], mu_al, vs["V_blk"], n_trials=1.0, kappa=0.30, gain_sigma=0.20, device=device)
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l, sc_l, P_ens, mode="procrustes", lam=150.0)
                    sa2 = st["A2_v1pro_rc12_raw"]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg_a2, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                    ll_ens_d = fuse_d("ll_cur", ll_krr_0, use_tg=False)
                    ll_ens_g = fuse_d("ll_cur_g", ll_krr_g0, use_tg=True) if (ptg_in_em or r_idx == 5 or (log_all_rds and r_idx in (1, 2, 3))) else None
                    ll_ens = ll_ens_g if ptg_in_em else ll_ens_d
                    if log_all_rds:
                        rd_out[f"rd{r_idx}_d"] = ll_ens_d
                        if r_idx in (1, 2, 3):
                            rd_out[f"rd{r_idx}_g"] = ll_ens_g

                rd_out["rd5_g"] = ll_ens_g
                if log_all_rds:
                    for vn in ALL_CNN:
                        vs = st[vn]
                        vs["ll_k0075"] = score_direct_gpu(vs["sc"], vs["Y_m"], vs["mu_al_cur"], vs["V_blk"], n_trials=4.0, kappa=0.075, gain_sigma=0.0, device=device)
                        vs["ll_k120g"] = score_direct_gpu(vs["sc"], vs["Y_tr"], vs["mu_al_cur"], vs["V_blk"], n_trials=1.0, kappa=1.20, gain_sigma=0.20, device=device)
                        vs["ll_k000g"] = score_direct_gpu(vs["sc"], vs["Y_tr"], vs["mu_al_cur"], vs["V_blk"], n_trials=1.0, kappa=0.00, gain_sigma=0.20, device=device)
                    rd_out["rd5_k0075_g00"] = fuse_d("ll_k0075", ll_krr_k0075, use_tg=False)
                    rd_out["rd5_k120_g20"] = fuse_d("ll_k120g", ll_krr_k120g, use_tg=True)
                    rd_out["rd5_k000_g20"] = fuse_d("ll_k000g", ll_krr_k000g, use_tg=True)

                    # GPU-FAST Post-EM Centered 9-shift MicroGaze across ALL 5 CNN views!
                    shifts9 = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]
                    lp9_t = torch.tensor([-0.25 * (oy * oy + ox * ox) for oy, ox in shifts9], dtype=torch.float32, device=device)[:, None, None]
                    for vn in ALL_CNN:
                        vs = st[vn]
                        gmod = g_map[vs["gabor_scales"]]
                        vy, vx = vs["val_sh"]
                        p9_list = []
                        for oy, ox in shifts9:
                            p_sh = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                            for i, m_c in enumerate(vs["models_cpu"]):
                                wait_for_free_vram(1.6)
                                mg = m_c.to(device)
                                es = vs["em_states"][i]
                                g1 = torch.linspace(-1.0, 1.0, 16, device=device)
                                gy_, gx_ = torch.meshgrid(g1, g1, indexing="ij")
                                base_g = torch.stack([gx_, gy_], dim=-1)[None].expand(vs["U"], 16, 16, 2)
                                sp0 = mg.spatial.detach()
                                sh_rf = 0.25 * torch.tanh(es["rf_xy"].to(device))
                                sp_em = torch.nn.functional.grid_sample(sp0.view(vs["U"], 1, 16, 16), base_g + sh_rf[:, None, None, :], mode="bilinear", padding_mode="zeros", align_corners=True).view(vs["U"], 256) + es["d_sp"].to(device)
                                fw_em = mg.feat_w.detach() + es["d_fw"].to(device)
                                T0 = (mg.temp_basis[None] + mg.temp_delta).detach() if getattr(mg, "temp_delta", None) is not None else mg.temp_basis[None].expand(vs["U"], mg.temp_rank, vs["B"]).detach()
                                T_em = T0 + es["d_T"].to(device)
                                gn_em = es["gain"].to(device); bs_em = es["bias"].to(device); b0 = mg.shared_bias.detach()
                                if not vs["is_pyramid"]:
                                    cf_sh = extract_stn_core_features_tta(mg, raw_1ch, gmod, vy + oy, vx + ox, tta=False, device=device)
                                    with torch.inference_mode():
                                        h = torch.einsum("ncp,up->nuc", cf_sh, sp_em)
                                        z = torch.einsum("nuc,ucr->nur", h, fw_em)
                                        y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                                        p_sh += (y * gn_em[None] + bs_em[None]).reshape(N_CHARS_TRAIN, vs["D"]).cpu().numpy() / len(vs["models_cpu"])
                                    del cf_sh
                                else:
                                    fnw_em = mg.fine_w.detach() + es["d_fnw"].to(device)
                                    hf_sh, f16_sh = extract_stn_pyramid_features_tta(mg, raw_1ch, gmod, vy + oy, vx + ox, tta=False, device=device)
                                    with torch.inference_mode():
                                        hc = torch.einsum("ncp,up->nuc", f16_sh, sp_em)
                                        z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf_sh, fnw_em)
                                        y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                                        p_sh += (y * gn_em[None] + bs_em[None]).reshape(N_CHARS_TRAIN, vs["D"]).cpu().numpy() / len(vs["models_cpu"])
                                    del hf_sh, f16_sh
                                mg.cpu()
                            mu_eb_s = apply_eb_weights(vs["sc"].W, vs["W_eb"], [p_sh, vs["Y_emp_cur"]], W_inv=vs["W_inv"])
                            mw_s = mu_eb_s.astype(np.float64) @ vs["sc"].W
                            mu_c_s = ((vs["sc"].a[None] + vs["sc"].b[None] * mw_s) @ vs["W_inv"]).astype(np.float32)
                            p9_list.append(mu_c_s)
                        mu_c_0 = p9_list[4]
                        mu9_al = [vs["mu_al_cur"] + (m_s - mu_c_0) for m_s in p9_list]

                        # Vectorized GPU scoring for ALL 9 shifts x 4 trials in <0.1s!
                        W_t = torch.as_tensor(vs["sc"].W, dtype=torch.float32, device=device)
                        var_1 = np.maximum(vs["V_blk"] + 0.30 * vs["sc"].H, 1e-5)
                        isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
                        with torch.inference_mode():
                            P9_w = [(torch.as_tensor(m_a, dtype=torch.float32, device=device) @ W_t) * isd_1[None, :] for m_a in mu9_al]
                            p9_n2 = [pw.square().sum(dim=1)[None, :] for pw in P9_w]
                            ll_gz0 = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                            ll_gz2 = torch.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=torch.float32, device=device)
                            sg2 = 0.20 ** 2
                            for k in range(4):
                                Yw = (torch.as_tensor(vs["Y_tr"][:, k], dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
                                yn2 = Yw.square().sum(dim=1)[:, None]
                                s0_l, s2_l = [], []
                                for si in range(9):
                                    yp = Yw @ P9_w[si].T
                                    pn2 = p9_n2[si]
                                    d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
                                    s0_l.append(-0.5 * d2)
                                    proj = yp - pn2
                                    denom = 1.0 + sg2 * pn2
                                    d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
                                    s2_l.append(-0.5 * (d2_m + torch.log(denom)))
                                ll_gz0 += torch.logsumexp(torch.stack(s0_l, dim=0) / 1.5 + lp9_t, dim=0) * 1.5
                                ll_gz2 += torch.logsumexp(torch.stack(s2_l, dim=0) / 1.5 + lp9_t, dim=0) * 1.5
                            vs["ll_gz0"] = ll_gz0.cpu().numpy()
                            vs["ll_gz2"] = ll_gz2.cpu().numpy()
                            del P9_w, p9_n2, ll_gz0, ll_gz2
                        torch.cuda.empty_cache()
                    rd_out["rd5_gaze_g00"] = fuse_d("ll_gz0", ll_krr_k0075, use_tg=True)
                    rd_out["rd5_gaze_g20"] = fuse_d("ll_gz2", ll_krr_g0, use_tg=True)
                return rd_out

            fold_save = {}
            o_base = run_cfg(w_dict=w_v5, ridge_w=500.0, fix_w=False, l2_pull=5.0, ptg_in_em=False, log_all_rds=True)
            for k in ("rd1_d", "rd2_d", "rd3_d", "rd4_d", "rd5_d", "rd1_g", "rd2_g", "rd3_g", "rd5_k0075_g00", "rd5_k120_g20", "rd5_k000_g20", "rd5_gaze_g00", "rd5_gaze_g20"):
                buckets[k].append(o_base[k]); fold_save[k] = o_base[k]
            buckets["rd5_k030_g20"].append(o_base["rd5_g"]); fold_save["rd5_k030_g20"] = o_base["rd5_g"]

            for bk, kw in [
                ("fixW_rd5_g20", dict(w_dict=w_v5, fix_w=True, l2_pull=5.0, ptg_in_em=False)),
                ("ridge3k_rd5_g20", dict(w_dict=w_v5, ridge_w=3000.0, fix_w=False, l2_pull=5.0, ptg_in_em=False)),
                ("l2pull10_rd5_g20", dict(w_dict=w_v5, ridge_w=500.0, fix_w=False, l2_pull=10.0, ptg_in_em=False)),
                ("inEM_ptG_rd5_g20", dict(w_dict=w_v5, ridge_w=500.0, fix_w=False, l2_pull=5.0, ptg_in_em=True)),
                ("cleanW_rd5_g20", dict(w_dict=w_clean, ridge_w=500.0, fix_w=False, l2_pull=5.0, ptg_in_em=False)),
                ("cleanW_fixW_inEM", dict(w_dict=w_clean, fix_w=True, l2_pull=5.0, ptg_in_em=True)),
            ]:
                val_ll = run_cfg(**kw)["rd5_g"]
                buckets[bk].append(val_ll); fold_save[bk] = val_ll

            np.savez(p2_f, **fold_save)
            # Quick per-fold summary at t_post_oof * 0.70 so we see progress live!
            q_scores = {
                q: eval_ll_with_swapguard(fold_save[q], all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.70, device=device)["OCF_mbr"]
                for q in ("rd1_g", "rd3_g", "rd5_k030_g20", "rd5_k0075_g00", "rd5_k120_g20", "rd5_gaze_g20", "fixW_rd5_g20", "inEM_ptG_rd5_g20", "cleanW_rd5_g20", "cleanW_fixW_inEM")
            }
            print(
                f"  [Done {mouse} s{val_s+1} in {time.time()-t_f:.0f}s] "
                + " | ".join(f"{k}={v:.2f}" for k, v in q_scores.items()),
                flush=True,
            )
            del views_state; torch.cuda.empty_cache()

    print("\n" + "=" * 112)
    print("ALL-8 LOSO DEEP EM DIAGNOSTIC TABLE (m=0.65, O_sym; v5 EM5_g baseline = 47.338)")
    print("=" * 112, flush=True)
    for k, lls8 in buckets.items():
        ocf, dsg, mi, t1, cells = eval_all8_lofo(lls8, all_chars, bin_pics, O_sym, mult=0.65, device=device)
        print(
            f"  [{k:18s}] ALL-8={ocf:6.3f} (vs v5 {ocf-47.338:+6.3f}) | dSG={dsg:+6.3f} | MI={mi:.3f}b | Top1={t1:5.2f}% "
            f"| m1={np.mean(cells[:4]):5.2f} m2={np.mean(cells[4:]):5.2f}",
            flush=True,
        )


def part2b_t1_synthetic_drift_audit(raw_1ch: np.ndarray, bin_pics: np.ndarray, O_dir: np.ndarray, device: str):
    print("\n" + "=" * 112)
    print("PART 2B: TASK 1 v5 7-VIEW ZERO-LEAKAGE SYNTHETIC-DRIFT + 1,700-POOL DISCOVERY + SWAPGUARD")
    print("=" * 112, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_idx))
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    bin_un = bin_pics[unseen_idx]
    rng_pool = np.random.default_rng(101)
    distractors = np.sort(rng_pool.choice(seen_idx, size=1360, replace=False))
    disc_idx = np.concatenate([unseen_idx[:300], unseen_idx[300:], distractors])
    true_ex = set(range(300, 340))
    raw_disc = raw_1ch[disc_idx]

    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    w_v5 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24_v5": 0.12,
    }
    w_clean = {
        "A1_v1pro_rc12_ansc": 0.20, "A2_v1pro_rc12_raw": 0.00,
        "A3_v1pro_rc12ns_ansc": 0.14, "A4_v1pro_bin5_ansc": 0.10,
        A5_NAME: 0.28, "KRR": 0.06, "C_contrastive_fine24_v5": 0.22,
    }

    for mouse in ("mice1", "mice2"):
        rng_d = np.random.default_rng(2026 if mouse == "mice1" else 2027)
        s_lls_disc = {s: {} for s in range(4)}
        s_ts = {}
        ev_a1, pre_a1, U_a1 = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D_a1 = U_a1 * ev_a1.shape[-1]
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        t1_sh_a1 = np.load(a1_dir / "t1_shifts.npy")
        g_u_s = [np.exp(rng_d.normal(0.0, 0.12, size=(1, 1, U_a1, 1))).astype(np.float32) for _ in range(4)]
        b_u_s = [rng_d.normal(0.03, 0.04, size=(1, 1, U_a1, 1)).astype(np.float32) for _ in range(4)]

        a1_tr_seen, a1_te_un = [], []
        for vcfg in V5_CNN_VIEWS:
            vn = vcfg["name"]; vd = PROD_V5_DIR / mouse / vn
            is_pyr = vcfg["is_pyramid"]; gmod = g_map[vcfg["gabor_scales"]]
            sc_t1, ex_t1 = load_scorer(vd / "calib_t1.npz")
            s_ts[vn] = float(ex_t1["T_opt_sess"])
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_r.shape[-1]
            ms, shs = [], []
            for sd in range(vcfg["n_t1"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"t1_cal_seed_{sd}.pt", device=device)
                ms.append(m); shs.append(sh)
            for s in range(4):
                ev_dr = np.maximum(ev_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
                pre_dr = np.maximum(pre_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
                tr_c, te_c = preprocess_train_and_test_same_session(ev_r[s, seen_idx], pre_r[s, seen_idx], ev_dr, pre_dr, zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 4, D)
                Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
                V_blk = sc_t1.estimate_trial_var_from_block(Y_tr_s)
                if vn == "A1_v1pro_rc12_ansc":
                    a1_tr_seen.append(tr_c); a1_te_un.append((Ym_c, Y_tr_s))
                per_m_sh = [(float(sh[s, 0]), float(sh[s, 1])) for sh in shs]
                mu = predict_stn_tta(ms, raw_disc, gmod, 0.0, 0.0, sess_idx=s, per_model_shifts=per_m_sh, tta=True, is_pyramid=is_pyr, device=device)
                mu_c = mu - mu[:300].mean(0, keepdims=True)
                s_lls_disc[s][vn] = sc_t1.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()

        kdir = PROD_V5_DIR / mouse / "KRR_v5"
        sc_krr, ex_krr = load_scorer(kdir / "calib_t1.npz")
        s_ts["KRR"] = float(ex_krr["T_opt_sess"])
        X_seen_s = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch[seen_idx], float(t1_sh_a1[os, 0]), float(t1_sh_a1[os, 1]), ref_stats=ref_stats, device=device)[0] for os in range(4)]
        K_ss_l = [build_mixed_kernel(X_seen_s[os], X_seen_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0] for os in range(4)]
        Y_seen_m = [a1_tr_seen[os].mean(1).reshape(len(seen_idx), D_a1) for os in range(4)]
        for s in range(4):
            X_ds, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_disc, float(t1_sh_a1[s, 0]), float(t1_sh_a1[s, 1]), ref_stats=ref_stats, device=device)
            ds = np.sqrt((t1_sh_a1[:, 0] - t1_sh_a1[s, 0]) ** 2 + (t1_sh_a1[:, 1] - t1_sh_a1[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            mu_k = np.zeros((len(disc_idx), D_a1), dtype=np.float32)
            for os in range(4):
                K_ds, _, _ = build_mixed_kernel(X_ds, X_seen_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
                mu_k += float(wp[os]) * fit_predict_krr(K_ss_l[os], K_ds, Y_seen_m[os], lam=0.35, loo=False)
            mu_kc = mu_k - mu_k[:300].mean(0, keepdims=True)
            Ym_c, Y_tr_s = a1_te_un[s]
            s_lls_disc[s]["KRR"] = sc_krr.score_ll(Ym_c, mu_kc, V_query=sc_krr.estimate_trial_var_from_block(Y_tr_s), n_trials=4.0, kappa=0.30, use_calibration=True)

        cdir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        cmeta = json.loads((cdir / "done_v5.json").read_text())
        s_ts["C_contrastive_fine24_v5"] = float(cmeta["T_opt_t1_sess"])
        b24_r, aux_r, _ = load_mouse_fine_train(mouse)
        ck1 = torch.load(cdir / "t1_cal_seed_0.pt", map_location="cpu", weights_only=False)
        cm = NeuralVisualContrastiveNet(n_units=ck1["n_units"], n_sessions=ck1["n_sessions"], emb_dim=ck1["emb_dim"], in_ch=ck1["in_ch"]).to(device)
        cm.load_state_dict(ck1["state_dict"]); cm.eval()
        for s in range(4):
            b_dr = np.maximum(b24_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
            a_dr = np.maximum(aux_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
            b_z, _, _ = zscore_session(b_dr); a_z, _, _ = zscore_session(a_dr)
            s_lls_disc[s]["C_contrastive_fine24_v5"] = score_contrastive_block_warped([cm], raw_disc, g_map[2], b_z, a_z, dy=float(t1_sh_a1[s, 0]), dx=float(t1_sh_a1[s, 1]), sess_idx=s, device=device)
        del cm; torch.cuda.empty_cache()

        for lbl, wm in [("v5_weights", w_v5), ("clean_weights", w_clean)]:
            keys = list(wm.keys())
            fused_disc = [fuse_calibrated_lls([s_lls_disc[s][k] for k in keys], [wm[k] for k in keys], [s_ts[k] for k in keys]) for s in range(4)]
            m0, _ = run_subset_prior_em(fused_disc, n_t0=300, temp=0.80, n_rounds=1, eta=0.0, n_iters=500, device=device)
            m4, _ = run_subset_prior_em(fused_disc, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
            h0 = len(set((300 + np.argsort(-m0[300:])[:40]).tolist()) & true_ex)
            h4 = len(set((300 + np.argsort(-m4[300:])[:40]).tolist()) & true_ex)
            s4 = np.sort(m4[300:])[::-1]

            rng_sw = np.random.default_rng(777)
            disc_sw = []
            for ll in fused_disc:
                ls = ll.copy(); ls[:, 300:] = ll[:, 300 + rng_sw.permutation(ll.shape[1] - 300)]; disc_sw.append(ls)
            msw, _ = run_subset_prior_em(disc_sw, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
            hsw = len(set((300 + np.argsort(-msw[300:])[:40]).tolist()) & true_ex)

            ocfs_1, dsgs_1, t1s_1 = [], [], []
            for s in range(4):
                r = eval_ll_with_swapguard(fused_disc[s][:, :340], gt_340, bin_un, O_un, sink_temp=0.70, device=device)
                ocfs_1.append(r["OCF_mbr"]); dsgs_1.append(r["Delta_SwapGuard"]); t1s_1.append(r["Top1_sink"])
            print(
                f"  [{mouse} {lbl:13s} T1 Synthetic-Drift (4tr/s, 1700-pool)] "
                f"Disc: R0={h0:2d}/40 -> EM4={h4:2d}/40 (#40={s4[39]:.3f}->#41={s4[40]:.3f}) | Disc-SG NULL={hsw:2d}/40 "
                f"| 340-way Decode(4tr): OCF={np.mean(ocfs_1):6.2f} dSG={np.mean(dsgs_1):+6.2f} Top1={np.mean(t1s_1):5.1f}%",
                flush=True,
            )

    d4 = json.loads((PROD_DIR / "task1_diagnostics_v5.json").read_text())
    d5 = json.loads((PROD_V5_DIR / "task1_diagnostics_v5.json").read_text())
    e4, e5 = set(d4["extra40_chars"]), set(d5["extra40_chars"])
    print(f"\n  [Blind T1 Extra-40 Audit] v4 vs v5 shared = {len(e4 & e5)}/40 | only_v4={''.join(sorted(e4-e5))} | only_v5={''.join(sorted(e5-e4))}", flush=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy")

    part2b_t1_synthetic_drift_audit(raw_1ch, bin_pics, O_dir, device)
    part2a_t2_em_deep_audit(raw_1ch, bin_pics, O_sym, device)
    print(f"\nAUDIT PART 2 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
