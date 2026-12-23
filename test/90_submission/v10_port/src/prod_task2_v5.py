"""Stage 3 Production v5.1 Task 2 Pipeline (7-Active-View W_CLEAN SessionSTN_v2 + SwapGuard-Clean Wiener-ZCA find_day_shift_v5 + ProxEB + 5-rd c1b Joint EM + Post-EM Centered 9-Shift MicroGaze + ptGain + Exact O_dir).

Writes to `--out-dir` (default `/data/siclink/work/prod_v5/`, leaving `prod_v1/`, v4, & v5 archives untouched!).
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
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
)
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_cross_day,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    find_day_shift_v5,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    score_calibrated_mu_ptgain,
    score_post_em_microgaze_gpu,
    wait_for_free_vram,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


def fit_pooled_krr_v5_t2_scorer(mouse: str, ev_a1_raw: np.ndarray, pre_a1_raw: np.ndarray, res_full_a1: np.ndarray, raw_1ch: np.ndarray, ref_stats: dict, device: str = "cuda:0"):
    """Fit zero-leakage pooled 4-session shift-aligned KRR_v5 scorer (alpha=0.75) strictly on s1..s4 LOSO."""
    U, B = ev_a1_raw.shape[-2], ev_a1_raw.shape[-1]
    D = U * B
    a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
    krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
    Y_c_l, P_c_l, E_c_l, Y_tr_l = [], [], [], []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        with np.load(a1_dir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
            w0_p = z["w0_prox"].astype(np.float32)
        Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_a1_raw[os] for os in tr_ss], [pre_a1_raw[os] for os in tr_ss], ev_a1_raw[val_s], pre_a1_raw[val_s])
        Y_emp_p = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_p).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        pred_k = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
        Y_c_l.append(Y_val.mean(1).reshape(N_CHARS_TRAIN, D))
        P_c_l.append(pred_k); E_c_l.append(Y_emp_p)
        Y_tr_l.append(Y_val.reshape(N_CHARS_TRAIN, 4, D))
    sc_k = CalibratedWhitenedScorer(alpha=0.75).fit_basis(res_full_a1, np.mean(P_c_l, axis=0))
    W_inv_k = np.linalg.inv(sc_k.W)
    Y_c, P_c, E_c = np.concatenate(Y_c_l, axis=0), np.concatenate(P_c_l, axis=0), np.concatenate(E_c_l, axis=0)
    V_c = np.mean([sc_k.estimate_trial_var_from_block(yt) for yt in Y_tr_l], axis=0)
    W_eb_k = fit_eb_weights(sc_k.W, Y_c, [P_c, E_c], ridge_w=50.0)
    sc_k.fit_calibration(Y_c, apply_eb_weights(sc_k.W, W_eb_k, [P_c, E_c], W_inv=W_inv_k), V_cal=V_c, n_trials=4.0)
    return sc_k, W_eb_k, W_inv_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--o-mat", choices=["sym", "dir"], default="dir")
    ap.add_argument("--mbr-mult", type=float, default=0.65)
    ap.add_argument("--use-ptgain", action="store_true", default=True)
    ap.add_argument("--no-ptgain", dest="use_ptgain", action="store_false")
    ap.add_argument("--use-microgaze", action="store_true", default=True)
    ap.add_argument("--no-microgaze", dest="use_microgaze", action="store_false")
    ap.add_argument("--em5-both", action="store_true", default=True)
    ap.add_argument("--m1-em7", dest="em5_both", action="store_false")
    ap.add_argument("--out-dir", type=str, default=str(PROD_V5_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_mat = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy") if args.o_mat == "dir" else load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    wait_for_free_vram(1.8)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    oof_em_temps_p = PROD_V5_DIR / "t2_v5_1_oof_temps.json"
    if not oof_em_temps_p.exists():
        oof_em_temps_p = PROD_V5_DIR / "t2_v5_oof_temps.json"
    oof_em_temps = json.loads(oof_em_temps_p.read_text()) if oof_em_temps_p.exists() else {}

    # CV-verified W_CLEAN weights + 8% FanoQP-EM (verify_v5_1_all8_final.py: 47.813 OCF, +0.475 vs v5, +7.242 vs v4!):
    # A2_v1pro_rc12_raw gets 0% Gaussian LL weight (noisy raw counts), while still running EM to update FanoQP_EM!
    w_qp = 0.08
    sc_main = 1.0 - w_qp
    w_base = {
        "A1_v1pro_rc12_ansc": 0.20, "A2_v1pro_rc12_raw": 0.00,
        "A3_v1pro_rc12ns_ansc": 0.14, "A4_v1pro_bin5_ansc": 0.10,
        A5_NAME: 0.28, "KRR": 0.06, "C": 0.22,
    }

    task2_preds_u8 = {}
    t2_diag = {}

    for mouse in ["mice1", "mice2"]:
        t_m = time.time()
        print(f"\n{'='*100}\nTASK 2 V5.1 PRODUCTION: {mouse.upper()} SESSION 5 (W_CLEAN SessionSTN_v2 + Wiener-ZCA Shift + c1b EM + MicroGaze={args.use_microgaze} + ptGain={args.use_ptgain} + O_{args.o_mat})\n{'='*100}", flush=True)

        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        kmeta = json.loads((krr_dir / "done_v5.json").read_text())
        cmeta = json.loads((c_dir / "done_v5.json").read_text())
        t_krr, t_krr_g, t_contr = float(kmeta["T_opt_t2"]), float(kmeta["T_opt_t2_ptgain"]), float(cmeta["T_opt_t2"])

        ev_raw_a2, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        qp_oof_map, qp_oof_ts = {}, []
        for s_i in range(4):
            tr_ss = [os for os in range(4) if os != s_i]
            with np.load(a2_dir / f"loso_t2_meta_s{s_i+1}.npz", allow_pickle=False) as z:
                ll_qp_s = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s_i], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
            qp_oof_map[s_i] = ll_qp_s
            qp_oof_ts.append(fit_global_temp_nll(ll_qp_s, all_chars, device=device))
        t_qp = float(np.mean(qp_oof_ts))

        t_post_list = []
        for s_i in range(4):
            lls, ws, ts = [], [], []
            for vn in ALL_CNN:
                if w_base[vn] <= 0.0:
                    continue
                vd = PROD_V5_DIR / mouse / vn
                _, ex = load_scorer(vd / "calib_t2.npz")
                lls.append(np.load(vd / f"oof_T2_s{s_i+1}.npy")); ws.append(w_base[vn] * sc_main); ts.append(float(ex["T_opt"]))
            lls.append(np.load(krr_dir / f"oof_T2_s{s_i+1}.npy")); ws.append(w_base["KRR"] * sc_main); ts.append(t_krr)
            lls.append(np.load(c_dir / f"oof_T2_s{s_i+1}.npy")); ws.append(w_base["C"] * sc_main); ts.append(t_contr)
            lls.append(qp_oof_map[s_i]); ws.append(w_qp); ts.append(t_qp)
            t_post_list.append(fit_global_temp_nll(fuse_calibrated_lls(lls, ws, ts), all_chars, device=device))
        t_post_oof = float(np.mean(t_post_list))
        print(f"  [{mouse}] Strict 4-Sess OOF T_post_oof={t_post_oof:.3f} (T_krr={t_krr:.3f}, T_c={t_contr:.3f}, T_qp={t_qp:.3f})", flush=True)

        # ---- 1) Prepare ALL 5 CNN Views (SessionSTN_v2 + SwapGuard-Clean find_day_shift_v5 + ProxEB!) ----
        views_state = {}
        s5_sample_ids = None
        a1_raw_bundle, s5_raw_a2 = None, None
        a1_s5_shift = (0.0, 0.0)
        a1_s5_gain = 0.0
        a1_full_shifts = None
        view_shifts_log = {}

        for vcfg in V5_CNN_VIEWS:
            vname = vcfg["name"]
            vd = PROD_V5_DIR / mouse / vname
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            sc_t2, ex_t2 = load_scorer(vd / "calib_t2.npz")
            W_eb, t_opt, t_opt_g = ex_t2["W_eb"], float(ex_t2["T_opt"]), float(ex_t2["T_opt_ptgain"])
            W_full = np.load(vd / "whitener_full.npy")
            full_sh = np.load(vd / "full_shifts.npy")

            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name=vcfg["rep"], transform=vcfg["tf"])[0]
            s5_sample_ids = s5_blk["sample_ids"]
            if vname == "A2_v1pro_rc12_raw":
                s5_raw_a2 = s5_blk["ev"]
            w0_rate = compute_rate_sim_session_weights([ev_tr_raw[s] for s in range(4)], s5_blk["ev"], tau=0.60)
            Y_tr_list, Y_s5 = preprocess_train_and_test_cross_day([ev_tr_raw[s] for s in range(4)], [pre_tr_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
            Y_s5_tr = Y_s5.reshape(N_CHARS_TRAIN, -1, D)
            Y_s5_m = Y_s5_tr.mean(1)
            V_blk = sc_t2.estimate_trial_var_from_block(Y_s5_tr)
            n_tr = float(Y_s5_tr.shape[1])

            if vname == "A1_v1pro_rc12_ansc":
                res_full_a1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_list], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_full_a1, Y_s5_tr)
                a1_full_shifts = full_sh

            wait_for_free_vram(1.8)
            models = [(load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"full_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_full"])]
            if vcfg["gabor_scales"] == 2:
                inv_std_sh = 1.0 / np.sqrt(np.maximum(V_blk / n_tr, 1e-5))
                wait_for_free_vram(1.8)
                dy_5, dx_5, sh_g, sh_z = find_day_shift_v5(models, raw_1ch, gmod, Y_s5_m, sc_t2.W, inv_std_sh, b_cal=None, max_shift=7, is_pyramid=is_pyr, device=device, return_z=True)
                if vname == "A1_v1pro_rc12_ansc":
                    a1_s5_shift = (dy_5, dx_5)
                    a1_s5_gain = float(sh_g)
                elif sh_g == 0.0 and a1_s5_gain > 0.0:
                    dy_5, dx_5 = a1_s5_shift
            else:
                # Coarse 5-ch views (A3/A4) share exact physical eye shift from verified 9-ch A1 anchor (canonical frames agree <0.12px!)
                dy_5, dx_5 = a1_s5_shift
                sh_g, sh_z = a1_s5_gain, -1.0
            view_shifts_log[vname] = [float(dy_5), float(dx_5), float(sh_g), float(sh_z)]
            w0_prox = compute_shift_prox_weights(w0_rate, full_sh, (dy_5, dx_5), sigma_px=2.5)
            Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_list]
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([E.reshape(N_CHARS_TRAIN, U, B) for E in Y_emp_s], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

            wait_for_free_vram(1.8)
            if not is_pyr:
                core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, dy_5, dx_5, tta=True, batch_size=256, device=device).cpu() for m in models]
                pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                with torch.inference_mode():
                    for m, cf_c in zip(models, core_cpu):
                        pred0 += m.readout_from_feat(cf_c.to(device), sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)
                extra_f = {"core_list_cpu": core_cpu}
            else:
                hf_cpu, f16_cpu = [], []
                pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                for m in models:
                    hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, dy_5, dx_5, tta=True, batch_size=256, device=device)
                    with torch.inference_mode():
                        hc = torch.einsum("ncp,up->nuc", f16g, m.spatial)
                        z = torch.einsum("nuc,ucr->nur", hc, m.feat_w) + torch.einsum("nuc,ucr->nur", hfg, m.fine_w)
                        y = torch.einsum("nur,urb->nub", z, m.temp_basis[None] + m.temp_delta) + m.shared_bias[None]
                        pred0 += y.reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)
                    hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}

            W_inv = np.linalg.inv(sc_t2.W)
            mu0 = apply_eb_weights(sc_t2.W, W_eb, [pred0, Y_emp0], W_inv=W_inv)
            ll0 = sc_t2.score_ll(Y_s5_m, mu0, V_query=V_blk, n_trials=n_tr, kappa=0.30, use_calibration=True)
            ll0_g = sum(sc_t2.score_ll(Y_s5_tr[:, k], mu0, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(int(n_tr)))
            views_state[vname] = {
                "is_pyramid": is_pyr, "gabor_scales": vcfg["gabor_scales"], "s5_shift": (float(dy_5), float(dx_5)),
                "U": U, "B": B, "D": D, "sc": sc_t2, "W_inv": W_inv, "W_eb": W_eb, "W_full": W_full,
                "t_opt": t_opt, "t_opt_g": t_opt_g, "w0_prox": w0_prox, "W_u_cur": w0_prox.copy(),
                "Y_s5_tr": Y_s5_tr, "Y_s5_m": Y_s5_m, "V_blk": V_blk, "n_trials": n_tr,
                "Y_emp_sessions": Y_emp_s, "Y_emp_cur": Y_emp0, "pred_cur": pred0,
                "models_cpu": [m.cpu() for m in models], "em_states": [None] * len(models),
                "ll_cur": ll0, "ll_cur_g": ll0_g, **extra_f,
            }
            torch.cuda.empty_cache()
            print(f"  [{mouse}] {vname}: s5_shift=({dy_5:+.1f},{dx_5:+.1f}) g={sh_g:+.5f} z={sh_z:.2f} | w_prox={np.round(w0_prox.mean(0),3).tolist()}", flush=True)

        # ---- 2) Family B Shift-Aligned Woodbury-LOO Gabor KRR_v5 ----
        st_a1 = views_state["A1_v1pro_rc12_ansc"]
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t2_scorer(mouse, a1_raw_bundle[0], a1_raw_bundle[1], a1_raw_bundle[2], raw_1ch, ref_stats, device=device)
        V_blk_krr = sc_krr.estimate_trial_var_from_block(a1_raw_bundle[3])
        wait_for_free_vram(2.0)
        pred_krr = predict_shift_aligned_krr_loo(raw_1ch, st_a1["Y_emp_sessions"], a1_full_shifts, a1_s5_shift, st_a1["w0_prox"], st_a1["U"], st_a1["B"], ref_stats, lam=0.35, device=device)
        mu_krr = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_krr, st_a1["Y_emp_cur"]], W_inv=W_inv_krr)
        ll_krr = sc_krr.score_ll(st_a1["Y_s5_m"], mu_krr, V_query=V_blk_krr, n_trials=st_a1["n_trials"], kappa=0.30, use_calibration=True)
        ll_krr_g = sum(sc_krr.score_ll(st_a1["Y_s5_tr"][:, k], mu_krr, V_query=V_blk_krr, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(int(st_a1["n_trials"])))

        # ---- 3) Family C Shift-Aligned C_v5 Contrastive Fine24 ----
        s5_fine = load_test_fine_blocks(mouse, "task2")[0]
        b24_s5_z, _, _ = zscore_session(s5_fine["b24"])
        aux_s5_z, _, _ = zscore_session(s5_fine["aux"])
        wait_for_free_vram(2.0)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        zv_list, zn_list, sc_list = extract_contrastive_embeddings_warped(c_models, raw_1ch, g_map[2], b24_s5_z, aux_s5_z, dy=a1_s5_shift[0], dx=a1_s5_shift[1], sess_idx=None, device=device)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        ll_contr = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

        # ---- 4) Family D Shift-Aligned FanoQP_v5 ----
        st_a2 = views_state["A2_v1pro_rc12_raw"]
        ev_raw_tr_list = [ev_raw_a2[s] for s in range(4)]
        ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, st_a2["w0_prox"], pred_a2_raw_z=st_a2["pred_cur"])

        def fuse_now(use_g: bool = False) -> np.ndarray:
            act_cnns = [vn for vn in ALL_CNN if w_base[vn] > 0.0]
            if not use_g:
                lls = [views_state[vn]["ll_cur"] for vn in act_cnns] + [ll_krr, ll_contr, ll_qp]
                ts = [views_state[vn]["t_opt"] for vn in act_cnns] + [t_krr, t_contr, t_qp]
            else:
                lls = [views_state[vn]["ll_cur_g"] for vn in act_cnns] + [ll_krr_g, ll_contr, ll_qp]
                ts = [views_state[vn]["t_opt_g"] for vn in act_cnns] + [t_krr_g, t_contr, t_qp]
            ws = [w_base[vn] * sc_main for vn in act_cnns] + [w_base["KRR"] * sc_main, w_base["C"] * sc_main, w_qp]
            return fuse_calibrated_lls(lls, ws, ts)

        ll_ens = fuse_now(use_g=False)
        P0 = sinkhorn_log(ll_ens, temp=t_post_oof * 0.75, n_iters=40, device=device)
        print(f"  [{mouse}] Round-0 8-View v5: mean_maxP={P0.max(1).mean():.4f} | >0.5={(P0.max(1)>0.5).sum()} | >0.8={(P0.max(1)>0.8).sum()}", flush=True)

        # ---- 5) FULL 8-VIEW c1b JOINT MULTI-VIEW EM ----
        use_em7 = (not args.em5_both) and (mouse == "mice1")
        lam_u_mouse = 2500.0 if mouse == "mice1" else 3500.0
        fit_temp_flag = use_em7
        update_krr_flag = use_em7
        temp_mults = (2.2, 1.7, 1.35, 1.10, 0.90, 0.80, 0.75) if use_em7 else (2.2, 1.7, 1.35, 1.10, 0.90)
        temp_schedule = tuple(t_post_oof * x for x in temp_mults)
        print(f"  [{mouse}] Running {len(temp_schedule)}-round c1b Joint EM (l2=5+unfreezeT+rfShift2D, AB={fit_temp_flag}, KRR_EM={update_krr_flag})", flush=True)

        for rd, t_em in enumerate(temp_schedule, start=1):
            t_r = time.time()
            is_last = (rd == len(temp_schedule))
            P_ens = sinkhorn_log(ll_ens, temp=float(t_em), n_iters=35, device=device)

            w_log = None
            for vn in ALL_CNN:
                vs = views_state[vn]
                pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                if not vs["is_pyramid"]:
                    for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                        wait_for_free_vram(1.5)
                        mg = m_c.to(device); cg = cf_c.to(device)
                        p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"])
                        mg.cpu(); del cg
                else:
                    for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                        wait_for_free_vram(1.8)
                        mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                        p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"])
                        mg.cpu(); del hfg, f16g
                torch.cuda.empty_cache()

                Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_s5_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                if vn == "A1_v1pro_rc12_ansc":
                    w_log = np.round(W_u.mean(0), 3).tolist()
                if w_base[vn] > 0.0:
                    mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                    mw = mu_eb.astype(np.float64) @ vs["sc"].W
                    mu_cal0 = ((vs["sc"].a[None, :] + vs["sc"].b[None, :] * mw) @ vs["W_inv"]).astype(np.float32)
                    mu_al = _fit_bilinear_drift_map(mu_cal0, vs["Y_s5_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u_mouse, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_flag)
                    vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_s5_m"], mu_al, vs["V_blk"], n_trials=vs["n_trials"], kappa=0.30)
                    if is_last and (args.use_ptgain or args.use_microgaze):
                        if args.use_microgaze:
                            vs["ll_cur_g"] = score_post_em_microgaze_gpu(
                                vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["s5_shift"],
                                Y_emp_rd, mu_al, vs["Y_s5_tr"], vs["sc"], vs["W_eb"], vs["W_inv"], vs["V_blk"],
                                is_pyramid=vs["is_pyramid"], kappa=0.30, gain_sigma=(0.20 if args.use_ptgain else 0.0), device=device,
                            )
                        else:
                            vs["ll_cur_g"] = score_calibrated_mu_ptgain(vs["sc"], vs["Y_s5_tr"], mu_al, vs["V_blk"], kappa=0.30, gain_sigma=0.20)

            if update_krr_flag:
                sa1 = views_state["A1_v1pro_rc12_ansc"]
                pred_k = predict_shift_aligned_krr_loo(raw_1ch, sa1["Y_emp_sessions"], a1_full_shifts, a1_s5_shift, sa1["W_u_cur"], sa1["U"], sa1["B"], ref_stats, lam=0.35, device=device)
                mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, sa1["Y_emp_cur"]], W_inv=W_inv_krr)
                mw_k = mu_k.astype(np.float64) @ sc_krr.W
                mu_kc = ((sc_krr.a[None, :] + sc_krr.b[None, :] * mw_k) @ W_inv_krr).astype(np.float32)
                mu_ka = _fit_bilinear_drift_map(mu_kc, sa1["Y_s5_m"], P_ens, sa1["U"], sa1["B"], lam_u=lam_u_mouse, lam_b=5000.0, fit_unit=True, fit_temp=fit_temp_flag)
                ll_krr = _score_calibrated_mu_direct(sc_krr, sa1["Y_s5_m"], mu_ka, V_blk_krr, n_trials=sa1["n_trials"], kappa=0.30)
                if is_last and args.use_ptgain:
                    ll_krr_g = score_calibrated_mu_ptgain(sc_krr, sa1["Y_s5_tr"], mu_ka, V_blk_krr, kappa=0.30, gain_sigma=0.20)

            ll_contr = adapt_contrastive_embeddings_from_posterior(zv_list, zn_list, sc_list, P_ens, mode="procrustes", lam=150.0)
            sa2 = views_state["A2_v1pro_rc12_raw"]
            ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])

            ll_ens = fuse_now(use_g=False)
            P_chk = sinkhorn_log(ll_ens, temp=t_post_oof * 0.75, n_iters=40, device=device)
            print(f"  [{mouse}] EM Rd {rd}/{len(temp_schedule)} ({time.time()-t_r:.1f}s): maxP={P_chk.max(1).mean():.4f} | >0.5={(P_chk.max(1)>0.5).sum()} | >0.8={(P_chk.max(1)>0.8).sum()} | A1_W={w_log}", flush=True)

        ll_final = fuse_now(use_g=(args.use_ptgain or args.use_microgaze))
        for vn in list(views_state.keys()):
            del views_state[vn]
        torch.cuda.empty_cache()

        # Select strictly OOF post-EM decoding temperature from verified `t2_v5_1_oof_temps.json`!
        if args.use_microgaze:
            t_key = "T_em5_mg_qp08_oof"
        elif use_em7:
            t_key = "T_em7_ptgain_oof" if args.use_ptgain else "T_em7_oof"
        else:
            t_key = "T_em5_g_qp08_oof" if args.use_ptgain else "T_em5_oof"
        t_dec_base = float(oof_em_temps.get(mouse, {}).get(t_key, oof_em_temps.get(mouse, {}).get("T_em5_ptgain_oof", t_post_oof)))
        wait_for_free_vram(1.5)
        P_final = sinkhorn_log(ll_final, temp=t_dec_base * args.mbr_mult, n_iters=60, device=device)
        mbr_idx = mbr_select(P_final, O_mat, device=device)
        mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)
        np.save(out_dir / f"t2_v5_ll_ens_{mouse}.npy", ll_final.astype(np.float32))
        np.save(out_dir / f"t2_v5_P_final_{mouse}.npy", P_final.astype(np.float32))

        for r_i, sid in enumerate(s5_sample_ids):
            task2_preds_u8[sid] = mbr_u8[r_i]
        t2_diag[mouse] = {
            "t_post_oof": t_post_oof, "t_dec_base": t_dec_base, "t_key": t_key,
            "mbr_mult": args.mbr_mult, "o_mat": args.o_mat, "use_ptgain": args.use_ptgain,
            "use_microgaze": args.use_microgaze, "w_base": w_base, "w_qp": w_qp,
            "view_shifts": view_shifts_log, "mean_maxP_r0": float(P0.max(1).mean()),
            "mean_maxP_final": float(P_final.max(1).mean()),
            "n_gt05_final": int((P_final.max(1) > 0.5).sum()),
            "n_gt08_final": int((P_final.max(1) > 0.8).sum()),
            "unique_mbr": int(len(np.unique(mbr_idx))), "elapsed_s": float(time.time() - t_m),
        }
        print(f"  >>> [{mouse} FINAL] T_dec={t_dec_base*args.mbr_mult:.3f} | maxP={P_final.max(1).mean():.4f} | >0.5={(P_final.max(1)>0.5).sum()} | >0.8={(P_final.max(1)>0.8).sum()} | uniq={len(np.unique(mbr_idx))} <<<", flush=True)

    assert len(task2_preds_u8) == 5496
    ordered_imgs = np.stack([task2_preds_u8[f"test_task2_pic{i}"] for i in range(5496)], axis=0)
    np.savez_compressed(out_dir / "preds_task2.npz", images=ordered_imgs)
    (out_dir / "task2_diagnostics_v5.json").write_text(json.dumps(t2_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 2 V5.1 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved {out_dir / 'preds_task2.npz'} <<<", flush=True)


if __name__ == "__main__":
    main()
