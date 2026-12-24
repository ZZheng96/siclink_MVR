"""Production v6 Day-5 Task 2 Pipeline (`prod_task2_v6.py`):
Complete 9-View Integrated 5-Round `c1b` Joint Multi-View EM + Track 1A `mg49_au_t065_p15` (`A_U`-Mapped +-3px
49-Shift Post-EM MicroGaze + `ptGain`) + Track 2A `eocf_t6` (`A1_v6, A5_v6`) + Track 2B `V6_CrossMouse`
+ Track 3A `D_white_gated_v6` (Procrustes EM) + Exact Directed `O_dir` Binary MBR!

Writes strictly to `--out-dir` (default `/data/siclink/work/prod_v6/`), leaving `prod_v1/`,
`prod_v5/`, `best_tasks/`, and all prior archives 100% UNTOUCHED!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    _compute_em_shift_preds_gpu,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from neural_decoder import NeuralVisualContrastiveNet, adapt_contrastive_embeddings_from_posterior
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_o_dir_matrix,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_cross_day,
)
from prod_task2_v5 import fit_pooled_krr_v5_t2_scorer
from prod_task3_v5_p1 import GRID_25_2PX
from prod_train_v6 import project_dwhite_features
from session_adapt import (
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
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
    wait_for_free_vram,
)
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    extract_v6_features_tta,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
)
from verify_v6_t2_all8_em import (
    ALL_CNN_V6,
    CNN_V6_SPECS,
    W_V6_T2,
    _ckpt_path,
    _view_dir,
    compute_v6_crossmouse_em_shift_preds_gpu,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=["49", "25"], default="49")
    ap.add_argument("--mbr-mult", type=float, default=0.65)
    ap.add_argument("--out-dir", type=str, default=str(PROD_V6_DIR))
    ap.add_argument("--active-views", type=str, default=None)
    ap.add_argument("--skip-a2-cnn", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_w_keys = list(W_V6_T2.keys())
    active_set = set(k.strip() for k in args.active_views.split(",") if k.strip()) if args.active_views else set(all_w_keys)
    skip_a2 = bool(args.skip_a2_cnn) or ("A2_v5" not in active_set)
    if skip_a2:
        assert "A1_v6_eocf" in active_set, "--skip-a2-cnn requires A1_v6_eocf in active views"
    specs_active = [s for s in CNN_V6_SPECS if s["key"] in active_set]
    cnn_load_specs = [s for s in specs_active if not (skip_a2 and s["key"] == "A2_v5")]
    cnn_load_keys = {s["key"] for s in cnn_load_specs}
    active_cnn_keys = [s["key"] for s in specs_active if W_V6_T2[s["key"]] > 0.0]
    has_krr = "KRR_v5" in active_set
    has_c = "C_v5" in active_set
    has_dw = "D_white_gated_v6" in active_set
    if has_krr or has_c or has_dw:
        assert "A1_v6_eocf" in active_set, "KRR_v5 / C_v5 / D_white blind inference references A1_v6_eocf canonical frame"
    print(f"[prod_task2_v6] active_cnn={active_cnn_keys}, krr={has_krr}, C={has_c}, dw={has_dw}, skip_a2={skip_a2}", flush=True)

    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = load_o_dir_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    wait_for_free_vram(1.6)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    oof_temps_p = PROD_V6_DIR / "t2_v6_oof_temps.json"
    assert oof_temps_p.exists(), f"Missing verified OOF temperatures: {oof_temps_p}; run verify_v6_t2_all8_em.py first!"
    oof_em_temps = json.loads(oof_temps_p.read_text(encoding="utf-8"))

    if args.grid == "49":
        shift_coords = GRID_49_3PX
        mg_cfg = [("mg_sel", list(range(len(GRID_49_3PX))), 0.65, 0.15)]
        t_key = "T_em5_mg49_au_oof"
    else:
        shift_coords = GRID_25_2PX
        mg_cfg = [("mg_sel", list(range(len(GRID_25_2PX))), 0.55, 0.05)]
        t_key = "T_em5_mg25_au_oof"

    task2_preds_u8 = {}
    t2_diag = {}

    for mouse in ("mice1", "mice2"):
        t_m = time.time()
        print(f"\n{'='*110}\nTASK 2 V6 PRODUCTION: {mouse.upper()} SESSION 5 (9-View Integrated EM + mg{args.grid}_au + Exact O_dir)\n{'='*110}", flush=True)

        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        t_krr = t_krr_g = t_contr = t_dw = None
        if has_krr:
            kmeta = json.loads((krr_dir / "done_v5.json").read_text())
            t_krr, t_krr_g = float(kmeta["T_opt_t2"]), float(kmeta["T_opt_t2_ptgain"])
        if has_c:
            cmeta = json.loads((c_dir / "done_v5.json").read_text())
            t_contr = float(cmeta["T_opt_t2"])
        if has_dw:
            dwmeta = json.loads((dw_dir / "done_v6.json").read_text())
            t_dw = float(dwmeta["T_opt_t2"])

        ev_raw_a2, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        qp_meta_dir = (PROD_V6_DIR / mouse / "A1_v6_eocf") if skip_a2 else a2_dir
        qp_oof_map, qp_oof_ts = {}, []
        for s_i in range(4):
            tr_ss = [os for os in range(4) if os != s_i]
            with np.load(qp_meta_dir / f"loso_t2_meta_s{s_i+1}.npz", allow_pickle=False) as z:
                ll_qp_s = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s_i], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
            qp_oof_map[s_i] = ll_qp_s
            qp_oof_ts.append(fit_global_temp_nll(ll_qp_s, all_chars, device=device))
        t_qp = float(np.mean(qp_oof_ts))

        # Strict 4-session OOF T_post_oof for Round-0 ensemble over active views
        t_post_list = []
        for s_i in range(4):
            lls, ws, ts = [], [], []
            for spec in specs_active:
                vk = spec["key"]
                if W_V6_T2[vk] <= 0.0:
                    continue
                vd = _view_dir(spec, mouse)
                _, ex = load_scorer(vd / "calib_t2.npz")
                lls.append(np.load(vd / f"oof_T2_s{s_i+1}.npy"))
                ws.append(W_V6_T2[vk] * 0.92)
                ts.append(float(ex["T_opt"]))
            if has_krr:
                lls.append(np.load(krr_dir / f"oof_T2_s{s_i+1}.npy")); ws.append(W_V6_T2["KRR_v5"] * 0.92); ts.append(t_krr)
            if has_c:
                lls.append(np.load(c_dir / f"oof_T2_s{s_i+1}.npy")); ws.append(W_V6_T2["C_v5"] * 0.92); ts.append(t_contr)
            if has_dw:
                lls.append(np.load(dw_dir / f"oof_T2_s{s_i+1}.npy")); ws.append(W_V6_T2["D_white_gated_v6"] * 0.92); ts.append(t_dw)
            lls.append(qp_oof_map[s_i]); ws.append(0.08); ts.append(t_qp)
            t_post_list.append(fit_global_temp_nll(fuse_calibrated_lls(lls, ws, ts), all_chars, device=device))
        t_post_oof = float(np.mean(t_post_list))
        fmt_t = lambda v: (f"{v:.3f}" if v is not None else "NA")
        print(f"  [{mouse}] Strict 4-Sess OOF T_post_oof={t_post_oof:.3f} (T_krr={fmt_t(t_krr)}, T_c={fmt_t(t_contr)}, T_dw={fmt_t(t_dw)}, T_qp={t_qp:.3f})", flush=True)

        # ---- 1) Prepare ALL 6 CNN Views ----
        views_state = {}
        s5_sample_ids = None
        a1_raw_bundle, s5_raw_a2 = None, None
        a1_s5_shift = (0.0, 0.0)
        a1_s5_gain = 0.0
        a1_full_shifts = None
        fallback_shift = (0.0, 0.0)
        fallback_gain = 0.0
        fallback_z = 0.0
        view_shifts_log = {}

        # Run 9-ch views (A5, A2, A1) first; A1_v6_eocf anchors all A1-frame views (fallback to highest-Z peer ONLY if A1 fails z-gate!)
        ordered_specs = sorted(
            [s for s in CNN_V6_SPECS if s["key"] in cnn_load_keys],
            key=lambda s: (0 if s["key"] == "A5_v6_eocf" else (1 if s["key"] == "A2_v5" else (2 if s["key"] == "A1_v6_eocf" else 3))),
        )
        for spec in ordered_specs:
            vk = spec["key"]
            vd = _view_dir(spec, mouse)
            sc_t2, ex_t2 = load_scorer(vd / "calib_t2.npz")
            W_eb, t_opt, t_opt_g = ex_t2["W_eb"], float(ex_t2["T_opt"]), float(ex_t2["T_opt_ptgain"])
            W_full = np.load(vd / "whitener_full.npy")
            full_sh = np.load(vd / "full_shifts.npy")

            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=spec["rep"], transform=spec["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name=spec["rep"], transform=spec["tf"])[0]
            s5_sample_ids = s5_blk["sample_ids"]
            if vk == "A2_v5":
                s5_raw_a2 = s5_blk["ev"]
            w0_rate = compute_rate_sim_session_weights([ev_tr_raw[s] for s in range(4)], s5_blk["ev"], tau=0.60)
            Y_tr_list, Y_s5 = preprocess_train_and_test_cross_day([ev_tr_raw[s] for s in range(4)], [pre_tr_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
            Y_s5_tr = Y_s5.reshape(N_CHARS_TRAIN, -1, D)
            Y_s5_m = Y_s5_tr.mean(1)
            V_blk = sc_t2.estimate_trial_var_from_block(Y_s5_tr)
            n_tr = float(Y_s5_tr.shape[1])

            if vk == "A1_v6_eocf":
                res_full_a1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_list], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_full_a1, Y_s5_tr, Y_s5)
                a1_full_shifts = full_sh

            wait_for_free_vram(1.6)
            if spec["kind"] == "v1pro":
                gmod = g_map[spec["gabor_scales"]]
                models = [load_v5_v1_checkpoint(_ckpt_path(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            elif spec["kind"] == "pyramid":
                gmod = g_map[spec["gabor_scales"]]
                models = [load_v5_pyramid_checkpoint(_ckpt_path(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            else:
                gmod = None
                models = [load_v6_crossmouse_ckpt(_ckpt_path(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]

            if spec["kind"] in ("v1pro", "pyramid") and spec["gabor_scales"] == 2:
                inv_std_sh = 1.0 / np.sqrt(np.maximum(V_blk / n_tr, 1e-5))
                wait_for_free_vram(1.6)
                dy_5, dx_5, sh_g, sh_z = find_day_shift_v5(models, raw_1ch, gmod, Y_s5_m, sc_t2.W, inv_std_sh, max_shift=7, is_pyramid=(spec["kind"] == "pyramid"), device=device, return_z=True)
                if float(sh_g) > 0.0 and float(sh_z) > fallback_z:
                    fallback_shift = (float(dy_5), float(dx_5))
                    fallback_gain = float(sh_g)
                    fallback_z = float(sh_z)
                elif float(sh_g) == 0.0 and fallback_gain > 0.0:
                    dy_5, dx_5 = fallback_shift
                if vk == "A1_v6_eocf":
                    a1_s5_shift = (float(dy_5), float(dx_5))
                    a1_s5_gain = float(sh_g) if float(sh_g) > 0.0 else fallback_gain
            else:
                # 5-ch A3/A4 and V6_CrossMouse share exact canonical physical eye shift from A1_v6_eocf (never hijacked by A5!)
                dy_5, dx_5 = a1_s5_shift
                sh_g, sh_z = a1_s5_gain, -1.0
            view_shifts_log[vk] = [float(dy_5), float(dx_5), float(sh_g), float(sh_z)]
            w0_prox = compute_shift_prox_weights(w0_rate, full_sh, (dy_5, dx_5), sigma_px=2.5)
            Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_list]
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([E.reshape(N_CHARS_TRAIN, U, B) for E in Y_emp_s], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

            wait_for_free_vram(1.6)
            if spec["kind"] == "v1pro":
                core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, dy_5, dx_5, tta=True, batch_size=256, device=device).cpu() for m in models]
                pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                with torch.inference_mode():
                    for m, cf_c in zip(models, core_cpu):
                        pred0 += m.readout_from_feat(cf_c.to(device), sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)
                extra_f = {"core_list_cpu": core_cpu}
            elif spec["kind"] == "pyramid":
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
            else:
                hf_cpu, f16_cpu = [], []
                pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                for m in models:
                    hfg, f16g = extract_v6_features_tta(m, mouse, raw_1ch, fe_dog, dy_5, dx_5, tta=True, batch_size=256, device=device)
                    with torch.inference_mode():
                        ro = m.readouts[mouse]
                        _, sp16 = ro.build_spatial_masks(sess_idx=None)
                        hc = torch.einsum("ncp,up->nuc", f16g, sp16)
                        z = torch.einsum("nuc,ucr->nur", hc, ro.feat_w) + torch.einsum("nuc,ucr->nur", hfg, ro.fine_w)
                        y = torch.einsum("nur,urb->nub", z, ro.temp_basis[None] + ro.temp_delta) + ro.shared_bias[None]
                        pred0 += y.reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)
                    hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}

            W_inv = np.linalg.inv(sc_t2.W)
            mu0 = apply_eb_weights(sc_t2.W, W_eb, [pred0, Y_emp0], W_inv=W_inv)
            ll0 = sc_t2.score_ll(Y_s5_m, mu0, V_query=V_blk, n_trials=n_tr, kappa=0.30, use_calibration=True)
            views_state[vk] = {
                "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "s5_shift": (float(dy_5), float(dx_5)),
                "U": U, "B": B, "D": D, "sc": sc_t2, "W_inv": W_inv, "W_eb": W_eb, "W_full": W_full,
                "t_opt": t_opt, "t_opt_g": t_opt_g, "w0_prox": w0_prox, "W_u_cur": w0_prox.copy(),
                "Y_s5_tr": Y_s5_tr, "Y_s5_m": Y_s5_m, "V_blk": V_blk, "n_trials": n_tr,
                "Y_emp_sessions": Y_emp_s, "Y_emp_cur": Y_emp0, "pred_cur": pred0,
                "models_cpu": [m.cpu() for m in models], "em_states": [None] * len(models),
                "ll_cur": ll0, "ll_mg": ll0, **extra_f,
            }
            torch.cuda.empty_cache()
            print(f"  [{mouse}] {vk:14s}: s5_shift=({dy_5:+.1f},{dx_5:+.1f}) g={sh_g:+.5f} z={sh_z:.2f} | w_prox={np.round(w0_prox.mean(0),3).tolist()}", flush=True)

        if skip_a2:
            views_state["A2_v5"] = dict(views_state["A1_v6_eocf"])
            s5_raw_a2 = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="raw")[0]["ev"]

        # ---- 2) KRR_v5 ----
        st_a1 = views_state["A1_v6_eocf"]
        ll_krr = ll_krr_g = None
        if has_krr:
            sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t2_scorer(mouse, a1_raw_bundle[0], a1_raw_bundle[1], a1_raw_bundle[2], raw_1ch, ref_stats, device=device)
            V_blk_krr = sc_krr.estimate_trial_var_from_block(a1_raw_bundle[3])
            wait_for_free_vram(1.6)
            pred_krr = predict_shift_aligned_krr_loo(raw_1ch, st_a1["Y_emp_sessions"], a1_full_shifts, a1_s5_shift, st_a1["w0_prox"], st_a1["U"], st_a1["B"], ref_stats, lam=0.35, device=device)
            mu_krr = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_krr, st_a1["Y_emp_cur"]], W_inv=W_inv_krr)
            ll_krr = sc_krr.score_ll(st_a1["Y_s5_m"], mu_krr, V_query=V_blk_krr, n_trials=st_a1["n_trials"], kappa=0.30, use_calibration=True)
            ll_krr_g = sum(sc_krr.score_ll(st_a1["Y_s5_tr"][:, k], mu_krr, V_query=V_blk_krr, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(int(st_a1["n_trials"])))

        # ---- 3) C_v5 ----
        ll_contr = None
        if has_c:
            s5_fine = load_test_fine_blocks(mouse, "task2")[0]
            b24_s5_z, _, _ = zscore_session(s5_fine["b24"])
            aux_s5_z, _, _ = zscore_session(s5_fine["aux"])
            wait_for_free_vram(1.6)
            c_models = []
            for sd in range(cmeta["n_full"]):
                ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
                cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
                cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
            zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped(c_models, raw_1ch, g_map[2], b24_s5_z, aux_s5_z, dy=a1_s5_shift[0], dx=a1_s5_shift[1], sess_idx=None, device=device)
            for cm in c_models:
                del cm
            torch.cuda.empty_cache()
            ll_contr = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

        # ---- 4) D_white_gated_v6 (5 full seeds!) ----
        ll_dw = None
        if has_dw:
            dw_models = []
            P_y_dw, P_a_dw = None, None
            for sd in range(int(dwmeta["n_seeds"])):
                d_ck = torch.load(dw_dir / f"full_t2_seed_{sd}.pt", map_location="cpu", weights_only=False)
                if P_y_dw is None:
                    P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                dm.load_state_dict(d_ck["state_dict"]); dm.eval()
                dw_models.append(dm)
            V_s5_dw, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_s5_shift[0], a1_s5_shift[1], ref_stats=ref_stats, device=device)
            X_s5_dw = project_dwhite_features(a1_raw_bundle[4], aux_s5_z, P_y_dw, P_a_dw)
            _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_models, X_s5_dw, sess_idx=None, V_query=V_s5_dw, return_embs=True, device=device)
            for dm in dw_models:
                del dm
            torch.cuda.empty_cache()
            ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

        # ---- 5) FanoQP ----
        st_a2 = views_state["A2_v5"]
        ev_raw_tr_list = [ev_raw_a2[s] for s in range(4)]
        ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, st_a2["w0_prox"], pred_a2_raw_z=st_a2["pred_cur"])

        def fuse_now(use_mg: bool = False) -> np.ndarray:
            act_cnns = [vk for vk in active_cnn_keys]
            key = "ll_mg" if use_mg else "ll_cur"
            lls = [views_state[vk][key] for vk in act_cnns]
            ws = [W_V6_T2[vk] * 0.92 for vk in act_cnns]
            ts = [views_state[vk]["t_opt_g" if use_mg else "t_opt"] for vk in act_cnns]
            if has_krr:
                lls.append(ll_krr_g if use_mg else ll_krr); ws.append(W_V6_T2["KRR_v5"] * 0.92); ts.append(t_krr_g if use_mg else t_krr)
            if has_c:
                lls.append(ll_contr); ws.append(W_V6_T2["C_v5"] * 0.92); ts.append(t_contr)
            if has_dw:
                lls.append(ll_dw); ws.append(W_V6_T2["D_white_gated_v6"] * 0.92); ts.append(t_dw)
            lls.append(ll_qp); ws.append(0.08); ts.append(t_qp)
            return fuse_calibrated_lls(lls, ws, ts)

        ll_ens = fuse_now(use_mg=False)
        P0 = sinkhorn_log(ll_ens, temp=t_post_oof * 0.75, n_iters=40, device=device)
        print(f"  [{mouse}] Round-0 9-View v6: maxP={P0.max(1).mean():.4f} | >0.5={(P0.max(1)>0.5).sum()} | >0.8={(P0.max(1)>0.8).sum()}", flush=True)

        # ---- 6) 5-ROUND INTEGRATED 9-VIEW c1b JOINT MULTI-VIEW EM + mg49_au_t065_p15 ----
        lam_u_mouse = 2500.0 if mouse == "mice1" else 3500.0
        temp_schedule = tuple(t_post_oof * x for x in (2.2, 1.7, 1.35, 1.10, 0.90))
        for rd, t_em in enumerate(temp_schedule, start=1):
            t_r = time.time()
            is_last = (rd == len(temp_schedule))
            P_ens = sinkhorn_log(ll_ens, temp=float(t_em), n_iters=35, device=device)
            w_log = None
            for vk in list(views_state.keys()):
                vs = views_state[vk]
                if vk == "A2_v5" and skip_a2:
                    vs["pred_cur"] = views_state["A1_v6_eocf"]["pred_cur"].copy()
                    vs["W_u_cur"] = views_state["A1_v6_eocf"]["W_u_cur"].copy()
                    continue
                pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                if vs["kind"] == "v1pro":
                    for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                        wait_for_free_vram(1.4)
                        mg = m_c.to(device); cg = cf_c.to(device)
                        p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"])
                        mg.cpu(); del cg
                elif vs["kind"] == "pyramid":
                    for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                        wait_for_free_vram(1.5)
                        mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                        p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"])
                        mg.cpu(); del hfg, f16g
                else:
                    for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                        wait_for_free_vram(1.5)
                        mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                        p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"])
                        mg.cpu(); del hfg, f16g
                torch.cuda.empty_cache()

                Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_s5_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                if vk == "A1_v6_eocf":
                    w_log = np.round(W_u.mean(0), 3).tolist()
                if W_V6_T2[vk] > 0.0:
                    mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                    mw = mu_eb.astype(np.float64) @ vs["sc"].W
                    mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                    mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_s5_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u_mouse)
                    vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_s5_m"], mu_al, vs["V_blk"], n_trials=vs["n_trials"], kappa=0.30)
                    if is_last:
                        if vs["kind"] == "crossmouse":
                            pg = compute_v6_crossmouse_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["s5_shift"], shift_coords, batch_size=256, device=device)
                        else:
                            pg = _compute_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["s5_shift"], shift_coords, is_pyramid=(vs["kind"] == "pyramid"), batch_size=256, device=device)
                        vs["ll_mg"] = score_post_em_microgaze_multi_gpu(pg, shift_coords, mu_al, vs["Y_s5_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_cfg, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)["mg_sel"]
                        del pg

            if has_c:
                ll_contr = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c, sc_c, P_ens, mode="procrustes", lam=150.0)
            if has_dw:
                ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw, sc_dw, P_ens, mode="procrustes", lam=150.0)
            sa2 = views_state["A2_v5"]
            ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
            ll_ens = fuse_now(use_mg=False)
            P_chk = sinkhorn_log(ll_ens, temp=t_post_oof * 0.75, n_iters=40, device=device)
            print(f"  [{mouse}] EM Rd {rd}/5 ({time.time()-t_r:.1f}s): maxP={P_chk.max(1).mean():.4f} | >0.5={(P_chk.max(1)>0.5).sum()} | >0.8={(P_chk.max(1)>0.8).sum()} | A1_W={w_log}", flush=True)

        np.save(out_dir / f"t2_v6_ll_mean_{mouse}.npy", ll_ens.astype(np.float32))
        ll_final = fuse_now(use_mg=True)
        for vk in list(views_state.keys()):
            del views_state[vk]
        torch.cuda.empty_cache()

        t_dec_base = float(oof_em_temps[mouse][t_key])
        wait_for_free_vram(1.4)
        P_final = sinkhorn_log(ll_final, temp=t_dec_base * args.mbr_mult, n_iters=60, device=device)
        mbr_idx = mbr_select(P_final, O_dir, device=device)
        mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)
        np.save(out_dir / f"t2_v6_ll_ens_{mouse}.npy", ll_final.astype(np.float32))
        np.save(out_dir / f"t2_v6_P_final_{mouse}.npy", P_final.astype(np.float32))

        for r_i, sid in enumerate(s5_sample_ids):
            task2_preds_u8[sid] = mbr_u8[r_i]
        t2_diag[mouse] = {
            "t_post_oof": t_post_oof, "t_dec_base": t_dec_base, "t_key": t_key, "mbr_mult": args.mbr_mult,
            "grid": args.grid, "w_v6": W_V6_T2, "view_shifts": view_shifts_log,
            "mean_maxP_r0": float(P0.max(1).mean()), "mean_maxP_final": float(P_final.max(1).mean()),
            "n_gt05_final": int((P_final.max(1) > 0.5).sum()), "n_gt08_final": int((P_final.max(1) > 0.8).sum()),
            "unique_mbr": int(len(np.unique(mbr_idx))), "elapsed_s": float(time.time() - t_m),
        }
        print(f"  >>> [{mouse} FINAL V6] T_dec={t_dec_base*args.mbr_mult:.3f} | maxP={P_final.max(1).mean():.4f} | >0.5={(P_final.max(1)>0.5).sum()} | >0.8={(P_final.max(1)>0.8).sum()} | uniq={len(np.unique(mbr_idx))} <<<", flush=True)

    assert len(task2_preds_u8) == 5496
    ordered_imgs = np.stack([task2_preds_u8[f"test_task2_pic{i}"] for i in range(5496)], axis=0)
    assert ordered_imgs.dtype == np.uint8 and np.all((ordered_imgs == 0) | (ordered_imgs == 255))
    np.savez_compressed(out_dir / "preds_task2.npz", images=ordered_imgs)
    (out_dir / "task2_diagnostics_v6.json").write_text(json.dumps(t2_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 2 V6 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved {out_dir / 'preds_task2.npz'} <<<", flush=True)


if __name__ == "__main__":
    main()
