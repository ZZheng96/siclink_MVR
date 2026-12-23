"""Production v8 Day-7 Task 2 Pipeline (`prod_task2_v8.py`):
100% exact train-serve parity with `verify_v8_t2_all8_em.py`:
  1. Complete 10-View Integrated 5-Round `c1b` Joint Multi-View EM (`A1_v6_eocf, A5_v6_eocf, V7_CrossMouse_HiRes4,
     V6_CrossMouse, A3_v5, A4_v5, KRR_v5, C_v5, D_white_gated_v6 + 8% FanoQP-EM`) with native SwapGuard-clean
     `find_day_shift_v7` for `V7_CrossMouse_HiRes4` + `A1_v6_eocf` anchor for shared-frame views!
  2. Exact `A_U`-mapped `49-shift` (`+-3px, t=0.65, p=0.15`) Post-EM MicroGaze + `ptGain` across ALL 6 active CNN views!
  3. Optional In-EM GW-Guided Joint EM (`--in-em-lam`) + Post-EM Dual-Subspace (`rc12_ansc + rc12_pow75`) Free-Rotation
     Target-Own-Subspace Alignment (`--post-gw-lam`, `--post-gw-b {preB,emB}`) with strictly verified OOF temperatures!
  4. Exact Directed `O_dir` Binary MBR (`uint8` strictly `{0, 255}`)!

Writes strictly to `--out-dir` (default `/data/siclink/work/prod_v8/day7_t2_v8/`), leaving
`prod_v1/`, `prod_v5/`, `prod_v6/`, `prod_v7/`, `best_tasks/`, and all prior archives 100% UNTOUCHED!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    _compute_em_shift_preds_gpu,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk3_encoder_poc import (
    extract_v7_em_features,
    find_day_shift_v7,
    fit_v7_slot_c1b_em,
)
from exp_r8_t2_gw_and_transport import (
    build_unsupervised_signal_embedding,
    build_unsupervised_signal_subspace_4rep,
    sinkhorn_gpu_t,
)
from gabor_krr import build_mixed_kernel
from neural_decoder import NeuralVisualContrastiveNet, adapt_contrastive_embeddings_from_posterior
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_cross_day,
)
from prod_task2_v5 import fit_pooled_krr_v5_t2_scorer
from prod_train_v6 import project_dwhite_features
from prod_train_v8 import PROD_V8_DIR, load_v7cm_ckpt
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
from verify_v6_t2_all8_em import compute_v6_crossmouse_em_shift_preds_gpu
from verify_v8_t2_all8_em import (
    ALL_CNN_V8,
    CNN_V8_SPECS,
    W_V8_T2,
    _ckpt_path,
    _view_dir,
    build_rich_b_all,
    compute_dual_subspace_gw_potential,
    compute_v7cm_em_shift_preds_gpu,
    run_post_em_dual_gw,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-em-lam", type=float, default=1.25)
    ap.add_argument("--post-gw-lam", type=float, default=1.5)
    ap.add_argument("--post-gw-b", choices=["preB", "emB"], default="emB")
    ap.add_argument("--loo-ridge", action="store_true", help="Use exact Woodbury Leave-One-Out Ridge (H_jj=0, zero self-echo!)")
    ap.add_argument("--post-gw-ptgain", action="store_true", help="Use 4-trial marginal ptGain inside Post-EM Dual-Subspace GW")
    ap.add_argument("--mbr-mult", type=float, default=0.65)
    ap.add_argument("--out-dir", type=str, default=str(PROD_V8_DIR / "day7_t2_v8"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda:0"

    # Load strictly verified ALL-8 OOF temperatures from verify_v8_t2_all8_em.py!
    summary_p = PROD_V8_DIR / "t2_v8_all8_summary.json"
    assert summary_p.exists(), f"Missing {summary_p}; run verify_v8_t2_all8_em.py first!"
    v8_sum = json.loads(summary_p.read_text(encoding="utf-8"))
    base_tag = "v8_10v_inEM_GW" if args.in_em_lam > 0.0 else "v8_10v_noInEM"
    # Extract exact OOF unary temps (`t_unary`) & post-GW temps (`t_post`) from cached ALL-8 folds
    cv_cache_dir = PROD_V8_DIR / "t2_v8_cv"
    all_chars = np.arange(N_CHARS_TRAIN)
    ll_key = "ll_in_gw" if args.in_em_lam > 0.0 else "ll_no_gw"
    oof_t_unary = {}
    for m in ("mice1", "mice2"):
        ts_m = []
        for s in range(4):
            with np.load(cv_cache_dir / f"{m}_s{s+1}.npz", allow_pickle=False) as zc:
                ts_m.append(fit_global_temp_nll(zc[ll_key], all_chars, device=device))
        oof_t_unary[m] = float(np.mean(ts_m))

    bnm = f"{args.post_gw_b}_looptg" if (args.loo_ridge and args.post_gw_ptgain) else args.post_gw_b
    lam_s = f"{args.post_gw_lam:.2f}" if (args.post_gw_lam * 10) % 1 != 0 else f"{args.post_gw_lam:.1f}"
    vtag = f"{base_tag}_postGW_{bnm}_l{lam_s}"
    if args.post_gw_lam > 0.0:
        if vtag not in v8_sum["variants"]:
            raise KeyError(f"Missing calibrated OOF variant `{vtag}` in {summary_p}! Available: {sorted(v8_sum['variants'].keys())}")
        oof_t_dec = {
            "mice1": float(v8_sum["variants"][vtag]["oof_T_m1"]),
            "mice2": float(v8_sum["variants"][vtag]["oof_T_m2"]),
        }
    else:
        oof_t_dec = dict(oof_t_unary)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    wait_for_free_vram(1.8)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    shift_coords = GRID_49_3PX
    mg_cfg = [("mg_sel", list(range(len(GRID_49_3PX))), 0.65, 0.15)]
    act_cnns = [vk for vk in ALL_CNN_V8 if W_V8_T2[vk] > 0.0]

    task2_preds_u8 = {}
    t2_diag = {"config": vars(args), "oof_t_unary": oof_t_unary, "oof_t_dec": oof_t_dec, "mice": {}}

    for mouse in ("mice1", "mice2"):
        t_m = time.time()
        print(
            f"\n{'='*116}\nTASK 2 V8 PRODUCTION: {mouse.upper()} SESSION 5 "
            f"(10-View +V7CM + inEM_GW={args.in_em_lam} + PostGW({args.post_gw_b}, lam={args.post_gw_lam}) + Exact O_dir)\n{'='*116}",
            flush=True,
        )
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        kmeta = json.loads((krr_dir / "done_v5.json").read_text())
        cmeta = json.loads((c_dir / "done_v5.json").read_text())
        dwmeta = json.loads((dw_dir / "done_v6.json").read_text())
        t_krr, t_krr_g = float(kmeta["T_opt_t2"]), float(kmeta["T_opt_t2_ptgain"])
        t_contr, t_dw = float(cmeta["T_opt_t2"]), float(dwmeta["T_opt_t2"])

        ev_raw_a2, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        qp_oof_map, qp_oof_ts = {}, []
        for s_i in range(4):
            tr_ss = [os for os in range(4) if os != s_i]
            with np.load(a2_dir / f"loso_t2_meta_s{s_i+1}.npz", allow_pickle=False) as z:
                ll_qp_s = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s_i], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
            qp_oof_map[s_i] = ll_qp_s
            qp_oof_ts.append(fit_global_temp_nll(ll_qp_s, all_chars, device=device))
        t_qp = float(np.mean(qp_oof_ts))

        # Strict 4-session OOF T_post_oof for 10-view Round-0 ensemble
        t_post_list = []
        for s_i in range(4):
            lls, ws, ts = [], [], []
            for spec in CNN_V8_SPECS:
                vk = spec["key"]
                if W_V8_T2[vk] <= 0.0:
                    continue
                vd = _view_dir(spec, mouse)
                _, ex = load_scorer(vd / "calib_t2.npz")
                lls.append(np.load(vd / f"oof_T2_s{s_i+1}.npy"))
                ws.append(W_V8_T2[vk] * 0.92)
                ts.append(float(ex["T_opt"]))
            lls += [np.load(krr_dir / f"oof_T2_s{s_i+1}.npy"), np.load(c_dir / f"oof_T2_s{s_i+1}.npy"), np.load(dw_dir / f"oof_T2_s{s_i+1}.npy"), qp_oof_map[s_i]]
            ws += [W_V8_T2["KRR_v5"] * 0.92, W_V8_T2["C_v5"] * 0.92, W_V8_T2["D_white_gated_v6"] * 0.92, 0.08]
            ts += [t_krr, t_contr, t_dw, t_qp]
            t_post_list.append(fit_global_temp_nll(fuse_calibrated_lls(lls, ws, ts), all_chars, device=device))
        t_post_oof = float(np.mean(t_post_list))
        print(f"  [{mouse}] Strict 4-Sess OOF T_post_oof={t_post_oof:.3f} | T_unary_oof={oof_t_unary[mouse]:.4f} | T_dec_oof={oof_t_dec[mouse]:.4f}", flush=True)

        # ---- 1) Prepare ALL 7 CNN Views (A5, A2, A1 first so A1 anchors shared-frame views; V7CM runs native find_day_shift_v7!) ----
        views_state = {}
        s5_sample_ids = None
        a1_raw_bundle, s5_raw_a2 = None, None
        a1_s5_shift, a1_s5_gain, a1_full_shifts = (0.0, 0.0), 0.0, None
        fallback_shift, fallback_gain, fallback_z = (0.0, 0.0), 0.0, 0.0
        view_shifts_log = {}
        Y_tr_a_list, Y_s5_4a, Y_s5_4p = None, None, None

        ordered_specs = sorted(
            CNN_V8_SPECS,
            key=lambda s: (0 if s["key"] == "A5_v6_eocf" else (1 if s["key"] == "A2_v5" else (2 if s["key"] == "A1_v6_eocf" else (3 if s["key"] == "V7_CrossMouse_HiRes4" else 4)))),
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
                Y_tr_a_list = Y_tr_list
                Y_s5_4a = Y_s5_tr
            if vk == "A5_v6_eocf":
                Y_s5_4p = Y_s5_tr

            wait_for_free_vram(1.6)
            if spec["kind"] == "v1pro":
                gmod = g_map[spec["gabor_scales"]]
                models = [load_v5_v1_checkpoint(_ckpt_path(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            elif spec["kind"] == "pyramid":
                gmod = g_map[spec["gabor_scales"]]
                models = [load_v5_pyramid_checkpoint(_ckpt_path(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            elif spec["kind"] == "crossmouse":
                gmod = None
                models = [load_v6_crossmouse_ckpt(_ckpt_path(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            else:
                gmod = None
                models = [load_v7cm_ckpt(_ckpt_path(spec, mouse, f"full_joint_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_full"])]

            inv_std_sh = 1.0 / np.sqrt(np.maximum(V_blk / n_tr, 1e-5))
            if spec["kind"] in ("v1pro", "pyramid") and spec["gabor_scales"] == 2:
                wait_for_free_vram(1.6)
                dy_5, dx_5, sh_g, sh_z = find_day_shift_v5(models, raw_1ch, gmod, Y_s5_m, sc_t2.W, inv_std_sh, max_shift=7, is_pyramid=(spec["kind"] == "pyramid"), device=device, return_z=True)
                if float(sh_g) > 0.0 and float(sh_z) > fallback_z:
                    fallback_shift, fallback_gain, fallback_z = (float(dy_5), float(dx_5)), float(sh_g), float(sh_z)
                elif float(sh_g) == 0.0 and fallback_gain > 0.0:
                    dy_5, dx_5 = fallback_shift
                if vk == "A1_v6_eocf":
                    a1_s5_shift = (float(dy_5), float(dx_5))
                    a1_s5_gain = float(sh_g) if float(sh_g) > 0.0 else fallback_gain
            elif spec["kind"] == "v7cm":
                wait_for_free_vram(1.6)
                dy_5, dx_5, sh_g, sh_z = find_day_shift_v7(models[0], mouse, raw_1ch, fe_dog, Y_s5_m, sc_t2.W, inv_std_sh, max_shift=7, device=device, return_z=True)
                if float(sh_g) == 0.0 and a1_s5_gain > 0.0:
                    dy_5, dx_5 = a1_s5_shift
                    sh_g = a1_s5_gain
            else:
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
            elif spec["kind"] == "crossmouse":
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
            else:  # v7cm
                v7_cpu = []
                pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                for m in models:
                    fg = extract_v7_em_features(m, mouse, raw_1ch, fe_dog, dy_5, dx_5, tta=True, batch_size=256, device=device)
                    with torch.inference_mode():
                        ro = m.readouts[mouse]
                        mu, sig, rho = ro.get_rf_params(d_mu=None)
                        g16 = ro._gaussian_masks(mu, sig, rho, 16)
                        if ro.use_surround:
                            mu2 = (mu + 0.35 * torch.tanh(ro.raw_dmu2)).clamp(-0.96, 0.96)
                            sig2 = (F.softplus(ro.raw_sig2) + 0.08).clamp(max=1.4)
                            sp16 = g16 + ro.surr_w[:, None] * ro._gaussian_masks(mu2, sig2, rho, 16)
                        else:
                            sp16 = g16
                        if ro.use_sp_resid:
                            sp16 = sp16 + ro.sp16_resid
                        hc = torch.einsum("ncp,up->nuc", fg["f16"], sp16)
                        z = torch.einsum("nuc,ucr->nur", hc, ro.feat_w) + torch.einsum("nukc,ukcr->nur", fg["h64"], ro.sub64_w) + torch.einsum("nukc,ukcr->nur", fg["h32"], ro.sub32_w)
                        y = torch.einsum("nur,urb->nub", z, ro.temp_basis[None] + ro.temp_delta) + ro.shared_bias[None]
                        pred0 += y.reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models)
                    v7_cpu.append({k: (v.cpu() if v is not None else None) for k, v in fg.items()})
                    del fg
                extra_f = {"v7_feats_cpu": v7_cpu}

            W_inv = np.linalg.inv(sc_t2.W)
            mu0 = apply_eb_weights(sc_t2.W, W_eb, [pred0, Y_emp0], W_inv=W_inv)
            ll0 = sc_t2.score_ll(Y_s5_m, mu0, V_query=V_blk, n_trials=n_tr, kappa=0.30, use_calibration=True)
            views_state[vk] = {
                "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "s5_shift": (float(dy_5), float(dx_5)),
                "U": U, "B": B, "D": D, "sc": sc_t2, "W_inv": W_inv, "W_eb": W_eb, "W_full": W_full,
                "t_opt": t_opt, "t_opt_g": t_opt_g, "w0_prox": w0_prox, "W_u_cur": w0_prox.copy(),
                "Y_s5_tr": Y_s5_tr, "Y_s5_m": Y_s5_m, "V_blk": V_blk, "n_trials": n_tr,
                "Y_emp_sessions": Y_emp_s, "Y_emp_cur": Y_emp0, "pred0": pred0, "pred_cur": pred0,
                "models_cpu": [m.cpu() for m in models], "em_states": [None] * len(models),
                "ll_cur": ll0, "ll_mg": ll0, **extra_f,
            }
            torch.cuda.empty_cache()
            print(f"  [{mouse}] {vk:20s}: s5_shift=({dy_5:+.1f},{dx_5:+.1f}) g={sh_g:+.5f} z={sh_z:.2f} | w_prox={np.round(w0_prox.mean(0),3).tolist()}", flush=True)

        # ---- 2) Build Dual Unsupervised Target-Own Subspaces (ansc + pow75) + B_emp16 + B_vis ----
        st_a1 = views_state["A1_v6_eocf"]
        Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_s5_4a, alpha=0.45, max_rank=160, device=device)
        Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_s5_4p, alpha=0.45, max_rank=160, device=device)
        Z_pairs = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]
        Y_tr_16a = np.concatenate([y.reshape(N_CHARS_TRAIN, 4, st_a1["D"]) for y in Y_tr_a_list], axis=1)
        B_emp16, _ = build_unsupervised_signal_embedding(Y_tr_16a, alpha=0.45, max_rank=128, device=device)
        X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_s5_shift[0], a1_s5_shift[1], ref_stats=ref_stats, device=device)
        K_vis = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
        ev_k, V_k = torch.linalg.eigh(torch.as_tensor(K_vis, dtype=torch.float32, device=device))
        ord_k = torch.argsort(ev_k.clamp_min(0.0), descending=True)[:160]
        B_vis = V_k[:, ord_k] * torch.sqrt(ev_k.clamp_min(0.0)[ord_k])[None, :]
        B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
        B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)
        del ev_k, V_k
        B_all_pre = build_rich_b_all([views_state[vk]["pred0"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp16, B_vis, device=device)
        BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
        chol_pre = torch.linalg.cholesky(BtB_pre)

        # ---- 3) KRR_v5, C_v5, D_white_v6, FanoQP ----
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t2_scorer(mouse, a1_raw_bundle[0], a1_raw_bundle[1], a1_raw_bundle[2], raw_1ch, ref_stats, device=device)
        V_blk_krr = sc_krr.estimate_trial_var_from_block(a1_raw_bundle[3])
        pred_krr = predict_shift_aligned_krr_loo(raw_1ch, st_a1["Y_emp_sessions"], a1_full_shifts, a1_s5_shift, st_a1["w0_prox"], st_a1["U"], st_a1["B"], ref_stats, lam=0.35, device=device)
        mu_krr = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_krr, st_a1["Y_emp_cur"]], W_inv=W_inv_krr)
        ll_krr = sc_krr.score_ll(st_a1["Y_s5_m"], mu_krr, V_query=V_blk_krr, n_trials=st_a1["n_trials"], kappa=0.30, use_calibration=True)
        ll_krr_g = sum(sc_krr.score_ll(st_a1["Y_s5_tr"][:, k], mu_krr, V_query=V_blk_krr, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(int(st_a1["n_trials"])))

        s5_fine = load_test_fine_blocks(mouse, "task2")[0]
        b24_s5_z, _, _ = zscore_session(s5_fine["b24"])
        aux_s5_z, _, _ = zscore_session(s5_fine["aux"])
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

        dw_models, P_y_dw, P_a_dw = [], None, None
        for sd in range(int(dwmeta["n_seeds"])):
            d_ck = torch.load(dw_dir / f"full_t2_seed_{sd}.pt", map_location="cpu", weights_only=False)
            if P_y_dw is None:
                P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
            dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
            dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_models.append(dm)
        X_s5_dw = project_dwhite_features(a1_raw_bundle[4], aux_s5_z, P_y_dw, P_a_dw)
        _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_models, X_s5_dw, sess_idx=None, V_query=X_vis, return_embs=True, device=device)
        for dm in dw_models:
            del dm
        torch.cuda.empty_cache()
        ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

        st_a2 = views_state["A2_v5"]
        ev_raw_tr_list = [ev_raw_a2[s] for s in range(4)]
        ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, st_a2["w0_prox"], pred_a2_raw_z=st_a2["pred_cur"])

        def fuse_now(use_mg: bool = False) -> np.ndarray:
            key = "ll_mg" if use_mg else "ll_cur"
            lls = [views_state[vk][key] for vk in act_cnns] + [ll_krr_g if use_mg else ll_krr, ll_contr, ll_dw, ll_qp]
            ws = [W_V8_T2[vk] * 0.92 for vk in act_cnns] + [W_V8_T2["KRR_v5"] * 0.92, W_V8_T2["C_v5"] * 0.92, W_V8_T2["D_white_gated_v6"] * 0.92, 0.08]
            ts = [views_state[vk]["t_opt_g" if use_mg else "t_opt"] for vk in act_cnns] + [t_krr_g if use_mg else t_krr, t_contr, t_dw, t_qp]
            return fuse_calibrated_lls(lls, ws, ts)

        ll_ens = fuse_now(use_mg=False)
        P0 = sinkhorn_log(ll_ens, temp=t_post_oof * 0.75, n_iters=40, device=device)
        print(f"  [{mouse}] Round-0 10-View v8: maxP={P0.max(1).mean():.4f} | >0.5={(P0.max(1)>0.5).sum()} | >0.8={(P0.max(1)>0.8).sum()}", flush=True)

        # ---- 4) 5-ROUND INTEGRATED 10-VIEW c1b JOINT MULTI-VIEW EM (+ optional In-EM GW) + mg49_au ----
        lam_u_mouse = 2500.0 if mouse == "mice1" else 3500.0
        for rd, mult in enumerate((2.2, 1.7, 1.35, 1.10, 0.90), start=1):
            t_r = time.time()
            is_last = (rd == 5)
            if args.in_em_lam > 0.0 and rd >= 2:
                L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_post_oof, 1e-6)
                P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_pairs, B_all_pre, chol_pre, use_ptgain=False)
                P_ens = sinkhorn_gpu_t(L_t + float(args.in_em_lam) * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                del L_t, P_pre, Q_gw
            else:
                P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)

            w_log = None
            for vk in ALL_CNN_V8:
                vs = views_state[vk]
                pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                if vs["kind"] == "v1pro":
                    for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                        mg = m_c.to(device); cg = cf_c.to(device)
                        p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del cg
                elif vs["kind"] == "pyramid":
                    for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                        mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                        p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                elif vs["kind"] == "crossmouse":
                    for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                        mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                        p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                else:  # v7cm
                    for i, (m_c, f_c) in enumerate(zip(vs["models_cpu"], vs["v7_feats_cpu"])):
                        mg = m_c.to(device)
                        fg = {k: (v.to(device) if v is not None else None) for k, v in f_c.items()}
                        p_i, vs["em_states"][i] = fit_v7_slot_c1b_em(mg, mouse, fg, vs["Y_s5_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                        pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del fg
                torch.cuda.empty_cache()

                Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_s5_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                if vk == "A1_v6_eocf":
                    w_log = np.round(W_u.mean(0), 3).tolist()
                if W_V8_T2[vk] > 0.0:
                    mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                    mw = mu_eb.astype(np.float64) @ vs["sc"].W
                    mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                    mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_s5_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u_mouse)
                    vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_s5_m"], mu_al, vs["V_blk"], n_trials=vs["n_trials"], kappa=0.30)
                    if is_last:
                        if vs["kind"] == "v7cm":
                            pg = compute_v7cm_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["s5_shift"], shift_coords, batch_size=256, device=device)
                        elif vs["kind"] == "crossmouse":
                            pg = compute_v6_crossmouse_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["s5_shift"], shift_coords, batch_size=256, device=device)
                        else:
                            pg = _compute_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["s5_shift"], shift_coords, is_pyramid=(vs["kind"] == "pyramid"), batch_size=256, device=device)
                        vs["ll_mg"] = score_post_em_microgaze_multi_gpu(pg, shift_coords, mu_al, vs["Y_s5_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_cfg, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)["mg_sel"]
                        del pg

            ll_contr = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c, sc_c, P_ens, mode="procrustes", lam=150.0)
            ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw, sc_dw, P_ens, mode="procrustes", lam=150.0)
            sa2 = views_state["A2_v5"]
            ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
            ll_ens = fuse_now(use_mg=False)
            P_chk = sinkhorn_log(ll_ens, temp=t_post_oof * 0.75, n_iters=40, device=device)
            print(f"  [{mouse}] EM Rd {rd}/5 ({time.time()-t_r:.1f}s): maxP={P_chk.max(1).mean():.4f} | >0.5={(P_chk.max(1)>0.5).sum()} | >0.8={(P_chk.max(1)>0.8).sum()} | A1_W={w_log}", flush=True)

        ll_unary = fuse_now(use_mg=True)
        B_all_em = build_rich_b_all([views_state[vk]["pred_cur"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp16, B_vis, device=device)
        B_use = B_all_em if args.post_gw_b == "emB" else B_all_pre
        for vk in list(views_state.keys()):
            del views_state[vk]
        torch.cuda.empty_cache()

        # ---- 5) Post-EM Dual-Subspace Free-Rotation Target-Own-Subspace Alignment ----
        np.save(out_dir / f"t2_v8_B_use_{mouse}.npy", B_use.cpu().numpy().astype(np.float32))
        if args.post_gw_lam > 0.0:
            ll_final = run_post_em_dual_gw(
                ll_unary, oof_t_unary[mouse], Z_pairs, B_use,
                lam_gw=float(args.post_gw_lam), ridge=20.0, n_steps=8, eta=0.45,
                use_ptgain=bool(args.post_gw_ptgain), loo_ridge=bool(args.loo_ridge),
                sink_mult=0.65, device=device,
            )
        else:
            ll_final = ll_unary.astype(np.float32)

        t_dec_base = float(oof_t_dec[mouse])
        P_cal = sinkhorn_log(ll_final, temp=t_dec_base, n_iters=60, device=device)
        H_cal = float(-(P_cal * np.log2(np.maximum(P_cal, 1e-12))).sum(axis=1).mean())
        P_final = sinkhorn_log(ll_final, temp=t_dec_base * args.mbr_mult, n_iters=60, device=device)
        mbr_idx = mbr_select(P_final, O_dir, device=device)
        mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)
        np.save(out_dir / f"t2_v8_ll_unary_{mouse}.npy", ll_unary.astype(np.float32))
        np.save(out_dir / f"t2_v8_ll_final_{mouse}.npy", ll_final.astype(np.float32))
        np.save(out_dir / f"t2_v8_P_final_{mouse}.npy", P_final.astype(np.float32))

        for r_i, sid in enumerate(s5_sample_ids):
            task2_preds_u8[sid] = mbr_u8[r_i]
        t2_diag["mice"][mouse] = {
            "t_post_oof": t_post_oof, "t_unary_oof": oof_t_unary[mouse], "t_dec_base": t_dec_base,
            "H_cal_bits": round(H_cal, 4), "view_shifts": view_shifts_log,
            "mean_maxP_r0": float(P0.max(1).mean()), "mean_maxP_final": float(P_final.max(1).mean()),
            "n_gt05_final": int((P_final.max(1) > 0.5).sum()), "n_gt08_final": int((P_final.max(1) > 0.8).sum()),
            "unique_mbr": int(len(np.unique(mbr_idx))), "elapsed_s": float(time.time() - t_m),
        }
        print(
            f"  >>> [{mouse} FINAL V8] T_dec={t_dec_base*args.mbr_mult:.4f} | H_cal={H_cal:.3f}b | maxP={P_final.max(1).mean():.4f} "
            f"| >0.5={(P_final.max(1)>0.5).sum()} | >0.8={(P_final.max(1)>0.8).sum()} | uniq={len(np.unique(mbr_idx))} <<<",
            flush=True,
        )
        del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, Z_pairs, B_emp16, B_vis, B_all_pre, B_all_em, BtB_pre, chol_pre
        torch.cuda.empty_cache()

    assert len(task2_preds_u8) == 5496
    ordered_imgs = np.stack([task2_preds_u8[f"test_task2_pic{i}"] for i in range(5496)], axis=0)
    assert ordered_imgs.dtype == np.uint8 and np.all((ordered_imgs == 0) | (ordered_imgs == 255))
    np.savez_compressed(out_dir / "preds_task2.npz", images=ordered_imgs)
    (out_dir / "task2_diagnostics_v8.json").write_text(json.dumps(t2_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 2 V8 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved {out_dir / 'preds_task2.npz'} <<<", flush=True)


if __name__ == "__main__":
    main()
