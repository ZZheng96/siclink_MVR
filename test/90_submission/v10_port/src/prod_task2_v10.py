"""Production v10 Day-7 Task 2 Pipeline (`prod_task2_v10.py`):
100% exact train-serve parity with `verify_v10_t2_all8_em.py`:
  1. 5-Seed Triple-`NeuroCLIP` (`nc_ansc` + `nc_pow75` + `nc_cm`, pure zero-shot `MG49`) integrated BOTH:
     - Inside 5-round `SupEM_Aff6` Joint EM (`--w-nc-em`, exact In-EM Woodbury LOO-Ridge + 4-trial `ptGain` + `--in-em-bnc` `B_nc_vis`), AND
     - Pre-PostGW fusion (`--w-nc-final`) + Post-EM exact Woodbury LOO-Ridge / KRR GW ($H_{jj}^{\text{LOO}} \equiv 0$) + 4-trial `ptGain` + `--post-bnc` `B_nc_vis`!
  2. Multi-seed `V8C_A5Core_HiRes4` (`n_full=4`, `--use-v8c`) alongside the verified 10-view `v8` bank (`A1_v6, A5_v6, V7CM, V6CM, A3_v5, A4_v5, KRR_v5, C_v5, D_white_v6 + 8% FanoQP-EM`).
  3. Live gated 6-DOF Screen-Plane Affine check (`z_gate=2.5`, 0/8 null FP) on blind `session5`.
  4. Strictly calibrated 4-session OOF temperatures loaded directly from verified `t2_v10_all8_summary.json` (`T_ratio == 1.000`).
  5. Exact Directed `O_dir` Binary MBR (`uint8` strictly `{0, 255}`, `gray == 0`) + full diagnostics vs live `v6.1` and staged `v8.1`.

Writes strictly to `--out-dir` (default `/data/siclink/work/prod_v10/day7_t2_v10/`), leaving
`prod_v1/`..`prod_v9/`, `best_tasks/`, and all prior archives 100% UNTOUCHED!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk3_encoder_poc import find_day_shift_v7, fit_v7_slot_c1b_em
from exp_r8_t2_gw_and_transport import (
    build_unsupervised_signal_embedding,
    build_unsupervised_signal_subspace_4rep,
    sinkhorn_gpu_t,
    warp_raw_affine6_bicubic,
)
from exp_r9_neuroclip_poc import NeuroCLIPNet, make_dual_channel_neural
from exp_r9_t2_super_em import (
    compute_em_shift_preds_affine6_gpu,
    detect_affine6_gated,
    extract_cnn_feats_affine6_tta,
)
from exp_r10_neuroclip_v2_poc import (
    CM_DIR,
    POW75_DIR,
    PROD_V10_DIR,
    NeuroCLIPCrossMouseNet,
    NeuroCLIPPow75Net,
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
from prod_train_v10 import ANSC_DIR, MG_CFGS_PROD, load_v8c_ckpt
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
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
)
from verify_v8_t2_all8_em import (
    CNN_V8_SPECS,
    W_V8_T2,
    build_rich_b_all,
    compute_dual_subspace_gw_potential,
)
from verify_v10_t2_all8_em import (
    CNN_V10_SPECS,
    NC_DIRS,
    NC_FAMS,
    W_V10_T2,
    _ckpt_path_v10,
    _run_post_gw_dispatch,
    _view_dir_v10,
    augment_b_with_nc,
    build_nc_neural_subspace_4rep,
    build_nc_vis_basis,
    score_neuroclip_microgaze_affine6_gpu,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-section", type=str, default="stage3_eval")
    ap.add_argument("--variant", type=str, required=True, help="Exact verified variant key in t2_v10_all8_summary.json")
    ap.add_argument("--w-nc-final", type=float, default=-1.0, help="Pre-PostGW Triple-NC weight (<0 loads best_fixed['w'])")
    ap.add_argument("--post-gw-lam", type=float, default=-1.0, help="Post-EM GW lambda (<0 loads best_fixed['lam'])")
    ap.add_argument("--use-v8c", action="store_true", help="Include 4-seed V8C_A5Core_HiRes4 (11-view bank)")
    ap.add_argument("--w-nc-em", type=float, default=0.25, help="In-EM Triple-NC weight (0.0 disables In-EM NC)")
    ap.add_argument("--in-em-lam", type=float, default=1.25)
    ap.add_argument("--in-em-bnc", type=float, default=0.55)
    ap.add_argument("--post-bnc", type=float, default=0.55)
    ap.add_argument("--use-z-nc", action="store_true")
    ap.add_argument("--gw-mode", type=str, default="loo_r20", choices=["loo_r20", "par_krr_w0.15_rk4", "par_krr_w0.20_rk8", "joint_krr_g0.30_r20"])
    ap.add_argument("--mg-key", type=str, default="mg49_t05", choices=["tta9", "mg49_t05", "mg49_t10"])
    ap.add_argument("--no-affine6", action="store_true", help="Disable live gated 6-DOF affine check")
    ap.add_argument("--z-gate", type=float, default=2.5)
    ap.add_argument("--n-nc-seeds", type=int, default=5)
    ap.add_argument("--mbr-mult", type=float, default=0.65)
    ap.add_argument("--out-dir", type=str, default=str(PROD_V10_DIR / "day7_t2_v10"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda:0"
    all_chars = np.arange(N_CHARS_TRAIN)

    # Load strictly verified ALL-8 OOF calibration from verify_v10_t2_all8_em.py!
    summary_p = PROD_V10_DIR / "t2_v10_all8_summary.json"
    assert summary_p.exists(), f"Missing {summary_p}; run verify_v10_t2_all8_em.py first!"
    v10_sum = json.loads(summary_p.read_text(encoding="utf-8"))
    sect = v10_sum[args.summary_section]
    assert args.variant in sect, f"Variant `{args.variant}` not found in {args.summary_section}: {sorted(sect.keys())}"
    vrec = sect[args.variant]

    w_nc_final = float(vrec["best_fixed"]["w"]) if args.w_nc_final < 0.0 else float(args.w_nc_final)
    post_gw_lam = float(vrec["best_fixed"]["lam"]) if args.post_gw_lam < 0.0 else float(args.post_gw_lam)
    fkey = f"w{w_nc_final:.2f}_l{post_gw_lam:.2f}"
    assert fkey in vrec["fixed_table"], f"Missing calibrated `{fkey}` in `{args.variant}` fixed_table! Available: {sorted(vrec['fixed_table'].keys())}"
    cal_row = vrec["fixed_table"][fkey]

    oof_T_base = {"mice1": float(cal_row["oof_T_base_m1"]), "mice2": float(cal_row["oof_T_base_m2"])}
    oof_T_nc = {"mice1": float(cal_row["oof_T_nc_m1"]), "mice2": float(cal_row["oof_T_nc_m2"])}
    oof_T_unary = {"mice1": float(cal_row["oof_T_unary_m1"]), "mice2": float(cal_row["oof_T_unary_m2"])}
    oof_T_dec = {"mice1": float(cal_row["oof_T_dec_m1"]), "mice2": float(cal_row["oof_T_dec_m2"])}
    oof_T_nc_fams = {"mice1": cal_row["oof_T_nc_fams_m1"], "mice2": cal_row["oof_T_nc_fams_m2"]}

    # Cross-assert exact T_ratio == 1.000 parity against each NeuroCLIP family's calib_t2.json!
    for fam in NC_FAMS:
        cal_fam = json.loads((NC_DIRS[fam] / "calib_t2.json").read_text(encoding="utf-8"))
        for m in ("mice1", "mice2"):
            t_json = float(cal_fam["mice"][m][args.mg_key]["mean"])
            t_sum = float(oof_T_nc_fams[m][fam])
            assert abs(t_json - t_sum) < 1e-3, f"NC {fam}/{m} calib mismatch: json={t_json} vs sum={t_sum}"
    print(f"[CALIB PARITY PASS] Variant={args.variant} ({fkey}) | CV ALL8={cal_row['ALL8']:.3f} Nested={vrec['nested']['ALL8']:.3f}", flush=True)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    wait_for_free_vram(2.0)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    specs = CNN_V10_SPECS if args.use_v8c else CNN_V8_SPECS
    w_map = W_V10_T2 if args.use_v8c else W_V8_T2
    all_cnns = [s["key"] for s in specs]
    act_cnns = [vk for vk in all_cnns if w_map[vk] > 0.0]
    shift_coords = GRID_49_3PX
    mg_cfg = [("mg_sel", list(range(len(GRID_49_3PX))), 0.65, 0.15)]

    task2_preds_u8 = {}
    t2_diag = {
        "config": {**vars(args), "resolved_w_nc_final": w_nc_final, "resolved_post_gw_lam": post_gw_lam, "cv_ref": cal_row},
        "oof_T_base": oof_T_base, "oof_T_nc": oof_T_nc, "oof_T_unary": oof_T_unary, "oof_T_dec": oof_T_dec,
        "mice": {},
    }

    for mouse in ("mice1", "mice2"):
        t_m = time.time()
        print(
            f"\n{'='*118}\nTASK 2 V10 PRODUCTION: {mouse.upper()} SESSION 5 "
            f"(use_v8c={args.use_v8c}, w_nc_em={args.w_nc_em}, w_nc_final={w_nc_final:.2f}, "
            f"inEM_LOO={args.in_em_lam}, postGW={args.gw_mode}(l={post_gw_lam:.2f}, bnc={args.post_bnc}, znc={args.use_z_nc}))\n{'='*118}",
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

        # Build exact 4-session OOF Round-0 base & base+NC temperatures (100% matched to verify_v10_t2_all8_em.py!)
        nc_oof_fams = {fam: [np.load(NC_DIRS[fam] / f"oof_T2_{mouse}_s{s_i+1}_{args.mg_key}.npy").astype(np.float32) for s_i in range(4)] for fam in NC_FAMS}
        nc_oof_triple = []
        for s_i in range(4):
            cjs = [j for j in range(4) if j != s_i]
            ts_f = [float(np.mean([fit_global_temp_nll(nc_oof_fams[fam][j], all_chars, device=device) for j in cjs])) for fam in NC_FAMS]
            nc_oof_triple.append(fuse_calibrated_lls([nc_oof_fams[fam][s_i] for fam in NC_FAMS], [1 / 3, 1 / 3, 1 / 3], ts_f))
        t_nc_r0_oof = float(np.mean([fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_oof_triple]))

        ll_b_oof_list, t_b_r0_list = [], []
        for s_i in range(4):
            lls, ws, ts = [], [], []
            for spec in specs:
                vk = spec["key"]
                if w_map[vk] <= 0.0:
                    continue
                vd = _view_dir_v10(spec, mouse)
                _, ex = load_scorer(vd / "calib_t2.npz")
                lls.append(np.load(vd / f"oof_T2_s{s_i+1}.npy"))
                ws.append(w_map[vk] * 0.92)
                ts.append(float(ex["T_opt"]))
            lls += [np.load(krr_dir / f"oof_T2_s{s_i+1}.npy"), np.load(c_dir / f"oof_T2_s{s_i+1}.npy"), np.load(dw_dir / f"oof_T2_s{s_i+1}.npy"), qp_oof_map[s_i]]
            ws += [w_map["KRR_v5"] * 0.92, w_map["C_v5"] * 0.92, w_map["D_white_gated_v6"] * 0.92, 0.08]
            ts += [t_krr, t_contr, t_dw, t_qp]
            ll_b_s = fuse_calibrated_lls(lls, ws, ts)
            ll_b_oof_list.append(ll_b_s)
            t_b_r0_list.append(fit_global_temp_nll(ll_b_s, all_chars, device=device))
        t_base_r0_oof = float(np.mean(t_b_r0_list))
        if args.w_nc_em > 0.0:
            t_ens_r0_oof = float(np.mean([
                fit_global_temp_nll(fuse_calibrated_lls([ll_b_oof_list[s_i], nc_oof_triple[s_i]], [1.0 - args.w_nc_em, args.w_nc_em], [t_base_r0_oof, t_nc_r0_oof]), all_chars, device=device)
                for s_i in range(4)
            ]))
        else:
            t_ens_r0_oof = t_base_r0_oof
        print(
            f"  [{mouse}] Strict 4-Sess OOF: T_base_r0={t_base_r0_oof:.4f}, T_nc_r0={t_nc_r0_oof:.4f}, "
            f"T_ens_r0={t_ens_r0_oof:.4f} | T_base={oof_T_base[mouse]:.4f}, T_nc={oof_T_nc[mouse]:.4f}, "
            f"T_unary={oof_T_unary[mouse]:.4f}, T_dec={oof_T_dec[mouse]:.4f}",
            flush=True,
        )

        # ---- 1) Detect 2-DOF shifts (A5, A2, A1 first) + Live Gated 6-DOF Affine Check on A1_v6_eocf! ----
        views_state = {}
        s5_sample_ids = None
        a1_raw_bundle, s5_raw_a2 = None, None
        a1_s5_shift, a1_s5_gain, a1_full_shifts = (0.0, 0.0), 0.0, None
        fallback_shift, fallback_gain, fallback_z = (0.0, 0.0), 0.0, 0.0
        view_shifts_log = {}
        Y_tr_a_list, Y_s5_4a, Y_s5_4p = None, None, None
        Y_s5_a_4d, Y_s5_p_4d = None, None
        s5_aff_rec = {"best_cfg": [1.0, 0.0, 0.0], "used_cfg": [1.0, 0.0, 0.0], "z_real": 0.0, "z_ext_null": 0.0, "trig": False}

        # Run A1_v6_eocf first to detect shift & gated 6-DOF affine BEFORE extracting any CNN features!
        ordered_specs = sorted(
            specs,
            key=lambda s: (
                0 if s["key"] == "A5_v6_eocf" else (
                    1 if s["key"] == "A2_v5" else (
                        2 if s["key"] == "A1_v6_eocf" else (
                            3 if s["key"] in ("V7_CrossMouse_HiRes4", "V8C_A5Core_HiRes4") else 4
                        )
                    )
                )
            ),
        )
        # Pass 1a: detect 2-DOF shifts + gated 6-DOF affine on A1_v6_eocf (before extracting features so ALL views share the exact same affine!)
        preloaded_meta = {}
        for spec in ordered_specs:
            vk = spec["key"]; vd = _view_dir_v10(spec, mouse)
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
                Y_s5_a_4d = Y_s5
            if vk == "A5_v6_eocf":
                Y_s5_4p = Y_s5_tr
                Y_s5_p_4d = Y_s5

            wait_for_free_vram(1.6)
            if spec["kind"] == "v1pro":
                gmod = g_map[spec["gabor_scales"]]
                models = [load_v5_v1_checkpoint(_ckpt_path_v10(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            elif spec["kind"] == "pyramid":
                gmod = g_map[spec["gabor_scales"]]
                models = [load_v5_pyramid_checkpoint(_ckpt_path_v10(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            elif spec["kind"] == "crossmouse":
                gmod = None
                models = [load_v6_crossmouse_ckpt(_ckpt_path_v10(spec, mouse, f"full_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_full"])]
            elif spec["kind"] == "v7cm":
                gmod = None
                models = [load_v7cm_ckpt(_ckpt_path_v10(spec, mouse, f"full_joint_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_full"])]
            else:  # v8c
                gmod = None
                models = [load_v8c_ckpt(_ckpt_path_v10(spec, mouse, f"full_joint_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_full"])]

            inv_std_sh = 1.0 / np.sqrt(np.maximum(V_blk / n_tr, 1e-5))
            if spec["kind"] in ("v1pro", "pyramid") and spec["gabor_scales"] == 2:
                dy_5, dx_5, sh_g, sh_z = find_day_shift_v5(models, raw_1ch, gmod, Y_s5_m, sc_t2.W, inv_std_sh, max_shift=7, is_pyramid=(spec["kind"] == "pyramid"), device=device, return_z=True)
                if float(sh_g) > 0.0 and float(sh_z) > fallback_z:
                    fallback_shift, fallback_gain, fallback_z = (float(dy_5), float(dx_5)), float(sh_g), float(sh_z)
                elif float(sh_g) == 0.0 and fallback_gain > 0.0:
                    dy_5, dx_5 = fallback_shift
                if vk == "A1_v6_eocf":
                    a1_s5_shift = (float(dy_5), float(dx_5))
                    a1_s5_gain = float(sh_g) if float(sh_g) > 0.0 else fallback_gain
                    if not args.no_affine6:
                        s5_aff_rec = detect_affine6_gated(
                            models, raw_1ch, g_map[2], a1_s5_shift, Y_s5_m, sc_t2.W, inv_std_sh, U, B,
                            is_pyramid=False, z_gate=args.z_gate, seed=29900 + (0 if mouse == "mice1" else 500), device=device,
                        )
                        print(f"  [{mouse} AFFINE6 GATE] sh={a1_s5_shift} best={s5_aff_rec['best_cfg']} z_real={s5_aff_rec['z_real']:.2f} (trig={s5_aff_rec['trig']}) z_null={s5_aff_rec['z_ext_null']:.2f}", flush=True)
            elif spec["kind"] in ("v7cm", "v8c"):
                dy_5, dx_5, sh_g, sh_z = find_day_shift_v7(models[0], mouse, raw_1ch, fe_dog, Y_s5_m, sc_t2.W, inv_std_sh, max_shift=7, device=device, return_z=True)
                if float(sh_g) == 0.0 and a1_s5_gain > 0.0:
                    dy_5, dx_5 = a1_s5_shift
                    sh_g = a1_s5_gain
            else:
                dy_5, dx_5 = a1_s5_shift
                sh_g, sh_z = a1_s5_gain, -1.0

            view_shifts_log[vk] = [float(dy_5), float(dx_5), float(sh_g), float(sh_z)]
            preloaded_meta[vk] = {
                "spec": spec, "sc_t2": sc_t2, "W_eb": W_eb, "t_opt": t_opt, "t_opt_g": t_opt_g, "W_full": W_full,
                "full_sh": full_sh, "w0_rate": w0_rate, "Y_tr_list": Y_tr_list, "Y_s5_tr": Y_s5_tr, "Y_s5_m": Y_s5_m,
                "V_blk": V_blk, "n_tr": n_tr, "U": U, "B": B, "D": D, "s5_shift": (float(dy_5), float(dx_5)),
                "models_cpu": [m.cpu() for m in models],
            }
            for m in models:
                del m
            torch.cuda.empty_cache()

        s5_aff_cfg = tuple(float(x) for x in s5_aff_rec["used_cfg"])
        is_aff_s5 = (s5_aff_cfg != (1.0, 0.0, 0.0))

        # Pass 1b: Extract exact affine-aware TTA features for all CNN views
        for spec in ordered_specs:
            vk = spec["key"]
            pm = preloaded_meta[vk]
            dy_5, dx_5 = pm["s5_shift"]
            w0_prox = compute_shift_prox_weights(pm["w0_rate"], pm["full_sh"], (dy_5, dx_5), sigma_px=2.5)
            Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, pm["D"]).astype(np.float32) for Y in pm["Y_tr_list"]]
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([E.reshape(N_CHARS_TRAIN, pm["U"], pm["B"]) for E in Y_emp_s], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, pm["D"]).astype(np.float32)
            spec_eff = {**spec, "kind": "v7cm"} if spec["kind"] == "v8c" else spec
            ms_gpu = [m.to(device) for m in pm["models_cpu"]]
            pred0, extra_f = extract_cnn_feats_affine6_tta(spec_eff, ms_gpu, mouse, raw_1ch, g_map, fe_dog, (dy_5, dx_5), s5_aff_cfg, device=device)
            for m in ms_gpu:
                m.cpu()
            torch.cuda.empty_cache()

            W_inv = np.linalg.inv(pm["sc_t2"].W)
            mu0 = apply_eb_weights(pm["sc_t2"].W, pm["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
            ll0 = pm["sc_t2"].score_ll(pm["Y_s5_m"], mu0, V_query=pm["V_blk"], n_trials=pm["n_tr"], kappa=0.30, use_calibration=True)
            views_state[vk] = {
                "kind": spec_eff["kind"], "gabor_scales": spec["gabor_scales"], "s5_shift": (dy_5, dx_5),
                "U": pm["U"], "B": pm["B"], "D": pm["D"], "sc": pm["sc_t2"], "W_inv": W_inv, "W_eb": pm["W_eb"], "W_full": pm["W_full"],
                "t_opt": pm["t_opt"], "t_opt_g": pm["t_opt_g"], "w0_prox": w0_prox, "W_u_cur": w0_prox.copy(),
                "Y_s5_tr": pm["Y_s5_tr"], "Y_s5_m": pm["Y_s5_m"], "V_blk": pm["V_blk"], "n_trials": pm["n_tr"],
                "Y_emp_sessions": Y_emp_s, "Y_emp_cur": Y_emp0, "pred0": pred0, "pred_cur": pred0,
                "models_cpu": pm["models_cpu"], "em_states": [None] * len(pm["models_cpu"]),
                "ll_cur": ll0, "ll_mg": ll0, **extra_f,
            }
            sh_info = view_shifts_log[vk]
            print(f"  [{mouse}] {vk:20s}: s5_shift=({dy_5:+.1f},{dx_5:+.1f}) g={sh_info[2]:+.5f} z={sh_info[3]:.2f} | w_prox={np.round(w0_prox.mean(0),3).tolist()}", flush=True)
        del preloaded_meta

        # ---- 2) Run 5-Seed Triple-`NeuroCLIP` (`nc_ansc` + `nc_pow75` + `nc_cm`, pure zero-shot `MG49`) on Blind `session5`! ----
        s5_fine = load_test_fine_blocks(mouse, "task2")[0]
        b24_s5_z, _, _ = zscore_session(s5_fine["b24"])
        aux_s5_z, _, _ = zscore_session(s5_fine["aux"])

        nc_fam_lls, nc_zv_l, nc_zn4_l = [], [], []
        for fam in NC_FAMS:
            ddir = NC_DIRS[fam]
            W_u_full = np.load(ddir / f"whitener_full_{mouse}.npy")
            Y_s5_nc = Y_s5_p_4d if fam == "pow75" else Y_s5_a_4d
            X_s5_nc = make_dual_channel_neural(Y_s5_nc, W_u_full)
            U_nc, B_nc = Y_s5_nc.shape[2], Y_s5_nc.shape[3]
            ms_nc = []
            for sd in range(args.n_nc_seeds):
                if fam == "cm":
                    ck = torch.load(ddir / f"nc_cm_full_joint_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                elif fam == "pow75":
                    ck = torch.load(ddir / f"nc_pow75_full_{mouse}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPPow75Net(U_nc, B_nc, 4, in_ch_vis=fe_dog.out_ch).to(device)
                else:
                    ck = torch.load(ddir / f"nc_ansc_full_{mouse}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPNet(U_nc, B_nc, 4, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval()
                ms_nc.append(mc)
            d_nc, emb_nc = score_neuroclip_microgaze_affine6_gpu(
                ms_nc, raw_1ch, fe_dog, X_s5_nc, aux_s5_z, a1_s5_shift[0], a1_s5_shift[1],
                aff_cfg=s5_aff_cfg, sess_idx=None, mouse=(mouse if fam == "cm" else None),
                mg_configs=MG_CFGS_PROD, return_embs=True, device=device,
            )
            for mc in ms_nc:
                del mc
            torch.cuda.empty_cache()
            nc_fam_lls.append(d_nc[args.mg_key].astype(np.float32))
            nc_zv_l.append(emb_nc["zv_seeds"].astype(np.float32))
            nc_zn4_l.append(emb_nc["zn4_seeds"].astype(np.float32))
        nc_fam_ts = [float(oof_T_nc_fams[mouse][fam]) for fam in NC_FAMS]
        ll_nc_s5 = fuse_calibrated_lls(nc_fam_lls, [1 / 3, 1 / 3, 1 / 3], nc_fam_ts)
        B_nc_vis_s5 = build_nc_vis_basis(nc_zv_l, max_rank=160, device=device)
        P_nc_chk = sinkhorn_log(ll_nc_s5, temp=oof_T_nc[mouse] * 0.65, n_iters=40, device=device)
        print(f"  [{mouse}] 5-sd Triple-NeuroCLIP ({args.mg_key}): maxP={P_nc_chk.max(1).mean():.4f} | >0.5={(P_nc_chk.max(1)>0.5).sum()} | >0.8={(P_nc_chk.max(1)>0.8).sum()}", flush=True)

        # ---- 3) Build Dual Target-Own Subspaces + Optional Z_nc + B_emp16 + B_vis + K_vis + In-EM LOO Cholesky ----
        st_a1 = views_state["A1_v6_eocf"]
        Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_s5_4a, alpha=0.45, max_rank=160, device=device)
        Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_s5_4p, alpha=0.45, max_rank=160, device=device)
        Z_pairs_em = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]
        Z_pairs_post = list(Z_pairs_em)
        if args.use_z_nc:
            Z4_nc, Zm_nc, ww_nc = build_nc_neural_subspace_4rep(nc_zn4_l, proj_dim=384, alpha=0.45, max_rank=160, device=device)
            Z_pairs_post.append((Z4_nc, Zm_nc, ww_nc))

        Y_tr_16a = np.concatenate([y.reshape(N_CHARS_TRAIN, 4, st_a1["D"]) for y in Y_tr_a_list], axis=1)
        B_emp16, _ = build_unsupervised_signal_embedding(Y_tr_16a, alpha=0.45, max_rank=128, device=device)
        if is_aff_s5:
            raw_g_a = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
            raw_aff_aux = warp_raw_affine6_bicubic(raw_g_a, 0.0, 0.0, s5_aff_cfg[0], s5_aff_cfg[1], s5_aff_cfg[2]).cpu().numpy().astype(np.float32)
            del raw_g_a
        else:
            raw_aff_aux = raw_1ch

        X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_s5_shift[0], a1_s5_shift[1], ref_stats=ref_stats, device=device)
        K_vis_np = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
        K_vis_t = torch.as_tensor(K_vis_np, dtype=torch.float32, device=device)
        ev_k, V_k = torch.linalg.eigh(K_vis_t)
        ev_k = ev_k.clamp_min(0.0)
        ord_k = torch.argsort(ev_k, descending=True)[:160]
        B_vis = V_k[:, ord_k] * torch.sqrt(ev_k[ord_k])[None, :]
        B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
        B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)

        B_all_pre_base = build_rich_b_all([views_state[vk]["pred0"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp16, B_vis, device=device)
        B_all_pre = augment_b_with_nc(B_all_pre_base, B_nc_vis_s5, args.in_em_bnc)
        BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
        chol_pre = torch.linalg.cholesky(BtB_pre)
        h_diag_pre = (B_all_pre.T * torch.cholesky_solve(B_all_pre.T, chol_pre)).sum(dim=0).clamp(max=0.95)

        # ---- 4) KRR_v5, C_v5, D_white_v6, FanoQP ----
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t2_scorer(mouse, a1_raw_bundle[0], a1_raw_bundle[1], a1_raw_bundle[2], raw_1ch, ref_stats, device=device)
        V_blk_krr = sc_krr.estimate_trial_var_from_block(a1_raw_bundle[3])
        pred_krr = predict_shift_aligned_krr_loo(raw_1ch, st_a1["Y_emp_sessions"], a1_full_shifts, a1_s5_shift, st_a1["w0_prox"], st_a1["U"], st_a1["B"], ref_stats, lam=0.35, device=device)
        mu_krr = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_krr, st_a1["Y_emp_cur"]], W_inv=W_inv_krr)
        ll_krr = sc_krr.score_ll(st_a1["Y_s5_m"], mu_krr, V_query=V_blk_krr, n_trials=st_a1["n_trials"], kappa=0.30, use_calibration=True)
        ll_krr_g = sum(sc_krr.score_ll(st_a1["Y_s5_tr"][:, k], mu_krr, V_query=V_blk_krr, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(int(st_a1["n_trials"])))

        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped(c_models, raw_aff_aux, g_map[2], b24_s5_z, aux_s5_z, dy=a1_s5_shift[0], dx=a1_s5_shift[1], sess_idx=None, device=device)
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
        V_dw_s5, _ = extract_v1_pyramid_features_warped(raw_aff_aux, raw_aff_aux, a1_s5_shift[0], a1_s5_shift[1], ref_stats=ref_stats, device=device)
        X_s5_dw = project_dwhite_features(a1_raw_bundle[4], aux_s5_z, P_y_dw, P_a_dw)
        _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_models, X_s5_dw, sess_idx=None, V_query=V_dw_s5, return_embs=True, device=device)
        for dm in dw_models:
            del dm
        torch.cuda.empty_cache()
        ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

        st_a2 = views_state["A2_v5"]
        ev_raw_tr_list = [ev_raw_a2[s] for s in range(4)]
        ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, st_a2["w0_prox"], pred_a2_raw_z=st_a2["pred_cur"])

        def fuse_base(use_mg: bool = False) -> np.ndarray:
            key = "ll_mg" if use_mg else "ll_cur"
            lls = [views_state[vk][key] for vk in act_cnns] + [ll_krr_g if use_mg else ll_krr, ll_contr, ll_dw, ll_qp]
            ws = [w_map[vk] * 0.92 for vk in act_cnns] + [w_map["KRR_v5"] * 0.92, w_map["C_v5"] * 0.92, w_map["D_white_gated_v6"] * 0.92, 0.08]
            ts = [views_state[vk]["t_opt_g" if use_mg else "t_opt"] for vk in act_cnns] + [t_krr_g if use_mg else t_krr, t_contr, t_dw, t_qp]
            return fuse_calibrated_lls(lls, ws, ts)

        def fuse_in_em(ll_b: np.ndarray) -> np.ndarray:
            if args.w_nc_em <= 0.0:
                return ll_b
            return fuse_calibrated_lls([ll_b, ll_nc_s5], [1.0 - args.w_nc_em, args.w_nc_em], [t_base_r0_oof, t_nc_r0_oof])

        ll_ens = fuse_in_em(fuse_base(use_mg=False))
        P0 = sinkhorn_log(ll_ens, temp=t_ens_r0_oof * 0.75, n_iters=40, device=device)
        print(f"  [{mouse}] Round-0 V10 Ensemble: maxP={P0.max(1).mean():.4f} | >0.5={(P0.max(1)>0.5).sum()} | >0.8={(P0.max(1)>0.8).sum()}", flush=True)

        # ---- 5) 5-ROUND INTEGRATED V10 SUPER-EM (In-EM Woodbury LOO-Ridge + 4-Trial ptGain + Triple-NC!) ----
        lam_u_mouse = 2500.0 if mouse == "mice1" else 3500.0
        em_round_logs = []
        for rd, mult in enumerate((2.2, 1.7, 1.35, 1.10, 0.90), start=1):
            t_r = time.time()
            is_last = (rd == 5)
            if args.in_em_lam > 0.0 and rd >= 2:
                L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_ens_r0_oof, 1e-6)
                P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_pairs_em, B_all_pre, chol_pre, use_ptgain=True, h_diag=h_diag_pre)
                P_ens = sinkhorn_gpu_t(L_t + float(args.in_em_lam) * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                del L_t, P_pre, Q_gw
            else:
                P_ens = sinkhorn_log(ll_ens, temp=t_ens_r0_oof * float(mult), n_iters=35, device=device)

            w_log = None
            for vk in all_cnns:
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
                else:  # v7cm or v8c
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
                if w_map[vk] > 0.0:
                    mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                    mw = mu_eb.astype(np.float64) @ vs["sc"].W
                    mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                    mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_s5_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u_mouse)
                    vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_s5_m"], mu_al, vs["V_blk"], n_trials=vs["n_trials"], kappa=0.30)
                    if is_last:
                        gmod = g_map[vs["gabor_scales"]] if vs["kind"] in ("v1pro", "pyramid") else None
                        pg = compute_em_shift_preds_affine6_gpu(vs["kind"], vs["models_cpu"], vs["em_states"], mouse, raw_1ch, gmod, fe_dog, vs["s5_shift"], s5_aff_cfg, shift_coords, batch_size=256, device=device)
                        vs["ll_mg"] = score_post_em_microgaze_multi_gpu(pg, shift_coords, mu_al, vs["Y_s5_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_cfg, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)["mg_sel"]
                        del pg

            ll_contr = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c, sc_c, P_ens, mode="procrustes", lam=150.0)
            ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw, sc_dw, P_ens, mode="procrustes", lam=150.0)
            sa2 = views_state["A2_v5"]
            ll_qp = compute_t2_fano_qp_ll(ev_raw_tr_list, s5_raw_a2, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
            ll_ens = fuse_in_em(fuse_base(use_mg=False))
            P_chk = sinkhorn_log(ll_ens, temp=t_ens_r0_oof * 0.75, n_iters=40, device=device)
            r_log = {"rd": rd, "maxP": round(float(P_chk.max(1).mean()), 4), "gt05": int((P_chk.max(1) > 0.5).sum()), "gt08": int((P_chk.max(1) > 0.8).sum()), "A1_W": w_log}
            em_round_logs.append(r_log)
            print(f"  [{mouse}] EM Rd {rd}/5 ({time.time()-t_r:.1f}s): maxP={r_log['maxP']:.4f} | >0.5={r_log['gt05']} | >0.8={r_log['gt08']} | A1_W={w_log}", flush=True)

        ll_base_mg49 = fuse_base(use_mg=True)
        B_all_em_base = build_rich_b_all([views_state[vk]["pred_cur"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp16, B_vis, device=device)
        B_use = augment_b_with_nc(B_all_em_base, B_nc_vis_s5, args.post_bnc)
        for vk in list(views_state.keys()):
            del views_state[vk]
        torch.cuda.empty_cache()

        # ---- 6) Pre-PostGW Fusion + Post-EM Woodbury LOO-Ridge / KRR GW + Exact Directed O_dir MBR ----
        ll_unary = fuse_calibrated_lls([ll_base_mg49, ll_nc_s5], [1.0 - w_nc_final, w_nc_final], [oof_T_base[mouse], oof_T_nc[mouse]]) if w_nc_final > 0.0 else ll_base_mg49
        Kv_use = K_vis_t if args.gw_mode == "joint_krr_g0.30_r20" else None
        Kev_use = (ev_k, V_k) if args.gw_mode.startswith("par_krr") else None
        ll_final = _run_post_gw_dispatch(ll_unary, oof_T_unary[mouse], Z_pairs_post, B_use, Kv_use, Kev_use, args.gw_mode, post_gw_lam, device=device)

        t_dec_base = float(oof_T_dec[mouse])
        P_cal = sinkhorn_log(ll_final, temp=t_dec_base, n_iters=60, device=device)
        H_cal = float(-(P_cal * np.log2(np.maximum(P_cal, 1e-12))).sum(axis=1).mean())
        P_final = sinkhorn_log(ll_final, temp=t_dec_base * args.mbr_mult, n_iters=60, device=device)
        mbr_idx = mbr_select(P_final, O_dir, device=device)
        mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)

        np.save(out_dir / f"t2_v10_ll_base_{mouse}.npy", ll_base_mg49.astype(np.float32))
        np.save(out_dir / f"t2_v10_ll_nc_{mouse}.npy", ll_nc_s5.astype(np.float32))
        np.save(out_dir / f"t2_v10_ll_unary_{mouse}.npy", ll_unary.astype(np.float32))
        np.save(out_dir / f"t2_v10_ll_final_{mouse}.npy", ll_final.astype(np.float32))
        np.save(out_dir / f"t2_v10_P_final_{mouse}.npy", P_final.astype(np.float32))
        np.save(out_dir / f"t2_v10_B_use_{mouse}.npy", B_use.cpu().numpy().astype(np.float32))

        for r_i, sid in enumerate(s5_sample_ids):
            task2_preds_u8[sid] = mbr_u8[r_i]

        t2_diag["mice"][mouse] = {
            "t_base_r0_oof": round(t_base_r0_oof, 5), "t_nc_r0_oof": round(t_nc_r0_oof, 5), "t_ens_r0_oof": round(t_ens_r0_oof, 5),
            "t_base_oof": oof_T_base[mouse], "t_nc_oof": oof_T_nc[mouse],
            "t_unary_oof": oof_T_unary[mouse], "t_dec_base": t_dec_base, "t_dec_eff": round(t_dec_base * args.mbr_mult, 5),
            "H_cal_bits": round(H_cal, 4),
            "affine6_gate": s5_aff_rec,
            "view_shifts": view_shifts_log,
            "em_rounds": em_round_logs,
            "nc_standalone_maxP": round(float(P_nc_chk.max(1).mean()), 4),
            "nc_standalone_gt05": int((P_nc_chk.max(1) > 0.5).sum()),
            "mean_maxP_r0": round(float(P0.max(1).mean()), 4),
            "mean_maxP_final": round(float(P_final.max(1).mean()), 4),
            "n_gt05_final": int((P_final.max(1) > 0.5).sum()),
            "n_gt08_final": int((P_final.max(1) > 0.8).sum()),
            "unique_mbr": int(len(np.unique(mbr_idx))),
            "elapsed_s": round(float(time.time() - t_m), 1),
        }
        print(
            f"  >>> [{mouse} FINAL V10] T_dec={t_dec_base*args.mbr_mult:.4f} | H_cal={H_cal:.3f}b | maxP={P_final.max(1).mean():.4f} "
            f"| >0.5={(P_final.max(1)>0.5).sum()} | >0.8={(P_final.max(1)>0.8).sum()} | uniq={len(np.unique(mbr_idx))} <<<",
            flush=True,
        )
        del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, Z_pairs_em, Z_pairs_post, B_emp16, B_vis, B_nc_vis_s5, B_all_pre_base, B_all_pre, BtB_pre, chol_pre, h_diag_pre, B_all_em_base, B_use, K_vis_t, ev_k, V_k
        torch.cuda.empty_cache()

    assert len(task2_preds_u8) == 5496
    ordered_imgs = np.stack([task2_preds_u8[f"test_task2_pic{i}"] for i in range(5496)], axis=0)
    assert ordered_imgs.dtype == np.uint8 and np.all((ordered_imgs == 0) | (ordered_imgs == 255))
    ink = float((ordered_imgs == 255).mean())
    n_gray = int((~np.all((ordered_imgs == 0) | (ordered_imgs == 255), axis=(1, 2))).sum())

    # Exact Top-1 / PNG agreement diagnostics vs live `v6.1` AND staged `v8.1`!
    agreements = {"ink": round(ink, 5), "gray_rows": n_gray}
    ref_paths = {
        "v6_1_live": Path("/data/siclink/work/best_tasks/best_preds_task2.npz"),
        "v8_1_staged": PROD_V8_DIR / "day7_t2_v8_1_looptg" / "preds_task2.npz",
    }
    for rnm, rp in ref_paths.items():
        if rp.exists():
            ref_arr = np.load(rp, allow_pickle=False)["images"]
            ag_all = float(np.all(ordered_imgs == ref_arr, axis=(1, 2)).mean() * 100.0)
            ag_m1 = float(np.all(ordered_imgs[:2748] == ref_arr[:2748], axis=(1, 2)).mean() * 100.0)
            ag_m2 = float(np.all(ordered_imgs[2748:] == ref_arr[2748:], axis=(1, 2)).mean() * 100.0)
            agreements[f"exact_png_match_vs_{rnm}"] = {"all": round(ag_all, 2), "m1": round(ag_m1, 2), "m2": round(ag_m2, 2)}
            print(f"  [AGREEMENT vs {rnm:12s}] ALL={ag_all:5.2f}% (m1={ag_m1:5.2f}%, m2={ag_m2:5.2f}%)", flush=True)
    # Also Top-1 argmax P_final agreement vs v8.1 if P_final saved!
    for m_i, mouse in enumerate(("mice1", "mice2")):
        p_v81_p = PROD_V8_DIR / "day7_t2_v8_1_looptg" / f"t2_v8_P_final_{mouse}.npy"
        p_v10_p = out_dir / f"t2_v10_P_final_{mouse}.npy"
        if p_v81_p.exists() and p_v10_p.exists():
            a1 = np.argmax(np.load(p_v81_p), axis=1)
            a2 = np.argmax(np.load(p_v10_p), axis=1)
            agreements[f"top1_P_match_vs_v81_{mouse}"] = round(float((a1 == a2).mean() * 100.0), 2)
    t2_diag["agreements"] = agreements

    np.savez_compressed(out_dir / "preds_task2.npz", images=ordered_imgs)
    (out_dir / "task2_diagnostics_v10.json").write_text(json.dumps(t2_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 2 V10 PRODUCTION COMPLETE ({(time.time()-t0)/60.0:.2f}m)! Saved {out_dir / 'preds_task2.npz'} (ink={ink:.4f}, gray={n_gray}) <<<", flush=True)


if __name__ == "__main__":
    main()
