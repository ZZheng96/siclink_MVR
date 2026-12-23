"""Round 11.1 — Anti-Bloat Consolidation & LOVO Pruning (`exp_r11_1_lean_core_lovo.py`).

Goal: Prevent model bloat BEFORE launching Round 11.2 (P1 Deep Target-Day Self-Training) by auditing
which of the 10 legacy Task 2 views are genuinely load-bearing once 5-seed Triple-`NeuroCLIP` is present.
  - Part A (ALL-8 Pre-EM LOVO on cached `oof_T2_s*.npy`, zero retraining):
      * Leave-one-view-out across all 10 legacy views (`A1, A3, A4, A5, V6CM, V7CM, KRR, C_v5, D_white, FanoQP`) + Triple-NC
      * Lean Core subsets: `Lean-2G+NC`, `Lean-3G+NC`, `Lean-3G+D+NC`, `Lean-3G+C+D+NC`, `Lean-3G+FanoQP+NC`, `Pure-NC`
      * Checks ALL-8 OCF, MI, `m1/m2`, AND extrapolation folds (`m1 s1, m1 s4, m2 s1, m2 s4`)!
  - Part B (2-Fold Pilot `m1 s4` + `m2 s3` FULL 5-Round In-EM + Post-EM 3-Subspace LOO-GW + E2E_SG + TrueUC_SG):
      * Head-to-head comparison of `v10` Full 10-view (`m1 s4=71.72, m2 s3=50.45`) vs top Lean Core subsets
      * Plus temporal-recency source session weighting ablation on `m1 s4` (forward extrapolation matching `s5`!)
      * Logs exact OCF, `ex_dSG`, MI, `E2E_SG`, `TrueUC_SG`, and wall-clock EM speedup!

Saves strictly under `/data/siclink/work/prod_v11/r11_1_lean_core/`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    eval_ll_exact_analytical,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk3_encoder_poc import fit_v7_slot_c1b_em
from exp_r8_t2_gw_and_transport import sinkhorn_gpu_t
from exp_r9_t2_super_em import (
    OUT_DIR as SUP_R9_DIR,
    compute_em_shift_preds_affine6_gpu,
    extract_cnn_feats_affine6_tta,
)
from gabor_krr import build_mixed_kernel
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
from prod_train_v6 import project_dwhite_features
from prod_train_v8 import load_v7cm_ckpt
from session_adapt import (
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_contrastive_embeddings_warped,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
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
    NC_FAMS,
    _ckpt_path_v10,
    _run_post_gw_dispatch,
    _view_dir_v10,
    augment_b_with_nc,
    build_shared_fold_geometry,
    build_triple_nc_for_folds,
    load_all8_neuroclip_bundle,
)

PROD_V11_DIR = Path("/data/siclink/work/prod_v11")
OUT_DIR = PROD_V11_DIR / "r11_1_lean_core"


def load_all8_pre_em_views(all_chars: np.ndarray, device: str = "cuda:0") -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[float]]]:
    """Load pre-EM OOF T2 LL matrices for all 10 legacy views across all 8 folds."""
    view_keys = [
        "A1_v6_eocf", "A3_v5", "A4_v5", "A5_v6_eocf", "V6_CrossMouse", "V7_CrossMouse_HiRes4",
        "KRR_v5", "C_v5", "D_white_gated_v6", "FanoQP",
    ]
    lls = {k: [] for k in view_keys}
    ts = {k: [] for k in view_keys}
    spec_by_k = {s["key"]: s for s in CNN_V8_SPECS}

    for mouse in ("mice1", "mice2"):
        ev_raw_a2, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            for ck in ("A1_v6_eocf", "A3_v5", "A4_v5", "A5_v6_eocf", "V6_CrossMouse", "V7_CrossMouse_HiRes4"):
                vd = _view_dir_v10(spec_by_k[ck], mouse)
                m = np.load(vd / f"oof_T2_s{val_s+1}.npy").astype(np.float32)
                lls[ck].append(m); ts[ck].append(fit_global_temp_nll(m, all_chars, device=device))
            mk = np.load(krr_dir / f"oof_T2_s{val_s+1}.npy").astype(np.float32)
            mc = np.load(c_dir / f"oof_T2_s{val_s+1}.npy").astype(np.float32)
            md = np.load(dw_dir / f"oof_T2_s{val_s+1}.npy").astype(np.float32)
            with np.load(a2_dir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                mq = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[val_s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
            for k, mat in (("KRR_v5", mk), ("C_v5", mc), ("D_white_gated_v6", md), ("FanoQP", mq)):
                lls[k].append(mat); ts[k].append(fit_global_temp_nll(mat, all_chars, device=device))
    return lls, ts


def eval_pre_em_subset(
    name: str,
    view_weights: Dict[str, float],
    w_nc: float,
    lls_base: Dict[str, List[np.ndarray]],
    ts_base: Dict[str, List[float]],
    nc_lofo: List[np.ndarray],
    ts_nc: List[float],
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    device: str = "cuda:0",
) -> dict:
    keys = [k for k, w in view_weights.items() if w > 0.0]
    w_sum = sum(view_weights[k] for k in keys)
    ws_norm = [view_weights[k] / w_sum for k in keys] if w_sum > 0 else []

    fused_list, t_fused = [], []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        if len(keys) == 0:
            ll_f = nc_lofo[fi]
        else:
            ts_k = [float(np.mean([ts_base[k][j] for j in cjs])) for k in keys]
            ll_b = fuse_calibrated_lls([lls_base[k][fi] for k in keys], ws_norm, ts_k)
            if w_nc <= 0.0:
                ll_f = ll_b
            else:
                # Calibrate ll_b using strictly cjs
                tb_in = float(np.mean([
                    fit_global_temp_nll(
                        fuse_calibrated_lls(
                            [lls_base[k][cj] for k in keys], ws_norm,
                            [float(np.mean([ts_base[k][kk] for kk in cjs if kk != cj])) for k in keys],
                        ),
                        all_chars, device=device,
                    )
                    for cj in cjs
                ]))
                tn_in = float(np.mean([ts_nc[j] for j in cjs]))
                ll_f = fuse_calibrated_lls([ll_b, nc_lofo[fi]], [1.0 - w_nc, w_nc], [tb_in, tn_in])
        fused_list.append(ll_f)
        t_fused.append(fit_global_temp_nll(ll_f, all_chars, device=device))

    ocfs, dsgs, mis = [], [], []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        tc = float(np.mean([t_fused[j] for j in cjs]))
        ev = eval_ll_exact_analytical(fused_list[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
        ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"])

    extrap = float(np.mean([ocfs[0], ocfs[3], ocfs[4], ocfs[7]]))  # s1 & s4 extrapolation folds!
    rec = {
        "n_legacy": len(keys),
        "ALL8": round(float(np.mean(ocfs)), 3),
        "ex_dSG": round(float(np.mean(dsgs)), 3),
        "MI": round(float(np.mean(mis)), 4),
        "m1": round(float(np.mean(ocfs[:4])), 2),
        "m2": round(float(np.mean(ocfs[4:])), 2),
        "extrap_s1s4": round(extrap, 2),
        "pilot_m1s4_m2s3": round(0.5 * (ocfs[3] + ocfs[6]), 2),
        "folds": [round(x, 2) for x in ocfs],
    }
    print(
        f"  [{name:28s}] n_leg={len(keys):2d} ALL8={rec['ALL8']:6.3f} MI={rec['MI']:.4f}b "
        f"| m1={rec['m1']:5.2f} m2={rec['m2']:5.2f} extrap={rec['extrap_s1s4']:5.2f} | pilot={rec['pilot_m1s4_m2s3']:5.2f} {rec['folds']}",
        flush=True,
    )
    return rec


def run_pilot_em_subset(
    tag: str,
    active_cnns: List[str],
    cnn_weights: Dict[str, float],
    use_krr: bool,
    use_c: bool,
    use_dw: bool,
    use_qp: bool,
    w_nc_em: float,
    w_nc_final: float,
    lam_gw: float,
    recency_alpha: float,  # 0.0 = standard; >0 = multiply source session prior by exp(-alpha * |s - val_s|)
    pilot_folds: List[Tuple[str, int]],
    geom: List[dict],
    nc_recs: List[dict],
    nc_ts: dict,
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    ref_stats: dict,
    device: str = "cuda:0",
) -> dict:
    """Run FULL 5-round In-EM + Post-EM 3-Subspace LOO-GW + E2E_SG + TrueUC_SG on selected pilot folds."""
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    spec_by_k = {s["key"]: s for s in CNN_V8_SPECS}
    run_cnns = list(active_cnns) + (["A2_v5"] if (use_qp and "A2_v5" not in active_cnns) else [])
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_configs = [("mg49_au_t065_p15", idx_49, 0.65, 0.15)]
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    nc_2d_all, nc_2d_up_all = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", "mg49_t05", fams=NC_FAMS)
    ts_nc_all = [fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_2d_all]

    # Reference v10 4-fold OOF temps (strictly out-of-fold / matched scale for pilot comparison!)
    v10_sum = json.loads(Path("/data/siclink/work/prod_v10/t2_v10_all8_summary.json").read_text())
    ref_cal = v10_sum["stage3c_peak"]["inEM_nc_Aff6_Bnc0.55_Znc_PEAK"]["fixed_table"]["w0.32_l2.25"]

    # Normalize weights cleanly
    w_parts = {k: cnn_weights[k] for k in active_cnns}
    if use_krr: w_parts["KRR_v5"] = 0.05
    if use_c: w_parts["C_v5"] = 0.18
    if use_dw: w_parts["D_white_gated_v6"] = 0.16
    w_non_qp_sum = sum(w_parts.values())
    scale_non_qp = (0.92 if use_qp else 1.00) / max(w_non_qp_sum, 1e-8)
    w_eff = {k: v * scale_non_qp for k, v in w_parts.items()}
    w_qp_eff = 0.08 if use_qp else 0.0

    fold_results = {}
    for mouse, val_s in pilot_folds:
        tf = time.time()
        fi = (0 if mouse == "mice1" else 4) + val_s
        bm = 0 if fi < 4 else 4
        tr_ss = [s for s in range(4) if s != val_s]
        cal_ss = tr_ss
        g = geom[fi]; nr = nc_recs[fi]
        lam_u = 2500.0 if mouse == "mice1" else 3500.0

        # Load required raw tensors only (faster!)
        needed_tfs = set((spec_by_k[vk]["rep"], spec_by_k[vk]["tf"]) for vk in run_cnns)
        needed_tfs.add(("rc12", "anscombe"))
        if use_qp: needed_tfs.add(("rc12", "raw"))
        raw_tensors = {k: load_mouse_train_tensors(mouse, rep_name=k[0], transform=k[1]) for k in needed_tfs}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

        # Recency prior multiplier on tr_ss (strictly function of session index distance |s - val_s|!)
        if recency_alpha > 0.0:
            rec_w = np.array([np.exp(-recency_alpha * abs(os - val_s)) for os in tr_ss], dtype=np.float32)
            rec_w = rec_w / rec_w.mean()
        else:
            rec_w = np.ones(3, dtype=np.float32)

        consensus_sh, best_g = (0.0, 0.0), 0.0
        for cname in ("A1_v6_eocf", "A5_v6_eocf"):
            with np.load(PROD_V6_DIR / mouse / cname / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zcs:
                cg = float(zcs["shift_gain"]) if "shift_gain" in zcs else 0.0
                if cg > best_g:
                    best_g = cg; consensus_sh = tuple(float(x) for x in zcs["val_shift"])

        views_state = {}
        for vk in run_cnns:
            spec = spec_by_k[vk]; vd = _view_dir_v10(spec, mouse)
            sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
            with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                val_sh = tuple(float(x) for x in z["val_shift"])
                sh_g_v = float(z["shift_gain"]) if "shift_gain" in z else (1.0 if val_sh != (0.0, 0.0) else 0.0)
                w0_prox = z["w0_prox"].astype(np.float32)
                tr_sh_v = z["tr_shifts"].astype(np.float32) if "tr_shifts" in z else None
            ev_r, pre_r, U_v = raw_tensors[(spec["rep"], spec["tf"])]
            B_v = ev_r.shape[-1]; D_v = U_v * B_v
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D_v).astype(np.float32) for Y in Y_tr]
            if sh_g_v == 0.0 and best_g > 0.0 and val_sh == (0.0, 0.0):
                val_sh = consensus_sh
                if tr_sh_v is not None:
                    w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                    w0_prox = compute_shift_prox_weights(w0_rate, tr_sh_v, val_sh, sigma_px=2.5)
            if recency_alpha > 0.0:
                w0_prox = w0_prox * rec_w[None, :]
                w0_prox = w0_prox / np.maximum(w0_prox.sum(axis=1, keepdims=True), 1e-8)

            wait_for_free_vram(1.6)
            if spec["kind"] == "v1pro":
                ms = [load_v5_v1_checkpoint(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
            elif spec["kind"] == "pyramid":
                ms = [load_v5_pyramid_checkpoint(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
            elif spec["kind"] == "crossmouse":
                ms = [load_v6_crossmouse_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
            else:
                ms = [load_v7cm_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]

            pred0, extra_f = extract_cnn_feats_affine6_tta(spec, ms, mouse, raw_1ch, g_map, fe_dog, val_sh, (1.0, 0.0, 0.0), device=device)
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D_v).astype(np.float32)
            W_inv = np.linalg.inv(sc_f.W)
            mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
            t_opt = float(np.mean([fit_global_temp_nll(np.load(vd / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_opt_g = float(np.mean([fit_global_temp_nll(np.load(vd / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))
            views_state[vk] = {
                "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
                "U": U_v, "B": B_v, "D": D_v, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                "t_opt": t_opt, "t_opt_g": t_opt_g, "w0_prox": w0_prox,
                "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D_v), "Y_val_4d": Y_val,
                "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0,
                "models_cpu": [m.cpu() for m in ms], **extra_f,
            }
            torch.cuda.empty_cache()

        # Optional non-CNN auxiliary views
        sc_k = ex_k = W_inv_k = pred_k0 = t_krr = t_krr_g = None
        if use_krr:
            sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
            W_inv_k = np.linalg.inv(sc_k.W)
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
            t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

        zv_c = zn_c = sc_c = t_c = None
        if use_c:
            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=g["a1_sh"][0], dx=g["a1_sh"][1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

        zv_dw = zn_dw = sc_dw = t_dw = None
        if use_dw:
            dw_ms, P_y_dw, P_a_dw = [], None, None
            for sd in range(5):
                d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                if P_y_dw is None: P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_ms.append(dm)
            V_dw_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, g["a1_sh"][0], g["a1_sh"][1], ref_stats=ref_stats, device=device)
            X_dw_val = project_dwhite_features(views_state["A1_v6_eocf"]["Y_val_4d"], aux_z[val_s], P_y_dw, P_a_dw)
            _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_ms, X_dw_val, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
            for dm in dw_ms: del dm
            torch.cuda.empty_cache()
            t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

        qp_oof, t_qp, ev_tr_a2, ev_raw_a2_val = {}, 1.0, None, None
        if use_qp:
            ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]
            ev_raw_a2_val = ev_raw_a2[val_s]
            for cs in cal_ss:
                tr_c = [os for os in range(4) if os != cs]
                with np.load(a2_dir / f"loso_t2_meta_s{cs+1}.npz", allow_pickle=False) as z:
                    qp_oof[cs] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_c], ev_raw_a2[cs], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

        # Strictly LOFO Round-0 temps (no touch of val_s)
        t_nc_oof = float(np.mean([ts_nc_all[bm + cs] for cs in cal_ss]))
        t_base_r0_l, t_ens_r0_l = [], []
        for cs in cal_ss:
            lls_c = [np.load(_view_dir_v10(spec_by_k[vk], mouse) / f"oof_T2_s{cs+1}.npy") for vk in active_cnns]
            ws_c = [w_eff[vk] for vk in active_cnns]
            ts_c = [views_state[vk]["t_opt"] for vk in active_cnns]
            if use_krr: lls_c.append(np.load(krr_dir / f"oof_T2_s{cs+1}.npy")); ws_c.append(w_eff["KRR_v5"]); ts_c.append(t_krr)
            if use_c: lls_c.append(np.load(c_dir / f"oof_T2_s{cs+1}.npy")); ws_c.append(w_eff["C_v5"]); ts_c.append(t_c)
            if use_dw: lls_c.append(np.load(dw_dir / f"oof_T2_s{cs+1}.npy")); ws_c.append(w_eff["D_white_gated_v6"]); ts_c.append(t_dw)
            if use_qp: lls_c.append(qp_oof[cs]); ws_c.append(w_qp_eff); ts_c.append(t_qp)
            lb_c = fuse_calibrated_lls(lls_c, ws_c, ts_c)
            t_base_r0_l.append(fit_global_temp_nll(lb_c, all_chars, device=device))
        t_base_r0 = float(np.mean(t_base_r0_l))
        t_ens_r0 = float(np.mean([
            fit_global_temp_nll(
                fuse_calibrated_lls(
                    [fuse_calibrated_lls(
                        [np.load(_view_dir_v10(spec_by_k[vk], mouse) / f"oof_T2_s{cs+1}.npy") for vk in active_cnns]
                        + ([np.load(krr_dir / f"oof_T2_s{cs+1}.npy")] if use_krr else [])
                        + ([np.load(c_dir / f"oof_T2_s{cs+1}.npy")] if use_c else [])
                        + ([np.load(dw_dir / f"oof_T2_s{cs+1}.npy")] if use_dw else [])
                        + ([qp_oof[cs]] if use_qp else []),
                        [w_eff[vk] for vk in active_cnns]
                        + ([w_eff["KRR_v5"]] if use_krr else [])
                        + ([w_eff["C_v5"]] if use_c else [])
                        + ([w_eff["D_white_gated_v6"]] if use_dw else [])
                        + ([w_qp_eff] if use_qp else []),
                        [views_state[vk]["t_opt"] for vk in active_cnns]
                        + ([t_krr] if use_krr else [])
                        + ([t_c] if use_c else [])
                        + ([t_dw] if use_dw else [])
                        + ([t_qp] if use_qp else []),
                    ), nc_2d_all[bm + cs]],
                    [1.0 - w_nc_em, w_nc_em], [t_base_r0, t_nc_oof],
                ),
                all_chars, device=device,
            )
            for cs in cal_ss
        ])) if w_nc_em > 0.0 else t_base_r0

        B_emp12_g, B_vis_g = g["B_emp12"].to(device), g["B_vis"].to(device)
        B_nc_2d = nr["B_nc_vis_2dof"].to(device)
        B_all_pre = augment_b_with_nc(
            build_rich_b_all([views_state[vk]["pred0"] for vk in active_cnns], [views_state[vk]["sc"].W for vk in active_cnns], B_emp12_g, B_vis_g, device=device),
            B_nc_2d, 0.55,
        )
        BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
        chol_pre = torch.linalg.cholesky(BtB_pre)
        h_diag_pre = (B_all_pre.T * torch.cholesky_solve(B_all_pre.T, chol_pre)).sum(dim=0).clamp(max=0.95)
        Z4_a_g, Zm_a_g, ww_a_g = g["Z4_a"].to(device), g["Zm_a"].to(device), g["ww_a"].to(device)
        Z4_p_g, Zm_p_g, ww_p_g = g["Z4_p"].to(device), g["Zm_p"].to(device), g["ww_p"].to(device)
        Z4_nc_g, Zm_nc_g, ww_nc_g = nr["Z4_nc"].to(device), nr["Zm_nc"].to(device), nr["ww_nc"].to(device)

        def _run_em_pass(shuffle_perm=None):
            st = {}
            for vk in run_cnns:
                v = views_state[vk]
                Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                Y_m = Y_tr.mean(1)
                V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                st[vk] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy()}
            ll_krr = ll_krr_g = ll_c = ll_dw = ll_qp = None
            if use_krr:
                sa1 = st["A1_v6_eocf"]
                V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
                ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
            zn_c_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_c] if use_c else None
            zn_dw_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_dw] if use_dw else None
            if use_c: ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
            if use_dw: ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
            ev_tg = (ev_raw_a2_val[shuffle_perm] if shuffle_perm is not None else ev_raw_a2_val) if use_qp else None
            if use_qp: ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v5"]["w0_prox"], pred_a2_raw_z=st["A2_v5"]["pred0"])
            ll_nc_u = nc_2d_all[fi][shuffle_perm] if shuffle_perm is not None else nc_2d_all[fi]

            if shuffle_perm is not None:
                sp_t = torch.as_tensor(shuffle_perm, dtype=torch.long, device=device)
                Z_pairs_u = [(Z4_a_g[sp_t], Zm_a_g[sp_t], ww_a_g), (Z4_p_g[sp_t], Zm_p_g[sp_t], ww_p_g)]
            else:
                Z_pairs_u = [(Z4_a_g, Zm_a_g, ww_a_g), (Z4_p_g, Zm_p_g, ww_p_g)]

            def fuse_base(key="ll_cur", use_tg=False):
                lls_b = [st[vk][key] for vk in active_cnns]
                ws_b = [w_eff[vk] for vk in active_cnns]
                ts_b = [st[vk]["t_opt_g" if use_tg else "t_opt"] for vk in active_cnns]
                if use_krr: lls_b.append(ll_krr_g if use_tg else ll_krr); ws_b.append(w_eff["KRR_v5"]); ts_b.append(t_krr_g if use_tg else t_krr)
                if use_c: lls_b.append(ll_c); ws_b.append(w_eff["C_v5"]); ts_b.append(t_c)
                if use_dw: lls_b.append(ll_dw); ws_b.append(w_eff["D_white_gated_v6"]); ts_b.append(t_dw)
                if use_qp: lls_b.append(ll_qp); ws_b.append(w_qp_eff); ts_b.append(t_qp)
                return fuse_calibrated_lls(lls_b, ws_b, ts_b)

            def fuse_nc(lb):
                return lb if w_nc_em <= 0.0 else fuse_calibrated_lls([lb, ll_nc_u], [1.0 - w_nc_em, w_nc_em], [t_base_r0, t_nc_oof])

            ll_ens = fuse_nc(fuse_base("ll_cur", False))
            for r_idx, mult in enumerate(m5, start=1):
                if r_idx >= 2:
                    L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                    L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_ens_r0, 1e-6)
                    P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                    Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_pairs_u, B_all_pre, chol_pre, use_ptgain=True, h_diag=h_diag_pre)
                    P_ens = sinkhorn_gpu_t(L_t + 1.25 * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                    del L_t, P_pre, Q_gw
                else:
                    P_ens = sinkhorn_log(ll_ens, temp=t_ens_r0 * float(mult), n_iters=35, device=device)

                for vk in run_cnns:
                    vs = st[vk]
                    pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                    if vs["kind"] == "v1pro":
                        for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                            mg = m_c.to(device); cg = cf_c.to(device)
                            p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del cg
                    elif vs["kind"] == "pyramid":
                        for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                            mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                            p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                    elif vs["kind"] == "crossmouse":
                        for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                            mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                            p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                    else:
                        for i, (m_c, f_c) in enumerate(zip(vs["models_cpu"], vs["v7_feats_cpu"])):
                            mg = m_c.to(device); fg = {k: (v.to(device) if v is not None else None) for k, v in f_c.items()}
                            p_i, vs["em_states"][i] = fit_v7_slot_c1b_em(mg, mouse, fg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del fg
                    torch.cuda.empty_cache()

                    Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                    vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                    if vk in active_cnns:
                        mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                        mw = mu_eb.astype(np.float64) @ vs["sc"].W
                        mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                        mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                        vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                        if r_idx == 5:
                            gmod = g_map[vs["gabor_scales"]] if vs["kind"] in ("v1pro", "pyramid") else None
                            pg = compute_em_shift_preds_affine6_gpu(vs["kind"], vs["models_cpu"], vs["em_states"], mouse, raw_1ch, gmod, fe_dog, vs["val_sh"], (1.0, 0.0, 0.0), GRID_49_3PX, batch_size=256, device=device)
                            vs["ll_mg49"] = score_post_em_microgaze_multi_gpu(pg, GRID_49_3PX, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_configs, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)["mg49_au_t065_p15"]
                            del pg
                if use_c: ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, P_ens, mode="procrustes", lam=150.0)
                if use_dw: ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, P_ens, mode="procrustes", lam=150.0)
                if use_qp: ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v5"]["W_u_cur"], pred_a2_raw_z=st["A2_v5"]["pred_cur"])
                ll_ens = fuse_nc(fuse_base("ll_cur", False))

            B_em = augment_b_with_nc(
                build_rich_b_all([st[vk]["pred_cur"] for vk in active_cnns], [st[vk]["sc"].W for vk in active_cnns], B_emp12_g, B_vis_g, device=device),
                B_nc_2d, 0.55,
            )
            return fuse_base("ll_mg49", True), B_em

        t_em0 = time.time()
        ll_base, B_em = _run_em_pass(None)
        em_real_s = time.time() - t_em0
        ll_base_sg, B_em_sg = _run_em_pass(g["perm_sg"])

        # Evaluate using strictly OOF-scale temperatures (matched to v10 reference scale!)
        tb_o = float(ref_cal["oof_T_base_m1"] if mouse == "mice1" else ref_cal["oof_T_base_m2"])
        tn_o = float(ref_cal["oof_T_nc_m1"] if mouse == "mice1" else ref_cal["oof_T_nc_m2"])
        tu_o = float(ref_cal["oof_T_unary_m1"] if mouse == "mice1" else ref_cal["oof_T_unary_m2"])
        td_o = float(ref_cal["oof_T_dec_m1"] if mouse == "mice1" else ref_cal["oof_T_dec_m2"])
        # Adjust tb_o by ratio of base R0 temp vs full v10 R0 temp (strictly from cal_ss, ZERO touch of val_s!)
        t_b_scale = t_base_r0 / (0.69309 if mouse == "mice1" else 0.71897)
        tb_use = tb_o * t_b_scale

        ll_u = fuse_calibrated_lls([ll_base, nc_2d_all[fi]], [1.0 - w_nc_final, w_nc_final], [tb_use, tn_o])
        Z_real = [(Z4_a_g, Zm_a_g, ww_a_g), (Z4_p_g, Zm_p_g, ww_p_g), (Z4_nc_g, Zm_nc_g, ww_nc_g)]
        ll_pg = _run_post_gw_dispatch(ll_u, tu_o, Z_real, B_em, None, None, "loo_r20", lam_gw, device=device)
        ev = eval_ll_exact_analytical(ll_pg, all_chars, O_dir, sink_temp=td_o * 0.65, device=device)
        ev_b = eval_ll_exact_analytical(ll_base, all_chars, O_dir, sink_temp=tb_use * 0.65, device=device)

        # E2E_SG & TrueUC_SG
        sp_t = torch.as_tensor(g["perm_sg"], dtype=torch.long, device=device)
        pc_t = torch.as_tensor(g["perm_c"], dtype=torch.long, device=device)
        Z_rp = [(Z4_a_g[sp_t], Zm_a_g[sp_t], ww_a_g), (Z4_p_g[sp_t], Zm_p_g[sp_t], ww_p_g), (Z4_nc_g[sp_t], Zm_nc_g[sp_t], ww_nc_g)]
        lu_sg = fuse_calibrated_lls([ll_base_sg, nc_2d_all[fi][g["perm_sg"]]], [1.0 - w_nc_final, w_nc_final], [tb_use, tn_o])
        lp_sg = _run_post_gw_dispatch(lu_sg, tu_o, Z_rp, B_em_sg, None, None, "loo_r20", lam_gw, device=device)
        re = eval_ll_exact_analytical(lp_sg, all_chars, O_dir, sink_temp=td_o * 0.65, device=device)

        Z_up = [
            (g["Z4_a_up"].to(device), g["Zm_a_up"].to(device), g["ww_a_up"].to(device)),
            (g["Z4_p_up"].to(device), g["Zm_p_up"].to(device), g["ww_p_up"].to(device)),
            (nr["Z4_nc_up"].to(device), nr["Zm_nc_up"].to(device), nr["ww_nc_up"].to(device)),
        ]
        lu_uc = fuse_calibrated_lls([ll_base_sg, nc_2d_up_all[fi][:, g["perm_c"]]], [1.0 - w_nc_final, w_nc_final], [tb_use, tn_o])
        lp_uc = _run_post_gw_dispatch(lu_uc, tu_o, Z_up, B_em_sg[pc_t], None, None, "loo_r20", lam_gw, device=device)
        ru = eval_ll_exact_analytical(lp_uc, all_chars, O_dir, sink_temp=td_o * 0.65, device=device)

        fold_results[g["fold_id"]] = {
            "OCF_base_em": round(ev_b["OCF"], 2), "MI_base_em": round(ev_b["MI"], 3),
            "OCF": round(ev["OCF"], 2), "ex_dSG": round(ev["ex_dSG"], 2), "MI": round(ev["MI"], 4), "Top1": round(ev["Top1"], 2),
            "E2E_SG": round(re["OCF"], 2), "E2E_SG_T1": round(re["Top1"], 2),
            "TrueUC_SG": round(ru["OCF"], 2), "TrueUC_SG_T1": round(ru["Top1"], 2),
            "em_real_min": round(em_real_s / 60.0, 2),
        }
        print(
            f"  [{tag:24s} {g['fold_id']}] ({em_real_s/60.0:.2f}m EM) base_em={ev_b['OCF']:5.2f} -> FINAL={ev['OCF']:5.2f} "
            f"(ex_dSG={ev['ex_dSG']:+6.2f}, MI={ev['MI']:.4f}b, T1={ev['Top1']:5.2f}%) "
            f"| E2E_SG={re['OCF']:5.2f}({re['Top1']:.2f}%) TrueUC_SG={ru['OCF']:5.2f}({ru['Top1']:.2f}%)",
            flush=True,
        )
        # Cache lean fold outputs for direct reuse in Round 11.2!
        np.savez(
            OUT_DIR / f"{tag}_{g['fold_id']}.npz",
            ll_base=ll_base, ll_base_sg=ll_base_sg,
            B_em=B_em.cpu().numpy().astype(np.float32), B_em_sg=B_em_sg.cpu().numpy().astype(np.float32),
            t_base_r0=np.array(t_base_r0, dtype=np.float64),
        )
        del views_state, B_emp12_g, B_vis_g, B_nc_2d, B_all_pre, BtB_pre, chol_pre, h_diag_pre, Z4_a_g, Zm_a_g, ww_a_g, Z4_p_g, Zm_p_g, ww_p_g, Z4_nc_g, Zm_nc_g, ww_nc_g, Z_up
        torch.cuda.empty_cache()

    mean_ocf = float(np.mean([v["OCF"] for v in fold_results.values()]))
    mean_mi = float(np.mean([v["MI"] for v in fold_results.values()]))
    mean_em_m = float(np.mean([v["em_real_min"] for v in fold_results.values()]))
    return {"mean_OCF": round(mean_ocf, 3), "mean_MI": round(mean_mi, 4), "mean_em_min": round(mean_em_m, 2), "folds": fold_results, "elapsed_min": round((time.time() - t0) / 60.0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="partA,partB")
    args = ap.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    wait_for_free_vram(2.5)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    affine_info = json.loads((SUP_R9_DIR / "r9_t2_super_em_summary.json").read_text())["affine6_diag"]
    nc_recs, nc_ts = load_all8_neuroclip_bundle(raw_1ch, fe_dog, affine_info, all_chars, n_seeds=5, device=device)
    geom = build_shared_fold_geometry(raw_1ch, ref_stats, device=device)
    nc_2d, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", "mg49_t05", fams=NC_FAMS)
    ts_nc = [fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_2d]

    summary = {}

    if "partA" in parts:
        print("=" * 124)
        print("ROUND 11.1 PART A: ALL-8 PRE-EM LOVO PRUNING & LEAN CORE CONSOLIDATION (WITH 5-SEED TRIPLE-NEUROCLIP)")
        print("=" * 124, flush=True)
        lls_b, ts_b = load_all8_pre_em_views(all_chars, device=device)
        full_w = {
            "A1_v6_eocf": 0.14 * 0.92, "A3_v5": 0.08 * 0.92, "A4_v5": 0.06 * 0.92, "A5_v6_eocf": 0.16 * 0.92,
            "V6_CrossMouse": 0.06 * 0.92, "V7_CrossMouse_HiRes4": 0.11 * 0.92,
            "KRR_v5": 0.05 * 0.92, "C_v5": 0.18 * 0.92, "D_white_gated_v6": 0.16 * 0.92, "FanoQP": 0.08,
        }
        pa = {}
        pa["Full_10v_noNC"] = eval_pre_em_subset("Full_10v (no NC)", full_w, 0.0, lls_b, ts_b, nc_2d, ts_nc, O_dir, all_chars, device)
        pa["Full_10v+NC32"] = eval_pre_em_subset("Full_10v + NC(0.32)", full_w, 0.32, lls_b, ts_b, nc_2d, ts_nc, O_dir, all_chars, device)
        for drop_k in list(full_w.keys()):
            sub = {k: v for k, v in full_w.items() if k != drop_k}
            pa[f"drop_{drop_k}"] = eval_pre_em_subset(f"LOVO drop {drop_k}", sub, 0.32, lls_b, ts_b, nc_2d, ts_nc, O_dir, all_chars, device)

        lean_specs = [
            ("Pure_TripleNC_ONLY", {}, 1.0),
            ("Lean_2G(A1,A5)+NC", {"A1_v6_eocf": 0.48, "A5_v6_eocf": 0.52}, 0.36),
            ("Lean_3G(A1,A5,V7)+NC", {"A1_v6_eocf": 0.34, "A5_v6_eocf": 0.38, "V7_CrossMouse_HiRes4": 0.28}, 0.36),
            ("Lean_3G+FanoQP+NC", {"A1_v6_eocf": 0.31, "A5_v6_eocf": 0.35, "V7_CrossMouse_HiRes4": 0.26, "FanoQP": 0.08}, 0.36),
            ("Lean_3G+C+NC", {"A1_v6_eocf": 0.28, "A5_v6_eocf": 0.30, "V7_CrossMouse_HiRes4": 0.22, "C_v5": 0.20}, 0.32),
            ("Lean_3G+D+NC", {"A1_v6_eocf": 0.28, "A5_v6_eocf": 0.30, "V7_CrossMouse_HiRes4": 0.22, "D_white_gated_v6": 0.20}, 0.32),
            ("Lean_3G+C+D+NC", {"A1_v6_eocf": 0.23, "A5_v6_eocf": 0.25, "V7_CrossMouse_HiRes4": 0.18, "C_v5": 0.18, "D_white_gated_v6": 0.16}, 0.32),
            ("Lean_3G+C+D+QP+NC", {"A1_v6_eocf": 0.21, "A5_v6_eocf": 0.23, "V7_CrossMouse_HiRes4": 0.17, "C_v5": 0.17, "D_white_gated_v6": 0.14, "FanoQP": 0.08}, 0.32),
        ]
        for nm, vw, wnc in lean_specs:
            pa[nm] = eval_pre_em_subset(nm, vw, wnc, lls_b, ts_b, nc_2d, ts_nc, O_dir, all_chars, device)
        summary["partA_pre_em_lovo"] = pa

    if "partB" in parts:
        print("\n" + "=" * 124)
        print("ROUND 11.1 PART B: 2-FOLD PILOT (m1 s4 + m2 s3) FULL 5-RD EM + 3-SUBSPACE LOO-GW: LEAN CORE vs 10v v10 + RECENCY")
        print("=" * 124, flush=True)
        pilot_folds = [("mice1", 3), ("mice2", 2)]  # m1 s4 (extrapolation) + m2 s3 (weak mouse)
        pb = {}
        # Reference v10 10-view numbers on these exact 2 folds (m1 s4=70.95/71.72, m2 s3=50.04/50.45)
        pb["v10_10v_ref_cached"] = {"m1_s4_fix": 70.95, "m1_s4_tzl": 71.72, "m2_s3_fix": 50.04, "m2_s3_tzl": 50.45, "mean_fix": 60.495, "mean_tzl": 61.085}

        lean_em_cfgs = [
            ("Lean_2G_NC",        ["A1_v6_eocf", "A5_v6_eocf"], {"A1_v6_eocf": 0.48, "A5_v6_eocf": 0.52}, False, False, False, False, 0.36, 0.0),
            ("Lean_3G_NC",        ["A1_v6_eocf", "A5_v6_eocf", "V7_CrossMouse_HiRes4"], {"A1_v6_eocf": 0.34, "A5_v6_eocf": 0.38, "V7_CrossMouse_HiRes4": 0.28}, False, False, False, False, 0.36, 0.0),
            ("Lean_3G_CD_NC",     ["A1_v6_eocf", "A5_v6_eocf", "V7_CrossMouse_HiRes4"], {"A1_v6_eocf": 0.23, "A5_v6_eocf": 0.25, "V7_CrossMouse_HiRes4": 0.18}, False, True,  True,  False, 0.32, 0.0),
            ("Lean_3G_NC_rec0.4", ["A1_v6_eocf", "A5_v6_eocf", "V7_CrossMouse_HiRes4"], {"A1_v6_eocf": 0.34, "A5_v6_eocf": 0.38, "V7_CrossMouse_HiRes4": 0.28}, False, False, False, False, 0.36, 0.4),
        ]
        for tag, acnns, cw, uk, uc, ud, uq, wnf, ra in lean_em_cfgs:
            pb[tag] = run_pilot_em_subset(
                tag, acnns, cw, uk, uc, ud, uq,
                w_nc_em=0.25, w_nc_final=wnf, lam_gw=2.25, recency_alpha=ra,
                pilot_folds=pilot_folds, geom=geom, nc_recs=nc_recs, nc_ts=nc_ts,
                raw_1ch=raw_1ch, O_dir=O_dir, g_map=g_map, fe_dog=fe_dog, ref_stats=ref_stats, device=device,
            )
        summary["partB_pilot_em"] = pb

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    out_p = OUT_DIR / "r11_1_lean_core_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> ROUND 11.1 COMPLETE in {summary['elapsed_min']:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
