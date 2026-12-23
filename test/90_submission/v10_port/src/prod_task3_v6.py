"""Production v6 (Day-6 Candidate) Task 3 Verifier & Inference Pipeline (`prod_task3_v6.py`).

Combines ALL strictly Round-6 CV + SwapGuard-proven Task 3 winners on top of Day-4 live v5.2 (`MG25 + Spec435`):
  - Upgraded `A1_v6_eocf` (0.14) & `A5_v6_eocf` (0.19) [`eocf_t6 lam=50`, MG25 + ptGain]
  - Verified `prod_v5` `A3_v5` (0.10), `A4_v5` (0.07), `KRR_v5` (0.05), `C_v5` (0.17)
  - NEW `V6_CrossMouse` (0.18) [Shared Core `core_ch=128` + DoG + 2-Lobe Signed Gaussian2D RF + `eocf_t6`, MG25 + ptGain]
  - NEW `D_white_gated_v6` (0.10) [Top-192 Whitened-Subspace SwiGLU + Aux + OCF-SoftCE, 5 seeds]
  - Phase 1A/1B: Exact `asub` W-space 25-Shift +-2px MicroGaze (`temp_gaze=0.80, prior_gaze=0.25`) + `ptGain (0.20)`
                 + Strictly Offline `Spec435` (`u_cap=15.8`) Cluster-Prototype Bank + Exact Analytical `E[OCF_null]`.

Modes:
  --mode verify : Full zero-leakage ALL-8 CV (`s1..s4 x 2m`, `rep=0..2 -> rep=3`) head-to-head vs Day-4 live `v5.2`!
                  Saves `prod_v6/t3_v6_oof_temps.json` & `prod_v6/t3_v6_all8_summary.json`.
  --mode infer  : Production inference on `test/task3` (21,984 imgs) using full 4-session models -> `prod_v6/preds_task3.npz`
                  (cleanly staged for Day-6; NEVER mixed into Day-5 Task-2-only staggered package!).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5 import fit_pooled_krr_v5_t3_scorer
from prod_task3_v5_p1 import (
    GRID_9_1PX,
    GRID_25_2PX,
    W_CLEAN,
    load_spec_cluster_bank,
    predict_stn_grid,
    score_grid_microgaze_gpu,
)
from prod_train_v6 import project_dwhite_features
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    score_contrastive_block_warped,
    wait_for_free_vram,
)
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
)

W_V6_T3_8V = {
    "A1_v6_eocf": 0.14,
    "A3_v5": 0.10,
    "A4_v5": 0.07,
    "A5_v6_eocf": 0.19,
    "V6_CrossMouse": 0.18,
    "KRR_v5": 0.05,
    "C_v5": 0.17,
    "D_white_gated_v6": 0.10,
}

# Verified 10-view WMSE + EOCF Loss-Diverse Task 3 ensemble (strictly beats 8-view on BOTH mice, Bin, Spec435, ex_dSG, MI, Top1!)
W_V6_T3 = {
    "A1_v6_eocf": 0.08,
    "A1_v5": 0.08,
    "A3_v5": 0.09,
    "A4_v5": 0.06,
    "A5_v6_eocf": 0.11,
    "A5_v5": 0.10,
    "V6_CrossMouse": 0.16,
    "KRR_v5": 0.05,
    "C_v5": 0.17,
    "D_white_gated_v6": 0.10,
}

CNN_T3_V6_SPECS = [
    dict(key="A1_v6_eocf",    kind="v1pro",      root="v6", subdir="A1_v6_eocf",           rep="rc12",    tf="anscombe", gabor_scales=2, n_t3=2, n_full=4),
    dict(key="A1_v5",         kind="v1pro",      root="v5", subdir="A1_v1pro_rc12_ansc",   rep="rc12",    tf="anscombe", gabor_scales=2, n_t3=2, n_full=4),
    dict(key="A3_v5",         kind="v1pro",      root="v5", subdir="A3_v1pro_rc12ns_ansc", rep="rc12_ns", tf="anscombe", gabor_scales=1, n_t3=1, n_full=3),
    dict(key="A4_v5",         kind="v1pro",      root="v5", subdir="A4_v1pro_bin5_ansc",   rep="bin5",    tf="anscombe", gabor_scales=1, n_t3=1, n_full=3),
    dict(key="A5_v6_eocf",    kind="pyramid",    root="v6", subdir="A5_v6_eocf",           rep="rc12",    tf="pow75",    gabor_scales=2, n_t3=2, n_full=4),
    dict(key="A5_v5",         kind="pyramid",    root="v5", subdir=A5_NAME,                rep="rc12",    tf="pow75",    gabor_scales=2, n_t3=2, n_full=4),
    dict(key="V6_CrossMouse", kind="crossmouse", root="cm", subdir="V6_CrossMouse",        rep="rc12",    tf="pow75",    gabor_scales=2, n_t3=2, n_full=4),
]

CNN_T3_V5_ONLY_SPECS = []


def _vdir(spec: dict, mouse: str) -> Path:
    if spec["root"] == "v6":
        return PROD_V6_DIR / mouse / spec["subdir"]
    if spec["root"] == "v5":
        return PROD_V5_DIR / mouse / spec["subdir"]
    return PROD_V6_DIR / spec["subdir"] / mouse


def _ckpath(spec: dict, mouse: str, fname: str) -> Path:
    if spec["root"] == "cm":
        return PROD_V6_DIR / spec["subdir"] / fname
    return _vdir(spec, mouse) / fname


@torch.no_grad()
def predict_v6_grid(
    models: list,
    mouse: str,
    per_model_shifts: List[Tuple[float, float]],
    shift_coords: List[Tuple[float, float]],
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    sess_idx: int,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Predict all individual sharp shifts (len(shift_coords), N, D) for V6CrossMouseModel."""
    N = len(raw_1ch)
    ro0 = models[0].readouts[mouse]
    D = ro0.n_units * ro0.n_bins
    out = np.zeros((len(shift_coords), N, D), dtype=np.float32)
    for si, (oy, ox) in enumerate(shift_coords):
        out[si] = predict_v6_tta(
            models, mouse, raw_1ch, fe_dog, float(oy), float(ox),
            sess_idx=sess_idx, per_model_shifts=per_model_shifts,
            tta=False, batch_size=batch_size, device=device,
        )
    return out


def eval_t3_exact(
    ll: np.ndarray,
    gt: np.ndarray,
    O_mat: np.ndarray,
    sink_temp: float,
    device: str = "cuda:0",
) -> dict:
    """Exact analytical E[OCF_null] evaluation supporting BOTH binary (2748,2748) & expanded Spec435 (3183,2748) O_mat!"""
    N = len(gt)
    P = sinkhorn_log(ll, temp=float(sink_temp), n_iters=50, device=device)
    pred = mbr_select(P, O_mat, device=device)
    ocf = float(O_mat[pred, gt].mean())
    ex_null = float(O_mat[pred].mean())
    p_true = np.clip(P[np.arange(N), gt], 1e-12, 1.0)
    mi = float(np.log2(N) + np.mean(np.log2(p_true)))
    top1 = float(100.0 * np.mean(P.argmax(axis=1) == gt))
    pfrac = float(100.0 * np.mean(pred >= N))
    return {"OCF": ocf, "ex_dSG": ocf - ex_null, "MI": mi, "Top1": top1, "proto_pct": pfrac}


def compute_view_t3_mg25_oof(
    mouse: str,
    spec: dict,
    raw_1ch: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    shift_coords: List[Tuple[float, float]],
    gain_sigma: float = 0.20,
    temp_gaze: float = 0.80,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
) -> List[np.ndarray]:
    """Compute (or load cached) exact `asub` W-space MG25+ptGain OOF LLs (`s=0..3`) for a CNN view on `rep=0..2 -> rep=3`."""
    vk = spec["key"]
    cache_dir = PROD_V6_DIR / "t3_v6_mg25_oof_cache" / mouse
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"{vk}_mg25.npz"
    if cp.exists():
        with np.load(cp, allow_pickle=False) as z:
            return [z[f"s{s+1}"].astype(np.float32) for s in range(4)]

    idx_9 = [shift_coords.index(sh) for sh in GRID_9_1PX]
    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=spec["rep"], transform=spec["tf"])
    B = ev_raw.shape[-1]; D = U * B
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

    wait_for_free_vram(1.6)
    models, sh_list = [], []
    for sd in range(spec["n_t3"]):
        if spec["kind"] == "crossmouse":
            m, sh_map, _ = load_v6_crossmouse_ckpt(_ckpath(spec, mouse, f"t3_joint_seed_{sd}.pt"), device=device)
            sh = sh_map[mouse]
        elif spec["kind"] == "pyramid":
            m, sh = load_v5_pyramid_checkpoint(_ckpath(spec, mouse, f"t3_cal_seed_{sd}.pt"), device=device)
        else:
            m, sh = load_v5_v1_checkpoint(_ckpath(spec, mouse, f"t3_cal_seed_{sd}.pt"), device=device)
        models.append(m); sh_list.append(sh)
    sh3 = np.mean(sh_list, axis=0).astype(np.float32)

    preds_g = np.zeros((4, len(shift_coords), N_CHARS_TRAIN, D), dtype=np.float32)
    for s in range(4):
        pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
        if spec["kind"] == "crossmouse":
            preds_g[s] = predict_v6_grid(models, mouse, pms, shift_coords, raw_1ch, fe_dog, sess_idx=s, batch_size=256, device=device)
        else:
            preds_g[s] = predict_stn_grid(models, pms, shift_coords, raw_1ch, g_map[spec["gabor_scales"]], sess_idx=s, is_pyramid=(spec["kind"] == "pyramid"), batch_size=256, device=device)
    for m in models:
        del m
    torch.cuda.empty_cache()

    preds_tta = preds_g[:, idx_9].mean(axis=1)
    same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
    oth_l = []
    for s in range(4):
        oths = [os for os in range(4) if os != s]
        ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
        oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

    sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
    W_inv3 = np.linalg.inv(sc3_b.W)
    V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

    lls_v = []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3_b.W.copy(); sc_cv.V_base = sc3_b.V_base.copy()
        srcs_c = [
            np.concatenate([preds_tta[cs] for cs in cal_ss], axis=0),
            np.concatenate([same_l[cs] for cs in cal_ss], axis=0),
            np.concatenate([oth_l[cs] for cs in cal_ss], axis=0),
        ]
        Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
        W_eb = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
        sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, W_eb, srcs_c, W_inv=W_inv3), n_trials=1.0)
        same_w = same_l[val_s].astype(np.float64) @ sc_cv.W
        oth_w = oth_l[val_s].astype(np.float64) @ sc_cv.W
        w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
        base_w = same_w * w1[None, :] + oth_w * w2[None, :]
        mu_g_w = [
            (sc_cv.b[None, :] * ((preds_g[val_s, si].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w)).astype(np.float32)
            for si in range(len(shift_coords))
        ]
        ll_s = score_grid_microgaze_gpu(
            Y_val_3[val_s], mu_g_w, shift_coords, sc_cv, V_s3[val_s],
            kappa=0.5, gain_sigma=gain_sigma, temp_gaze=temp_gaze, prior_gaze=prior_gaze,
            device=device, templates_in_w_space=True,
        )
        lls_v.append(ll_s)
    np.savez(cp, **{f"s{s+1}": lls_v[s] for s in range(4)})
    return lls_v


def compute_krr_t3_ptgain_oof(mouse: str, raw_1ch: np.ndarray, ref_stats: dict, gain_sigma: float = 0.20, device: str = "cuda:0") -> List[np.ndarray]:
    cache_dir = PROD_V6_DIR / "t3_v6_mg25_oof_cache" / mouse
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / "KRR_v5_ptgain.npz"
    if cp.exists():
        with np.load(cp, allow_pickle=False) as z:
            return [z[f"s{s+1}"].astype(np.float32) for s in range(4)]

    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    B = ev_raw.shape[-1]; D = U * B
    sh3 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
    Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
    preds_k3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    for s in range(4):
        ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
        w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
        preds_k3[s] = predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device)
    oth_k = []
    for si in range(4):
        oths = [os for os in range(4) if os != si]
        ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
        oth_k.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))
    sc3_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_k3.mean(0))
    W_inv3_k = np.linalg.inv(sc3_k.W)
    V_s3_k = [sc3_k.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
    lls_k = []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_k = CalibratedWhitenedScorer(alpha=0.60); sc_k.W = sc3_k.W.copy(); sc_k.V_base = sc3_k.V_base.copy()
        srcs_c = [
            np.concatenate([preds_k3[cs] for cs in cal_ss], axis=0),
            np.concatenate([Y_s3_m[cs] for cs in cal_ss], axis=0),
            np.concatenate([oth_k[cs] for cs in cal_ss], axis=0),
        ]
        Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
        Web = fit_eb_weights(sc_k.W, Yc, srcs_c, ridge_w=100.0)
        sc_k.fit_calibration(Yc, apply_eb_weights(sc_k.W, Web, srcs_c, W_inv=W_inv3_k), n_trials=1.0)
        ll_k = sc_k.score_ll(Y_val_3[val_s], apply_eb_weights(sc_k.W, Web, [preds_k3[val_s], Y_s3_m[val_s], oth_k[val_s]], W_inv=W_inv3_k), V_query=V_s3_k[val_s], n_trials=1.0, kappa=0.5, gain_sigma=gain_sigma)
        lls_k.append(ll_k)
    np.savez(cp, **{f"s{s+1}": lls_k[s] for s in range(4)})
    return lls_k


def run_verify(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, u_cap: float = 15.8, device: str = "cuda:0"):
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    _, O_exp, bank_meta = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=u_cap)
    print("=" * 124)
    print("TASK 3 PRODUCTION V6 ALL-8 ZERO-LEAKAGE CV VERIFICATION (V6 8-View + MG25 + Spec435 vs Live Day-4 v5.2!)")
    print("=" * 124, flush=True)

    w_v52_map = {"A1_v5": 0.20, "A3_v5": 0.14, "A4_v5": 0.10, "A5_v5": 0.28, "KRR_v5": 0.06, "C_v5": 0.22}
    systems = {
        "v52_live_ref":   w_v52_map,
        "v6_eocf_only":   {"A1_v6_eocf": 0.20, "A3_v5": 0.14, "A4_v5": 0.10, "A5_v6_eocf": 0.28, "KRR_v5": 0.06, "C_v5": 0.22},
        "v6_plus_cm":     {"A1_v6_eocf": 0.16, "A3_v5": 0.11, "A4_v5": 0.08, "A5_v6_eocf": 0.21, "V6_CrossMouse": 0.20, "KRR_v5": 0.05, "C_v5": 0.19},
        "v6_full_8v":     W_V6_T3_8V,
        "v6_v5_loss_div": W_V6_T3,
    }
    res_bin = {sn: [] for sn in systems}
    res_exp = {sn: [] for sn in systems}
    sg_exp = {sn: [] for sn in systems}
    oof_temps_out = {}

    for mouse in ("mice1", "mice2"):
        mult = 0.85 if mouse == "mice1" else 0.95
        oof_lls: Dict[str, List[np.ndarray]] = {}
        oof_ts: Dict[str, List[float]] = {}
        for spec in CNN_T3_V6_SPECS + CNN_T3_V5_ONLY_SPECS:
            vk = spec["key"]
            lls_v = compute_view_t3_mg25_oof(mouse, spec, raw_1ch, g_map, fe_dog, GRID_25_2PX, device=device)
            oof_lls[vk] = lls_v
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_v]
            print(f"  [{mouse}] {vk:15s} MG25 OOF ready (T={np.mean(oof_ts[vk]):.3f})", flush=True)

        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        oof_lls["C_v5"] = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        oof_lls["D_white_gated_v6"] = [np.load(dw_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]

        # Strict nested-LOFO Sinkhorn temperature & fusion per system
        for sn, wmap in systems.items():
            keys = [k for k, w in wmap.items() if w > 0]
            ws = [wmap[k] for k in keys]
            fused_s = []
            ts_s = []
            for s in range(4):
                # Strict LOFO per-view temperatures from other 3 sessions!
                cal_ss = [cs for cs in range(4) if cs != s]
                t_cal_v = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys]
                ll_f = fuse_calibrated_lls([oof_lls[k][s] for k in keys], ws, t_cal_v)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))

            for val_s in range(4):
                cal_ss = [cs for cs in range(4) if cs != val_s]
                t_sink_cv = float(np.mean([ts_s[cs] for cs in cal_ss]))
                res_bin[sn].append(eval_t3_exact(fused_s[val_s], all_chars, O_dir, sink_temp=t_sink_cv * mult, device=device))
                res_exp[sn].append(eval_t3_exact(fused_s[val_s], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device))
                perm = np.random.default_rng(7700 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                sg_exp[sn].append(eval_t3_exact(fused_s[val_s][perm], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device))

            if sn == "v6_v5_loss_div":
                per_v_full = {k: float(np.mean(oof_ts[k])) for k in keys}
                t_sink_full = float(np.mean(ts_s))
                oof_temps_out[mouse] = {"per_view_t": per_v_full, "t_sink_oof": t_sink_full, "t_sink_per_s": ts_s}

    print("\n" + "=" * 124)
    print("FINAL ALL-8 T3 ZERO-LEAKAGE CV HEAD-TO-HEAD (STRICT NESTED-LOFO TEMPS + EXACT ANALYTICAL E[null])")
    print("=" * 124, flush=True)
    summary = {}
    base_exp = float(np.mean([r["OCF"] for r in res_exp["v52_live_ref"]]))
    base_bin = float(np.mean([r["OCF"] for r in res_bin["v52_live_ref"]]))
    for sn in systems:
        mb = float(np.mean([r["OCF"] for r in res_bin[sn]]))
        me = float(np.mean([r["OCF"] for r in res_exp[sn]]))
        de = float(np.mean([r["ex_dSG"] for r in res_exp[sn]]))
        mi = float(np.mean([r["MI"] for r in res_exp[sn]]))
        t1 = float(np.mean([r["Top1"] for r in res_exp[sn]]))
        m1 = float(np.mean([r["OCF"] for r in res_exp[sn][:4]]))
        m2 = float(np.mean([r["OCF"] for r in res_exp[sn][4:]]))
        sg_o = float(np.mean([r["OCF"] for r in sg_exp[sn]]))
        sg_t1 = float(np.mean([r["Top1"] for r in sg_exp[sn]]))
        summary[sn] = {
            "bin_ALL8": mb, "bin_delta": mb - base_bin,
            "spec_ALL8": me, "spec_delta": me - base_exp,
            "spec_ex_dSG": de, "MI": mi, "Top1": t1, "m1": m1, "m2": m2,
            "sg_null_ocf": sg_o, "sg_null_t1": sg_t1,
            "folds_spec": [round(r["OCF"], 3) for r in res_exp[sn]],
        }
        print(
            f"  [{sn:14s}] Bin={mb:6.3f} ({mb-base_bin:+6.3f}) | Spec435={me:6.3f} ({me-base_exp:+6.3f}) "
            f"ex_dSG={de:+6.3f} MI={mi:.3f}b T1={t1:5.2f}% | m1={m1:5.2f} m2={m2:5.2f} | SG={sg_o:5.2f} ({sg_t1:.2f}%)",
            flush=True,
        )
    (PROD_V6_DIR / "t3_v6_oof_temps.json").write_text(json.dumps(oof_temps_out, indent=2), encoding="utf-8")
    (PROD_V6_DIR / "t3_v6_all8_summary.json").write_text(json.dumps({"summary": summary, "oof_temps": oof_temps_out, "bank_meta": bank_meta}, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V6 VERIFY COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


def run_infer(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, out_dir: Path, u_cap: float = 15.8, device: str = "cuda:0"):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_p = PROD_V6_DIR / "t3_v6_oof_temps.json"
    assert oof_p.exists(), f"Missing {oof_p}; run --mode verify first!"
    oof_temps = json.loads(oof_p.read_text(encoding="utf-8"))
    action_u8, O_exp, bank_meta = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=u_cap)
    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}
    task3_preds_u8, task3_bin_u8 = {}, {}
    t3_diag = {"bank_meta": bank_meta, "w_v6_t3": W_V6_T3, "mult_by_mouse": mult_by_mouse, "blocks": {}}

    for mouse in ("mice1", "mice2"):
        t_m = time.time()
        per_view_t = oof_temps[mouse]["per_view_t"]
        t_sink_oof = float(oof_temps[mouse]["t_sink_oof"])
        print(f"\n{'='*110}\nTASK 3 V6 PRODUCTION (DAY-6 CANDIDATE): {mouse.upper()} (T_sink={t_sink_oof:.4f}, mult={mult_by_mouse[mouse]})\n{'='*110}", flush=True)

        a1_v5_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        a1_v5_full_sh = np.load(a1_v5_dir / "full_shifts.npy")
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        cmeta = json.loads((c_dir / "done_v5.json").read_text())
        dwmeta = json.loads((dw_dir / "done_v6.json").read_text())

        per_sess_lls = {s: [] for s in range(4)}
        per_sess_ws = {s: [] for s in range(4)}
        per_sess_ts = {s: [] for s in range(4)}
        sids_map = {}
        a1_tr_clean, a1_te_clean, a1_te_4d, a1_raw_bundle = None, None, None, None

        # 1) Active CNN views (A1_v6_eocf, A3_v5, A4_v5, A5_v6_eocf, V6_CrossMouse) with MG25 + ptGain!
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            vd = _vdir(spec, mouse)
            sc_t3, ex_t3 = load_scorer(vd / "calib_t3.npz")
            W_eb = ex_t3["W_eb"]
            full_sh = np.load(vd / "full_shifts.npy")
            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=spec["rep"], transform=spec["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            te_blks = load_mouse_test_blocks(mouse, "task3", rep_name=spec["rep"], transform=spec["tf"])

            Y_tr_c, Y_te_c, Y_te_4d, V_sess = [], [], [], []
            for s in range(4):
                sids_map[s] = te_blks[s]["sample_ids"]
                tr_c, te_c = preprocess_train_and_test_same_session(ev_tr_raw[s], pre_tr_raw[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True)
                Y_tr_c.append(tr_c); Y_te_4d.append(te_c); Y_te_c.append(te_c[:, 0].reshape(N_CHARS_TRAIN, D))
                V_sess.append(sc_t3.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D)))
            if vk == "A1_v6_eocf":
                a1_tr_clean, a1_te_clean, a1_te_4d = Y_tr_c, Y_te_c, Y_te_4d
                res_f1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_c], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_f1, U, B, D)

            wait_for_free_vram(1.6)
            models, sh_list = [], []
            for sd in range(spec["n_full"]):
                if spec["kind"] == "crossmouse":
                    m, sh_map, _ = load_v6_crossmouse_ckpt(_ckpath(spec, mouse, f"full_seed_{sd}.pt"), device=device)
                    sh = sh_map[mouse]
                elif spec["kind"] == "pyramid":
                    m, sh = load_v5_pyramid_checkpoint(_ckpath(spec, mouse, f"full_seed_{sd}.pt"), device=device)
                else:
                    m, sh = load_v5_v1_checkpoint(_ckpath(spec, mouse, f"full_seed_{sd}.pt"), device=device)
                models.append(m); sh_list.append(sh)

            for s in range(4):
                wait_for_free_vram(1.6)
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                if spec["kind"] == "crossmouse":
                    preds_g_s = predict_v6_grid(models, mouse, pms, GRID_25_2PX, raw_1ch, fe_dog, sess_idx=s, batch_size=256, device=device)
                else:
                    preds_g_s = predict_stn_grid(models, pms, GRID_25_2PX, raw_1ch, g_map[spec["gabor_scales"]], sess_idx=s, is_pyramid=(spec["kind"] == "pyramid"), batch_size=256, device=device)
                same_s = Y_tr_c[s].mean(1).reshape(N_CHARS_TRAIN, D)
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((full_sh[oths, 0] - full_sh[s, 0]) ** 2 + (full_sh[oths, 1] - full_sh[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
                oth_s = sum(wp[k] * Y_tr_c[os].mean(1).reshape(N_CHARS_TRAIN, D) for k, os in enumerate(oths))
                same_w = same_s.astype(np.float64) @ sc_t3.W
                oth_w = oth_s.astype(np.float64) @ sc_t3.W
                w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
                base_w = same_w * w1[None, :] + oth_w * w2[None, :]
                mu_g_w = [
                    (sc_t3.b[None, :] * ((preds_g_s[si].astype(np.float64) @ sc_t3.W) * w0[None, :] + base_w)).astype(np.float32)
                    for si in range(len(GRID_25_2PX))
                ]
                ll_s = score_grid_microgaze_gpu(
                    Y_te_c[s], mu_g_w, GRID_25_2PX, sc_t3, V_sess[s],
                    kappa=0.5, gain_sigma=0.20, temp_gaze=0.80, prior_gaze=0.25,
                    device=device, templates_in_w_space=True,
                )
                per_sess_lls[s].append(ll_s); per_sess_ws[s].append(W_V6_T3[vk]); per_sess_ts[s].append(per_view_t[vk])
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vk:15s} (MG25 + ptGain, T={per_view_t[vk]:.3f})", flush=True)

        # 2) KRR_v5 with ptGain
        ev_1, pre_1, res_f1, U1, B1, D1 = a1_raw_bundle
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t3_scorer(mouse, ev_1, pre_1, res_f1, raw_1ch, ref_stats, device=device)
        Y_s_m1 = [Y.mean(1).reshape(N_CHARS_TRAIN, D1).astype(np.float32) for Y in a1_tr_clean]
        for s in range(4):
            ds_all = np.sqrt((a1_v5_full_sh[:, 0] - a1_v5_full_sh[s, 0]) ** 2 + (a1_v5_full_sh[:, 1] - a1_v5_full_sh[s, 1]) ** 2)
            wp_all = np.exp(-0.5 * (ds_all / 2.5) ** 2); wp_all[s] *= 1.5; wp_all /= wp_all.sum()
            w_u = np.repeat(wp_all[None, :], U1, axis=0).astype(np.float32)
            pred_k = predict_shift_aligned_krr_loo(raw_1ch, Y_s_m1, a1_v5_full_sh, (float(a1_v5_full_sh[s, 0]), float(a1_v5_full_sh[s, 1])), w_u, U1, B1, ref_stats, lam=0.35, device=device)
            oths = [os for os in range(4) if os != s]
            ds_o = np.sqrt((a1_v5_full_sh[oths, 0] - a1_v5_full_sh[s, 0]) ** 2 + (a1_v5_full_sh[oths, 1] - a1_v5_full_sh[s, 1]) ** 2)
            wp_o = np.exp(-0.5 * (ds_o / 2.5) ** 2); wp_o /= wp_o.sum()
            oth_s = sum(wp_o[k] * Y_s_m1[os] for k, os in enumerate(oths))
            Mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, Y_s_m1[s], oth_s], W_inv=W_inv_krr)
            V_sk = sc_krr.estimate_trial_var_from_block(a1_tr_clean[s].reshape(N_CHARS_TRAIN, 4, D1))
            ll_k = sc_krr.score_ll(a1_te_clean[s], Mu_k, V_query=V_sk, n_trials=1.0, kappa=0.5, use_calibration=True, gain_sigma=0.20)
            per_sess_lls[s].append(ll_k); per_sess_ws[s].append(W_V6_T3["KRR_v5"]); per_sess_ts[s].append(per_view_t["KRR_v5"])

        # 3) C_v5 Contrastive Fine24 & 4) D_white_gated_v6 (5 full_t3 seeds)
        b24_tr, aux_tr, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task3")
        wait_for_free_vram(1.6)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        dw_models = []
        P_y_dw, P_a_dw = None, None
        for sd in range(int(dwmeta["n_seeds"])):
            d_ck = torch.load(dw_dir / f"full_t3_seed_{sd}.pt", map_location="cpu", weights_only=False)
            if P_y_dw is None:
                P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
            dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
            dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_models.append(dm)

        for s in range(4):
            _, bmu, bsd = zscore_session(b24_tr[s])
            _, amu, asd = zscore_session(aux_tr[s])
            b_te = ((te_fine[s]["b24"] - bmu) / bsd).astype(np.float32)
            a_te = ((te_fine[s]["aux"] - amu) / asd).astype(np.float32)
            ll_c = score_contrastive_block_warped(c_models, raw_1ch, g_map[2], b_te, a_te, dy=float(a1_v5_full_sh[s, 0]), dx=float(a1_v5_full_sh[s, 1]), sess_idx=s, device=device)
            per_sess_lls[s].append(ll_c); per_sess_ws[s].append(W_V6_T3["C_v5"]); per_sess_ts[s].append(per_view_t["C_v5"])

            V_dw_s, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(a1_v5_full_sh[s, 0]), float(a1_v5_full_sh[s, 1]), ref_stats=ref_stats, device=device)
            X_dw_te = project_dwhite_features(a1_te_4d[s], a_te, P_y_dw, P_a_dw)
            ll_dw = score_dwhite_models(dw_models, X_dw_te, sess_idx=s, V_query=V_dw_s, device=device)
            per_sess_lls[s].append(ll_dw); per_sess_ws[s].append(W_V6_T3["D_white_gated_v6"]); per_sess_ts[s].append(per_view_t["D_white_gated_v6"])

        for m in c_models + dw_models:
            del m
        torch.cuda.empty_cache()

        for s in range(4):
            ll_f = fuse_calibrated_lls(per_sess_lls[s], per_sess_ws[s], per_sess_ts[s])
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * mult_by_mouse[mouse], n_iters=50, device=device)
            act_exp = mbr_select(P_mbr, O_exp, device=device)
            act_bin = mbr_select(P_mbr, O_dir, device=device)
            imgs_exp = action_u8[act_exp]
            imgs_bin = action_u8[act_bin]
            np.save(out_dir / f"t3_v6_ll_ens_{mouse}_s{s+1}.npy", ll_f.astype(np.float32))
            for r_i, sid in enumerate(sids_map[s]):
                task3_preds_u8[sid] = imgs_exp[r_i]
                task3_bin_u8[sid] = imgs_bin[r_i]
            mp = float(P_mbr.max(1).mean())
            n05 = int((P_mbr.max(1) > 0.5).sum())
            pfrac = float((act_exp >= N_CHARS_TRAIN).mean())
            ink128 = float((imgs_exp >= 128).mean())
            t3_diag["blocks"][f"{mouse}_s{s+1}"] = {"t_sink_oof": t_sink_oof, "mult": mult_by_mouse[mouse], "mean_maxP": mp, "n_gt05": n05, "proto_frac": pfrac, "unique_actions": int(len(np.unique(act_exp))), "mean_ink128": ink128}
            print(f"  [{mouse} T3 s{s+1}] maxP={mp:.4f} | >0.5={n05:3d} | proto%={100*pfrac:4.1f}% | uniq={len(np.unique(act_exp)):4d} | ink={ink128:.4f}", flush=True)
        print(f"  [{mouse}] done in {time.time()-t_m:.1f}s", flush=True)

    assert len(task3_preds_u8) == 21984
    ordered_exp = np.stack([task3_preds_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    ordered_bin = np.stack([task3_bin_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    assert ordered_exp.dtype == np.uint8 and int((ordered_exp.max(axis=(1, 2)) == 0).sum()) == 0
    assert int((ordered_exp.min(axis=(1, 2)) == 255).sum()) == 0
    mean_ink = float((ordered_exp >= 128).mean())
    assert 0.08 < mean_ink < 0.40
    np.savez_compressed(out_dir / "preds_task3.npz", images=ordered_exp)
    np.savez_compressed(out_dir / "preds_task3_bin2748.npz", images=ordered_bin)
    (out_dir / "task3_diagnostics_v6.json").write_text(json.dumps(t3_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V6 (DAY-6 CANDIDATE) INFER COMPLETE ({(time.time()-t0)/60.0:.2f}m)! Saved {out_dir / 'preds_task3.npz'} (ink={mean_ink:.4f}) <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "infer"], required=True)
    ap.add_argument("--out-dir", type=str, default=str(PROD_V6_DIR))
    ap.add_argument("--u-cap", type=float, default=15.8)
    args = ap.parse_args()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    if args.mode == "verify":
        run_verify(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, u_cap=args.u_cap, device=device)
    else:
        run_infer(raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats, Path(args.out_dir), u_cap=args.u_cap, device=device)


if __name__ == "__main__":
    main()
