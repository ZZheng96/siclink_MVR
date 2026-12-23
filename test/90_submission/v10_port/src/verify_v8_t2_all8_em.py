"""Production v8 Task 2 ALL-8 LOSO Verifier + GW-Guided 10-View Joint EM + Dual-Subspace Free-Rotation GW + 8-Fold EM-SG (`verify_v8_t2_all8_em.py`).

Integrates ALL Round-8 Task-2 breakthroughs cleanly on top of live Day-5 `v6.1` (`50.179`, Kaggle LB `61.98057`):
  1. Scaled multi-seed `V7_CrossMouse_HiRes4` (`K=4` subunits on `64x64 + 32x32` + zero-mean `sess_d_mu`, `eocf_t6 lam=50`)
     in a clean 10-view ensemble (`A1_v6, A5_v6, V7_CrossMouse_HiRes4, V6_CrossMouse, A3_v5, A4_v5, KRR_v5, C_v5, D_white_v6 + 8% FanoQP-EM`)
     with exact model-outer GPU `49-shift` EM-adapted MicroGaze (`compute_v7cm_em_shift_preds_gpu`)!
  2. Dual-Subspace Free-Rotation Target-Own-Subspace Alignment (`rc12_ansc` + `rc12_pow75` unsupervised 4-rep signal subspaces,
     100% invariant to unit permutations & orthogonal cortical rotations!), tested BOTH:
       - Post-EM on top of `v8_em5_mg49_au` (using EM-adapted CNN predictions + `B_emp12` + `B_vis`!)
       - In-EM GW-Guided Joint EM (injecting `Q_gw` into EM Rounds 2..5 + Post-EM refinement!)
  3. Strict LOFO OOF calibration + strict Nested-LOFO `lam_gw` + FULL 8-Fold End-to-End EM-SwapGuard
     + ALL-8 Column-Permuted Source Causal Ablation (`ColPermAbl`) + Unit+Col Null (`SG_uc`)!

All caches & summaries saved strictly under `/data/siclink/work/prod_v8/t2_v8_cv/`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    _compute_em_shift_preds_gpu,
    eval_ll_exact_analytical,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk3_encoder_poc import extract_v7_em_features, fit_v7_slot_c1b_em
from exp_r8_t2_gw_and_transport import (
    build_encoder_embedding,
    build_unsupervised_signal_embedding,
    build_unsupervised_signal_subspace_4rep,
    score_subspace_4rep_ptgain,
    sinkhorn_gpu_t,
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
from prod_task3_v5_p1 import GRID_25_2PX
from prod_train_v6 import project_dwhite_features
from prod_train_v8 import PROD_V8_DIR, V7CM_DIR, load_v7cm_ckpt, predict_v7cm_tta
from session_adapt import _fit_per_unit_session_weights, _score_calibrated_mu_direct, compute_rate_sim_session_weights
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
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    extract_v6_features_tta,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
)
from verify_v6_t2_all8_em import compute_v6_crossmouse_em_shift_preds_gpu

# Clean 10-view Production v8 Task 2 weights (summing to 1.00 before 8% FanoQP-EM)
W_V8_T2 = {
    "A1_v6_eocf": 0.13,
    "A2_v5": 0.00,                    # EM runs strictly to update 8% FanoQP-EM
    "A3_v5": 0.08,
    "A4_v5": 0.05,
    "A5_v6_eocf": 0.18,
    "V7_CrossMouse_HiRes4": 0.14,     # NEW K=4 multi-subunit 64x64+32x32 cross-mouse!
    "V6_CrossMouse": 0.08,            # Retained for 1-lobe + 4-subunit architectural diversity!
    "KRR_v5": 0.04,
    "C_v5": 0.16,
    "D_white_gated_v6": 0.14,
}
CNN_V8_SPECS = [
    dict(key="A1_v6_eocf",           kind="v1pro",      root="v6",  subdir="A1_v6_eocf",           rep="rc12",    tf="anscombe", gabor_scales=2, n_t2=2, n_full=4),
    dict(key="A2_v5",                kind="v1pro",      root="v5",  subdir="A2_v1pro_rc12_raw",    rep="rc12",    tf="raw",      gabor_scales=2, n_t2=2, n_full=4),
    dict(key="A3_v5",                kind="v1pro",      root="v5",  subdir="A3_v1pro_rc12ns_ansc", rep="rc12_ns", tf="anscombe", gabor_scales=1, n_t2=1, n_full=3),
    dict(key="A4_v5",                kind="v1pro",      root="v5",  subdir="A4_v1pro_bin5_ansc",   rep="bin5",    tf="anscombe", gabor_scales=1, n_t2=1, n_full=3),
    dict(key="A5_v6_eocf",           kind="pyramid",    root="v6",  subdir="A5_v6_eocf",           rep="rc12",    tf="pow75",    gabor_scales=2, n_t2=2, n_full=4),
    dict(key="V6_CrossMouse",        kind="crossmouse", root="cm",  subdir="V6_CrossMouse",        rep="rc12",    tf="pow75",    gabor_scales=2, n_t2=2, n_full=4),
    dict(key="V7_CrossMouse_HiRes4", kind="v7cm",       root="v7c", subdir="V7_CrossMouse_HiRes4", rep="rc12",    tf="pow75",    gabor_scales=2, n_t2=2, n_full=4),
]
ALL_CNN_V8 = [s["key"] for s in CNN_V8_SPECS]


def _view_dir(spec: dict, mouse: str) -> Path:
    if spec["root"] == "v6":
        return PROD_V6_DIR / mouse / spec["subdir"]
    if spec["root"] == "v5":
        return PROD_V5_DIR / mouse / spec["subdir"]
    if spec["root"] == "cm":
        return PROD_V6_DIR / spec["subdir"] / mouse
    return V7CM_DIR / mouse


def _ckpt_path(spec: dict, mouse: str, name: str) -> Path:
    if spec["root"] == "cm":
        return PROD_V6_DIR / spec["subdir"] / name
    if spec["root"] == "v7c":
        return V7CM_DIR / name
    return _view_dir(spec, mouse) / name


@torch.no_grad()
def compute_v7cm_em_shift_preds_gpu(
    models_cpu: list,
    em_states: list,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    day_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact model-outer GPU 49-shift EM-adapted predictor for `V7CrossMouseModel` (`K=4` subunits), 100% matched to `fit_v7_slot_c1b_em`!"""
    M_cand = len(raw_1ch)
    ro0 = models_cpu[0].readouts[mouse]
    U, B_bins = ro0.n_units, ro0.n_bins
    D = U * B_bins
    S_grid = len(shift_coords)
    vy, vx = float(day_shift[0]), float(day_shift[1])
    out = np.zeros((S_grid, M_cand, D), dtype=np.float32)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)

    for m_c, es in zip(models_cpu, em_states):
        wait_for_free_vram(1.5)
        mg = m_c.to(device); mg.eval()
        try:
            ro = mg.readouts[mouse]
            mu0, _, _ = ro.get_rf_params(d_mu=None)
            mu_e, sig_e, rho_e = ro.get_rf_params(d_mu=es["d_mu"].to(device), d_raw_sig=es["d_sig"].to(device))
            g16 = ro._gaussian_masks(mu_e, sig_e, rho_e, 16)
            if ro.use_surround:
                mu2 = (mu_e + 0.35 * torch.tanh(ro.raw_dmu2)).clamp(-0.96, 0.96)
                sig2 = (F.softplus(ro.raw_sig2) + 0.08).clamp(max=1.4)
                sp16_em = g16 + (ro.surr_w + es["d_surr"].to(device))[:, None] * ro._gaussian_masks(mu2, sig2, rho_e, 16)
            else:
                sp16_em = g16
            if ro.use_sp_resid:
                sp16_em = sp16_em + ro.sp16_resid
            fw_em = ro.feat_w.detach() + es["d_fw"].to(device)
            w64_em = ro.sub64_w.detach() + es["d_w64"].to(device)
            w32_em = ro.sub32_w.detach() + es["d_w32"].to(device)
            T_em = (ro.temp_basis[None] + ro.temp_delta).detach() + es["d_T"].to(device)
            gn_em = es["gain"].to(device)
            bs_em = es["bias"].to(device)
            b0 = ro.shared_bias.detach()
            inv_nm = 1.0 / float(len(models_cpu))

            for si, (oy, ox) in enumerate(shift_coords):
                dy_t = torch.tensor(float(vy + oy), dtype=torch.float32, device=device)
                dx_t = torch.tensor(float(vx + ox), dtype=torch.float32, device=device)
                p_cur = np.empty((M_cand, D), dtype=np.float32)
                for st in range(0, M_cand, batch_size):
                    rb = raw_gpu[st:st + batch_size]
                    xb = frontend(warp_raw_bicubic(rb, dy_t, dx_t))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f64, f32, f16 = mg.core(xb)
                    hc = torch.einsum("ncp,up->nuc", f16.float(), sp16_em)
                    h64 = ro._sample_subunits(f64.float(), mu0)
                    h32 = ro._sample_subunits(f32.float(), mu0)
                    z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nukc,ukcr->nur", h64, w64_em) + torch.einsum("nukc,ukcr->nur", h32, w32_em)
                    y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                    p_cur[st:st + batch_size] = (y * gn_em[None] + bs_em[None]).reshape(len(rb), D).cpu().numpy()
                out[si] += p_cur * inv_nm
        finally:
            mg.cpu()
            torch.cuda.empty_cache()
    del raw_gpu
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def compute_dual_subspace_gw_potential(
    P_cur: torch.Tensor,
    Z_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],  # list of (Z4_sub, Zm_sub, w_wien)
    B_src: torch.Tensor,
    chol_B: torch.Tensor,
    use_ptgain: bool = False,
    h_diag: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-step Dual-Subspace Free-Rotation Target-Own-Subspace Alignment potential Q_n (unit global RMS).

    When `h_diag` (exact ridge hat-matrix diagonal `diag(B (B^T B + rI)^{-1} B^T)`) is provided, applies
    exact Woodbury Leave-One-Out (LOO) Ridge (`mu_sub_loo = (mu_sub - h_diag * Y_bar) / (1 - h_diag)`),
    eliminating 100% of character self-echo (`H_jj^{LOO} == 0` identically)!
    """
    Q_acc = None
    for Z4_s, Zm_s, ww_s in Z_pairs:
        Y_bar = P_cur.T @ Zm_s
        M_hat = torch.cholesky_solve(B_src.T @ Y_bar, chol_B)
        mu_sub = B_src @ M_hat
        if h_diag is not None:
            mu_sub = (mu_sub - h_diag[:, None] * Y_bar) / (1.0 - h_diag[:, None])
        Q_s = score_subspace_4rep_ptgain(Z4_s, mu_sub, ww_s, gain_sigma=0.20, use_ptgain=use_ptgain)
        Q_s = Q_s - Q_s.mean(dim=1, keepdim=True)
        Q_s = Q_s / (float(torch.sqrt(Q_s.square().mean()).item()) + 1e-8)
        Q_acc = Q_s if Q_acc is None else (Q_acc + Q_s)
    Q_acc = Q_acc / float(len(Z_pairs))
    Q_acc = Q_acc - Q_acc.mean(dim=1, keepdim=True)
    return Q_acc / (float(torch.sqrt(Q_acc.square().mean()).item()) + 1e-8)


@torch.no_grad()
def run_post_em_dual_gw(
    L_unary: np.ndarray,
    t_unary: float,
    Z_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    B_src: torch.Tensor,
    lam_gw: float = 1.5,
    ridge: float = 20.0,
    n_steps: int = 8,
    eta: float = 0.45,
    use_ptgain: bool = False,
    loo_ridge: bool = False,
    sink_mult: float = 0.65,
    device: str = "cuda:0",
) -> np.ndarray:
    L_u = torch.as_tensor(L_unary, dtype=torch.float32, device=device)
    L0 = (L_u - L_u.mean(dim=1, keepdim=True)) / max(float(t_unary), 1e-6)
    if lam_gw <= 0.0:
        return L0.cpu().numpy()
    P = sinkhorn_gpu_t(L0, temp=sink_mult, n_iters=40)
    BtB = B_src.T @ B_src + float(ridge) * torch.eye(B_src.shape[1], device=device, dtype=torch.float32)
    chol_B = torch.linalg.cholesky(BtB)
    h_diag = None
    if loo_ridge:
        H_col = torch.cholesky_solve(B_src.T, chol_B)
        h_diag = (B_src.T * H_col).sum(dim=0).clamp(max=0.95)
    Q_last = None
    for _ in range(n_steps):
        Q_last = compute_dual_subspace_gw_potential(P, Z_pairs, B_src, chol_B, use_ptgain=use_ptgain, h_diag=h_diag)
        P_new = sinkhorn_gpu_t(L0 + float(lam_gw) * Q_last, temp=sink_mult, n_iters=35)
        P = (1.0 - eta) * P + eta * P_new
    out = (L0 + float(lam_gw) * Q_last).cpu().numpy().astype(np.float32)
    del L_u, L0, P, BtB, chol_B, Q_last
    if h_diag is not None:
        del h_diag
    return out


def build_rich_b_all(
    pred_list: List[np.ndarray],
    W_list: List[np.ndarray],
    B_emp12: torch.Tensor,
    B_vis: torch.Tensor,
    device: str = "cuda:0",
) -> torch.Tensor:
    B_enc = build_encoder_embedding(pred_list, W_list, max_rank=160, device=device)
    B_all = torch.cat([B_enc * 0.65, B_emp12 * 0.50, B_vis * 0.55], dim=1)
    B_all = B_all - B_all.mean(dim=0, keepdim=True)
    return B_all / B_all.norm(dim=1, keepdim=True).clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-em-lam", type=float, default=1.25)
    ap.add_argument("--all8-sg", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    cache_dir = PROD_V8_DIR / "t2_v8_cv"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    idx_49 = list(range(len(GRID_49_3PX)))
    mg_configs = [("mg49_au_t065_p15", idx_49, 0.65, 0.15)]
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    print("=" * 124)
    print(f"PRODUCTION V8 TASK 2 ALL-8 LOSO: 10-VIEW (+V7_CrossMouse_HiRes4) + GW-GUIDED JOINT EM (lam={args.in_em_lam}) + DUAL-SUBSPACE POST-EM GW + 8/8 EM-SG")
    print("=" * 124, flush=True)

    fold_records = []
    sg_nulls = []

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {(s["rep"], s["tf"]): load_mouse_train_tensors(mouse, rep_name=s["rep"], transform=s["tf"]) for s in CNN_V8_SPECS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        cnn_oof_t, cnn_oof_tg = {}, {}
        for spec in CNN_V8_SPECS:
            vk = spec["key"]; vd = _view_dir(spec, mouse)
            cnn_oof_t[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}.npy"), all_chars, device=device) for s in range(4)]
            cnn_oof_tg[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}_ptgain.npy"), all_chars, device=device) for s in range(4)]

        for val_s in range(4):
            cf = cache_dir / f"{mouse}_s{val_s+1}.npz"
            mf = cache_dir / f"{mouse}_s{val_s+1}_meta.json"
            tr_ss = [s for s in range(4) if s != val_s]
            cal_ss = tr_ss

            # Prepare dual target-own subspaces (ansc + pow75) + B_emp12 + B_vis (fast ~3s/fold!)
            ev_a, pre_a, U = raw_tensors[("rc12", "anscombe")]
            ev_p, pre_p, _ = raw_tensors[("rc12", "pow75")]
            B = ev_a.shape[-1]; D = U * B
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            Y_tr_p, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Y_tr_12a = np.concatenate([y.reshape(N_CHARS_TRAIN, 4, D) for y in Y_tr_a], axis=1)

            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            B_emp12, _ = build_unsupervised_signal_embedding(Y_tr_12a, alpha=0.45, max_rank=128, device=device)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as za1:
                a1_val_sh = tuple(float(x) for x in za1["val_shift"])
            X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_val_sh[0], a1_val_sh[1], ref_stats=ref_stats, device=device)
            K_vis = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
            ev_k, V_k = torch.linalg.eigh(torch.as_tensor(K_vis, dtype=torch.float32, device=device))
            ord_k = torch.argsort(ev_k.clamp_min(0.0), descending=True)[:160]
            B_vis = V_k[:, ord_k] * torch.sqrt(ev_k.clamp_min(0.0)[ord_k])[None, :]
            B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
            B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)
            del ev_k, V_k

            if cf.exists() and mf.exists():
                with np.load(cf, allow_pickle=False) as zc:
                    rec = {
                        "mouse": mouse, "val_s": val_s, "U": U, "B": B, "D": D,
                        "Y_val_4a": Y_val_4a, "Y_val_4p": Y_val_4p,
                        "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                        "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                        "B_all_pre": torch.as_tensor(zc["B_all_pre"]),
                        "B_all_em_no": torch.as_tensor(zc["B_all_em_no"]),
                        "B_all_em_gw": torch.as_tensor(zc["B_all_em_gw"]),
                        "B_all_em_no_sg": torch.as_tensor(zc["B_all_em_no_sg"]) if "B_all_em_no_sg" in zc else torch.as_tensor(zc["B_all_pre"]),
                        "B_all_em_gw_sg": torch.as_tensor(zc["B_all_em_gw_sg"]) if "B_all_em_gw_sg" in zc else torch.as_tensor(zc["B_all_pre"]),
                        "ll_no_gw": zc["ll_no_gw"], "ll_in_gw": zc["ll_in_gw"],
                        "ll_no_gw_sg": zc["ll_no_gw_sg"], "ll_in_gw_sg": zc["ll_in_gw_sg"],
                        "t_post_oof": float(zc["t_post_oof"]),
                    }
                fold_records.append(rec)
                meta = json.loads(mf.read_text())
                if "sg" in meta:
                    sg_nulls.append(meta["sg"])
                print(f"  [CACHE HIT {mouse} s{val_s+1}]", flush=True)
                del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, B_emp12, B_vis
                torch.cuda.empty_cache()
                continue

            t_f = time.time()
            consensus_sh, best_g = (0.0, 0.0), 0.0
            for cname in ("A1_v6_eocf", "A5_v6_eocf"):
                with np.load(PROD_V6_DIR / mouse / cname / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zc_s:
                    cg = float(zc_s["shift_gain"]) if "shift_gain" in zc_s else 0.0
                    if cg > best_g:
                        best_g = cg; consensus_sh = tuple(float(x) for x in zc_s["val_shift"])

            views_state = {}
            for spec in CNN_V8_SPECS:
                vk = spec["key"]; vd = _view_dir(spec, mouse)
                sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                    val_sh = tuple(float(x) for x in z["val_shift"])
                    sh_g_v = float(z["shift_gain"]) if "shift_gain" in z else (1.0 if val_sh != (0.0, 0.0) else 0.0)
                    w0_prox = z["w0_prox"].astype(np.float32)
                    pred0 = z["pred_al"].astype(np.float32)
                    tr_sh_v = z["tr_shifts"].astype(np.float32) if "tr_shifts" in z else None
                ev_r, pre_r, U_v = raw_tensors[(spec["rep"], spec["tf"])]
                B_v = ev_r.shape[-1]; D_v = U_v * B_v
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D_v).astype(np.float32) for Y in Y_tr]

                need_repred = (sh_g_v == 0.0 and best_g > 0.0 and val_sh == (0.0, 0.0))
                if need_repred:
                    val_sh = consensus_sh
                    if tr_sh_v is not None:
                        w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                        w0_prox = compute_shift_prox_weights(w0_rate, tr_sh_v, val_sh, sigma_px=2.5)

                wait_for_free_vram(1.6)
                if spec["kind"] == "v1pro":
                    gmod = g_map[spec["gabor_scales"]]
                    ms = [load_v5_v1_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_stn_tta(ms, raw_1ch, gmod, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=False, device=device)
                    extra_f = {"core_list_cpu": [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]}
                elif spec["kind"] == "pyramid":
                    gmod = g_map[spec["gabor_scales"]]
                    ms = [load_v5_pyramid_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_stn_tta(ms, raw_1ch, gmod, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=True, device=device)
                    hf_c, f16_c = [], []
                    for m in ms:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_c.append(hfg.cpu()); f16_c.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_c, "f16_list_cpu": f16_c}
                elif spec["kind"] == "crossmouse":
                    ms = [load_v6_crossmouse_ckpt(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_v6_tta(ms, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
                    hf_c, f16_c = [], []
                    for m in ms:
                        hfg, f16g = extract_v6_features_tta(m, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_c.append(hfg.cpu()); f16_c.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_c, "f16_list_cpu": f16_c}
                else:  # v7cm
                    ms = [load_v7cm_ckpt(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_v7cm_tta(ms, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
                    feats_cpu = []
                    for m in ms:
                        fg = extract_v7_em_features(m, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], tta=True, device=device)
                        feats_cpu.append({k: (v.cpu() if v is not None else None) for k, v in fg.items()})
                        del fg
                    extra_f = {"v7_feats_cpu": feats_cpu}

                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D_v).astype(np.float32)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                views_state[vk] = {
                    "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
                    "U": U_v, "B": B_v, "D": D_v, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                    "t_opt": float(np.mean([cnn_oof_t[vk][cs] for cs in cal_ss])),
                    "t_opt_g": float(np.mean([cnn_oof_tg[vk][cs] for cs in cal_ss])),
                    "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D_v), "Y_val_4d": Y_val,
                    "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0,
                    "models_cpu": [m.cpu() for m in ms], **extra_f,
                }
                torch.cuda.empty_cache()

            # KRR_v5, C_v5, D_white_v6
            sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
            W_inv_k = np.linalg.inv(sc_k.W)
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
            t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

            dw_ms, P_y_dw, P_a_dw = [], None, None
            for sd in range(5):
                d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                if P_y_dw is None:
                    P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_ms.append(dm)
            V_dw_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_val_sh[0], a1_val_sh[1], ref_stats=ref_stats, device=device)
            X_dw_val = project_dwhite_features(views_state["A1_v6_eocf"]["Y_val_4d"], aux_z[val_s], P_y_dw, P_a_dw)
            _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_ms, X_dw_val, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
            for dm in dw_ms:
                del dm
            torch.cuda.empty_cache()
            t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

            # Strict LOFO T_post_oof for 10-view Round-0 ensemble
            act_cnns = [vk for vk in ALL_CNN_V8 if W_V8_T2[vk] > 0]
            t_posts = []
            for cs in cal_ss:
                lls_c = [np.load(_view_dir(spec, mouse) / f"oof_T2_s{cs+1}.npy") for spec in CNN_V8_SPECS if W_V8_T2[spec["key"]] > 0]
                lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                ws_c = [W_V8_T2[vk] * 0.92 for vk in act_cnns] + [W_V8_T2["KRR_v5"] * 0.92, W_V8_T2["C_v5"] * 0.92, W_V8_T2["D_white_gated_v6"] * 0.92, 0.08]
                ts_c = [views_state[vk]["t_opt"] for vk in act_cnns] + [t_krr, t_c, t_dw, t_qp]
                t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
            t_post_oof = float(np.mean(t_posts))
            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]

            B_all_pre = build_rich_b_all([views_state[vk]["pred0"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp12, B_vis, device=device)
            BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
            chol_pre = torch.linalg.cholesky(BtB_pre)

            def run_v8_em(in_em_gw_lam: float = 0.0, shuffle_perm=None):
                st = {}
                for vk in ALL_CNN_V8:
                    v = views_state[vk]
                    Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                    Y_m = Y_tr.mean(1)
                    V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                    ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    st[vk] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None, "A_U_cur": None}
                sa1 = st["A1_v6_eocf"]
                V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
                ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                zn_c_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_c]
                zn_dw_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_dw]
                ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                ev_tg = ev_raw_a2[val_s][shuffle_perm] if shuffle_perm is not None else ev_raw_a2[val_s]
                ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v5"]["w0_prox"], pred_a2_raw_z=st["A2_v5"]["pred0"])

                if shuffle_perm is not None:
                    sp_t = torch.as_tensor(shuffle_perm, dtype=torch.long, device=device)
                    Z_pairs_u = [(Z4_a[sp_t], Zm_a[sp_t], ww_a), (Z4_p[sp_t], Zm_p[sp_t], ww_p)]
                else:
                    Z_pairs_u = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]

                def fuse_v(key="ll_cur", k_ll=ll_krr, use_tg=False):
                    lls = [st[vk][key] for vk in act_cnns] + [k_ll, ll_c, ll_dw, ll_qp]
                    ws = [W_V8_T2[vk] * 0.92 for vk in act_cnns] + [W_V8_T2["KRR_v5"] * 0.92, W_V8_T2["C_v5"] * 0.92, W_V8_T2["D_white_gated_v6"] * 0.92, 0.08]
                    ts = [st[vk]["t_opt_g" if use_tg else "t_opt"] for vk in act_cnns] + [t_krr_g if use_tg else t_krr, t_c, t_dw, t_qp]
                    return fuse_calibrated_lls(lls, ws, ts)

                ll_ens = fuse_v("ll_cur", ll_krr, False)
                for r_idx, mult in enumerate(m5, start=1):
                    # Inject Free-Rotation Dual-Subspace GW guidance inside EM Rounds 2..5 when enabled!
                    if in_em_gw_lam > 0.0 and r_idx >= 2:
                        L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                        L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_post_oof, 1e-6)
                        P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                        Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_pairs_u, B_all_pre, chol_pre, use_ptgain=False)
                        P_ens = sinkhorn_gpu_t(L_t + float(in_em_gw_lam) * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                        del L_t, P_pre, Q_gw
                    else:
                        P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)

                    for vk in ALL_CNN_V8:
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
                        else:  # v7cm
                            for i, (m_c, f_c) in enumerate(zip(vs["models_cpu"], vs["v7_feats_cpu"])):
                                mg = m_c.to(device)
                                fg = {k: (v.to(device) if v is not None else None) for k, v in f_c.items()}
                                p_i, vs["em_states"][i] = fit_v7_slot_c1b_em(mg, mouse, fg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del fg
                        torch.cuda.empty_cache()

                        Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                        vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                        if W_V8_T2[vk] > 0:
                            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                            mw = mu_eb.astype(np.float64) @ vs["sc"].W
                            mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                            mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                            vs["mu_al_cur"] = mu_al; vs["A_U_cur"] = A_U
                            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                            if r_idx == 5:
                                if vs["kind"] == "v7cm":
                                    pg = compute_v7cm_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["val_sh"], GRID_49_3PX, batch_size=256, device=device)
                                elif vs["kind"] == "crossmouse":
                                    pg = compute_v6_crossmouse_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["val_sh"], GRID_49_3PX, batch_size=256, device=device)
                                else:
                                    pg = _compute_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["val_sh"], GRID_49_3PX, is_pyramid=(vs["kind"] == "pyramid"), batch_size=256, device=device)
                                mres = score_post_em_microgaze_multi_gpu(pg, GRID_49_3PX, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_configs, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)
                                vs["ll_mg49"] = mres["mg49_au_t065_p15"]
                                del pg
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, P_ens, mode="procrustes", lam=150.0)
                    ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, P_ens, mode="procrustes", lam=150.0)
                    sa2 = st["A2_v5"]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                    ll_ens = fuse_v("ll_cur", ll_krr, False)

                B_all_em = build_rich_b_all([st[vk]["pred_cur"] for vk in act_cnns], [st[vk]["sc"].W for vk in act_cnns], B_emp12, B_vis, device=device)
                return fuse_v("ll_mg49", ll_krr_g, True), B_all_em.cpu().numpy().astype(np.float32)

            ll_no_gw, B_em_no = run_v8_em(in_em_gw_lam=0.0, shuffle_perm=None)
            ll_in_gw, B_em_gw = run_v8_em(in_em_gw_lam=args.in_em_lam, shuffle_perm=None)

            # Mandatory FULL 8-Fold End-to-End EM-SwapGuard!
            perm_sg = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            ll_no_gw_sg, B_em_no_sg = run_v8_em(in_em_gw_lam=0.0, shuffle_perm=perm_sg)
            ll_in_gw_sg, B_em_gw_sg = run_v8_em(in_em_gw_lam=args.in_em_lam, shuffle_perm=perm_sg)

            r_no = eval_ll_exact_analytical(ll_no_gw, all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
            r_in = eval_ll_exact_analytical(ll_in_gw, all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
            r_sg = eval_ll_exact_analytical(ll_in_gw_sg, all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
            sg_rec = {"fold": f"{mouse}_s{val_s+1}", "in_gw_sg_null": round(r_sg["OCF"], 2), "in_gw_sg_t1": round(r_sg["Top1"], 2)}
            sg_nulls.append(sg_rec)
            print(
                f"  [{mouse} s{val_s+1}] ({(time.time()-t_f)/60.0:.1f}m) v8_10v_noGW={r_no['OCF']:5.2f} (MI={r_no['MI']:.3f}b) "
                f"| v8_10v_inEM_GW={r_in['OCF']:5.2f} (MI={r_in['MI']:.3f}b, T1={r_in['Top1']:5.2f}%) | EM-SG={sg_rec}",
                flush=True,
            )

            np.savez(
                cf, ll_no_gw=ll_no_gw, ll_in_gw=ll_in_gw, ll_no_gw_sg=ll_no_gw_sg, ll_in_gw_sg=ll_in_gw_sg,
                B_all_pre=B_all_pre.cpu().numpy().astype(np.float32),
                B_all_em_no=B_em_no, B_all_em_gw=B_em_gw,
                B_all_em_no_sg=B_em_no_sg, B_all_em_gw_sg=B_em_gw_sg,
                t_post_oof=np.array(t_post_oof, dtype=np.float64),
            )
            mf.write_text(json.dumps({"sg": sg_rec}, indent=2), encoding="utf-8")
            fold_records.append({
                "mouse": mouse, "val_s": val_s, "U": U, "B": B, "D": D,
                "Y_val_4a": Y_val_4a, "Y_val_4p": Y_val_4p,
                "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                "B_all_pre": B_all_pre.cpu(),
                "B_all_em_no": torch.as_tensor(B_em_no), "B_all_em_gw": torch.as_tensor(B_em_gw),
                "B_all_em_no_sg": torch.as_tensor(B_em_no_sg), "B_all_em_gw_sg": torch.as_tensor(B_em_gw_sg),
                "ll_no_gw": ll_no_gw, "ll_in_gw": ll_in_gw, "ll_no_gw_sg": ll_no_gw_sg, "ll_in_gw_sg": ll_in_gw_sg,
                "t_post_oof": t_post_oof,
            })
            del views_state, Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, B_emp12, B_vis, B_all_pre, BtB_pre, chol_pre
            torch.cuda.empty_cache()

    # =========================================================================
    # FINAL STRICT LOFO & NESTED-LOFO EVALUATION + FULL 3-WAY GW SWAPGUARD!
    # =========================================================================
    print("\n" + "=" * 124)
    print("FINAL PRODUCTION V8 TASK 2 ALL-8 LOSO SUMMARY (vs live Day-5 v6.1 = 50.179, ex_dSG = +38.327, MI = 6.844b)")
    print("=" * 124, flush=True)

    summary = {"v61_live_ref": 50.179, "variants": {}, "sg_nulls_inem": sg_nulls}
    for base_tag, ll_key, b_key_pre, b_key_em in (
        ("v8_10v_noInEM", "ll_no_gw", "B_all_pre", "B_all_em_no"),
        ("v8_10v_inEM_GW", "ll_in_gw", "B_all_pre", "B_all_em_gw"),
    ):
        ts_raw = [fit_global_temp_nll(fr[ll_key], all_chars, device=device) for fr in fold_records]
        # 1) No Post-EM GW baseline
        ocfs, dsgs, mis, t1s = [], [], [], []
        for fi, fr in enumerate(fold_records):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([ts_raw[j] for j in range(bm, bm + 4) if j != fi]))
            r = eval_ll_exact_analytical(fr[ll_key], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
        mo = float(np.mean(ocfs))
        summary["variants"][f"{base_tag}_raw"] = {
            "ALL8": mo, "d_vs_v61": mo - 50.179, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
            "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs],
        }
        print(
            f"  [{base_tag+'_raw':26s}] ALL8={mo:6.3f} ({mo-50.179:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% "
            f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
            flush=True,
        )

        # 2) Post-EM Dual-Subspace Free-Rotation GW: Legacy (`preB`, `emB`) AND Exact LOO-Ridge + 4-Trial ptGain (`preB_looptg`, `emB_looptg`)!
        post_specs = [
            ("preB",        b_key_pre, False, False, (0.0, 1.0, 1.5, 2.0, 2.5, 3.0), (1.5, 2.0, 2.5)),
            ("emB",         b_key_em,  False, False, (0.0, 1.0, 1.5, 2.0, 2.5, 3.0), (1.5, 2.0, 2.5)),
            ("preB_looptg", b_key_pre, True,  True,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0), (1.25, 1.5, 1.75, 2.0)),
            ("emB_looptg",  b_key_em,  True,  True,  (0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0), (1.25, 1.5, 1.75, 2.0)),
        ]
        for bnm, bk, use_loo, use_ptg, lam_grid, report_lams in post_specs:
            ll_g, t_g = {l: [] for l in lam_grid}, {l: [] for l in lam_grid}
            for l in lam_grid:
                for fi, fr in enumerate(fold_records):
                    bm = 0 if fi < 4 else 4
                    tc_u = float(np.mean([ts_raw[j] for j in range(bm, bm + 4) if j != fi]))
                    Z_pairs = [(fr["Z4_a"].to(device), fr["Zm_a"].to(device), fr["ww_a"].to(device)), (fr["Z4_p"].to(device), fr["Zm_p"].to(device), fr["ww_p"].to(device))]
                    ll_p = run_post_em_dual_gw(fr[ll_key], tc_u, Z_pairs, fr[bk].to(device), lam_gw=float(l), ridge=20.0, n_steps=8, eta=0.45, use_ptgain=use_ptg, loo_ridge=use_loo, sink_mult=0.65, device=device)
                    ll_g[l].append(ll_p)
                    t_g[l].append(fit_global_temp_nll(ll_p, all_chars, device=device))
                    del Z_pairs
                torch.cuda.empty_cache()

            # Print fixed interior lambdas AND strict Nested-LOFO!
            for l_fix in report_lams:
                o_f, d_f, m_f, t1_f = [], [], [], []
                for fi in range(8):
                    bm = 0 if fi < 4 else 4
                    tc_o = float(np.mean([t_g[l_fix][j] for j in range(bm, bm + 4) if j != fi]))
                    r = eval_ll_exact_analytical(ll_g[l_fix][fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                    o_f.append(r["OCF"]); d_f.append(r["ex_dSG"]); m_f.append(r["MI"]); t1_f.append(r["Top1"])
                vtag = f"{base_tag}_postGW_{bnm}_l{l_fix:.2f}" if (l_fix * 10) % 1 != 0 else f"{base_tag}_postGW_{bnm}_l{l_fix:.1f}"
                summary["variants"][vtag] = {
                    "ALL8": float(np.mean(o_f)), "d_vs_v61": float(np.mean(o_f)) - 50.179,
                    "ex_dSG": float(np.mean(d_f)), "MI": float(np.mean(m_f)), "Top1": float(np.mean(t1_f)),
                    "m1": float(np.mean(o_f[:4])), "m2": float(np.mean(o_f[4:])), "folds": [round(x, 2) for x in o_f],
                    "oof_T_m1": float(np.mean(t_g[l_fix][:4])), "oof_T_m2": float(np.mean(t_g[l_fix][4:])),
                }
                print(
                    f"  [{vtag:32s}] ALL8={np.mean(o_f):6.3f} ({np.mean(o_f)-50.179:+6.3f}) ex_dSG={np.mean(d_f):+6.3f} MI={np.mean(m_f):.3f}b T1={np.mean(t1_f):5.2f}% "
                    f"| m1={np.mean(o_f[:4]):5.2f} {[round(x,2) for x in o_f[:4]]} | m2={np.mean(o_f[4:]):5.2f} {[round(x,2) for x in o_f[4:]]}",
                    flush=True,
                )

            # Strictly Nested-LOFO lambda selection + ALL-8 3-Way Strict SwapGuard!
            no_l, nd_l, nm_l, nt1_l, ch_l = [], [], [], [], []
            sg_col_l, sg_e2e_l, sg_e2e_t1, sg_uc_l, sg_uc_t1 = [], [], [], [], []
            sg_key = "ll_no_gw_sg" if ll_key == "ll_no_gw" else "ll_in_gw_sg"
            for fi, fr in enumerate(fold_records):
                bm = 0 if fi < 4 else 4
                cal_js = [j for j in range(bm, bm + 4) if j != fi]
                bl, bsc = 0.0, -1e9
                for l in lam_grid:
                    sc_l = [eval_ll_exact_analytical(ll_g[l][cj], all_chars, O_dir, sink_temp=float(np.mean([t_g[l][k] for k in cal_js if k != cj])) * 0.65, device=device)["OCF"] for cj in cal_js]
                    if float(np.mean(sc_l)) > bsc:
                        bsc, bl = float(np.mean(sc_l)), l
                ch_l.append(bl)
                tc_o = float(np.mean([t_g[bl][j] for j in cal_js]))
                tc_u = float(np.mean([ts_raw[j] for j in cal_js]))
                r = eval_ll_exact_analytical(ll_g[bl][fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                no_l.append(r["OCF"]); nd_l.append(r["ex_dSG"]); nm_l.append(r["MI"]); nt1_l.append(r["Top1"])

                # 3-Way Strict SwapGuard at chosen bl!
                rng = np.random.default_rng(8820 + fi)
                perm_c = torch.as_tensor(rng.permutation(N_CHARS_TRAIN), dtype=torch.long, device=device)
                perm_sg = np.random.default_rng(9850 + fr["val_s"] + (0 if fr["mouse"] == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
                Z_real = [(fr["Z4_a"].to(device), fr["Zm_a"].to(device), fr["ww_a"].to(device)), (fr["Z4_p"].to(device), fr["Zm_p"].to(device), fr["ww_p"].to(device))]
                Z_rp = [(fr["Z4_a"].to(device)[sp_t], fr["Zm_a"].to(device)[sp_t], fr["ww_a"].to(device)), (fr["Z4_p"].to(device)[sp_t], fr["Zm_p"].to(device)[sp_t], fr["ww_p"].to(device))]
                B_real = fr[bk].to(device); B_cp = B_real[perm_c]
                bk_sg = bk if bk == "B_all_pre" else f"{bk}_sg"
                B_sg_e2e = fr[bk_sg].to(device)

                # 1) ColPerm Ablation (REAL unary + REAL Z_tgt + COLUMN-PERMUTED B_src!)
                ll_cp = run_post_em_dual_gw(fr[ll_key], tc_u, Z_real, B_cp, lam_gw=float(bl), ridge=20.0, n_steps=8, eta=0.45, use_ptgain=use_ptg, loo_ridge=use_loo, device=device)
                sg_col_l.append(eval_ll_exact_analytical(ll_cp, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)["OCF"])

                # 2) Full End-to-End EM+GW SwapGuard (row-permuted from Round 0 through EM + Post-EM Dual GW!)
                ll_e2e = run_post_em_dual_gw(fr[sg_key], tc_u, Z_rp, B_sg_e2e, lam_gw=float(bl), ridge=20.0, n_steps=8, eta=0.45, use_ptgain=use_ptg, loo_ridge=use_loo, device=device)
                re2e = eval_ll_exact_analytical(ll_e2e, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                sg_e2e_l.append(re2e["OCF"]); sg_e2e_t1.append(re2e["Top1"])

                # 3) Unit+Col Null
                pu = rng.permutation(fr["U"])
                Ya_up = fr["Y_val_4a"].reshape(N_CHARS_TRAIN, 4, fr["U"], fr["B"])[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, fr["D"])
                Yp_up = fr["Y_val_4p"].reshape(N_CHARS_TRAIN, 4, fr["U"], fr["B"])[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, fr["D"])
                Z_up = [build_unsupervised_signal_subspace_4rep(Ya_up, alpha=0.45, max_rank=160, device=device), build_unsupervised_signal_subspace_4rep(Yp_up, alpha=0.45, max_rank=160, device=device)]
                ll_uc = run_post_em_dual_gw(fr[sg_key], tc_u, Z_up, B_sg_e2e[perm_c], lam_gw=float(bl), ridge=20.0, n_steps=8, eta=0.45, use_ptgain=use_ptg, loo_ridge=use_loo, device=device)
                ruc = eval_ll_exact_analytical(ll_uc, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                sg_uc_l.append(ruc["OCF"]); sg_uc_t1.append(ruc["Top1"])
                del Z_real, Z_rp, Z_up, B_real, B_cp, B_sg_e2e
            torch.cuda.empty_cache()

            nt = f"{base_tag}_postGW_{bnm}_NESTED"
            summary["variants"][nt] = {
                "ALL8": float(np.mean(no_l)), "d_vs_v61": float(np.mean(no_l)) - 50.179,
                "ex_dSG": float(np.mean(nd_l)), "MI": float(np.mean(nm_l)), "Top1": float(np.mean(nt1_l)),
                "m1": float(np.mean(no_l[:4])), "m2": float(np.mean(no_l[4:])),
                "folds": [round(x, 2) for x in no_l], "chosen_lam": ch_l,
                "ColPermAbl": round(float(np.mean(sg_col_l)), 3),
                "causal_over_colperm": round(float(np.mean(no_l)) - float(np.mean(sg_col_l)), 3),
                "E2E_EM_GW_SG_null": round(float(np.mean(sg_e2e_l)), 2), "E2E_SG_maxT1": round(float(np.max(sg_e2e_t1)), 2),
                "UC_SG_null": round(float(np.mean(sg_uc_l)), 2), "UC_SG_maxT1": round(float(np.max(sg_uc_t1)), 2),
            }
            print(
                f"  [{nt:32s}] ALL8={np.mean(no_l):6.3f} ({np.mean(no_l)-50.179:+6.3f}) ex_dSG={np.mean(nd_l):+6.3f} MI={np.mean(nm_l):.3f}b T1={np.mean(nt1_l):5.2f}% "
                f"| m1={np.mean(no_l[:4]):5.2f} m2={np.mean(no_l[4:]):5.2f} lam={ch_l} "
                f"| ColPermAbl={np.mean(sg_col_l):5.2f} (+{np.mean(no_l)-np.mean(sg_col_l):.2f}) | E2E_SG={np.mean(sg_e2e_l):5.2f}({np.max(sg_e2e_t1):.2f}%) UC_SG={np.mean(sg_uc_l):5.2f}({np.max(sg_uc_t1):.2f}%)",
                flush=True,
            )

    (PROD_V8_DIR / "t2_v8_all8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> VERIFY V8 T2 ALL-8 COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
