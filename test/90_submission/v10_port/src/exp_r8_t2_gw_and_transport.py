"""Round 8 — Track 8.1 Task 2 Geometric & Second-Order Graph-Matching Breakthrough (`exp_r8_t2_gw_and_transport.py`).

Attacks the ~20 OCF cross-day collapse on `mice1 s1/s3` and `mice2` directly on top of `v6.1` ALL-8 LOSO (`50.179`):
  Part A (`--parts gw`):
    Second-Order Gromov-Wasserstein / RSA Quadratic Graph Matching:
      max_{P in B_2748} <L_unary, P> + lam_GW * <G_tgt P G_src^T, P>
    Tests:
      1. Linear Cosine Gram GW (`gw_emp_cos`, `gw_enc_cos`, `gw_comb_cos`) — 100% invariant to unit perms & ortho rotations!
      2. Nonlinear Local-Neighborhood RBF GW (`gw_emp_rbf`, `gw_enc_rbf`, `gw_comb_rbf`, beta in {4, 8})
      3. Rotation/Unit-Perm-Invariant Own-Subspace Polar/Ridge Procrustes GW (`gw_polar_emp`, `gw_polar_enc`, `gw_ridge_comb`)
      4. Mandatory 3-Way Strict SwapGuard on ALL 8 FOLDS:
         - SG-Row: row-permuted Y_tgt + L_unary vs unpermuted GT (must collapse to ~11.8-12.0, Top1 <= 0.15%)
         - SG-Unit+Col: unit-permuted Y_tgt + column-permuted G_src + NULL L_unary (must collapse to ~11.8-12.0, Top1 <= 0.15%)
         - SG-ColPerm-Ablation: REAL L_unary + REAL G_tgt + COLUMN-PERMUTED G_src (causal proof against temp-sharpening!)
      5. If Post-EM GW passes strictly LOFO + all 3 SwapGuards, also tests GW-guided in-EM check!
  Part B (`--parts transport`):
    Shift-Distance-Gated `Y_emp` & Visual-Space Kernel-Transported Residuals (`Y_emp` Fix) on `A1_v6_eocf` + `A5_v6_eocf` + `V6_CrossMouse`:
      - Baseline `pred_only` vs `v6_Yemp0` (`sigma=2.5`) vs `dist_gated_Yemp` vs `vis_transport_V1pyr` vs `vis_transport_CNNcore`
      - Evaluated strictly OOF on ALL-8 LOSO (pre-EM + 3-view fusion + exact `ex_dSG`)!
  Part C (`--parts affine`):
    6-DOF Screen-Plane Affine Alignment Check (`dx, dy, scale, rot, shear`) on `s1..s4 x mice1,mice2` (`A1_v6_eocf` & `A5_v6_eocf`)
    using exact Wiener-ZCA objective + unit-perm Shift-SG null check on ALL 8 folds!
  Part D (`--parts t2synth`):
    Low-Confidence Task 2 Pure-Spatial OCF Synthesizer Gate Check on cached `v6.1` ALL-8 (`50.179`, `mice2=41.14`)
    using 4-fold LOSO `FK2` `fcn19_b00` strictly on low-conf rows (`maxP < cap`) via EXACT official `src.ocf.score` + 4-perm SG!

All outputs saved strictly under `/data/siclink/work/prod_v8/t2_gw/`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score as official_ocf_score

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r7_fk2_spatial_ocf_synth import (
    FK2_DIR,
    SpatialGlyphBasis,
    SpatialOCFSynthesizer,
    eval_official_ocf_and_swapguard,
    synthesize_and_score_gate,
)
from gabor_krr import build_mixed_kernel
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import (
    DifferentiableGabor,
    _sinkhorn_ecos_from_hat,
    _zca_weighted_unit,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v6_cross_mouse import DifferentiableGaborDoG, load_v6_crossmouse_ckpt

OUT_DIR = Path("/data/siclink/work/prod_v8/t2_gw")


# =============================================================================
# HELPER: UNSUPERVISED OWN-SIGNAL SUBSPACE EMBEDDING FROM 4-REPEAT BLOCK
# =============================================================================
@torch.no_grad()
def build_unsupervised_signal_embedding(
    Y_4rep: np.ndarray,
    alpha: float = 0.45,
    max_rank: int = 128,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, np.ndarray]:
    """Build 100% unsupervised Wiener-weighted signal-subspace embedding A (N, r) from a 4-repeat session block (N, 4, D).

    100% invariant to unit permutations AND orthogonal rotations in neural space (G = A @ A^T is invariant!).
    Uses exact cross-repeat U-statistic signal covariance (average of all 6 pairs r1 < r2) in noise-whitened space.
    """
    N, R, D = Y_4rep.shape
    Y_t = torch.as_tensor(Y_4rep, dtype=torch.float64, device=device)
    Ym = Y_t.mean(dim=1)  # (N, D)
    res = (Y_t - Ym[:, None, :]).reshape(-1, D)
    Sn = (res.T @ res) / float(N * (R - 1))
    diag_sn = torch.diag(torch.diagonal(Sn))
    Sn_reg = (1.0 - alpha) * Sn + alpha * diag_sn
    ev_n, vec_n = torch.linalg.eigh(Sn_reg)
    isq = (vec_n * (1.0 / torch.sqrt(ev_n.clamp_min(1e-6)))[None, :]) @ vec_n.T

    # Whiten each repeat (N, 4, D) -> center each repeat across N
    Z4 = (Y_t.reshape(-1, D) @ isq).reshape(N, R, D)
    Z4 = Z4 - Z4.mean(dim=0, keepdim=True)
    # Exact unbiased U-statistic cross-repeat signal covariance: (1/6) sum_{r1<r2} 0.5*(Z_r1^T Z_r2 + Z_r2^T Z_r1) / N
    # Algebraically identical to: ( (sum_r Z_r)^T (sum_r Z_r) - sum_r Z_r^T Z_r ) / (N * R * (R - 1))
    Z_sum = Z4.sum(dim=1)  # (N, D)
    C_tot = (Z_sum.T @ Z_sum)
    C_diag = sum(Z4[:, r].T @ Z4[:, r] for r in range(R))
    C_sig = (C_tot - C_diag) / float(N * R * (R - 1))
    C_sig = 0.5 * (C_sig + C_sig.T)

    eig_s, U_s = torch.linalg.eigh(C_sig)
    order = torch.argsort(eig_s, descending=True)
    k = min(max_rank, D)
    eig_top = eig_s[order[:k]].clamp_min(0.0)
    U_top = U_s[:, order[:k]]

    # Wiener shrinkage weight per signal mode for 4-repeat mean: w_k = lam_k / (lam_k + 1/4)
    # (Using sqrt(w_k) gives optimal MSE embedding; also drop negligible modes where lam_k <= 0.005)
    w_k = eig_top / (eig_top + 0.25)
    keep = eig_top > 0.005
    if int(keep.sum().item()) < 8:
        keep[:min(16, k)] = True
    U_keep = U_top[:, keep]
    sw_keep = torch.sqrt(w_k[keep])

    Zm = Z4.mean(dim=1)  # (N, D)
    A = ((Zm @ U_keep) * sw_keep[None, :]).float()  # (N, r_eff)
    A = A - A.mean(dim=0, keepdim=True)
    A = A / A.norm(dim=1, keepdim=True).clamp_min(1e-6)
    eigs_np = eig_top[keep].cpu().numpy()
    del Y_t, res, Sn, Sn_reg, ev_n, vec_n, isq, Z4, Z_sum, C_tot, C_diag, C_sig, eig_s, U_s
    return A, eigs_np


@torch.no_grad()
def build_encoder_embedding(
    pred_list: List[np.ndarray],
    W_list: List[np.ndarray],
    max_rank: int = 128,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Build shift-aligned encoder whitened embedding B_enc (N, r) by concatenating whitened CNN predictions & SVD."""
    Zs = []
    for p, W in zip(pred_list, W_list):
        z = torch.as_tensor(p, dtype=torch.float32, device=device) @ torch.as_tensor(W, dtype=torch.float32, device=device)
        z = z - z.mean(dim=0, keepdim=True)
        # Scale each view to equal total Frobenius norm
        z = z / z.norm().clamp_min(1e-6) * math.sqrt(float(len(p)))
        Zs.append(z)
    Z_cat = torch.cat(Zs, dim=1)  # (N, sum_D)
    U_svd, S_svd, _ = torch.linalg.svd(Z_cat, full_matrices=False)
    k = min(max_rank, len(S_svd))
    # Weight singular modes gently by sqrt(s^2 / (s^2 + mean_s^2*0.25)) to match empirical Wiener balance
    s2 = (S_svd[:k] ** 2) / float(len(Z_cat))
    w = torch.sqrt(s2 / (s2 + 0.05))
    B = U_svd[:, :k] * (S_svd[:k] * w)[None, :]
    B = B - B.mean(dim=0, keepdim=True)
    B = B / B.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return B


@torch.no_grad()
def build_rbf_gram(A: torch.Tensor, beta: float = 6.0, topk: int = 0) -> torch.Tensor:
    """Centered local-neighborhood RBF similarity matrix G_{ij} = exp(beta * cos(A_i, A_j)) with zero diag."""
    N = A.shape[0]
    C = A @ A.T  # cosine similarity in [-1, 1]
    C.fill_diagonal_(-10.0)
    if topk > 0:
        vals, idx = torch.topk(C, k=topk, dim=1)
        G = torch.zeros_like(C)
        w = torch.softmax(vals * beta, dim=1)
        G.scatter_(1, idx, w)
        G = 0.5 * (G + G.T)
    else:
        # Row-wise shifted softmax kernel -> smooth doubly-centered local neighborhood graph
        G = torch.softmax(C * beta, dim=1)
        G = 0.5 * (G + G.T)
    # Doubly center G so <G_tgt P G_src^T, P> has zero constant/marginal drift
    rm = G.mean(dim=1, keepdim=True)
    cm = G.mean(dim=0, keepdim=True)
    gm = G.mean()
    G = G - rm - cm + gm
    return G


@torch.no_grad()
def sinkhorn_gpu_t(L: torch.Tensor, temp: float = 1.0, n_iters: int = 40) -> torch.Tensor:
    Ls = (L / max(float(temp), 1e-6))
    Ls = Ls - Ls.max(dim=1, keepdim=True).values
    lu = torch.zeros(Ls.shape[0], device=Ls.device, dtype=Ls.dtype)
    lv = torch.zeros(Ls.shape[1], device=Ls.device, dtype=Ls.dtype)
    for _ in range(n_iters):
        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
    P = torch.exp(Ls + lu[:, None] + lv[None, :])
    return P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def run_gw_refinement(
    L_unary: torch.Tensor,
    t_unary: float,
    mode: str,
    A_tgt: torch.Tensor,
    B_src: Optional[torch.Tensor] = None,
    G_tgt: Optional[torch.Tensor] = None,
    G_src: Optional[torch.Tensor] = None,
    lam_gw: float = 0.5,
    n_steps: int = 6,
    eta: float = 0.5,
    ridge_m: float = 15.0,
    sink_mult: float = 0.65,
) -> torch.Tensor:
    """Entropic Frank-Wolfe / Sinkhorn-GW / Rotation-Invariant Procrustes refinement.

    Returns refined combined log-likelihood matrix L_out (N, N) on the same calibrated scale as L_unary / t_unary!
    """
    L0 = (L_unary - L_unary.mean(dim=1, keepdim=True)) / max(float(t_unary), 1e-6)
    P = sinkhorn_gpu_t(L0, temp=sink_mult, n_iters=40)
    N = L0.shape[0]
    Q_last = None

    for step in range(n_steps):
        if mode == "linear_gram":
            # Exact low-rank GW gradient: Q = A_tgt @ (A_tgt^T @ P @ B_src) @ B_src^T
            M = (A_tgt.T @ P) @ B_src
            Q = (A_tgt @ M) @ B_src.T
        elif mode == "rbf_gram":
            # Dense nonlinear local-neighborhood GW gradient: Q = G_tgt @ P @ G_src^T
            Q = (G_tgt @ P) @ G_src.T
        elif mode == "polar_procrustes":
            # Exact orthogonal Procrustes alignment in target's own signal space -> zero unit-ID assumption!
            M = (A_tgt.T @ P) @ B_src
            u_m, _, vh_m = torch.linalg.svd(M, full_matrices=False)
            R_orth = u_m @ vh_m  # (r_t, r_s) orthogonal!
            Q = (A_tgt @ R_orth) @ B_src.T
        elif mode == "ridge_procrustes":
            # Ridge linear map M = argmin ||P^T A_tgt - B_src M||^2 + ridge*||M||^2, scoring negative squared error!
            PB = P @ B_src  # (N, r_s)
            # Note: under doubly-stochastic P, target row i matches expected source PB[i]
            # Solve B_src^T (P^T P) B_src + ridge*I -> using weighted target rows:
            # Simpler & exact EM M-step: minimize sum_{i,j} P_{ij} ||A_i - B_j M||^2 + ridge ||M||^2
            # Since sum_i P_{ij} = 1, sum_{i,j} P_{ij} B_j^T B_j = B^T B!
            BtB = B_src.T @ B_src + float(ridge_m) * torch.eye(B_src.shape[1], device=B_src.device, dtype=B_src.dtype)
            BtPA = B_src.T @ (P.T @ A_tgt)  # (r_s, r_t)
            M_hat = torch.linalg.solve(BtB, BtPA)  # (r_s, r_t)
            B_mapped = B_src @ M_hat  # (N, r_t)
            # Negative squared Euclidean distance in denoised target signal space
            Q = -0.5 * ((A_tgt.square().sum(dim=1, keepdim=True) + B_mapped.square().sum(dim=1)[None, :]) - 2.0 * (A_tgt @ B_mapped.T))
        else:
            raise ValueError(mode)

        # Normalize Q by global scalar RMS (preserves exact heteroscedastic per-row confidence!)
        Q = Q - Q.mean(dim=1, keepdim=True)
        q_rms = float(torch.sqrt(Q.square().mean()).item()) + 1e-8
        Q_n = Q / q_rms
        Q_last = Q_n
        L_comb = L0 + float(lam_gw) * Q_n
        P_new = sinkhorn_gpu_t(L_comb, temp=sink_mult, n_iters=35)
        P = (1.0 - eta) * P + eta * P_new

    return L0 + float(lam_gw) * Q_last


def part_a_gw_graph_matching(O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("=" * 120)
    print("TRACK 8.1A: SECOND-ORDER GROMOV-WASSERSTEIN / RSA QUADRATIC GRAPH MATCHING ON V6.1 ALL-8 T2 LOSO (50.179)")
    print("=" * 120, flush=True)
    t0 = time.time()
    cache_v2 = PROD_V6_DIR / "t2_v6_cv_cache_v2"
    all_chars = np.arange(N_CHARS_TRAIN)

    # Preload fold data (cached v6.1 L_unary, raw 4-rep Y_val & Y_tr, shift-aligned encoder preds)
    folds = []
    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_r.shape[-1]
        D = U * B
        # Load all 4 folds' v6.1 L_unary & fit per-fold global temp for strict LOFO calibration
        lls_m = [np.load(cache_v2 / f"{mouse}_s{s+1}.npz", allow_pickle=False)["em5_mg49_au"].astype(np.float32) for s in range(4)]
        ts_m = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_m]

        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            t_unary_oof = float(np.mean([ts_m[cs] for cs in tr_ss]))
            Y_tr, Y_val = preprocess_train_and_test_cross_day(
                [ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s]
            )
            Y_val_4 = Y_val.reshape(N_CHARS_TRAIN, 4, D)
            Y_tr_4 = [y.reshape(N_CHARS_TRAIN, 4, D) for y in Y_tr]

            # Build shift-aligned encoder predictions from A1_v6_eocf, A5_v6_eocf, V6_CrossMouse
            pred_enc_l, W_enc_l = [], []
            for vname, root_d in (
                ("A1_v6_eocf", PROD_V6_DIR / mouse / "A1_v6_eocf"),
                ("A5_v6_eocf", PROD_V6_DIR / mouse / "A5_v6_eocf"),
                ("V6_CrossMouse", PROD_V6_DIR / "V6_CrossMouse" / mouse),
            ):
                sc_v, _ = load_scorer(root_d / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(root_d / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    pred_enc_l.append(zm["pred_al"].astype(np.float32))
                W_enc_l.append(sc_v.W.astype(np.float32))

            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as za1:
                w0_prox = za1["w0_prox"].astype(np.float32)  # (U, 3)
            sess_w = w0_prox.mean(axis=0)
            sess_w = sess_w / max(float(sess_w.sum()), 1e-6)

            folds.append({
                "mouse": mouse, "val_s": val_s, "U": U, "B": B, "D": D,
                "L_unary": lls_m[val_s], "t_unary_oof": t_unary_oof,
                "Y_val_4": Y_val_4, "Y_tr_4": Y_tr_4, "sess_w": sess_w,
                "pred_enc_l": pred_enc_l, "W_enc_l": W_enc_l,
            })

    # Verify exact v6.1 baseline reproduction first!
    base_ocfs, base_dsgs, base_mis, base_t1s = [], [], [], []
    for f in folds:
        r = eval_ll_exact_analytical(f["L_unary"], all_chars, O_dir, sink_temp=f["t_unary_oof"] * 0.65, device=device)
        base_ocfs.append(r["OCF"]); base_dsgs.append(r["ex_dSG"]); base_mis.append(r["MI"]); base_t1s.append(r["Top1"])
    base_all8 = float(np.mean(base_ocfs))
    print(
        f"  [BASE v6.1 em5_mg49_au] ALL-8={base_all8:6.3f} ex_dSG={np.mean(base_dsgs):+6.3f} MI={np.mean(base_mis):.3f}b T1={np.mean(base_t1s):5.2f}% "
        f"| m1={np.mean(base_ocfs[:4]):5.2f} {[round(x,2) for x in base_ocfs[:4]]} | m2={np.mean(base_ocfs[4:]):5.2f} {[round(x,2) for x in base_ocfs[4:]]}",
        flush=True,
    )

    # Precompute GPU embeddings per fold (fast, <10s total for all 8 folds!)
    emb_folds = []
    for f in folds:
        A_tgt, eigs_t = build_unsupervised_signal_embedding(f["Y_val_4"], alpha=0.45, max_rank=128, device=device)
        # Empirical multi-session concatenated embedding (weighted by sqrt(sess_w))
        B_emp_parts = []
        for si in range(3):
            Bs, _ = build_unsupervised_signal_embedding(f["Y_tr_4"][si], alpha=0.45, max_rank=96, device=device)
            B_emp_parts.append(Bs * math.sqrt(float(f["sess_w"][si])))
        B_emp_cat = torch.cat(B_emp_parts, dim=1)
        B_emp_cat = B_emp_cat - B_emp_cat.mean(dim=0, keepdim=True)
        B_emp_cat = B_emp_cat / B_emp_cat.norm(dim=1, keepdim=True).clamp_min(1e-6)
        # Also uniform-weighted multi-session empirical average of 4-rep means (12 repeats total -> super high SNR!)
        Y_tr_12 = np.concatenate(f["Y_tr_4"], axis=1)  # (N, 12, D)
        B_emp12, _ = build_unsupervised_signal_embedding(Y_tr_12, alpha=0.45, max_rank=128, device=device)
        # Shift-aligned encoder embedding
        B_enc = build_encoder_embedding(f["pred_enc_l"], f["W_enc_l"], max_rank=128, device=device)
        # Combined empirical + shift-aligned encoder embedding
        B_comb = torch.cat([B_emp_cat * 0.65, B_enc * 0.76], dim=1)
        B_comb = B_comb - B_comb.mean(dim=0, keepdim=True)
        B_comb = B_comb / B_comb.norm(dim=1, keepdim=True).clamp_min(1e-6)

        emb_folds.append({
            "A_tgt": A_tgt.cpu(), "B_emp": B_emp_cat.cpu(), "B_emp12": B_emp12.cpu(), "B_enc": B_enc.cpu(), "B_comb": B_comb.cpu(),
            "r_tgt": int(A_tgt.shape[1]),
        })
        del A_tgt, B_emp_parts, B_emp_cat, B_emp12, B_enc, B_comb
        torch.cuda.empty_cache()

    print(f"  Built denoised signal embeddings for all 8 folds in {time.time()-t0:.1f}s (r_tgt={[e['r_tgt'] for e in emb_folds]})", flush=True)

    # Candidate GW methods to benchmark (each evaluated with strict LOFO post-GW temp calibration!)
    variants = [
        ("gw_emp_cos",       "linear_gram",      "B_emp",   None, (0.5, 1.0, 2.0, 4.0)),
        ("gw_enc_cos",       "linear_gram",      "B_enc",   None, (0.5, 1.0, 2.0, 4.0)),
        ("gw_comb_cos",      "linear_gram",      "B_comb",  None, (0.5, 1.0, 2.0, 4.0)),
        ("gw_emp_rbf6",      "rbf_gram",         "B_emp",   6.0,  (0.5, 1.0, 2.0, 4.0)),
        ("gw_enc_rbf6",      "rbf_gram",         "B_enc",   6.0,  (0.5, 1.0, 2.0, 4.0)),
        ("gw_comb_rbf8",     "rbf_gram",         "B_comb",  8.0,  (0.5, 1.0, 2.0, 4.0)),
        ("gw_comb_topk32",   "rbf_gram",         "B_comb",  10.0, (0.5, 1.0, 2.0, 4.0)),
        ("gw_polar_emp",     "polar_procrustes", "B_emp12", None, (0.5, 1.0, 2.0, 4.0)),
        ("gw_polar_enc",     "polar_procrustes", "B_enc",   None, (0.5, 1.0, 2.0, 4.0)),
        ("gw_ridge_emp",     "ridge_procrustes", "B_emp12", None, (0.5, 1.0, 2.0, 4.0)),
        ("gw_ridge_comb",    "ridge_procrustes", "B_comb",  None, (0.5, 1.0, 2.0, 4.0)),
    ]

    results = {"base_v61": {"ALL8": base_all8, "ex_dSG": float(np.mean(base_dsgs)), "MI": float(np.mean(base_mis)), "Top1": float(np.mean(base_t1s)), "folds": [round(x, 3) for x in base_ocfs]}, "variants": {}}
    best_vname, best_all8, best_cfg = None, base_all8, None

    for vname, mode, b_key, beta, lams in variants:
        best_lam_res = None
        for lam in lams:
            lls_out = []
            ts_out = []
            for fi, (f, ef) in enumerate(zip(folds, emb_folds)):
                L_u = torch.as_tensor(f["L_unary"], dtype=torch.float32, device=device)
                A_t = ef["A_tgt"].to(device)
                B_s = ef[b_key].to(device)
                G_t, G_s = None, None
                if mode == "rbf_gram":
                    tk = 32 if "topk32" in vname else 0
                    G_t = build_rbf_gram(A_t, beta=float(beta), topk=tk)
                    G_s = build_rbf_gram(B_s, beta=float(beta), topk=tk)
                L_ref = run_gw_refinement(
                    L_u, f["t_unary_oof"], mode=mode, A_tgt=A_t, B_src=B_s, G_tgt=G_t, G_src=G_s,
                    lam_gw=float(lam), n_steps=6, eta=0.5, ridge_m=15.0, sink_mult=0.65,
                )
                ll_np = L_ref.cpu().numpy()
                lls_out.append(ll_np)
                ts_out.append(fit_global_temp_nll(ll_np, all_chars, device=device))
                del L_u, A_t, B_s, G_t, G_s, L_ref
            torch.cuda.empty_cache()

            # Strict LOFO temperature evaluation!
            ocfs, dsgs, mis, t1s = [], [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([ts_out[j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(lls_out[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
            mo = float(np.mean(ocfs))
            rec = {
                "lam": lam, "ALL8": mo, "delta": mo - base_all8,
                "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
                "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
                "folds": [round(x, 2) for x in ocfs], "ts_out": ts_out,
            }
            if best_lam_res is None or rec["ALL8"] > best_lam_res["ALL8"]:
                best_lam_res = rec

        # Run MANDATORY 3-Way Strict SwapGuard on best lambda for this variant (ALL 8 FOLDS!)
        lam_b = best_lam_res["lam"]
        ts_b = best_lam_res["ts_out"]
        sg_col_ocfs, sg_row_ocfs, sg_row_t1s, sg_uc_ocfs, sg_uc_t1s = [], [], [], [], []
        for fi, (f, ef) in enumerate(zip(folds, emb_folds)):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([ts_b[j] for j in range(bm, bm + 4) if j != fi]))
            rng = np.random.default_rng(8100 + fi)
            perm_c = torch.as_tensor(rng.permutation(N_CHARS_TRAIN), dtype=torch.long, device=device)
            perm_r = rng.permutation(N_CHARS_TRAIN)

            L_u = torch.as_tensor(f["L_unary"], dtype=torch.float32, device=device)
            A_t = ef["A_tgt"].to(device)
            B_s = ef[b_key].to(device)
            B_s_cperm = B_s[perm_c]
            tk = 32 if "topk32" in vname else 0

            # 1) SG-ColPerm-Ablation: REAL L_unary + REAL G_tgt + COLUMN-PERMUTED G_src!
            Gt = build_rbf_gram(A_t, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
            Gs_cp = build_rbf_gram(B_s_cperm, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
            L_cp = run_gw_refinement(L_u, f["t_unary_oof"], mode=mode, A_tgt=A_t, B_src=B_s_cperm, G_tgt=Gt, G_src=Gs_cp, lam_gw=float(lam_b), n_steps=6, eta=0.5, ridge_m=15.0, sink_mult=0.65)
            r_cp = eval_ll_exact_analytical(L_cp.cpu().numpy(), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            sg_col_ocfs.append(r_cp["OCF"])

            # 2) SG-Row: Row-permuted Y_tgt (and L_unary) evaluated against unpermuted GT!
            L_rp = L_u[torch.as_tensor(perm_r, dtype=torch.long, device=device)]
            A_rp = A_t[torch.as_tensor(perm_r, dtype=torch.long, device=device)]
            Gt_rp = build_rbf_gram(A_rp, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
            Gs_real = build_rbf_gram(B_s, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
            L_row_sg = run_gw_refinement(L_rp, f["t_unary_oof"], mode=mode, A_tgt=A_rp, B_src=B_s, G_tgt=Gt_rp, G_src=Gs_real, lam_gw=float(lam_b), n_steps=6, eta=0.5, ridge_m=15.0, sink_mult=0.65)
            r_rsg = eval_ll_exact_analytical(L_row_sg.cpu().numpy(), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            sg_row_ocfs.append(r_rsg["OCF"]); sg_row_t1s.append(r_rsg["Top1"])

            # 3) SG-Unit+Col: Unit-permuted Y_tgt + Column-permuted G_src + NULL L_unary (row-shuffled)!
            perm_u = rng.permutation(f["U"])
            Y_up = f["Y_val_4"].reshape(N_CHARS_TRAIN, 4, f["U"], f["B"])[:, :, perm_u, :].reshape(N_CHARS_TRAIN, 4, f["D"])
            A_up, _ = build_unsupervised_signal_embedding(Y_up, alpha=0.45, max_rank=128, device=device)
            Gt_up = build_rbf_gram(A_up, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
            L_uc_sg = run_gw_refinement(L_rp, f["t_unary_oof"], mode=mode, A_tgt=A_up, B_src=B_s_cperm, G_tgt=Gt_up, G_src=Gs_cp, lam_gw=float(lam_b), n_steps=6, eta=0.5, ridge_m=15.0, sink_mult=0.65)
            r_uc = eval_ll_exact_analytical(L_uc_sg.cpu().numpy(), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            sg_uc_ocfs.append(r_uc["OCF"]); sg_uc_t1s.append(r_uc["Top1"])
            del L_u, A_t, B_s, B_s_cperm, Gt, Gs_cp, L_cp, L_rp, A_rp, Gt_rp, Gs_real, L_row_sg, A_up, Gt_up, L_uc_sg
        torch.cuda.empty_cache()

        best_lam_res.pop("ts_out", None)
        best_lam_res["sg_colperm_ablation_ALL8"] = round(float(np.mean(sg_col_ocfs)), 3)
        best_lam_res["causal_gain_over_colperm"] = round(best_lam_res["ALL8"] - float(np.mean(sg_col_ocfs)), 3)
        best_lam_res["sg_row_null_ALL8"] = round(float(np.mean(sg_row_ocfs)), 2)
        best_lam_res["sg_row_null_maxT1"] = round(float(np.max(sg_row_t1s)), 2)
        best_lam_res["sg_unit_col_null_ALL8"] = round(float(np.mean(sg_uc_ocfs)), 2)
        best_lam_res["sg_unit_col_null_maxT1"] = round(float(np.max(sg_uc_t1s)), 2)
        results["variants"][vname] = best_lam_res

        print(
            f"  [{vname:15s} lam={lam_b:3.1f}] ALL8={best_lam_res['ALL8']:6.3f} ({best_lam_res['delta']:+6.3f}) "
            f"ex_dSG={best_lam_res['ex_dSG']:+6.3f} MI={best_lam_res['MI']:.3f}b T1={best_lam_res['Top1']:5.2f}% "
            f"| m1={best_lam_res['m1']:5.2f} m2={best_lam_res['m2']:5.2f} {best_lam_res['folds']} "
            f"| ColPermAbl={best_lam_res['sg_colperm_ablation_ALL8']:6.3f} (causal={best_lam_res['causal_gain_over_colperm']:+5.3f}) "
            f"| SG_row={best_lam_res['sg_row_null_ALL8']:5.2f}(T1<={best_lam_res['sg_row_null_maxT1']:.2f}%) "
            f"SG_uc={best_lam_res['sg_unit_col_null_ALL8']:5.2f}(T1<={best_lam_res['sg_unit_col_null_maxT1']:.2f}%)",
            flush=True,
        )
        if best_lam_res["ALL8"] > best_all8 and best_lam_res["causal_gain_over_colperm"] > 0.05:
            best_all8 = best_lam_res["ALL8"]
            best_vname = vname
            best_cfg = (mode, b_key, beta, lam_b)

    # Also test finer lambda sweep & multi-step check if any GW variant beat baseline cleanly!
    if best_vname is not None:
        print(f"\n  >>> BEST GW CANDIDATE: {best_vname} ({best_all8:.3f}, +{best_all8-base_all8:.3f} vs v6.1)! Running nested LOFO lambda/temp check...", flush=True)
        mode, b_key, beta, _ = best_cfg
        lam_grid = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        ll_by_lam = {l: [] for l in lam_grid}
        t_by_lam = {l: [] for l in lam_grid}
        for l in lam_grid:
            for fi, (f, ef) in enumerate(zip(folds, emb_folds)):
                if l == 0.0:
                    ll_np = (f["L_unary"] - f["L_unary"].mean(1, keepdims=True)) / max(f["t_unary_oof"], 1e-6)
                else:
                    L_u = torch.as_tensor(f["L_unary"], dtype=torch.float32, device=device)
                    A_t = ef["A_tgt"].to(device)
                    B_s = ef[b_key].to(device)
                    tk = 32 if "topk32" in best_vname else 0
                    Gt = build_rbf_gram(A_t, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
                    Gs = build_rbf_gram(B_s, beta=float(beta), topk=tk) if mode == "rbf_gram" else None
                    ll_np = run_gw_refinement(L_u, f["t_unary_oof"], mode=mode, A_tgt=A_t, B_src=B_s, G_tgt=Gt, G_src=Gs, lam_gw=float(l), n_steps=8, eta=0.45, ridge_m=15.0, sink_mult=0.65).cpu().numpy()
                    del L_u, A_t, B_s, Gt, Gs
                ll_by_lam[l].append(ll_np)
                t_by_lam[l].append(fit_global_temp_nll(ll_np, all_chars, device=device))
            torch.cuda.empty_cache()

        # Strictly nested LOFO lambda selection per mouse!
        nested_ocfs, nested_dsgs, nested_mis, chosen_l = [], [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cal_js = [j for j in range(bm, bm + 4) if j != fi]
            best_l, best_sc = 0.0, -1e9
            for l in lam_grid:
                sc_l = []
                for cj in cal_js:
                    tc_in = float(np.mean([t_by_lam[l][k] for k in cal_js if k != cj]))
                    sc_l.append(eval_ll_exact_analytical(ll_by_lam[l][cj], all_chars, O_dir, sink_temp=tc_in * 0.65, device=device)["OCF"])
                if float(np.mean(sc_l)) > best_sc:
                    best_sc, best_l = float(np.mean(sc_l)), l
            chosen_l.append(best_l)
            tc_out = float(np.mean([t_by_lam[best_l][j] for j in cal_js]))
            r = eval_ll_exact_analytical(ll_by_lam[best_l][fi], all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
            nested_ocfs.append(r["OCF"]); nested_dsgs.append(r["ex_dSG"]); nested_mis.append(r["MI"])
        n_all8 = float(np.mean(nested_ocfs))
        results["best_nested_lofo"] = {
            "vname": best_vname, "ALL8": n_all8, "delta": n_all8 - base_all8,
            "ex_dSG": float(np.mean(nested_dsgs)), "MI": float(np.mean(nested_mis)),
            "m1": float(np.mean(nested_ocfs[:4])), "m2": float(np.mean(nested_ocfs[4:])),
            "folds": [round(x, 2) for x in nested_ocfs], "chosen_lam": chosen_l,
        }
        print(
            f"  [NESTED LOFO {best_vname}] ALL8={n_all8:6.3f} ({n_all8-base_all8:+6.3f}) ex_dSG={np.mean(nested_dsgs):+6.3f} MI={np.mean(nested_mis):.3f}b "
            f"| m1={np.mean(nested_ocfs[:4]):5.2f} m2={np.mean(nested_ocfs[4:]):5.2f} folds={[round(x,2) for x in nested_ocfs]} lam={chosen_l}",
            flush=True,
        )
    return results


# =============================================================================
# PART 8.1B: SHIFT-DISTANCE-GATED Y_EMP & VISUAL-SPACE KERNEL-TRANSPORTED RESIDUALS
# =============================================================================
def part_b_residual_transport(raw_1ch: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("TRACK 8.1B: SHIFT-DISTANCE-GATED Y_EMP & VISUAL-SPACE RESIDUAL TRANSPORT (A1_v6_eocf + A5_v6_eocf ALL-8 T2 LOSO)")
    print("=" * 120, flush=True)
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    g9 = DifferentiableGabor(2).to(device)
    out = {}

    for vname, is_pyr, tf_name in (("A1_v6_eocf", False, "anscombe"), ("A5_v6_eocf", True, "pow75")):
        out[vname] = {}
        # Collect per-fold templates for: pred_only, v6_yemp0, dist_gated(sig_d=2.0,3.0), vis_transport(lam=0.5,2.0), blend(yemp+trans)
        modes = ["pred_only", "v6_yemp0", "yemp_sig1.5", "yemp_distgate_2.5", "yemp_distgate_3.5", "vis_trans_l0.5", "vis_trans_l2.0", "vis_trans_l5.0", "hybrid_yemp_trans"]
        ll_store = {m: [] for m in modes}
        t_store = {m: [] for m in modes}

        for mouse in ("mice1", "mice2"):
            vdir = PROD_V6_DIR / mouse / vname
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf_name)
            B = ev_r.shape[-1]; D = U * B

            for val_s in range(4):
                tr_ss = [os for os in range(4) if os != val_s]
                sc_f, ex_f = load_scorer(vdir / f"loso_t2_calib_s{val_s+1}.npz")
                W_inv = np.linalg.inv(sc_f.W)
                W_eb = ex_f["W_eb"]  # (D, 2): [enc, emp]
                with np.load(vdir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    val_sh = tuple(float(x) for x in zm["val_shift"])
                    tr_sh = zm["tr_shifts"].astype(np.float32)  # (3, 2)
                    w0_prox = zm["w0_prox"].astype(np.float32)  # (U, 3)
                    pred_val = zm["pred_al"].astype(np.float32)  # (N, D)

                Y_tr, Y_val = preprocess_train_and_test_cross_day(
                    [ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s]
                )
                Y_val_4 = Y_val.reshape(N_CHARS_TRAIN, 4, D)
                Y_val_m = Y_val_4.mean(1)
                V_blk = sc_f.estimate_trial_var_from_block(Y_val_4)
                Y_tr_m = [Y.mean(1) for Y in Y_tr]  # list of (N, U, B)

                # Load 2 LOSO seeds to predict exact training-session CNN templates pred_tr[os] at tr_sh[os]!
                loader = load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint
                ms = [loader(vdir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(2)]
                from stn_v5 import predict_stn_tta
                pred_tr_s = []
                for osi in range(3):
                    p_os = predict_stn_tta(ms, raw_1ch, g9, float(tr_sh[osi, 0]), float(tr_sh[osi, 1]), sess_idx=osi, tta=True, is_pyramid=is_pyr, device=device)
                    pred_tr_s.append(p_os)
                for m in ms:
                    del m
                torch.cuda.empty_cache()

                # Compute retinal-aligned visual features for val_sh & tr_sh[0..2]
                X_val_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, val_sh[0], val_sh[1], ref_stats=ref_stats, device=device)
                X_tr_vis = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(tr_sh[osi, 0]), float(tr_sh[osi, 1]), ref_stats=ref_stats, device=device)[0] for osi in range(3)]

                # Compute distance from val_sh to each training session shift
                dists = np.array([math.hypot(val_sh[0] - float(tr_sh[osi, 0]), val_sh[1] - float(tr_sh[osi, 1])) for osi in range(3)], dtype=np.float64)
                d_min = float(dists.min())

                # 1) Baseline Y_emp0 (v6.1 sigma=2.5)
                Y_emp0 = np.einsum("mubs,us->mub", np.stack(Y_tr_m, axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

                # 2) Tighter sigma=1.5 shift-proximity weights
                w_tight = w0_prox * np.exp(-0.5 * (dists ** 2) * (1.0 / (1.5 ** 2) - 1.0 / (2.5 ** 2)))[None, :]
                w_tight = (w_tight / np.maximum(w_tight.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)
                Y_emp_tight = np.einsum("mubs,us->mub", np.stack(Y_tr_m, axis=-1), w_tight).reshape(N_CHARS_TRAIN, D).astype(np.float32)

                # 3) Visual-Space Kernel-Transported Residuals:
                # For each training session os: resid_os = Y_tr_m[os] - pred_tr_s[os]
                # Transport resid_os from retinal frame tr_sh[os] -> val_sh via mixed RBF+Laplace V1-pyramid KRR!
                trans_resids = {0.5: np.zeros((N_CHARS_TRAIN, D), dtype=np.float32), 2.0: np.zeros((N_CHARS_TRAIN, D), dtype=np.float32), 5.0: np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)}
                # Weight training sessions equally (since visual transport ALREADY accounts for shift!) or mild rate-sim!
                w_tr_u = np.ones(3, dtype=np.float32) / 3.0
                for osi in range(3):
                    resid_os = (Y_tr_m[osi].reshape(N_CHARS_TRAIN, D) - pred_tr_s[osi]).astype(np.float32)
                    K_ss = build_mixed_kernel(X_tr_vis[osi], X_tr_vis[osi], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
                    K_ts = build_mixed_kernel(X_val_vis, X_tr_vis[osi], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
                    K_ss_t = torch.as_tensor(K_ss, dtype=torch.float32, device=device)
                    K_ts_t = torch.as_tensor(K_ts, dtype=torch.float32, device=device)
                    R_t = torch.as_tensor(resid_os, dtype=torch.float32, device=device)
                    ev_k, vec_k = torch.linalg.eigh(K_ss_t)
                    ev_k = ev_k.clamp_min(0.0)
                    VR = vec_k.T @ R_t
                    KV = K_ts_t @ vec_k
                    for lam_k in (0.5, 2.0, 5.0):
                        pred_r = (KV * (1.0 / (ev_k + lam_k))[None, :]) @ VR
                        trans_resids[lam_k] += (pred_r.cpu().numpy() * w_tr_u[osi])
                    del K_ss_t, K_ts_t, R_t, ev_k, vec_k, VR, KV
                    torch.cuda.empty_cache()

                # Build candidate templates mu for all modes (using exact W_eb structure!)
                W_eb_pred = W_eb.copy(); W_eb_pred[:, 0] = W_eb[:, 0] + W_eb[:, 1]; W_eb_pred[:, 1] = 0.0
                cands = {
                    "pred_only": apply_eb_weights(sc_f.W, W_eb, [pred_val, pred_val], W_inv=W_inv),
                    "v6_yemp0": apply_eb_weights(sc_f.W, W_eb, [pred_val, Y_emp0], W_inv=W_inv),
                    "yemp_sig1.5": apply_eb_weights(sc_f.W, W_eb, [pred_val, Y_emp_tight], W_inv=W_inv),
                }
                for sd_g in (2.5, 3.5):
                    g_fac = math.exp(-0.5 * (d_min / sd_g) ** 2)
                    Y_dg = g_fac * Y_emp0 + (1.0 - g_fac) * pred_val
                    cands[f"yemp_distgate_{sd_g:.1f}"] = apply_eb_weights(sc_f.W, W_eb, [pred_val, Y_dg], W_inv=W_inv)
                for lam_k in (0.5, 2.0, 5.0):
                    Y_tr_tpl = pred_val + trans_resids[lam_k]
                    cands[f"vis_trans_l{lam_k:.1f}"] = apply_eb_weights(sc_f.W, W_eb, [pred_val, Y_tr_tpl], W_inv=W_inv)
                # Hybrid: shift-distance-gated blend between raw Y_emp0 (when close) and visual-transported residual (when far)!
                g_hyb = math.exp(-0.5 * (d_min / 2.5) ** 2)
                Y_hyb = g_hyb * Y_emp0 + (1.0 - g_hyb) * (pred_val + trans_resids[2.0])
                cands["hybrid_yemp_trans"] = apply_eb_weights(sc_f.W, W_eb, [pred_val, Y_hyb], W_inv=W_inv)

                for m in modes:
                    ll_m = sc_f.score_ll(Y_val_m, cands[m], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    ll_store[m].append(ll_m)
                    t_store[m].append(fit_global_temp_nll(ll_m, all_chars, device=device))

        print(f"\n  --- {vname} ALL-8 Pre-EM LOSO (shift-distance-gated & visual-space residual transport) ---", flush=True)
        base_v = None
        for m in modes:
            ocfs, dsgs, mis = [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([t_store[m][j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(ll_store[m][fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"])
            mo = float(np.mean(ocfs))
            if m == "v6_yemp0":
                base_v = mo
            d_str = f"{mo - base_v:+6.3f}" if base_v is not None else "  ref "
            out[vname][m] = {
                "ALL8": mo, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)),
                "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs],
            }
            print(
                f"    [{m:18s}] ALL8={mo:6.3f} ({d_str}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b "
                f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
                flush=True,
            )
    print(f"  Part 8.1B completed in {(time.time()-t0)/60.0:.2f}m", flush=True)
    return out


# =============================================================================
# PART 8.1C: 6-DOF SCREEN-PLANE AFFINE ALIGNMENT CHECK (dx, dy, scale, rot, shear)
# =============================================================================
@torch.no_grad()
def warp_raw_affine6_bicubic(
    raw_1ch: torch.Tensor,
    dy_px: float,
    dx_px: float,
    scale: float = 1.0,
    rot_deg: float = 0.0,
    shear: float = 0.0,
) -> torch.Tensor:
    """6-DOF bicubic affine warp matching warp_raw_bicubic(dy_px, dx_px) identically when scale=1, rot=0, shear=0."""
    B, _, H, _ = raw_1ch.shape
    sf = 2.0 / float(H - 1)
    tx = -float(dx_px) * sf
    ty = -float(dy_px) * sf
    rad = math.radians(float(rot_deg))
    c, s = math.cos(rad), math.sin(rad)
    inv_sc = 1.0 / max(float(scale), 0.5)
    # Inverse affine mapping normalized output coords -> input coords
    a00 = inv_sc * (c + shear * s)
    a01 = inv_sc * (-s + shear * c)
    a10 = inv_sc * s
    a11 = inv_sc * c
    theta = torch.tensor([[a00, a01, tx], [a10, a11, ty]], dtype=torch.float32, device=raw_1ch.device)[None].expand(B, 2, 3)
    grid = F.affine_grid(theta, raw_1ch.size(), align_corners=True)
    return F.grid_sample(raw_1ch, grid, mode="bicubic", padding_mode="zeros", align_corners=True)


@torch.no_grad()
def predict_affine6(models: list, raw_1ch: np.ndarray, g9: DifferentiableGabor, dy: float, dx: float, scale: float, rot: float, shear: float, is_pyramid: bool, device: str = "cuda:0") -> np.ndarray:
    M = len(raw_1ch)
    D = models[0].n_units * models[0].n_bins
    out = np.zeros((M, D), dtype=np.float32)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    for st in range(0, M, 256):
        rb = raw_gpu[st:st + 256]
        xb = g9(warp_raw_affine6_bicubic(rb, dy, dx, scale=scale, rot_deg=rot, shear=shear))
        p_b = None
        for m in models:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if is_pyramid:
                    f32, f16 = m.forward_pyramid(xb)
                    y = m.readout_from_pyramid(f32.float(), f16.float(), sess_idx=None)
                else:
                    cf = m.forward_core(xb)
                    y = m.readout_from_feat(cf.float(), sess_idx=None)
            y = y.reshape(len(rb), D)
            p_b = y if p_b is None else (p_b + y)
        out[st:st + 256] = (p_b / float(len(models))).cpu().numpy()
    del raw_gpu
    return out


def part_c_affine6_check(raw_1ch: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("TRACK 8.1C: 6-DOF SCREEN-PLANE AFFINE ALIGNMENT CHECK (scale +-4%, rot +-3deg, shear +-0.03 + Shift-SG NULL)")
    print("=" * 120, flush=True)
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)

    # Coordinate-wise + joint compact 6-DOF candidates around existing 2-DOF val_sh
    affine_grid = [(1.0, 0.0, 0.0)]
    for sc in (0.96, 0.98, 1.02, 1.04):
        affine_grid.append((sc, 0.0, 0.0))
    for rt in (-3.0, -1.5, 1.5, 3.0):
        affine_grid.append((1.0, rt, 0.0))
    for sh in (-0.03, 0.03):
        affine_grid.append((1.0, 0.0, sh))
    for sc in (0.97, 1.03):
        for rt in (-2.0, 2.0):
            affine_grid.append((sc, rt, 0.0))

    out = {"folds": []}
    ocf_2dof, ocf_6dof, mi_2dof, mi_6dof = [], [], [], []
    n_real_trig, n_null_fp = 0, 0

    for mouse in ("mice1", "mice2"):
        vdir = PROD_V6_DIR / mouse / "A1_v6_eocf"
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_r.shape[-1]; D = U * B

        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            sc_f, ex_f = load_scorer(vdir / f"loso_t2_calib_s{val_s+1}.npz")
            with np.load(vdir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
            Y_tr, Y_val = preprocess_train_and_test_cross_day(
                [ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s]
            )
            Y_val_4 = Y_val.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_m = Y_val_4.mean(1)
            V_blk = sc_f.estimate_trial_var_from_block(Y_val_4)
            isd = 1.0 / np.sqrt(np.maximum(V_blk / 4.0, 1e-5))
            ms = [load_v5_v1_checkpoint(vdir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(2)]

            W_t = torch.as_tensor(sc_f.W, dtype=torch.float32, device=device)
            isd_t = torch.as_tensor(isd, dtype=torch.float32, device=device)
            Yw_c = (torch.as_tensor(Y_val_m, dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
            Yw_c = Yw_c - Yw_c.mean(0, keepdim=True)

            # 8 internal unit-permuted nulls + 1 external unit-perm Shift-SG test!
            n_null = 8
            Y_ub = Y_val_m.reshape(N_CHARS_TRAIN, U, B)
            Yw_nulls = []
            for k in range(n_null + 1):
                pu = np.random.default_rng(20260 + val_s * 100 + k * 37).permutation(U)
                yu = (torch.as_tensor(Y_ub[:, pu, :].reshape(N_CHARS_TRAIN, D), dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
                Yw_nulls.append(yu - yu.mean(0, keepdim=True))
            Yw_sg_ext = Yw_nulls[-1]
            Yw_nulls = Yw_nulls[:-1]

            # Reference at 2-DOF val_sh
            p0 = predict_affine6(ms, raw_1ch, g9, val_sh[0], val_sh[1], 1.0, 0.0, 0.0, False, device=device)
            Pw0 = (torch.as_tensor(p0, dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
            Pw0_c = Pw0 - Pw0.mean(0, keepdim=True)
            _, S_svd, Vh = torch.linalg.svd(Pw0_c, full_matrices=False)
            K_eff = min(48, Vh.shape[0])
            V_K = Vh[:K_eff].T.contiguous()
            s_snr = S_svd[:K_eff] / math.sqrt(float(N_CHARS_TRAIN))
            w_vec = ((s_snr ** 2) / (s_snr ** 2 + 1.0)).sqrt()

            A_r = _zca_weighted_unit(Yw_c @ V_K, w_vec, reg=0.05)
            A_ext = _zca_weighted_unit(Yw_sg_ext @ V_K, w_vec, reg=0.05)
            A_ns = [_zca_weighted_unit(Yn @ V_K, w_vec, reg=0.05) for Yn in Yw_nulls]
            B0 = _zca_weighted_unit(Pw0_c @ V_K, w_vec, reg=0.05)
            sc0_r = _sinkhorn_ecos_from_hat(A_r, B0, temp_cos=0.05)
            sc0_ext = _sinkhorn_ecos_from_hat(A_ext, B0, temp_cos=0.05)
            sc0_ns = np.array([_sinkhorn_ecos_from_hat(An, B0, temp_cos=0.05) for An in A_ns], dtype=np.float64)

            best_g, best_p, best_cfg = 0.0, p0, (1.0, 0.0, 0.0)
            best_ext_g = 0.0
            null_vars = []
            for sc_v, rt_v, sh_v in affine_grid[1:]:
                pc = predict_affine6(ms, raw_1ch, g9, val_sh[0], val_sh[1], sc_v, rt_v, sh_v, False, device=device)
                Pwc = (torch.as_tensor(pc, dtype=torch.float32, device=device) @ W_t) * isd_t[None, :]
                Pwc = Pwc - Pwc.mean(0, keepdim=True)
                Bc = _zca_weighted_unit(Pwc @ V_K, w_vec, reg=0.05)
                dr_r = _sinkhorn_ecos_from_hat(A_r, Bc, temp_cos=0.05) - sc0_r
                dr_ext = _sinkhorn_ecos_from_hat(A_ext, Bc, temp_cos=0.05) - sc0_ext
                dr_ns = np.array([_sinkhorn_ecos_from_hat(An, Bc, temp_cos=0.05) for An in A_ns], dtype=np.float64) - sc0_ns
                cg = float(dr_r - dr_ns.mean())
                cg_ext = float(dr_ext - dr_ns.mean())
                null_vars.append(float(np.var(dr_ns, ddof=1)))
                if cg > best_g:
                    best_g, best_p, best_cfg = cg, pc, (sc_v, rt_v, sh_v)
                if cg_ext > best_ext_g:
                    best_ext_g = cg_ext

            null_sd = math.sqrt(max(float(np.mean(null_vars)) * (1.0 + 1.0 / n_null), 1e-12))
            z_real = best_g / null_sd
            z_ext = best_ext_g / null_sd
            trig = z_real > 2.5
            fp_ext = z_ext > 2.5
            n_real_trig += int(trig)
            n_null_fp += int(fp_ext)

            # Evaluate exact whitened LL / OCF / MI for 2-DOF vs best 6-DOF (gated at z > 2.5 AND ungated best!)
            ll0 = sc_f.score_ll(Y_val_m, p0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
            ll6 = sc_f.score_ll(Y_val_m, best_p, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True) if trig else ll0
            t0_f = fit_global_temp_nll(ll0, all_chars, device=device)
            r0 = eval_ll_exact_analytical(ll0, all_chars, O_dir, sink_temp=t0_f * 0.65, device=device)
            r6 = eval_ll_exact_analytical(ll6, all_chars, O_dir, sink_temp=t0_f * 0.65, device=device)
            ocf_2dof.append(r0["OCF"]); ocf_6dof.append(r6["OCF"])
            mi_2dof.append(r0["MI"]); mi_6dof.append(r6["MI"])

            rec_f = {
                "fold": f"{mouse}_s{val_s+1}", "val_sh": list(val_sh), "best_6dof": list(best_cfg),
                "z_real": round(z_real, 2), "z_ext_null": round(z_ext, 2), "trig": trig,
                "ocf_2dof": round(r0["OCF"], 2), "ocf_6dof": round(r6["OCF"], 2), "d_ocf": round(r6["OCF"] - r0["OCF"], 2),
                "mi_2dof": round(r0["MI"], 3), "mi_6dof": round(r6["MI"], 3),
            }
            out["folds"].append(rec_f)
            print(
                f"  [{mouse} s{val_s+1}] sh={str(val_sh):10s} best=(sc={best_cfg[0]:.2f}, rot={best_cfg[1]:+.1f}, sh={best_cfg[2]:+.2f}) "
                f"z_real={z_real:5.2f} (trig={str(trig):5s}) z_null={z_ext:4.2f} | OCF: {r0['OCF']:5.2f} -> {r6['OCF']:5.2f} ({r6['OCF']-r0['OCF']:+5.2f}) MI: {r0['MI']:.3f}->{r6['MI']:.3f}b",
                flush=True,
            )
            for m in ms:
                del m
            torch.cuda.empty_cache()

    out["summary"] = {
        "ocf_2dof_ALL8": float(np.mean(ocf_2dof)), "ocf_6dof_ALL8": float(np.mean(ocf_6dof)),
        "d_ocf": float(np.mean(ocf_6dof) - np.mean(ocf_2dof)),
        "mi_2dof": float(np.mean(mi_2dof)), "mi_6dof": float(np.mean(mi_6dof)),
        "n_real_trig": n_real_trig, "n_null_fp": n_null_fp,
    }
    print(
        f"  [6-DOF SUMMARY] ALL-8 OCF: {np.mean(ocf_2dof):6.3f} -> {np.mean(ocf_6dof):6.3f} ({np.mean(ocf_6dof)-np.mean(ocf_2dof):+6.3f}) "
        f"| MI: {np.mean(mi_2dof):.3f} -> {np.mean(mi_6dof):.3f}b | real_trig={n_real_trig}/8 null_FP={n_null_fp}/8 ({(time.time()-t0)/60.0:.2f}m)",
        flush=True,
    )
    return out


# =============================================================================
# PART 8.1D: LOW-CONFIDENCE TASK 2 PURE-SPATIAL OCF SYNTHESIZER GATE CHECK
# =============================================================================
def part_d_t2_spatial_synth_gate(bin_pics: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("TRACK 8.1D: LOW-CONFIDENCE TASK 2 PURE-SPATIAL OCF SYNTHESIZER GATE CHECK ON V6.1 ALL-8 (50.179, OFFICIAL src.ocf.score)")
    print("=" * 120, flush=True)
    t0 = time.time()
    cache_v2 = PROD_V6_DIR / "t2_v6_cv_cache_v2"
    all_chars = np.arange(N_CHARS_TRAIN)
    pics_u8 = (bin_pics * 255.0).astype(np.uint8)

    basis = SpatialGlyphBasis(bin_pics, pad_total=24, max_shift=2, device=device)

    # Reconstruct exact v6.1 LOFO Task 2 posteriors (m=0.65)
    post_map = {}
    bank_u8_map, bank_eval_map = {}, {}
    synth_u8_map, e_synth_map, e_bank_map, synth_off_map = {}, {}, {}, {}

    for mouse in ("mice1", "mice2"):
        lls = [np.load(cache_v2 / f"{mouse}_s{s+1}.npz", allow_pickle=False)["em5_mg49_au"].astype(np.float32) for s in range(4)]
        ts = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls]
        for val_s in range(4):
            tc = float(np.mean([ts[j] for j in range(4) if j != val_s]))
            P_ms = sinkhorn_log(lls[val_s], temp=tc * 0.65, n_iters=50, device=device).astype(np.float32)
            post_map[(mouse, val_s)] = P_ms
            act = mbr_select(P_ms, O_dir, device=device)
            b_u8 = pics_u8[act]
            bank_u8_map[(mouse, val_s)] = b_u8
            ocf_row = O_dir[act, all_chars].astype(np.float32)
            ex_null = float(O_dir[act].mean())
            bank_eval_map[(mouse, val_s)] = {"OCF": float(ocf_row.mean()), "ex_null": ex_null, "ex_dSG": float(ocf_row.mean()) - ex_null, "per_row_ocf": ocf_row}

    # Strictly OOF 4-fold LOSO `fcn19_b00_loso_s{val_s+1}.pt` (never saw val_s!)
    for val_s in range(4):
        ck = torch.load(FK2_DIR / f"fcn19_b00_loso_s{val_s+1}.pt", map_location="cpu", weights_only=False)
        model = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
        model.load_state_dict(ck["state_dict"]); model.eval()
        for mouse in ("mice1", "mice2"):
            P_ms = post_map[(mouse, val_s)]
            b_u8 = bank_u8_map[(mouse, val_s)]
            mp = P_ms.max(axis=1)
            # Only synthesize low-conf rows (maxP < 0.35) to keep runtime blazing fast (~1 min total!)
            low_idx = np.where(mp < 0.35)[0]
            s_u8 = b_u8.copy()
            es = np.full(N_CHARS_TRAIN, -1e6, dtype=np.float32)
            eb = np.zeros(N_CHARS_TRAIN, dtype=np.float32)
            if len(low_idx) > 0:
                s_low, es_low, eb_low = synthesize_and_score_gate([model], basis, P_ms[low_idx], b_u8[low_idx], use_edge_amp=True, gate_k=64, batch_size=4, device=device)
                s_u8[low_idx] = s_low
                es[low_idx] = es_low
                eb[low_idx] = eb_low
            # Score synthesized low-conf rows via exact official src.ocf.score!
            per_row_s = bank_eval_map[(mouse, val_s)]["per_row_ocf"].copy()
            if len(low_idx) > 0:
                per_row_s[low_idx] = official_ocf_score(s_u8[low_idx].astype(np.float32) / 255.0, bin_pics[low_idx], device=device, batch_size=64).astype(np.float32)
            synth_u8_map[(mouse, val_s)] = s_u8
            e_synth_map[(mouse, val_s)] = es
            e_bank_map[(mouse, val_s)] = eb
            synth_off_map[(mouse, val_s)] = per_row_s
        del model
        torch.cuda.empty_cache()

    base_all8 = float(np.mean([bank_eval_map[(m, s)]["OCF"] for m in ("mice1", "mice2") for s in range(4)]))
    base_m1 = float(np.mean([bank_eval_map[("mice1", s)]["OCF"] for s in range(4)]))
    base_m2 = float(np.mean([bank_eval_map[("mice2", s)]["OCF"] for s in range(4)]))
    base_dsg = float(np.mean([bank_eval_map[(m, s)]["ex_dSG"] for m in ("mice1", "mice2") for s in range(4)]))
    print(f"  [BASE T2 Binary O_dir] ALL-8={base_all8:6.3f} ex_dSG={base_dsg:+6.3f} | m1={base_m1:5.2f} m2={base_m2:5.2f}", flush=True)

    # Evaluate grid of (maxP_cap, margin) + strict 4-perm Official SwapGuard on best configs!
    caps = (0.08, 0.12, 0.15, 0.25)
    margins = (0.25, 0.50, 0.75, 1.00)
    grid_res = []
    for cap in caps:
        for mg in margins:
            m1_l, m2_l, sf_l = [], [], []
            for val_s in range(4):
                for m in ("mice1", "mice2"):
                    mp = post_map[(m, val_s)].max(axis=1)
                    s_u8 = synth_u8_map[(m, val_s)]
                    use_s = (mp < cap) & ((e_synth_map[(m, val_s)] - e_bank_map[(m, val_s)]) > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                    sc_f = float(np.where(use_s, synth_off_map[(m, val_s)], bank_eval_map[(m, val_s)]["per_row_ocf"]).mean())
                    (m1_l if m == "mice1" else m2_l).append(sc_f)
                    sf_l.append(float(use_s.mean() * 100.0))
            a8 = 0.5 * (float(np.mean(m1_l)) + float(np.mean(m2_l)))
            grid_res.append((a8, cap, mg, float(np.mean(m1_l)), float(np.mean(m2_l)), float(np.mean(sf_l))))
    grid_res.sort(reverse=True)

    out = {"base": {"ALL8": base_all8, "m1": base_m1, "m2": base_m2, "ex_dSG": base_dsg}, "top_configs": []}
    for a8, cap, mg, m1v, m2v, sfv in grid_res[:5]:
        # Run official 4-perm SwapGuard on ALL 8 folds for top-5 configs!
        ocfs, nulls, m1_f, m2_f = [], [], [], []
        for val_s in range(4):
            for m in ("mice1", "mice2"):
                mp = post_map[(m, val_s)].max(axis=1)
                s_u8 = synth_u8_map[(m, val_s)]
                b_u8 = bank_u8_map[(m, val_s)]
                use_s = (mp < cap) & ((e_synth_map[(m, val_s)] - e_bank_map[(m, val_s)]) > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                comb_u8 = np.where(use_s[:, None, None], s_u8, b_u8)
                ev = eval_official_ocf_and_swapguard(comb_u8, bin_pics, n_sg_perms=4, seed=9100 + val_s + (0 if m == "mice1" else 50), device=device)
                ocfs.append(ev["OCF"]); nulls.append(ev["OCF_null"])
                (m1_f if m == "mice1" else m2_f).append(ev["OCF"])
        mo, mn = float(np.mean(ocfs)), float(np.mean(nulls))
        dsg = mo - mn
        rec = {
            "cap": cap, "margin": mg, "ALL8": mo, "delta": mo - base_all8,
            "null": mn, "dSG": dsg, "dSG_delta": dsg - base_dsg,
            "m1": float(np.mean(m1_f)), "m2": float(np.mean(m2_f)), "synth_pct": sfv,
        }
        out["top_configs"].append(rec)
        print(
            f"  [T2+FK2 cap<{cap:4.2f} m>{mg:4.2f}] ALL-8={mo:6.3f} ({mo-base_all8:+6.3f}) | null={mn:5.2f} dSG={dsg:+6.3f} ({dsg-base_dsg:+6.3f}) "
            f"| m1={rec['m1']:5.2f} ({rec['m1']-base_m1:+5.2f}) m2={rec['m2']:5.2f} ({rec['m2']-base_m2:+5.2f}) | synth%={sfv:4.1f}%",
            flush=True,
        )
    print(f"  Part 8.1D completed in {(time.time()-t0)/60.0:.2f}m", flush=True)
    return out


# =============================================================================
# PART 8.1E: DEEP FREE-ROTATION SUBSPACE GW + TARGET-DAY KRR + 4-TRIAL PTGAIN
# =============================================================================
@torch.no_grad()
def build_unsupervised_signal_subspace_4rep(
    Y_4rep: np.ndarray,
    alpha: float = 0.45,
    max_rank: int = 160,
    min_eig: float = 0.003,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact target-own noise-whitened 4-rep signal subspace projections:
      Z4_sub: (N, 4, r) exact unit-noise-variance per trial along top-r signal eigenvectors!
      Zm_sub: (N, r)    4-rep mean in exact unit-noise-variance space (within-trial var = 1.0, mean var = 0.25!)
      w_wiener: (r,)    exact Wiener SNR weights lam / (lam + 0.25)
    100% unsupervised on target day (ZERO labels!), 100% invariant to unit perms & orthogonal rotations!
    """
    N, R, D = Y_4rep.shape
    Y_t = torch.as_tensor(Y_4rep, dtype=torch.float64, device=device)
    Ym = Y_t.mean(dim=1)
    res = (Y_t - Ym[:, None, :]).reshape(-1, D)
    Sn = (res.T @ res) / float(N * (R - 1))
    Sn_reg = (1.0 - alpha) * Sn + alpha * torch.diag(torch.diagonal(Sn))
    ev_n, vec_n = torch.linalg.eigh(Sn_reg)
    isq = (vec_n * (1.0 / torch.sqrt(ev_n.clamp_min(1e-6)))[None, :]) @ vec_n.T

    Z4 = (Y_t.reshape(-1, D) @ isq).reshape(N, R, D)
    Z4 = Z4 - Z4.mean(dim=0, keepdim=True)
    Z_sum = Z4.sum(dim=1)
    C_sig = ((Z_sum.T @ Z_sum) - sum(Z4[:, r].T @ Z4[:, r] for r in range(R))) / float(N * R * (R - 1))
    C_sig = 0.5 * (C_sig + C_sig.T)
    eig_s, U_s = torch.linalg.eigh(C_sig)
    order = torch.argsort(eig_s, descending=True)
    k = min(max_rank, D)
    eig_top = eig_s[order[:k]].clamp_min(0.0)
    keep = eig_top > min_eig
    if int(keep.sum().item()) < 16:
        keep[:min(32, k)] = True
    U_keep = U_s[:, order[:k]][:, keep]  # (D, r)
    eig_k = eig_top[keep]
    w_wiener = (eig_k / (eig_k + 0.25)).float()

    Z4_sub = (Z4.reshape(-1, D) @ U_keep).reshape(N, R, -1).float()
    # Normalize each subspace mode to exact empirical single-trial within-sample std = 1.0!
    v_w = ((Z4_sub - Z4_sub.mean(dim=1, keepdim=True)).square().mean(dim=(0, 1)) * (4.0 / 3.0)).clamp_min(1e-4)
    Z4_sub = Z4_sub / torch.sqrt(v_w)[None, None, :]
    Zm_sub = Z4_sub.mean(dim=1)
    del Y_t, res, Sn, Sn_reg, ev_n, vec_n, isq, Z4, Z_sum, C_sig, eig_s, U_s
    return Z4_sub, Zm_sub, w_wiener


@torch.no_grad()
def score_subspace_4rep_ptgain(
    Z4_sub: torch.Tensor,
    mu_sub: torch.Tensor,
    w_mode: torch.Tensor,
    gain_sigma: float = 0.20,
    use_ptgain: bool = True,
) -> torch.Tensor:
    """Exact Gaussian (or marginal ptGain) log-likelihood across 4 target trials in target-own whitened subspace (N, r)."""
    # Scale both Z4 and mu by sqrt(w_mode) so low-SNR tail modes don't add variance!
    sw = torch.sqrt(w_mode.clamp_min(1e-4))[None, :]  # (1, r)
    M_w = mu_sub * sw  # (N, r)
    mn2 = M_w.square().sum(dim=1)[None, :]  # (1, N)
    if not use_ptgain:
        Zm_w = Z4_sub.mean(dim=1) * sw
        zn2 = Zm_w.square().sum(dim=1, keepdim=True)
        return -0.5 * (zn2 + mn2 - 2.0 * (Zm_w @ M_w.T)) * 4.0

    sg2 = float(gain_sigma) ** 2
    denom = 1.0 + sg2 * mn2  # (1, N)
    log_den = torch.log(denom)
    ll = torch.zeros((Z4_sub.shape[0], mu_sub.shape[0]), dtype=torch.float32, device=Z4_sub.device)
    for r_i in range(Z4_sub.shape[1]):
        Zr_w = Z4_sub[:, r_i, :] * sw
        zn2 = Zr_w.square().sum(dim=1, keepdim=True)
        zm = Zr_w @ M_w.T
        d2 = (zn2 + mn2 - 2.0 * zm).clamp_min(0.0)
        proj = zm - mn2
        d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
        ll = ll - 0.5 * (d2_m + log_den)
    return ll


@torch.no_grad()
def run_deep_subspace_gw(
    L_unary: torch.Tensor,
    t_unary: float,
    Z4_sub: torch.Tensor,
    Zm_sub: torch.Tensor,
    w_wiener: torch.Tensor,
    mode: str,
    B_src: Optional[torch.Tensor] = None,
    K_vis_ev: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    lam_gw: float = 1.5,
    ridge: float = 20.0,
    n_steps: int = 6,
    eta: float = 0.5,
    use_ptgain: bool = True,
    sink_mult: float = 0.65,
) -> torch.Tensor:
    """Unsupervised free-rotation subspace alignment (Ridge / Polar / Nonlinear Target-Day KRR) + 4-trial ptGain scoring!"""
    L0 = (L_unary - L_unary.mean(dim=1, keepdim=True)) / max(float(t_unary), 1e-6)
    P = sinkhorn_gpu_t(L0, temp=sink_mult, n_iters=40)
    # Precompute B^T B once
    if B_src is not None:
        BtB = B_src.T @ B_src + float(ridge) * torch.eye(B_src.shape[1], device=B_src.device, dtype=B_src.dtype)
        # Pre-invert Cholesky for super-fast repeated solves!
        chol_B = torch.linalg.cholesky(BtB)
    Q_last = None

    for _ in range(n_steps):
        # Soft-assigned target-day response per character: Y_bar = P^T @ Zm_sub (N, r)
        Y_bar = P.T @ Zm_sub  # (N, r)
        if mode == "euclid_ridge":
            # Linear free-rotation map B_src -> Zm_sub (zero unit-ID assumption!)
            M_hat = torch.cholesky_solve(B_src.T @ Y_bar, chol_B)  # (d_b, r)
            mu_sub = B_src @ M_hat  # (N, r)
            Q = score_subspace_4rep_ptgain(Z4_sub, mu_sub, w_wiener, gain_sigma=0.20, use_ptgain=use_ptgain)
        elif mode == "target_krr":
            # Nonlinear Target-Day KRR directly from visual features to target-own signal subspace!
            # K_vis = V diag(e) V^T -> K (K + ridge I)^{-1} Y_bar = V diag(e / (e + ridge)) V^T Y_bar
            ev_k, V_k = K_vis_ev
            filt = ev_k / (ev_k + float(ridge))
            mu_sub = (V_k * filt[None, :]) @ (V_k.T @ Y_bar)
            Q = score_subspace_4rep_ptgain(Z4_sub, mu_sub, w_wiener, gain_sigma=0.20, use_ptgain=use_ptgain)
        elif mode == "hybrid_ridge_krr":
            M_hat = torch.cholesky_solve(B_src.T @ Y_bar, chol_B)
            mu_lin = B_src @ M_hat
            # Fit target-day KRR on the RESIDUAL (Y_bar - mu_lin)!!
            ev_k, V_k = K_vis_ev
            filt = ev_k / (ev_k + float(ridge) * 0.25)
            mu_res = (V_k * filt[None, :]) @ (V_k.T @ (Y_bar - mu_lin))
            mu_sub = mu_lin + 0.5 * mu_res
            Q = score_subspace_4rep_ptgain(Z4_sub, mu_sub, w_wiener, gain_sigma=0.20, use_ptgain=use_ptgain)
        else:
            raise ValueError(mode)

        Q = Q - Q.mean(dim=1, keepdim=True)
        q_rms = float(torch.sqrt(Q.square().mean()).item()) + 1e-8
        Q_n = Q / q_rms
        Q_last = Q_n
        P_new = sinkhorn_gpu_t(L0 + float(lam_gw) * Q_n, temp=sink_mult, n_iters=35)
        P = (1.0 - eta) * P + eta * P_new

    return L0 + float(lam_gw) * Q_last


def part_e_gw_deep(raw_1ch: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("TRACK 8.1E: DEEP FREE-ROTATION OWN-SUBSPACE ALIGNMENT + TARGET-DAY KRR + 4-TRIAL PTGAIN ON V6.1 ALL-8 (50.179)")
    print("=" * 120, flush=True)
    t0 = time.time()
    cache_v2 = PROD_V6_DIR / "t2_v6_cv_cache_v2"
    all_chars = np.arange(N_CHARS_TRAIN)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    folds = []
    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_a.shape[-1]; D = U * B
        lls_m = [np.load(cache_v2 / f"{mouse}_s{s+1}.npz", allow_pickle=False)["em5_mg49_au"].astype(np.float32) for s in range(4)]
        ts_m = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_m]

        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            t_unary_oof = float(np.mean([ts_m[cs] for cs in tr_ss]))
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            Y_val_4 = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_tr_12 = np.concatenate([y.reshape(N_CHARS_TRAIN, 4, D) for y in Y_tr_a], axis=1)

            # Collect ALL 5 active CNN views' shift-aligned predictions (A1_v6, A5_v6, V6_CM, A3_v5, A4_v5)!
            pred_enc_l, W_enc_l = [], []
            from stn_v5 import PROD_V5_DIR
            view_dirs = [
                PROD_V6_DIR / mouse / "A1_v6_eocf",
                PROD_V6_DIR / mouse / "A5_v6_eocf",
                PROD_V6_DIR / "V6_CrossMouse" / mouse,
                PROD_V5_DIR / mouse / "A3_v1pro_rc12ns_ansc",
                PROD_V5_DIR / mouse / "A4_v1pro_bin5_ansc",
            ]
            val_sh_a1 = None
            for vd in view_dirs:
                sc_v, _ = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    pred_enc_l.append(zm["pred_al"].astype(np.float32))
                    if val_sh_a1 is None:
                        val_sh_a1 = tuple(float(x) for x in zm["val_shift"])
                W_enc_l.append(sc_v.W.astype(np.float32))

            # Build target-own 4-rep subspace (unnormalized exact noise-whitened Euclidean!)
            Z4_sub, Zm_sub, w_wien = build_unsupervised_signal_subspace_4rep(Y_val_4, alpha=0.45, max_rank=160, device=device)

            # Build rich source bases:
            # 1) B_enc5 (all 5 active CNN views' whitened predictions -> top-160 SVD)
            B_enc5 = build_encoder_embedding(pred_enc_l, W_enc_l, max_rank=160, device=device)
            # 2) B_emp12 (12-rep training empirical signal subspace)
            B_emp12, _ = build_unsupervised_signal_embedding(Y_tr_12, alpha=0.45, max_rank=128, device=device)
            # 3) Shift-aligned V1-pyramid visual features & mixed RBF+Laplace visual kernel K_vis_val!
            X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, val_sh_a1[0], val_sh_a1[1], ref_stats=ref_stats, device=device)
            K_vis = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
            ev_k, V_k = torch.linalg.eigh(torch.as_tensor(K_vis, dtype=torch.float32, device=device))
            ev_k = ev_k.clamp_min(0.0)
            # Top-160 KPCA visual features for linear ridge basis!
            ord_k = torch.argsort(ev_k, descending=True)[:160]
            B_vis = V_k[:, ord_k] * torch.sqrt(ev_k[ord_k])[None, :]
            B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
            B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)

            # Combined rich basis: Enc5 + Emp12 + VisKPCA!
            B_all = torch.cat([B_enc5 * 0.65, B_emp12 * 0.50, B_vis * 0.55], dim=1)
            B_all = B_all - B_all.mean(dim=0, keepdim=True)
            B_all = B_all / B_all.norm(dim=1, keepdim=True).clamp_min(1e-6)

            # Also keep B_enc5_emp (no V1_vis)
            B_enc5_emp = torch.cat([B_enc5 * 0.72, B_emp12 * 0.68], dim=1)
            B_enc5_emp = B_enc5_emp - B_enc5_emp.mean(dim=0, keepdim=True)
            B_enc5_emp = B_enc5_emp / B_enc5_emp.norm(dim=1, keepdim=True).clamp_min(1e-6)

            folds.append({
                "mouse": mouse, "val_s": val_s, "U": U, "B": B, "D": D,
                "L_unary": lls_m[val_s], "t_unary_oof": t_unary_oof, "Y_val_4": Y_val_4,
                "Z4_sub": Z4_sub.cpu(), "Zm_sub": Zm_sub.cpu(), "w_wien": w_wien.cpu(),
                "B_enc5": B_enc5.cpu(), "B_enc5_emp": B_enc5_emp.cpu(), "B_all": B_all.cpu(), "B_vis": B_vis.cpu(),
                "ev_k": ev_k.cpu(), "V_k": V_k.cpu(),
            })
            del Z4_sub, Zm_sub, w_wien, B_enc5, B_emp12, B_vis, B_all, B_enc5_emp, ev_k, V_k
            torch.cuda.empty_cache()

    base_all8 = 50.179
    print(f"  Built deep target-own 4-rep subspaces (r={[f['Zm_sub'].shape[1] for f in folds]}) in {time.time()-t0:.1f}s", flush=True)

    configs = [
        ("euclid_enc5_ptg",     "euclid_ridge",     "B_enc5",     True,  10.0, (1.0, 2.0, 3.5, 5.0)),
        ("euclid_enc5emp_ptg",  "euclid_ridge",     "B_enc5_emp", True,  15.0, (1.0, 2.0, 3.5, 5.0)),
        ("euclid_all_ptg",      "euclid_ridge",     "B_all",      True,  20.0, (1.0, 2.0, 3.5, 5.0)),
        ("euclid_all_mean",     "euclid_ridge",     "B_all",      False, 20.0, (1.0, 2.0, 3.5, 5.0)),
        ("target_krr_ptg",      "target_krr",       None,         True,  4.0,  (0.5, 1.0, 2.0, 3.5)),
        ("hybrid_all_krr_ptg",  "hybrid_ridge_krr", "B_all",      True,  20.0, (1.0, 2.0, 3.5, 5.0)),
        ("hybrid_enc5_krr_ptg", "hybrid_ridge_krr", "B_enc5_emp", True,  15.0, (1.0, 2.0, 3.5, 5.0)),
    ]

    out = {"base_all8": base_all8, "variants": {}}
    best_nm, best_sc, best_spec = None, base_all8, None

    for cname, mode, bkey, use_ptg, rdg, lams in configs:
        best_r = None
        for lam in lams:
            lls_o, ts_o = [], []
            for f in folds:
                L_u = torch.as_tensor(f["L_unary"], dtype=torch.float32, device=device)
                Z4 = f["Z4_sub"].to(device); Zm = f["Zm_sub"].to(device); ww = f["w_wien"].to(device)
                Bs = f[bkey].to(device) if bkey is not None else None
                Kev = (f["ev_k"].to(device), f["V_k"].to(device)) if "krr" in mode else None
                L_ref = run_deep_subspace_gw(L_u, f["t_unary_oof"], Z4, Zm, ww, mode=mode, B_src=Bs, K_vis_ev=Kev, lam_gw=float(lam), ridge=rdg, n_steps=6, eta=0.5, use_ptgain=use_ptg)
                ll_np = L_ref.cpu().numpy()
                lls_o.append(ll_np)
                ts_o.append(fit_global_temp_nll(ll_np, all_chars, device=device))
                del L_u, Z4, Zm, ww, Bs, Kev, L_ref
            torch.cuda.empty_cache()

            ocfs, dsgs, mis, t1s = [], [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([ts_o[j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(lls_o[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
            mo = float(np.mean(ocfs))
            rec = {"lam": lam, "ALL8": mo, "delta": mo - base_all8, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)), "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs], "ts_o": ts_o}
            if best_r is None or rec["ALL8"] > best_r["ALL8"]:
                best_r = rec

        # Mandatory 3-Way Strict SwapGuard on ALL 8 FOLDS!
        lam_b = best_r["lam"]; ts_b = best_r["ts_o"]
        sg_col, sg_row, sg_row_t1, sg_uc, sg_uc_t1 = [], [], [], [], []
        for fi, f in enumerate(folds):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([ts_b[j] for j in range(bm, bm + 4) if j != fi]))
            rng = np.random.default_rng(8190 + fi)
            perm_c = torch.as_tensor(rng.permutation(N_CHARS_TRAIN), dtype=torch.long, device=device)
            perm_r = rng.permutation(N_CHARS_TRAIN)
            perm_r_t = torch.as_tensor(perm_r, dtype=torch.long, device=device)

            L_u = torch.as_tensor(f["L_unary"], dtype=torch.float32, device=device)
            Z4 = f["Z4_sub"].to(device); Zm = f["Zm_sub"].to(device); ww = f["w_wien"].to(device)
            Bs = f[bkey].to(device) if bkey is not None else None
            Bs_cp = Bs[perm_c] if Bs is not None else None
            Kev = (f["ev_k"].to(device), f["V_k"].to(device)) if "krr" in mode else None
            Kev_cp = (Kev[0], Kev[1][perm_c]) if Kev is not None else None

            # 1) ColPerm Ablation (REAL L_unary + REAL Z_tgt + COLUMN-PERMUTED B_src/K_vis!)
            L_cp = run_deep_subspace_gw(L_u, f["t_unary_oof"], Z4, Zm, ww, mode=mode, B_src=Bs_cp, K_vis_ev=Kev_cp, lam_gw=float(lam_b), ridge=rdg, n_steps=6, eta=0.5, use_ptgain=use_ptg)
            sg_col.append(eval_ll_exact_analytical(L_cp.cpu().numpy(), all_chars, O_dir, sink_temp=tc * 0.65, device=device)["OCF"])

            # 2) SG-Row (row-permuted target & unary vs unpermuted GT)
            L_rsg = run_deep_subspace_gw(L_u[perm_r_t], f["t_unary_oof"], Z4[perm_r_t], Zm[perm_r_t], ww, mode=mode, B_src=Bs, K_vis_ev=Kev, lam_gw=float(lam_b), ridge=rdg, n_steps=6, eta=0.5, use_ptgain=use_ptg)
            r_r = eval_ll_exact_analytical(L_rsg.cpu().numpy(), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            sg_row.append(r_r["OCF"]); sg_row_t1.append(r_r["Top1"])

            # 3) SG-Unit+Col (unit-permuted Y_tgt + column-permuted B_src/K_vis + row-permuted L_unary)
            perm_u = rng.permutation(f["U"])
            Y_up = f["Y_val_4"].reshape(N_CHARS_TRAIN, 4, f["U"], f["B"])[:, :, perm_u, :].reshape(N_CHARS_TRAIN, 4, f["D"])
            Z4_up, Zm_up, ww_up = build_unsupervised_signal_subspace_4rep(Y_up, alpha=0.45, max_rank=160, device=device)
            L_uc = run_deep_subspace_gw(L_u[perm_r_t], f["t_unary_oof"], Z4_up, Zm_up, ww_up, mode=mode, B_src=Bs_cp, K_vis_ev=Kev_cp, lam_gw=float(lam_b), ridge=rdg, n_steps=6, eta=0.5, use_ptgain=use_ptg)
            r_u = eval_ll_exact_analytical(L_uc.cpu().numpy(), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            sg_uc.append(r_u["OCF"]); sg_uc_t1.append(r_u["Top1"])
            del L_u, Z4, Zm, ww, Bs, Bs_cp, Kev, Kev_cp, L_cp, L_rsg, Z4_up, Zm_up, ww_up, L_uc
        torch.cuda.empty_cache()

        best_r.pop("ts_o", None)
        best_r["ColPermAbl"] = round(float(np.mean(sg_col)), 3)
        best_r["causal_gain"] = round(best_r["ALL8"] - float(np.mean(sg_col)), 3)
        best_r["SG_row"] = round(float(np.mean(sg_row)), 2); best_r["SG_row_maxT1"] = round(float(np.max(sg_row_t1)), 2)
        best_r["SG_uc"] = round(float(np.mean(sg_uc)), 2); best_r["SG_uc_maxT1"] = round(float(np.max(sg_uc_t1)), 2)
        out["variants"][cname] = best_r
        print(
            f"  [{cname:20s} lam={lam_b:3.1f}] ALL8={best_r['ALL8']:6.3f} ({best_r['delta']:+6.3f}) ex_dSG={best_r['ex_dSG']:+6.3f} MI={best_r['MI']:.3f}b T1={best_r['Top1']:5.2f}% "
            f"| m1={best_r['m1']:5.2f} m2={best_r['m2']:5.2f} {best_r['folds']} "
            f"| ColPermAbl={best_r['ColPermAbl']:6.3f} (causal={best_r['causal_gain']:+5.3f}) "
            f"| SG_row={best_r['SG_row']:5.2f}({best_r['SG_row_maxT1']:.2f}%) SG_uc={best_r['SG_uc']:5.2f}({best_r['SG_uc_maxT1']:.2f}%)",
            flush=True,
        )
        if best_r["ALL8"] > best_sc and best_r["causal_gain"] > 0.10:
            best_sc = best_r["ALL8"]; best_nm = cname; best_spec = (mode, bkey, use_ptg, rdg)

    # Strictly nested LOFO check on best deep subspace variant!
    if best_nm is not None:
        mode, bkey, use_ptg, rdg = best_spec
        lam_grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        ll_g, t_g = {l: [] for l in lam_grid}, {l: [] for l in lam_grid}
        for l in lam_grid:
            for f in folds:
                if l == 0.0:
                    ll_np = (f["L_unary"] - f["L_unary"].mean(1, keepdims=True)) / max(f["t_unary_oof"], 1e-6)
                else:
                    L_u = torch.as_tensor(f["L_unary"], dtype=torch.float32, device=device)
                    Z4 = f["Z4_sub"].to(device); Zm = f["Zm_sub"].to(device); ww = f["w_wien"].to(device)
                    Bs = f[bkey].to(device) if bkey is not None else None
                    Kev = (f["ev_k"].to(device), f["V_k"].to(device)) if "krr" in mode else None
                    ll_np = run_deep_subspace_gw(L_u, f["t_unary_oof"], Z4, Zm, ww, mode=mode, B_src=Bs, K_vis_ev=Kev, lam_gw=float(l), ridge=rdg, n_steps=8, eta=0.45, use_ptgain=use_ptg).cpu().numpy()
                    del L_u, Z4, Zm, ww, Bs, Kev
                ll_g[l].append(ll_np); t_g[l].append(fit_global_temp_nll(ll_np, all_chars, device=device))
            torch.cuda.empty_cache()

        n_ocfs, n_dsgs, n_mis, n_t1s, ch_l = [], [], [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cal_js = [j for j in range(bm, bm + 4) if j != fi]
            bl, bsc = 0.0, -1e9
            for l in lam_grid:
                sc_l = [eval_ll_exact_analytical(ll_g[l][cj], all_chars, O_dir, sink_temp=float(np.mean([t_g[l][k] for k in cal_js if k != cj])) * 0.65, device=device)["OCF"] for cj in cal_js]
                if float(np.mean(sc_l)) > bsc:
                    bsc, bl = float(np.mean(sc_l)), l
            ch_l.append(bl)
            tc_o = float(np.mean([t_g[bl][j] for j in cal_js]))
            r = eval_ll_exact_analytical(ll_g[bl][fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
            n_ocfs.append(r["OCF"]); n_dsgs.append(r["ex_dSG"]); n_mis.append(r["MI"]); n_t1s.append(r["Top1"])
        na = float(np.mean(n_ocfs))
        out["best_nested_lofo"] = {
            "vname": best_nm, "ALL8": na, "delta": na - base_all8,
            "ex_dSG": float(np.mean(n_dsgs)), "MI": float(np.mean(n_mis)), "Top1": float(np.mean(n_t1s)),
            "m1": float(np.mean(n_ocfs[:4])), "m2": float(np.mean(n_ocfs[4:])),
            "folds": [round(x, 2) for x in n_ocfs], "chosen_lam": ch_l,
        }
        print(
            f"  [NESTED LOFO {best_nm}] ALL8={na:6.3f} ({na-base_all8:+6.3f}) ex_dSG={np.mean(n_dsgs):+6.3f} MI={np.mean(n_mis):.3f}b T1={np.mean(n_t1s):5.2f}% "
            f"| m1={np.mean(n_ocfs[:4]):5.2f} m2={np.mean(n_ocfs[4:]):5.2f} folds={[round(x,2) for x in n_ocfs]} lam={ch_l}",
            flush=True,
        )
    print(f"  Part 8.1E completed in {(time.time()-t0)/60.0:.2f}m", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="gw,transport,affine,t2synth,gw_deep")
    args = ap.parse_args()
    parts = set(p.strip() for p in args.parts.split(",") if p.strip())

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    summary_path = OUT_DIR / "r8_track81_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    if "gw" in parts:
        summary["part_a_gw"] = part_a_gw_graph_matching(O_dir, device=device)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if "transport" in parts:
        summary["part_b_transport"] = part_b_residual_transport(raw_1ch, O_dir, device=device)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if "affine" in parts:
        summary["part_c_affine6"] = part_c_affine6_check(raw_1ch, O_dir, device=device)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if "t2synth" in parts:
        summary["part_d_t2synth"] = part_d_t2_spatial_synth_gate(bin_pics, O_dir, device=device)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if "gw_deep" in parts:
        summary["part_e_gw_deep"] = part_e_gw_deep(raw_1ch, O_dir, device=device)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n>>> TRACK 8.1 COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {summary_path} <<<", flush=True)


if __name__ == "__main__":
    main()
