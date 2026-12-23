"""Round 11.2 — P1 Pilot: Deep Target-Day Transductive Self-Training on `NeuroCLIP` (`exp_r11_2_neuroclip_transductive_pilot.py`).

Tests the highest-leverage structural hypothesis for breaking past 65.75 -> 70 (especially `mice2`):
In `v10`, `NeuroCLIP` achieved `+2.445 OCF` live gain while being 100% FROZEN (`sess_idx=None`) on target day!
Here we adapt `NeuroCLIP`'s Neural Tower directly on target day (Visual Tower `Zv_grid` 100% FROZEN) using:
  - L1 (`N2N_only`): ZERO pseudo-labels! Pure target-day 4-repeat self-supervised `N2N` InfoNCE (+ target-day repeat re-whitening check).
  - L2 (`film_head`): Target-day per-unit FiLM + `n_head/aux_mlp/t_q` via full-2748 confidence-weighted Soft-`P` KL + `N2N` + strong `l2_pull`.
  - L3 (`full_ntower`): Target-day per-unit FiLM + FULL Neural Tower (`dw_t`, `t_proj`, `t_blocks`, `t_q`, `aux_mlp`, `n_head`) + strong `l2_pull`.
  Comparing BOTH Cross-Paradigm Teacher (`ll_base` EM + LOO-GW, ZERO `NeuroCLIP` unary -> immune to self-echo!)
  AND Joint Teacher (1-round & 2-round iterative co-training), re-scoring exact `MG49_t05` + refreshing `Z_nc`!

Pilot Folds: `mice1_s4` (forward extrapolation matching `s5`) + `mice2_s3` (weak mouse, largest headroom) + `mice2_s4` (weak mouse forward extrapolation).
Mandatory Ironclad Gates on EVERY variant:
  1. Standalone `NeuroCLIP` OCF / `ex_dSG` / MI / Top1 vs frozen `v10`.
  2. Fused (`ll_base + adapted Triple-NC + 3-Subspace LOO-GW`) OCF / `ex_dSG` / MI / Top1 vs `v10`.
  3. FULL END-TO-END Row-Permuted `E2E_EM_SG` (runs ENTIRE target-day self-training on row-permuted data!) -> MUST collapse to ~11.8-12.0 (`T1 <= 0.15%`).
  4. FULL END-TO-END TRUE Unit-Permuted `TrueUC_SG` (permutes `U` units before whitening & self-training + col-perm!) -> MUST collapse to ~11.8-12.0 (`T1 <= 0.15%`).

Saves strictly under `/data/siclink/work/prod_v11/r11_2_transductive_pilot/`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r8_t2_gw_and_transport import warp_raw_affine6_bicubic
from exp_r9_neuroclip_poc import (
    NeuroCLIPNet,
    fit_unit_spatial_whitener,
    make_dual_channel_neural,
)
from exp_r9_t2_super_em import OUT_DIR as SUP_R9_DIR
from exp_r10_neuroclip_v2_poc import (
    CM_DIR,
    POW75_DIR,
    PROD_V10_DIR,
    NeuroCLIPCrossMouseNet,
    NeuroCLIPPow75Net,
)
from neural_decoder import load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
)
from prod_task3_v5_p1 import GRID_9_1PX
from prod_train_v10 import ANSC_DIR
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v10_t2_all8_em import (
    NC_DIRS,
    NC_FAMS,
    V10_CV_DIR,
    _run_post_gw_dispatch,
    augment_b_with_nc,
    build_nc_neural_subspace_4rep,
    build_shared_fold_geometry,
    build_triple_nc_for_folds,
    load_all8_neuroclip_bundle,
)

OUT_DIR = Path("/data/siclink/work/prod_v11/r11_2_transductive_pilot")


# =============================================================================
# 1. FROZEN VISUAL BANK PRECOMPUTATION + TARGET-DAY NEURAL TOWER ADAPTER
# =============================================================================
@torch.inference_mode()
def precompute_frozen_visual_grid(
    model: nn.Module,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    mouse: Optional[str] = None,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute frozen `(49, M, D)` fp16 visual embeddings + `(M, D)` fp32 9-shift TTA anchor + logit scale ONCE."""
    model.eval()
    emb_dim = model.emb_dim
    M_cand = len(raw_1ch)
    sc = float(model.logit_scales[mouse].exp().clamp(max=50.0).item()) if (mouse is not None and hasattr(model, "logit_scales")) else float(model.logit_scale.exp().clamp(max=50.0).item())
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    shift_coords = GRID_49_3PX
    set_9 = set(GRID_9_1PX)

    zv_grid = torch.empty((len(shift_coords), M_cand, emb_dim), dtype=torch.float16, device=device)
    zv_9 = torch.zeros((M_cand, emb_dim), dtype=torch.float32, device=device)
    for si, (oy, ox) in enumerate(shift_coords):
        for st in range(0, M_cand, 256):
            rb = raw_gpu[st : st + 256]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                wb = warp_raw_affine6_bicubic(rb, float(dy + oy), float(dx + ox), 1.0, 0.0, 0.0)
                xb = fe_dog(wb)
                zb = model.encode_visual(xb, mouse=mouse) if mouse is not None else model.encode_visual(xb)
            zv_grid[si, st : st + 256] = zb.to(torch.float16)
            if (oy, ox) in set_9:
                zv_9[st : st + 256] += zb.float()
    del raw_gpu
    return zv_grid, F.normalize(zv_9, dim=-1), sc


def _get_neural_tower_ref(model: nn.Module, mouse: Optional[str] = None) -> nn.Module:
    if mouse is not None and hasattr(model, "neural_towers"):
        return model.neural_towers[mouse]
    return model


def _forward_neural_with_tgt_film(
    tower: nn.Module,
    x_2ub: torch.Tensor,
    aux_u2: torch.Tensor,
    tgt_scale: torch.Tensor,
    tgt_shift: torch.Tensor,
    is_cm_tower: bool,
) -> torch.Tensor:
    """Apply target-day per-unit FiLM `(tgt_scale, tgt_shift)` and run Neural Tower cleanly with BN frozen."""
    x_mod = x_2ub * tgt_scale[None] + tgt_shift[None]
    a_mod = aux_u2 * tgt_scale[0][None] + tgt_shift[0][None]
    if is_cm_tower:
        return tower(x_mod, a_mod, sess_idx=None, apply_aug=False)
    return tower.encode_neural(x_mod, a_mod, sess_idx=None, apply_aug=False)


def _row_centered_rms(L: np.ndarray) -> float:
    Lc = L - L.mean(axis=1, keepdims=True)
    return float(np.sqrt(np.mean(Lc * Lc))) + 1e-8


def _lock_ll_rms(L_adapt: np.ndarray, target_rms: float) -> Tuple[np.ndarray, float]:
    """Unsupervised row-centered global RMS lock to pre-adaptation scale (preserves T_ratio & prevents SG scale inflation)."""
    Lc = L_adapt - L_adapt.mean(axis=1, keepdims=True)
    cur_rms = float(np.sqrt(np.mean(Lc * Lc))) + 1e-8
    return (Lc * (float(target_rms) / cur_rms)).astype(np.float32), float(cur_rms / max(float(target_rms), 1e-8))


def adapt_neuroclip_model_target_day(
    base_model: nn.Module,
    zv_grid: torch.Tensor,      # (49, M, D) frozen fp16 MG49 visual bank on GPU
    zv_tta9: torch.Tensor,      # (M, D) frozen fp32 visual anchor on GPU (used only for loss_mode=="tta9" ablation)
    sc: float,
    X_val: np.ndarray,          # (N, R, 2, U, B)
    Aux_val: np.ndarray,        # (N, R, U, 2)
    P_teach: Optional[np.ndarray],  # (N, M) teacher posterior (None for pure N2N!)
    scope: str,                 # "film_only", "film_head", "full_ntower"
    loss_mode: str = "mg49",    # "mg49" (inference-isomorphic microgaze phase-preserving!) or "tta9"
    tau_mg: float = 0.5,
    prior_mg: float = 0.15,
    lam_n2v: float = 1.0,
    lam_n2n: float = 0.0,
    lam_film: float = 2.0,
    lam_l2: float = 10.0,
    conf_gamma: float = 0.5,    # row confidence weight = (max_j P_teach[i,j])^gamma
    steps: int = 120,
    batch_size: int = 128,
    lr_film: float = 1.5e-2,
    lr_tower: float = 4.0e-4,
    mouse: Optional[str] = None,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """Adapt a single NeuroCLIP neural tower on target-day data with frozen Visual Tower & frozen BN running stats."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = copy.deepcopy(base_model).to(device)
    m.eval()  # Keep ALL BatchNorm running stats & Dropout frozen!
    for p in m.parameters():
        p.requires_grad_(False)

    is_cm = (mouse is not None and hasattr(m, "neural_towers"))
    tower = _get_neural_tower_ref(m, mouse=mouse)
    U = X_val.shape[3]
    tgt_scale = nn.Parameter(torch.ones((2, U, 1), dtype=torch.float32, device=device))
    tgt_shift = nn.Parameter(torch.zeros((2, U, 1), dtype=torch.float32, device=device))

    # Select trainable parameters strictly inside the Neural Tower (Visual Tower NEVER touched!)
    tower_params, tower_init = [], []
    head_prefixes = ("n_head.", "aux_mlp.", "t_q.")
    ntower_prefixes = ("dw_t", "t_proj.", "pos_t", "t_blocks.", "t_q.", "aux_mlp.", "n_head.")
    if scope in ("film_head", "full_ntower"):
        prefixes = head_prefixes if scope == "film_head" else ntower_prefixes
        for pname, p in tower.named_parameters():
            if any(pname.startswith(pf) for pf in prefixes):
                # Do NOT touch BatchNorm affine inside t_proj unless full_ntower; BN running stats stay eval()!
                if "t_proj.1." in pname and scope != "full_ntower":
                    continue
                p.requires_grad_(True)
                tower_params.append(p)
                tower_init.append(p.detach().clone())

    param_groups = [{"params": [tgt_scale, tgt_shift], "lr": lr_film, "weight_decay": 0.0}]
    if tower_params:
        param_groups.append({"params": tower_params, "lr": lr_tower, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    X_g = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_val, dtype=torch.float32, device=device)
    N, R = X_g.shape[:2]

    P_g = row_w_g = None
    zv_grid_bf_t = r2_pen = None
    if P_teach is not None and lam_n2v > 0.0:
        P_g = torch.as_tensor(P_teach, dtype=torch.float32, device=device)
        mp = P_g.max(dim=1).values.clamp_min(1e-6)
        rw = mp.pow(conf_gamma) if conf_gamma > 0.0 else torch.ones_like(mp)
        row_w_g = rw / rw.mean().clamp_min(1e-6)
        if loss_mode == "mg49":
            # Pre-transpose (49, D, M) in bfloat16 for single-op batched GEMM + exact MG49_t05 logsumexp!
            zv_grid_bf_t = zv_grid.to(torch.bfloat16).transpose(1, 2).contiguous()
            r2_pen = torch.tensor(
                [float(prior_mg) * float(oy * oy + ox * ox) for (oy, ox) in GRID_49_3PX],
                dtype=torch.float32, device=device,
            )[:, None, None]

    def _compute_n2v_log_probs(z_bd: torch.Tensor) -> torch.Tensor:
        if loss_mode == "mg49":
            s_sbm = torch.matmul(z_bd.to(torch.bfloat16).unsqueeze(0), zv_grid_bf_t).float()  # (49, bs, M)
            l_mg = float(tau_mg) * torch.logsumexp((float(sc) / float(tau_mg)) * s_sbm - r2_pen, dim=0)
            return F.log_softmax(l_mg, dim=-1)
        return F.log_softmax(float(sc) * (z_bd.float() @ zv_tta9.T), dim=-1)

    rng = np.random.default_rng(seed)
    n2n_eye = torch.arange(batch_size, device=device)

    for step in range(steps):
        idx_np = rng.choice(N, size=batch_size, replace=False)
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
        r1 = torch.as_tensor(rng.integers(0, R, size=batch_size), dtype=torch.long, device=device)
        r2 = (r1 + torch.as_tensor(rng.integers(1, R, size=batch_size), dtype=torch.long, device=device)) % R

        x1, a1 = X_g[idx, r1], A_g[idx, r1]
        x2, a2 = X_g[idx, r2], A_g[idx, r2]

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z1 = _forward_neural_with_tgt_film(tower, x1, a1, tgt_scale, tgt_shift, is_cm)
            z2 = _forward_neural_with_tgt_film(tower, x2, a2, tgt_scale, tgt_shift, is_cm)

            loss = torch.zeros((), dtype=torch.float32, device=device)
            if P_g is not None and lam_n2v > 0.0:
                # Exact FULL-2748 inference-isomorphic MG49_t05 (or TTA9 ablation) soft CE on both repeats!
                log_p1 = _compute_n2v_log_probs(z1)
                log_p2 = _compute_n2v_log_probs(z2)
                q_b = P_g[idx]
                w_b = row_w_g[idx]
                ce1 = -(q_b * log_p1).sum(dim=-1)
                ce2 = -(q_b * log_p2).sum(dim=-1)
                loss_n2v = (0.5 * (ce1 + ce2) * w_b).sum() / w_b.sum().clamp_min(1e-6)
                loss = loss + float(lam_n2v) * loss_n2v

            if lam_n2n > 0.0:
                logits_nn = float(sc) * (z1.float() @ z2.float().T)
                loss_n2n = 0.5 * (F.cross_entropy(logits_nn, n2n_eye) + F.cross_entropy(logits_nn.T, n2n_eye))
                loss = loss + float(lam_n2n) * loss_n2n

            # Strong L2 anchor to source weights & identity FiLM (prevents drift/collapse!)
            loss_reg = float(lam_film) * ((tgt_scale - 1.0).square().mean() + tgt_shift.square().mean())
            if tower_params and lam_l2 > 0.0:
                l2_sum = sum((p - p0).square().mean() for p, p0 in zip(tower_params, tower_init)) / float(len(tower_params))
                loss_reg = loss_reg + float(lam_l2) * l2_sum
            loss = loss + loss_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_([tgt_scale, tgt_shift] + tower_params, 1.0)
        opt.step()
        sched.step()

    del X_g, A_g, P_g, row_w_g, tower_init, zv_grid_bf_t, r2_pen
    return m, tgt_scale.detach(), tgt_shift.detach()


@torch.inference_mode()
def score_adapted_family_mg49(
    adapted_models: List[Tuple[nn.Module, torch.Tensor, torch.Tensor]],
    zv_grids: List[torch.Tensor],   # per-seed (49, M, D) fp16 on GPU
    scales: List[float],
    X_val: np.ndarray,
    Aux_val: np.ndarray,
    mouse: Optional[str] = None,
    tau_mg: float = 0.5,
    prior_mg: float = 0.15,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray]:
    """Score adapted 5-seed NeuroCLIP family with exact MG49_t05 AND return `(S, N, R, D)` fp16 embeddings for `Z_nc`!"""
    N, R = X_val.shape[:2]
    S_grid, M_cand, emb_dim = zv_grids[0].shape
    n_models = len(adapted_models)
    r2_vals = [float(oy * oy + ox * ox) for (oy, ox) in GRID_49_3PX]

    X_g = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_val, dtype=torch.float32, device=device)

    zn_rep_list = []
    for m, ts, tb in adapted_models:
        m.eval()
        is_cm = (mouse is not None and hasattr(m, "neural_towers"))
        tower = _get_neural_tower_ref(m, mouse=mouse)
        zn_r = torch.empty((R, N, emb_dim), dtype=torch.float32, device=device)
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zb = _forward_neural_with_tgt_film(tower, X_g[st : st + 256, r], A_g[st : st + 256, r], ts, tb, is_cm)
                zn_r[r, st : st + 256] = zb.float()
        zn_rep_list.append(zn_r)

    ll_tot = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
    for r in range(R):
        lse_r = None
        for si in range(S_grid):
            S_si = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
            for m_i in range(n_models):
                S_si += (scales[m_i] / float(n_models)) * (zn_rep_list[m_i][r] @ zv_grids[m_i][si].float().T)
            val = S_si / float(tau_mg) - float(prior_mg) * r2_vals[si]
            lse_r = val if lse_r is None else torch.logaddexp(lse_r, val)
            del S_si
        ll_tot += (float(tau_mg) / float(R)) * lse_r
        del lse_r

    zn4_seeds = np.stack([z.transpose(0, 1).cpu().numpy() for z in zn_rep_list], axis=0).astype(np.float16)
    del X_g, A_g, zn_rep_list
    return ll_tot.cpu().numpy().astype(np.float32), zn4_seeds


# =============================================================================
# 2. MAIN PILOT ORCHESTRATOR (m1 s4 + m2 s3 + m2 s4 WITH FULL E2E_EM_SG & TrueUC_SG!)
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="mice1_s4,mice2_s3,mice2_s4", help="Comma-separated fold IDs")
    ap.add_argument("--n-seeds", type=int, default=5)
    args = ap.parse_args()
    fold_list = [f.strip() for f in args.folds.split(",") if f.strip()]

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    wait_for_free_vram(3.0)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    affine_info = json.loads((SUP_R9_DIR / "r9_t2_super_em_summary.json").read_text())["affine6_diag"]
    nc_recs, nc_ts = load_all8_neuroclip_bundle(raw_1ch, fe_dog, affine_info, all_chars, n_seeds=args.n_seeds, device=device)
    geom = build_shared_fold_geometry(raw_1ch, ref_stats, device=device)
    nc_2d_all, nc_2d_up_all = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", "mg49_t05", fams=NC_FAMS)

    v10_sum = json.loads((PROD_V10_DIR / "t2_v10_all8_summary.json").read_text())
    ref_cal = v10_sum["stage3c_peak"]["inEM_nc_Aff6_Bnc0.55_Znc_PEAK"]["fixed_table"]["w0.32_l2.25"]

    raw_by_tf = {
        tf: {m: load_mouse_train_tensors(m, rep_name="rc12", transform=tf) for m in ("mice1", "mice2")}
        for tf in ("anscombe", "pow75")
    }
    aux_z_by_m = {m: [zscore_session(load_mouse_fine_train(m)[1][s])[0] for s in range(4)] for m in ("mice1", "mice2")}

    # Pilot experiment grid (MG49 phase-preserving + RMS-locked T_ratio parity + explicit TTA9 & N2N ablations!):
    # (name, teacher_mode, scope, loss_mode, lam_n2v, lam_n2n, lam_film, lam_l2, conf_gamma, steps, lr_tower, n_rounds, blend_tgt_w)
    exp_configs = [
        ("L1a_N2N_only_film",          "none",        "film_only",   "mg49", 0.0, 1.00, 1.0,  0.0, 0.0, 120, 0.0,   1, 0.0),
        ("L1c_tgt_rewhiten50_frozen",  "none",        "frozen",      "mg49", 0.0, 0.00, 0.0,  0.0, 0.0,   0, 0.0,   1, 0.5),
        ("L2a_mg49_xp_film_n2n0",      "xparadigm",   "film_only",   "mg49", 1.0, 0.00, 1.0,  0.0, 0.5, 140, 0.0,   1, 0.0),
        ("L2b_mg49_xp_head_n2n0",      "xparadigm",   "film_head",   "mg49", 1.0, 0.00, 1.0, 15.0, 0.5, 140, 5e-4,  1, 0.0),
        ("L2c_mg49_xp_head_n2n15",     "xparadigm",   "film_head",   "mg49", 1.0, 0.15, 1.0, 15.0, 0.5, 140, 5e-4,  1, 0.0),
        ("L2d_tta9_xp_head_n2n25_abl", "xparadigm",   "film_head",   "tta9", 1.0, 0.25, 1.0, 15.0, 0.5, 140, 5e-4,  1, 0.0),
        ("L3a_mg49_xp_full_l2_20",     "xparadigm",   "full_ntower", "mg49", 1.0, 0.00, 1.0, 20.0, 0.5, 140, 4e-4,  1, 0.0),
        ("L3b_mg49_joint_r1_full",     "joint",       "full_ntower", "mg49", 1.0, 0.00, 1.0, 20.0, 0.5, 140, 4e-4,  1, 0.0),
        ("L3c_mg49_joint_r2_full",     "joint",       "full_ntower", "mg49", 1.0, 0.00, 1.0, 20.0, 0.5, 140, 4e-4,  2, 0.0),
        ("L3d_mg49_joint_r2_l2_5",     "joint",       "full_ntower", "mg49", 1.0, 0.00, 0.5,  5.0, 0.5, 160, 5e-4,  2, 0.0),
    ]

    summary = {"folds": fold_list, "per_fold": {}, "aggregate": {}}
    print("=" * 130)
    print(f"ROUND 11.2 P1 PILOT: DEEP TARGET-DAY TRANSDUCTIVE SELF-TRAINING ON NEUROCLIP ({fold_list}, {args.n_seeds} seeds)")
    print("=" * 130, flush=True)

    for fold_id in fold_list:
        mouse, s_tok = fold_id.split("_")
        val_s = int(s_tok[1:]) - 1
        fi = (0 if mouse == "mice1" else 4) + val_s
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        tr_ss = [s for s in range(4) if s != val_s]
        g = geom[fi]; nr = nc_recs[fi]
        pu = g["pu"]; perm_sg = g["perm_sg"]; perm_c = g["perm_c"]
        sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
        pc_t = torch.as_tensor(perm_c, dtype=torch.long, device=device)

        # Load cached Stage 2 `inEM_nc` outputs for this fold
        with np.load(V10_CV_DIR / "inEM_nc" / f"{fold_id}_2dof.npz", allow_pickle=False) as z2:
            ll_base = z2["ll_base"].astype(np.float32)
            ll_base_sg = z2["ll_base_sg"].astype(np.float32)
            B_em_raw = torch.as_tensor(z2["B_em"].astype(np.float32), device=device)
            B_em_sg_raw = torch.as_tensor(z2["B_em_sg"].astype(np.float32), device=device)
        B_nc_2d = nr["B_nc_vis_2dof"].to(device)
        B_em = augment_b_with_nc(B_em_raw, B_nc_2d, 0.55)
        B_em_sg = augment_b_with_nc(B_em_sg_raw, B_nc_2d, 0.55)

        Z_base_r = [(g["Z4_a"].to(device), g["Zm_a"].to(device), g["ww_a"].to(device)), (g["Z4_p"].to(device), g["Zm_p"].to(device), g["ww_p"].to(device))]
        Z_base_rp = [(g["Z4_a"].to(device)[sp_t], g["Zm_a"].to(device)[sp_t], g["ww_a"].to(device)), (g["Z4_p"].to(device)[sp_t], g["Zm_p"].to(device)[sp_t], g["ww_p"].to(device))]
        Z_base_up = [(g["Z4_a_up"].to(device), g["Zm_a_up"].to(device), g["ww_a_up"].to(device)), (g["Z4_p_up"].to(device), g["Zm_p_up"].to(device), g["ww_p_up"].to(device))]
        Z_nc_froz = (nr["Z4_nc"].to(device), nr["Zm_nc"].to(device), nr["ww_nc"].to(device))
        Z_nc_froz_rp = (nr["Z4_nc"].to(device)[sp_t], nr["Zm_nc"].to(device)[sp_t], nr["ww_nc"].to(device))
        Z_nc_froz_up = (nr["Z4_nc_up"].to(device), nr["Zm_nc_up"].to(device), nr["ww_nc_up"].to(device))

        # Strictly out-of-fold temperatures (ZERO touch of val_s!)
        tb_o = float(ref_cal["oof_T_base_m1"] if mouse == "mice1" else ref_cal["oof_T_base_m2"])
        tn_o = float(ref_cal["oof_T_nc_m1"] if mouse == "mice1" else ref_cal["oof_T_nc_m2"])
        tu_o = float(ref_cal["oof_T_unary_m1"] if mouse == "mice1" else ref_cal["oof_T_unary_m2"])
        td_o = float(ref_cal["oof_T_dec_m1"] if mouse == "mice1" else ref_cal["oof_T_dec_m2"])
        fam_ts = [float(np.mean([nc_ts["ll_2dof"]["mg49_t05"][fam][j] for j in cjs])) for fam in NC_FAMS]

        # Build teacher posteriors (real, row-perm SG, true-unit-perm UC)
        # (1) Cross-paradigm teacher: ll_base ONLY + 2-Subspace LOO-GW (ZERO NeuroCLIP unary!)
        ll_xp_r = _run_post_gw_dispatch(ll_base, tb_o, Z_base_r, B_em_raw, None, None, "loo_r20", 1.50, device=device)
        ll_xp_sg = _run_post_gw_dispatch(ll_base_sg, tb_o, Z_base_rp, B_em_sg_raw, None, None, "loo_r20", 1.50, device=device)
        ll_xp_uc = _run_post_gw_dispatch(ll_base_sg, tb_o, Z_base_up, B_em_sg_raw[pc_t], None, None, "loo_r20", 1.50, device=device)
        P_xp_r = sinkhorn_log(ll_xp_r, temp=1.15 * 0.65, n_iters=50, device=device)
        P_xp_sg = sinkhorn_log(ll_xp_sg, temp=1.15 * 0.65, n_iters=50, device=device)
        P_xp_uc = sinkhorn_log(ll_xp_uc, temp=1.15 * 0.65, n_iters=50, device=device)

        # (2) Joint v10 baseline + teacher
        def _eval_and_make_p(ll_nc_r, ll_nc_sg, ll_nc_uc, zn4_r_l, zn4_sg_l, zn4_uc_l, is_froz=False):
            if is_froz:
                znc_r, znc_sg, znc_uc = Z_nc_froz, Z_nc_froz_rp, Z_nc_froz_up
            else:
                znc_r = build_nc_neural_subspace_4rep(zn4_r_l, proj_dim=384, alpha=0.45, max_rank=160, device=device)
                znc_sg = build_nc_neural_subspace_4rep(zn4_sg_l, proj_dim=384, alpha=0.45, max_rank=160, device=device)
                znc_uc = build_nc_neural_subspace_4rep(zn4_uc_l, proj_dim=384, alpha=0.45, max_rank=160, device=device)
            lu_r = fuse_calibrated_lls([ll_base, ll_nc_r], [0.68, 0.32], [tb_o, tn_o])
            lu_sg = fuse_calibrated_lls([ll_base_sg, ll_nc_sg], [0.68, 0.32], [tb_o, tn_o])
            lu_uc = fuse_calibrated_lls([ll_base_sg, ll_nc_uc], [0.68, 0.32], [tb_o, tn_o])
            lp_r = _run_post_gw_dispatch(lu_r, tu_o, Z_base_r + [znc_r], B_em, None, None, "loo_r20", 2.25, device=device)
            lp_sg = _run_post_gw_dispatch(lu_sg, tu_o, Z_base_rp + [znc_sg], B_em_sg, None, None, "loo_r20", 2.25, device=device)
            lp_uc = _run_post_gw_dispatch(lu_uc, tu_o, Z_base_up + [znc_uc], B_em_sg[pc_t], None, None, "loo_r20", 2.25, device=device)

            ev_st = eval_ll_exact_analytical(ll_nc_r, all_chars, O_dir, sink_temp=tn_o * 0.65, device=device)
            ev_r = eval_ll_exact_analytical(lp_r, all_chars, O_dir, sink_temp=td_o * 0.65, device=device)
            ev_sg = eval_ll_exact_analytical(lp_sg, all_chars, O_dir, sink_temp=td_o * 0.65, device=device)
            ev_uc = eval_ll_exact_analytical(lp_uc, all_chars, O_dir, sink_temp=td_o * 0.65, device=device)
            P_j_r = sinkhorn_log(lp_r, temp=td_o * 0.65, n_iters=50, device=device)
            P_j_sg = sinkhorn_log(lp_sg, temp=td_o * 0.65, n_iters=50, device=device)
            P_j_uc = sinkhorn_log(lp_uc, temp=td_o * 0.65, n_iters=50, device=device)
            if not is_froz:
                del znc_r, znc_sg, znc_uc
            return (
                {
                    "NC_st_OCF": round(ev_st["OCF"], 2), "NC_st_MI": round(ev_st["MI"], 3),
                    "Fused_OCF": round(ev_r["OCF"], 2), "Fused_ex_dSG": round(ev_r["ex_dSG"], 2),
                    "Fused_MI": round(ev_r["MI"], 4), "Fused_T1": round(ev_r["Top1"], 2),
                    "E2E_EM_SG": round(ev_sg["OCF"], 2), "E2E_EM_SG_T1": round(ev_sg["Top1"], 2),
                    "TrueUC_SG": round(ev_uc["OCF"], 2), "TrueUC_SG_T1": round(ev_uc["Top1"], 2),
                },
                (P_j_r, P_j_sg, P_j_uc),
            )

        base_rec, (P_j0_r, P_j0_sg, P_j0_uc) = _eval_and_make_p(
            nc_2d_all[fi], nc_2d_all[fi][perm_sg], nc_2d_up_all[fi][:, perm_c], None, None, None, is_froz=True,
        )
        print(f"\n--- FOLD {fold_id} | L0 FROZEN v10 BASELINE ---", flush=True)
        print(
            f"  [L0_frozen_v10               ] NC_st={base_rec['NC_st_OCF']:5.2f}({base_rec['NC_st_MI']:.3f}b) "
            f"-> Fused={base_rec['Fused_OCF']:5.2f} (dSG={base_rec['Fused_ex_dSG']:+6.2f}, MI={base_rec['Fused_MI']:.4f}b, T1={base_rec['Fused_T1']:5.2f}%) "
            f"| E2E_SG={base_rec['E2E_EM_SG']:5.2f}({base_rec['E2E_EM_SG_T1']:.2f}%) TrueUC_SG={base_rec['TrueUC_SG']:5.2f}({base_rec['TrueUC_SG_T1']:.2f}%)",
            flush=True,
        )

        # Load all 3 NeuroCLIP families (5 seeds each) + precompute frozen visual grids ONCE per fold!
        fam_bundle = {}
        for fam in NC_FAMS:
            tf = "pow75" if fam == "pow75" else "anscombe"
            ev_r, pre_r, U = raw_by_tf[tf][mouse]
            B = ev_r.shape[-1]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            W_u_src = fit_unit_spatial_whitener(Y_tr, alpha=0.45)
            W_u_tgt = fit_unit_spatial_whitener([Y_val], alpha=0.45)
            W_u_b50 = 0.5 * W_u_src + 0.5 * W_u_tgt
            X_val_r = make_dual_channel_neural(Y_val, W_u_src)
            X_val_b50 = make_dual_channel_neural(Y_val, W_u_b50)
            X_val_up = make_dual_channel_neural(Y_val[:, :, pu, :], W_u_src)
            Y_val_up = Y_val[:, :, pu, :]
            W_u_tgt_up = fit_unit_spatial_whitener([Y_val_up], alpha=0.45)
            X_val_up_b50 = make_dual_channel_neural(Y_val_up, 0.5 * W_u_src + 0.5 * W_u_tgt_up)
            Aux_r = aux_z_by_m[mouse][val_s]
            Aux_up = Aux_r[:, :, pu, :]

            ddir = NC_DIRS[fam]
            with np.load(ddir / f"oof_T2_{mouse}_s{val_s+1}_embs.npz", allow_pickle=False) as ze:
                val_sh = tuple(float(x) for x in ze["val_shift"])
            ms, zv_grids, zv_tta9s, scs = [], [], [], []
            for sd in range(args.n_seeds):
                if fam == "cm":
                    ck = torch.load(ddir / f"nc_cm_t2_joint_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                elif fam == "pow75":
                    ck = torch.load(ddir / f"nc_pow75_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPPow75Net(U, B, 3, in_ch_vis=fe_dog.out_ch).to(device)
                else:
                    ck = torch.load(ddir / f"nc_ansc_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPNet(U, B, 3, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval()
                zg, z9, sc = precompute_frozen_visual_grid(mc, raw_1ch, fe_dog, val_sh[0], val_sh[1], mouse=(mouse if fam == "cm" else None), device=device)
                ms.append(mc.cpu()); zv_grids.append(zg); zv_tta9s.append(z9); scs.append(sc)
                torch.cuda.empty_cache()
            fam_bundle[fam] = {
                "ms": ms, "zv_grids": zv_grids, "zv_tta9s": zv_tta9s, "scales": scs,
                "X_r": X_val_r, "X_b50": X_val_b50, "X_up": X_val_up, "X_up_b50": X_val_up_b50,
                "Aux_r": Aux_r, "Aux_up": Aux_up, "U": U,
            }

        # Unsupervised pre-adaptation row-centered RMS references (100% blind-test-faithful, locks T_ratio!)
        rms0_fam_r = {fam: _row_centered_rms(nr["ll_2dof"]["mg49_t05"][fam]) for fam in NC_FAMS}
        rms0_fam_sg = {fam: _row_centered_rms(nr["ll_2dof"]["mg49_t05"][fam][perm_sg]) for fam in NC_FAMS}
        rms0_fam_uc = {fam: _row_centered_rms(nr["ll_up"]["mg49_t05"][fam][:, perm_c]) for fam in NC_FAMS}
        rms0_tri_r = _row_centered_rms(nc_2d_all[fi])
        rms0_tri_sg = _row_centered_rms(nc_2d_all[fi][perm_sg])
        rms0_tri_uc = _row_centered_rms(nc_2d_up_all[fi][:, perm_c])

        fold_out = {"L0_frozen_v10": base_rec}

        for (ename, tmode, scope, lmode, l_n2v, l_n2n, l_film, l_l2, c_gam, n_st, lr_t, n_rds, blend_w) in exp_configs:
            te = time.time()
            P_cur_r = P_xp_r if tmode == "xparadigm" else (P_j0_r if tmode == "joint" else None)
            P_cur_sg = P_xp_sg if tmode == "xparadigm" else (P_j0_sg if tmode == "joint" else None)
            P_cur_uc = P_xp_uc if tmode == "xparadigm" else (P_j0_uc if tmode == "joint" else None)

            rec_e = None
            rms_rr_l, rms_sg_l, rms_uc_l = [], [], []
            for rd in range(n_rds):
                lls_r_f, lls_sg_f, lls_uc_f = [], [], []
                zn4_r_f, zn4_sg_f, zn4_uc_f = [], [], []
                rms_rr_l, rms_sg_l, rms_uc_l = [], [], []
                for f_i, fam in enumerate(NC_FAMS):
                    fb = fam_bundle[fam]
                    m_arg = mouse if fam == "cm" else None
                    X_r_use = fb["X_b50"] if blend_w > 0 else fb["X_r"]
                    X_sg_use = X_r_use[perm_sg]
                    Aux_sg_use = fb["Aux_r"][perm_sg]
                    X_uc_use = fb["X_up_b50"] if blend_w > 0 else fb["X_up"]
                    Aux_uc_use = fb["Aux_up"]
                    # Column-permuted frozen visual grid for TrueUC_SG
                    zv_grids_uc = [zg[:, pc_t] for zg in fb["zv_grids"]]
                    zv_tta9s_uc = [z9[pc_t] for z9 in fb["zv_tta9s"]]

                    if scope == "frozen":
                        id_s = torch.ones((2, fb["U"], 1), dtype=torch.float32, device=device)
                        id_b = torch.zeros((2, fb["U"], 1), dtype=torch.float32, device=device)
                        ad_r = [(m_c.to(device), id_s, id_b) for m_c in fb["ms"]]
                        ll_r_m, z4_r_m = score_adapted_family_mg49(ad_r, fb["zv_grids"], fb["scales"], X_r_use, fb["Aux_r"], mouse=m_arg, device=device)
                        ll_sg_m, z4_sg_m = score_adapted_family_mg49(ad_r, fb["zv_grids"], fb["scales"], X_sg_use, Aux_sg_use, mouse=m_arg, device=device)
                        ll_uc_m, z4_uc_m = score_adapted_family_mg49(ad_r, zv_grids_uc, fb["scales"], X_uc_use, Aux_uc_use, mouse=m_arg, device=device)
                        for m_g, _, _ in ad_r: m_g.cpu()
                    else:
                        ad_r, ad_sg, ad_uc = [], [], []
                        for sd in range(args.n_seeds):
                            sd_seed = 11200 + fi * 100 + f_i * 20 + rd * 7 + sd
                            ad_r.append(adapt_neuroclip_model_target_day(
                                fb["ms"][sd], fb["zv_grids"][sd], fb["zv_tta9s"][sd], fb["scales"][sd], X_r_use, fb["Aux_r"], P_cur_r,
                                scope=scope, loss_mode=lmode, lam_n2v=l_n2v, lam_n2n=l_n2n, lam_film=l_film, lam_l2=l_l2,
                                conf_gamma=c_gam, steps=n_st, lr_tower=lr_t, mouse=m_arg, seed=sd_seed, device=device,
                            ))
                            ad_sg.append(adapt_neuroclip_model_target_day(
                                fb["ms"][sd], fb["zv_grids"][sd], fb["zv_tta9s"][sd], fb["scales"][sd], X_sg_use, Aux_sg_use, P_cur_sg,
                                scope=scope, loss_mode=lmode, lam_n2v=l_n2v, lam_n2n=l_n2n, lam_film=l_film, lam_l2=l_l2,
                                conf_gamma=c_gam, steps=n_st, lr_tower=lr_t, mouse=m_arg, seed=sd_seed, device=device,
                            ))
                            ad_uc.append(adapt_neuroclip_model_target_day(
                                fb["ms"][sd], zv_grids_uc[sd], zv_tta9s_uc[sd], fb["scales"][sd], X_uc_use, Aux_uc_use, P_cur_uc,
                                scope=scope, loss_mode=lmode, lam_n2v=l_n2v, lam_n2n=l_n2n, lam_film=l_film, lam_l2=l_l2,
                                conf_gamma=c_gam, steps=n_st, lr_tower=lr_t, mouse=m_arg, seed=sd_seed, device=device,
                            ))
                        ll_r_m, z4_r_m = score_adapted_family_mg49(ad_r, fb["zv_grids"], fb["scales"], X_r_use, fb["Aux_r"], mouse=m_arg, device=device)
                        ll_sg_m, z4_sg_m = score_adapted_family_mg49(ad_sg, fb["zv_grids"], fb["scales"], X_sg_use, Aux_sg_use, mouse=m_arg, device=device)
                        ll_uc_m, z4_uc_m = score_adapted_family_mg49(ad_uc, zv_grids_uc, fb["scales"], X_uc_use, Aux_uc_use, mouse=m_arg, device=device)
                        del ad_r, ad_sg, ad_uc
                    del zv_grids_uc, zv_tta9s_uc
                    torch.cuda.empty_cache()

                    # Unsupervised global RMS lock per family -> exact T_ratio preservation!
                    ll_r_m, rr_f = _lock_ll_rms(ll_r_m, rms0_fam_r[fam])
                    ll_sg_m, rsg_f = _lock_ll_rms(ll_sg_m, rms0_fam_sg[fam])
                    ll_uc_m, ruc_f = _lock_ll_rms(ll_uc_m, rms0_fam_uc[fam])
                    rms_rr_l.append(rr_f); rms_sg_l.append(rsg_f); rms_uc_l.append(ruc_f)

                    lls_r_f.append(ll_r_m); lls_sg_f.append(ll_sg_m); lls_uc_f.append(ll_uc_m)
                    zn4_r_f.append(z4_r_m); zn4_sg_f.append(z4_sg_m); zn4_uc_f.append(z4_uc_m)

                ll_tri_r, _ = _lock_ll_rms(fuse_calibrated_lls(lls_r_f, [1 / 3, 1 / 3, 1 / 3], fam_ts), rms0_tri_r)
                ll_tri_sg, _ = _lock_ll_rms(fuse_calibrated_lls(lls_sg_f, [1 / 3, 1 / 3, 1 / 3], fam_ts), rms0_tri_sg)
                ll_tri_uc, _ = _lock_ll_rms(fuse_calibrated_lls(lls_uc_f, [1 / 3, 1 / 3, 1 / 3], fam_ts), rms0_tri_uc)
                rec_e, (P_cur_r, P_cur_sg, P_cur_uc) = _eval_and_make_p(
                    ll_tri_r, ll_tri_sg, ll_tri_uc, zn4_r_f, zn4_sg_f, zn4_uc_f, is_froz=False,
                )

            t_nc_diag = float(fit_global_temp_nll(ll_tri_r, all_chars, device=device))
            rec_e["rms_ratio_r"] = round(float(np.mean(rms_rr_l)), 3)
            rec_e["rms_ratio_sg"] = round(float(np.mean(rms_sg_l)), 3)
            rec_e["rms_ratio_uc"] = round(float(np.mean(rms_uc_l)), 3)
            rec_e["T_nc_ratio_diag"] = round(t_nc_diag / max(tn_o, 1e-6), 3)
            rec_e["d_NC_st"] = round(rec_e["NC_st_OCF"] - base_rec["NC_st_OCF"], 2)
            rec_e["d_Fused_OCF"] = round(rec_e["Fused_OCF"] - base_rec["Fused_OCF"], 2)
            rec_e["d_Fused_MI"] = round(rec_e["Fused_MI"] - base_rec["Fused_MI"], 4)
            rec_e["elapsed_s"] = round(time.time() - te, 1)
            sg_ok = (rec_e["E2E_EM_SG"] <= 12.25 and rec_e["E2E_EM_SG_T1"] <= 0.20 and rec_e["TrueUC_SG"] <= 12.25 and rec_e["TrueUC_SG_T1"] <= 0.20)
            rec_e["SG_PASS"] = bool(sg_ok)
            fold_out[ename] = rec_e
            print(
                f"  [{ename:28s}] ({rec_e['elapsed_s']:5.1f}s) NC_st={rec_e['NC_st_OCF']:5.2f}({rec_e['d_NC_st']:+5.2f}, {rec_e['NC_st_MI']:.3f}b) "
                f"-> Fused={rec_e['Fused_OCF']:5.2f}({rec_e['d_Fused_OCF']:+5.2f}, MI={rec_e['Fused_MI']:.4f}b[{rec_e['d_Fused_MI']:+.4f}], T1={rec_e['Fused_T1']:5.2f}%) "
                f"| rmsR={rec_e['rms_ratio_r']:.2f}/{rec_e['rms_ratio_sg']:.2f} T_rat={rec_e['T_nc_ratio_diag']:.2f} "
                f"| E2E_SG={rec_e['E2E_EM_SG']:5.2f}({rec_e['E2E_EM_SG_T1']:.2f}%) TrueUC_SG={rec_e['TrueUC_SG']:5.2f}({rec_e['TrueUC_SG_T1']:.2f}%) [{'PASS' if sg_ok else 'FAIL'}]",
                flush=True,
            )

        summary["per_fold"][fold_id] = fold_out
        del fam_bundle, B_em_raw, B_em_sg_raw, B_nc_2d, B_em, B_em_sg, Z_base_r, Z_base_rp, Z_base_up, Z_nc_froz, Z_nc_froz_rp, Z_nc_froz_up
        torch.cuda.empty_cache()

    print("\n" + "=" * 130)
    print(f"ROUND 11.2 PILOT AGGREGATE SUMMARY ACROSS {fold_list}")
    print("=" * 130, flush=True)
    all_names = ["L0_frozen_v10"] + [c[0] for c in exp_configs]
    for nm in all_names:
        rs = [summary["per_fold"][f][nm] for f in fold_list]
        m_st = float(np.mean([r["NC_st_OCF"] for r in rs]))
        m_fu = float(np.mean([r["Fused_OCF"] for r in rs]))
        m_mi = float(np.mean([r["Fused_MI"] for r in rs]))
        m_sg = float(np.mean([r["E2E_EM_SG"] for r in rs]))
        m_uc = float(np.mean([r["TrueUC_SG"] for r in rs]))
        b_fu = float(np.mean([summary["per_fold"][f]["L0_frozen_v10"]["Fused_OCF"] for f in fold_list]))
        b_st = float(np.mean([summary["per_fold"][f]["L0_frozen_v10"]["NC_st_OCF"] for f in fold_list]))
        b_mi = float(np.mean([summary["per_fold"][f]["L0_frozen_v10"]["Fused_MI"] for f in fold_list]))
        all_pass = all(r.get("SG_PASS", True) for r in rs)
        summary["aggregate"][nm] = {
            "mean_NC_st": round(m_st, 3), "d_NC_st": round(m_st - b_st, 3),
            "mean_Fused_OCF": round(m_fu, 3), "d_Fused_OCF": round(m_fu - b_fu, 3),
            "mean_Fused_MI": round(m_mi, 4), "d_Fused_MI": round(m_mi - b_mi, 4),
            "mean_E2E_SG": round(m_sg, 2), "mean_TrueUC_SG": round(m_uc, 2), "ALL_SG_PASS": all_pass,
        }
        print(
            f"  [{nm:28s}] NC_st={m_st:6.3f}({m_st-b_st:+6.3f}) | Fused={m_fu:6.3f}({m_fu-b_fu:+6.3f}) "
            f"| MI={m_mi:.4f}b({m_mi-b_mi:+.4f}) | E2E_SG={m_sg:5.2f} TrueUC_SG={m_uc:5.2f} [{'PASS' if all_pass else 'FAIL'}]",
            flush=True,
        )

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    out_p = OUT_DIR / "r11_2_transductive_pilot_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> ROUND 11.2 PILOT COMPLETE in {summary['elapsed_min']:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
