"""Round 10 — Track 10.1: `NeuroCLIP` Visual-Tower MicroGaze (`MG25`/`MG49`) + `NeuroCLIP` v2 Diversity POC (`exp_r10_neuroclip_v2_poc.py`).

Two fast, high-leverage, 100% zero-leakage experiments:
  Part A (`--parts mg`):
    - Benchmarks Visual-Tower Per-Trial MicroGaze (`MG25 +-2px` & `MG49 +-3px`, both `per_rep` and `emb_mean`)
      against baseline `9-shift TTA` on the exact saved clean 3-seed `NeuroCLIP_Anscombe` checkpoints:
        * ALL-8 Task 3 (strict `rep 0..2`-only `nc_t3_strict_*` checkpoints, standalone + fusion onto `v7.1` `25.434` + strict Nested-LOFO + TRUE Unit-Perm SG)
        * ALL-8 Task 2 LOSO (`neuroclip_t2_*` checkpoints, standalone + `post_zs` & `preGW_zs_LOFO + PostGW` onto `v8.1` `50.755` + strict Nested-LOFO + FULL 8/8 3-Way TRUE Unit-Perm SG)
  Part B (`--parts v2`):
    - Trains & evaluates 3-seed complementary `NeuroCLIP` v2 variants (clean `apply_aug=False` BN refresh, strictly zero-leakage):
        (a) `NeuroCLIP_Pow75`: `pow75` spike transform + multi-scale `(k=1,3,7)` temporal stem + `A5` 3x3 visual stem
            (saved cleanly under `/data/siclink/work/prod_v10/neuroclip_pow75/` for direct reuse in Track 10.2!)
        (b) `NeuroCLIP_CrossMouse`: shared Visual Tower (`v_core` + `v_trunk`, jointly trained across `mice1 + mice2 = 212` units)
            with per-mouse Neural Towers & retinotopic `v_proj[mouse]`
            (saved cleanly under `/data/siclink/work/prod_v10/neuroclip_crossmouse/` for direct reuse in Track 10.2!)
    - Benchmarks standalone + orthogonal ensemble (`Anscombe + Pow75`, `Anscombe + CrossMouse`, `Anscombe + Pow75 + CrossMouse`)
      on ALL-8 T3 (strict `rep 0..2`-only) & ALL-8 T2 LOSO + strict Nested-LOFO + FULL 8/8 3-Way TRUE Unit-Perm SG!

All artifacts saved strictly under `/data/siclink/work/prod_v10/`.
Reads `prod_v5/`, `prod_v6/`, `prod_v8/`, `prod_v9/` strictly read-only!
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
import torch.nn as nn
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import SwiGLUBlock
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR
from exp_r8_t2_gw_and_transport import build_unsupervised_signal_subspace_4rep
from exp_r9_neuroclip_audit import AUD_DIR as NC_AUD_DIR, strict_nested_two_view_fuse_t2
from exp_r9_neuroclip_poc import (
    OUT_DIR as NC_POC_DIR,
    NeuroCLIPNet,
    TemporalAttnBlock,
    extract_neuroclip_embs_tta,
    fit_unit_spatial_whitener,
    make_dual_channel_neural,
)
from neural_decoder import load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, GRID_25_2PX, load_spec_cluster_bank
from prod_task3_v6 import CNN_T3_V6_SPECS, W_V6_T3, compute_krr_t3_ptgain_oof
from prod_train_v8 import PROD_V8_DIR
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    extract_v1_pyramid_features_warped,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_pyramid_se import SEResBlock2D
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v8_t2_all8_em import run_post_em_dual_gw

PROD_V10_DIR = Path("/data/siclink/work/prod_v10")
POC_OUT_DIR = PROD_V10_DIR / "r10_1_poc"
POW75_DIR = PROD_V10_DIR / "neuroclip_pow75"
CM_DIR = PROD_V10_DIR / "neuroclip_crossmouse"


# =============================================================================
# 1. VISUAL-TOWER PER-TRIAL MICROGAZE (`MG25` / `MG49`) STREAMING GPU SCORER
# =============================================================================
@torch.inference_mode()
def score_neuroclip_microgaze_multi_gpu(
    models: list,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_eval: np.ndarray,    # (N, R, 2, U, B)
    Aux_eval: np.ndarray,  # (N, R, U, 2)
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    mouse: Optional[str] = None,
    mg_configs: Optional[List[Tuple[str, str, float, float, str]]] = None,
    # Each cfg: (name, grid_name in {"mg25","mg49"}, tau_mg, prior_mg, rep_mode in {"per_rep","emb_mean"})
    device: str = "cuda:0",
) -> Dict[str, np.ndarray]:
    """Compute baseline 9-shift TTA AND streaming MG25/MG49 logsumexp LL matrices in one visual pass!

    For each shift `delta = (oy, ox)` in GRID_49_3PX:
      S(i, r, j, delta) = (1/M) sum_m sc_m * (z_n^{(m)}(i, r) @ z_v^{(m)}(j, delta))
      LL_mg(i, r, j) = tau_mg * logsumexp_delta ( S(i, r, j, delta) / tau_mg - prior_mg * (oy^2 + ox^2) )
      LL_tot(i, j) = (1/R) sum_{r=0}^{R-1} LL_mg(i, r, j)   [for rep_mode == "per_rep"]
    """
    if mg_configs is None:
        mg_configs = [
            ("mg25_pr_t1.0_p0.15", "mg25", 1.0, 0.15, "per_rep"),
            ("mg49_pr_t1.0_p0.15", "mg49", 1.0, 0.15, "per_rep"),
        ]
    N, R = X_eval.shape[:2]
    M_cand = len(raw_1ch)
    n_models = len(models)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_g = torch.as_tensor(X_eval, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_eval, dtype=torch.float32, device=device)

    need_49 = any(cfg[1] == "mg49" for cfg in mg_configs)
    shift_coords = GRID_49_3PX if need_49 else GRID_25_2PX
    S_grid = len(shift_coords)
    set_9 = set(GRID_9_1PX)
    set_25 = set(GRID_25_2PX)
    is_9 = [sh in set_9 for sh in shift_coords]
    is_25 = [sh in set_25 for sh in shift_coords]
    r2_vals = [float(oy * oy + ox * ox) for (oy, ox) in shift_coords]

    # 1) Precompute per-model visual embeddings across all grid shifts (fp16 on GPU: ~68 MB/seed for 49 shifts)
    #    and neural embeddings per repeat + normalized mean across repeats!
    Zv_grid_list: List[torch.Tensor] = []  # each: (S_grid, M_cand, D) fp16
    Zv_tta9_list: List[torch.Tensor] = []  # each: (M_cand, D) fp32
    Zn_rep_list: List[torch.Tensor] = []   # each: (R, N, D) fp32
    Zn_mean_list: List[torch.Tensor] = []  # each: (N, D) fp32
    sc_list: List[float] = []

    for m in models:
        m.eval()
        emb_dim = m.emb_dim
        if mouse is not None and hasattr(m, "logit_scales"):
            sc = float(m.logit_scales[mouse].exp().clamp(max=50.0).item())
        else:
            sc = float(m.logit_scale.exp().clamp(max=50.0).item())
        sc_list.append(sc)

        zv_all = torch.empty((S_grid, M_cand, emb_dim), dtype=torch.float16, device=device)
        zv_9 = torch.zeros((M_cand, emb_dim), dtype=torch.float32, device=device)
        for si, (oy, ox) in enumerate(shift_coords):
            dy_t = torch.tensor(float(dy + oy), dtype=torch.float32, device=device)
            dx_t = torch.tensor(float(dx + ox), dtype=torch.float32, device=device)
            for st in range(0, M_cand, 256):
                rb = raw_gpu[st : st + 256]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    xb = fe_dog(warp_raw_bicubic(rb, dy_t, dx_t))
                    zv_b = m.encode_visual(xb, mouse=mouse) if mouse is not None else m.encode_visual(xb)
                zv_all[si, st : st + 256] = zv_b.to(torch.float16)
                if is_9[si]:
                    zv_9[st : st + 256] += zv_b.float()
        Zv_grid_list.append(zv_all)
        Zv_tta9_list.append(F.normalize(zv_9, dim=-1))

        zn_r = torch.empty((R, N, emb_dim), dtype=torch.float32, device=device)
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if mouse is not None:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], mouse=mouse, sess_idx=sess_idx)
                    else:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], sess_idx=sess_idx)
                zn_r[r, st : st + 256] = zn_b.float()
        Zn_rep_list.append(zn_r)
        Zn_mean_list.append(F.normalize(zn_r.mean(dim=0), dim=-1))

    # 2) Exact 9-shift TTA baseline
    ll_tta9 = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
    for m_i in range(n_models):
        ll_tta9 += (sc_list[m_i] / float(n_models)) * (Zn_mean_list[m_i] @ Zv_tta9_list[m_i].T)
    out: Dict[str, np.ndarray] = {"tta9": ll_tta9.cpu().numpy().astype(np.float32)}
    del ll_tta9

    # 3) Streaming online logsumexp for `per_rep` configs
    pr_cfgs = [c for c in mg_configs if c[4] == "per_rep"]
    if pr_cfgs:
        pr_tot = {c[0]: torch.zeros((N, M_cand), dtype=torch.float32, device=device) for c in pr_cfgs}
        for r in range(R):
            lse_r: Dict[str, Optional[torch.Tensor]] = {c[0]: None for c in pr_cfgs}
            for si in range(S_grid):
                S_si = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
                for m_i in range(n_models):
                    S_si += (sc_list[m_i] / float(n_models)) * (Zn_rep_list[m_i][r] @ Zv_grid_list[m_i][si].float().T)
                r2 = r2_vals[si]
                in25 = is_25[si]
                for cname, gname, tau_mg, prior_mg, _ in pr_cfgs:
                    if gname == "mg25" and not in25:
                        continue
                    val = S_si / float(tau_mg) - float(prior_mg) * r2
                    if lse_r[cname] is None:
                        lse_r[cname] = val
                    else:
                        lse_r[cname] = torch.logaddexp(lse_r[cname], val)
                del S_si
            for cname, _, tau_mg, _, _ in pr_cfgs:
                pr_tot[cname] += (float(tau_mg) / float(R)) * lse_r[cname]
            del lse_r
        for cname in pr_tot:
            out[cname] = pr_tot[cname].cpu().numpy().astype(np.float32)
        del pr_tot

    # 4) Streaming online logsumexp for `emb_mean` configs (shared-day micro-shift marginalization on R-averaged emb!)
    em_cfgs = [c for c in mg_configs if c[4] == "emb_mean"]
    if em_cfgs:
        lse_e: Dict[str, Optional[torch.Tensor]] = {c[0]: None for c in em_cfgs}
        for si in range(S_grid):
            S_si = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
            for m_i in range(n_models):
                S_si += (sc_list[m_i] / float(n_models)) * (Zn_mean_list[m_i] @ Zv_grid_list[m_i][si].float().T)
            r2 = r2_vals[si]
            in25 = is_25[si]
            for cname, gname, tau_mg, prior_mg, _ in em_cfgs:
                if gname == "mg25" and not in25:
                    continue
                val = S_si / float(tau_mg) - float(prior_mg) * r2
                if lse_e[cname] is None:
                    lse_e[cname] = val
                else:
                    lse_e[cname] = torch.logaddexp(lse_e[cname], val)
            del S_si
        for cname, _, tau_mg, _, _ in em_cfgs:
            out[cname] = (float(tau_mg) * lse_e[cname]).cpu().numpy().astype(np.float32)
        del lse_e

    del raw_gpu, X_g, A_g, Zv_grid_list, Zv_tta9_list, Zn_rep_list, Zn_mean_list
    torch.cuda.empty_cache()
    return out


# =============================================================================
# 2. NEUROCLIP V2 ARCHITECTURES: (a) `NeuroCLIPPow75Net` & (b) `NeuroCLIPCrossMouseNet`
# =============================================================================
class NeuroCLIPPow75Net(nn.Module):
    """Complementary NeuroCLIP v2 for `pow75` spikes:
      - Multi-scale `(k=1, 3, 7)` depthwise temporal stem (instantaneous + local + wide sustained receptive field!)
      - `A5`-style 3x3 visual stem + extra 32x32 SE-ResBlock for fine stroke acuity!
      - Clean `apply_aug=False` BN refresh!
    """

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        in_ch_vis: int = 13,
        emb_dim: int = 256,
        d_model: int = 256,
        unit_drop: float = 0.15,
        noise_std: float = 0.20,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.in_ch_vis = in_ch_vis
        self.emb_dim = emb_dim
        self.unit_drop = unit_drop
        self.noise_std = noise_std

        self.sess_scale = nn.Parameter(torch.ones(n_sessions, 2, n_units, 1))
        self.sess_shift = nn.Parameter(torch.zeros(n_sessions, 2, n_units, 1))

        # Multi-scale temporal depthwise conv: k=1, k=3, k=7
        self.dw_t1 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=1, groups=2 * n_units, bias=False)
        self.dw_t3 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=3, padding=1, groups=2 * n_units, bias=False)
        self.dw_t7 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=7, padding=3, groups=2 * n_units, bias=False)
        self.t_proj = nn.Sequential(
            nn.Conv1d(6 * n_units, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pos_t = nn.Parameter(torch.randn(1, n_bins, d_model) * 0.02)
        self.t_blocks = nn.Sequential(
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
        )
        self.t_q = nn.Conv1d(d_model, 4, kernel_size=1)

        self.aux_mlp = nn.Sequential(
            nn.Linear(2 * n_units, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.n_head = nn.Sequential(
            nn.Linear(4 * d_model + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            SwiGLUBlock(384, 384, dropout=0.20),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )

        # A5-style 3x3 visual stem + retinotopic spatial pyramid (4x4 + 2x2 + 1x1)
        self.v_core = nn.Sequential(
            nn.Conv2d(in_ch_vis, 32, 3, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            SEResBlock2D(32, dilation=1),
            SEResBlock2D(32, dilation=1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),         # 16x16
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            SEResBlock2D(64, dilation=1),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),         # 8x8
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            SEResBlock2D(96, dilation=1),
            SEResBlock2D(96, dilation=2),
        )
        self.v_head = nn.Sequential(
            nn.Linear(96 * 21, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            SwiGLUBlock(384, 384, dropout=0.15),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_neural(
        self,
        x_2ub: torch.Tensor,
        aux_u2: torch.Tensor,
        sess_idx: Optional[int] = None,
        apply_aug: bool = True,
    ) -> torch.Tensor:
        B = x_2ub.shape[0]
        if sess_idx is not None:
            x_2ub = x_2ub * self.sess_scale[sess_idx][None] + self.sess_shift[sess_idx][None]
            aux_u2 = aux_u2 * self.sess_scale[sess_idx, 0][None] + self.sess_shift[sess_idx, 0][None]
        if self.training and apply_aug:
            if self.unit_drop > 0.0:
                keep = (torch.rand(B, 1, self.n_units, 1, device=x_2ub.device) >= self.unit_drop).float() / (1.0 - self.unit_drop)
                x_2ub = x_2ub * keep
                aux_u2 = aux_u2 * keep[:, 0]
            if self.noise_std > 0.0:
                x_2ub = x_2ub + self.noise_std * torch.randn_like(x_2ub)
            if torch.rand(1).item() < 0.35:
                t_drop = torch.randint(0, self.n_bins, (B,), device=x_2ub.device)
                t_mask = torch.ones((B, 1, 1, self.n_bins), device=x_2ub.device)
                t_mask[torch.arange(B, device=x_2ub.device), :, :, t_drop] = 0.0
                x_2ub = x_2ub * t_mask

        xf = x_2ub.reshape(B, 2 * self.n_units, self.n_bins)
        h_t = torch.cat([self.dw_t1(xf), self.dw_t3(xf), self.dw_t7(xf)], dim=1)  # (B, 6U, T)
        h = self.t_proj(h_t).transpose(1, 2) + self.pos_t
        h = self.t_blocks(h).transpose(1, 2)
        w = torch.softmax(self.t_q(h), dim=-1)
        pooled = torch.einsum("bdt,bqt->bqd", h, w).flatten(1)
        ha = self.aux_mlp(aux_u2.flatten(1))
        z = self.n_head(torch.cat([pooled, ha], dim=1))
        return F.normalize(z, dim=-1)

    def encode_visual(self, x_dog: torch.Tensor) -> torch.Tensor:
        f = self.v_core(x_dog)
        p4 = F.adaptive_avg_pool2d(f, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        p1 = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        return F.normalize(self.v_head(torch.cat([p4, p2, p1], dim=1)), dim=-1)

    def reg_loss(self) -> torch.Tensor:
        return 2.0 * ((self.sess_scale - 1.0).square().mean() + self.sess_shift.square().mean())


class _NeuralTowerModule(nn.Module):
    """Per-mouse neural tower for `NeuroCLIPCrossMouseNet`."""

    def __init__(self, n_units: int, n_bins: int, n_sessions: int, emb_dim: int = 256, d_model: int = 256, unit_drop: float = 0.15, noise_std: float = 0.20):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.unit_drop = unit_drop
        self.noise_std = noise_std
        self.sess_scale = nn.Parameter(torch.ones(n_sessions, 2, n_units, 1))
        self.sess_shift = nn.Parameter(torch.zeros(n_sessions, 2, n_units, 1))
        self.dw_t3 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=3, padding=1, groups=2 * n_units, bias=False)
        self.dw_t5 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=5, padding=2, groups=2 * n_units, bias=False)
        self.t_proj = nn.Sequential(
            nn.Conv1d(4 * n_units, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pos_t = nn.Parameter(torch.randn(1, n_bins, d_model) * 0.02)
        self.t_blocks = nn.Sequential(
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
        )
        self.t_q = nn.Conv1d(d_model, 4, kernel_size=1)
        self.aux_mlp = nn.Sequential(
            nn.Linear(2 * n_units, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.n_head = nn.Sequential(
            nn.Linear(4 * d_model + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            SwiGLUBlock(384, 384, dropout=0.20),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )

    def forward(self, x_2ub: torch.Tensor, aux_u2: torch.Tensor, sess_idx: Optional[int] = None, apply_aug: bool = True) -> torch.Tensor:
        B = x_2ub.shape[0]
        if sess_idx is not None:
            x_2ub = x_2ub * self.sess_scale[sess_idx][None] + self.sess_shift[sess_idx][None]
            aux_u2 = aux_u2 * self.sess_scale[sess_idx, 0][None] + self.sess_shift[sess_idx, 0][None]
        if self.training and apply_aug:
            if self.unit_drop > 0.0:
                keep = (torch.rand(B, 1, self.n_units, 1, device=x_2ub.device) >= self.unit_drop).float() / (1.0 - self.unit_drop)
                x_2ub = x_2ub * keep
                aux_u2 = aux_u2 * keep[:, 0]
            if self.noise_std > 0.0:
                x_2ub = x_2ub + self.noise_std * torch.randn_like(x_2ub)
            if torch.rand(1).item() < 0.35:
                t_drop = torch.randint(0, self.n_bins, (B,), device=x_2ub.device)
                t_mask = torch.ones((B, 1, 1, self.n_bins), device=x_2ub.device)
                t_mask[torch.arange(B, device=x_2ub.device), :, :, t_drop] = 0.0
                x_2ub = x_2ub * t_mask
        xf = x_2ub.reshape(B, 2 * self.n_units, self.n_bins)
        h_t = torch.cat([self.dw_t3(xf), self.dw_t5(xf)], dim=1)
        h = self.t_proj(h_t).transpose(1, 2) + self.pos_t
        h = self.t_blocks(h).transpose(1, 2)
        w = torch.softmax(self.t_q(h), dim=-1)
        pooled = torch.einsum("bdt,bqt->bqd", h, w).flatten(1)
        ha = self.aux_mlp(aux_u2.flatten(1))
        return F.normalize(self.n_head(torch.cat([pooled, ha], dim=1)), dim=-1)

    def reg_loss(self) -> torch.Tensor:
        return 2.0 * ((self.sess_scale - 1.0).square().mean() + self.sess_shift.square().mean())


class NeuroCLIPCrossMouseNet(nn.Module):
    """Cross-Mouse NeuroCLIP: shares `v_core` + `v_trunk` jointly across BOTH `mice1 + mice2` (212 units!)
    with per-mouse Neural Towers & retinotopic `v_proj[mouse]` (`384 -> 256`) so mice don't dilute each other's RF coverage!
    """

    def __init__(
        self,
        mouse_specs: Dict[str, Tuple[int, int, int]],  # {mouse: (U, B, S)}
        in_ch_vis: int = 13,
        emb_dim: int = 256,
        d_model: int = 256,
    ):
        super().__init__()
        self.mouse_specs = {m: tuple(int(v) for v in sp) for m, sp in mouse_specs.items()}
        self.in_ch_vis = in_ch_vis
        self.emb_dim = emb_dim

        # Shared Visual Core + Shared SwiGLU Visual Trunk across all 212 units!
        self.v_core = nn.Sequential(
            nn.Conv2d(in_ch_vis, 32, 3, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            SEResBlock2D(32, dilation=1),
            SEResBlock2D(32, dilation=1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),         # 16x16
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            SEResBlock2D(64, dilation=1),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),         # 8x8
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            SEResBlock2D(96, dilation=1),
            SEResBlock2D(96, dilation=2),
        )
        self.v_trunk = nn.Sequential(
            nn.Linear(96 * 21, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            SwiGLUBlock(384, 384, dropout=0.15),
            nn.LayerNorm(384),
        )
        self.v_proj = nn.ModuleDict({m: nn.Linear(384, emb_dim) for m in self.mouse_specs})
        self.neural_towers = nn.ModuleDict({
            m: _NeuralTowerModule(U, B_b, S, emb_dim=emb_dim, d_model=d_model)
            for m, (U, B_b, S) in self.mouse_specs.items()
        })
        self.logit_scales = nn.ParameterDict({
            m: nn.Parameter(torch.tensor(math.log(20.0))) for m in self.mouse_specs
        })

    def encode_visual(self, x_dog: torch.Tensor, mouse: str) -> torch.Tensor:
        f = self.v_core(x_dog)
        p4 = F.adaptive_avg_pool2d(f, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        p1 = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        h = self.v_trunk(torch.cat([p4, p2, p1], dim=1))
        return F.normalize(self.v_proj[mouse](h), dim=-1)

    def encode_neural(
        self,
        x_2ub: torch.Tensor,
        aux_u2: torch.Tensor,
        mouse: str,
        sess_idx: Optional[int] = None,
        apply_aug: bool = True,
    ) -> torch.Tensor:
        return self.neural_towers[mouse](x_2ub, aux_u2, sess_idx=sess_idx, apply_aug=apply_aug)

    def reg_loss(self) -> torch.Tensor:
        return sum(t.reg_loss() for t in self.neural_towers.values()) / float(len(self.neural_towers))


def train_neuroclip_generic(
    model: nn.Module,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_tr_list: List[np.ndarray],
    Aux_tr_list: List[np.ndarray],
    sess_shifts: np.ndarray,
    O_dir: np.ndarray,
    ocf_beta: float = 0.30,
    tau_ocf: float = 7.5,
    n2n_weight: float = 0.15,
    sess_drop_prob: float = 0.35,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> nn.Module:
    """Clean trainer for single-mouse NeuroCLIP (`NeuroCLIPNet` or `NeuroCLIPPow75Net`) with `apply_aug=False` BN refresh!"""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X_tr_list)
    N, R = X_tr_list[0].shape[:2]

    model = model.to(device)
    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_t = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=device) for x in X_tr_list], dim=0)
    A_t = torch.stack([torch.as_tensor(a, dtype=torch.float32, device=device) for a in Aux_tr_list], dim=0)
    O_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
    sh_t = torch.as_tensor(sess_shifts[:, :2], dtype=torch.float32, device=device)

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    ema_p = None
    ema_start = int(epochs * 0.55)
    rng = np.random.default_rng(seed + 1777)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            bs = len(idx)
            if bs < 16:
                continue
            rb = raw_t[idx]
            O_b = O_t[idx][:, idx]
            eye_b = torch.eye(bs, dtype=torch.float32, device=device)
            tgt_n2v = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b / float(tau_ocf), dim=1)
            tgt_v2n = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b.T / float(tau_ocf), dim=1)

            opt.zero_grad(set_to_none=True)
            loss_tot = 0.0
            scale = model.logit_scale.exp().clamp(max=50.0)
            for s in range(S):
                jy = torch.randint(-1, 2, (bs,), device=device).float()
                jx = torch.randint(-1, 2, (bs,), device=device).float()
                xb_v = fe_dog(warp_raw_bicubic(rb, sh_t[s, 0] + jy, sh_t[s, 1] + jx))

                r1 = torch.randint(0, R, (bs,), device=device)
                r2 = (r1 + torch.randint(1, R, (bs,), device=device)) % R
                xn1 = X_t[s, idx, r1]
                an1 = A_t[s, idx, r1]
                if rng.random() < 0.25:
                    xn1 = 0.5 * (xn1 + X_t[s, idx, r2])
                    an1 = 0.5 * (an1 + A_t[s, idx, r2])
                s_use = None if (rng.random() < sess_drop_prob) else s

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zv = model.encode_visual(xb_v)
                    zn1 = model.encode_neural(xn1, an1, sess_idx=s_use, apply_aug=True)
                logits = scale * (zn1.float() @ zv.float().T)
                l_n2v = -(tgt_n2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                l_v2n = -(tgt_v2n * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
                l_s = 0.5 * (l_n2v + l_v2n)

                if n2n_weight > 0.0 and R >= 2:
                    xn2 = X_t[s, idx, r2]
                    an2 = A_t[s, idx, r2]
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        zn2 = model.encode_neural(xn2, an2, sess_idx=s_use, apply_aug=True)
                    l_nn = scale * (zn1.float() @ zn2.float().T)
                    l_cons = 0.5 * (
                        -(tgt_n2v * F.log_softmax(l_nn, dim=1)).sum(dim=1).mean()
                        - (tgt_v2n * F.log_softmax(l_nn.T, dim=1)).sum(dim=1).mean()
                    )
                    l_s = l_s + n2n_weight * l_cons
                loss_tot = loss_tot + l_s / float(S)

            loss = loss_tot + model.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_p is None:
                        ema_p = [p.detach().clone() for p in model.parameters()]
                    else:
                        for e_p, p in zip(ema_p, model.parameters()):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)

    if ema_p is not None:
        with torch.no_grad():
            for p, e_p in zip(model.parameters(), ema_p):
                p.copy_(e_p)
            model.train()
            for mod in model.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    mod.reset_running_stats()
                    mod.momentum = None
            for s in range(S):
                for st in range(0, N, 256):
                    rb = raw_t[st : st + 256]
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _ = model.encode_visual(fe_dog(warp_raw_bicubic(rb, sh_t[s, 0], sh_t[s, 1])))
                        for r_i in range(R):
                            _ = model.encode_neural(X_t[s, st : st + 256, r_i], A_t[s, st : st + 256, r_i], sess_idx=s, apply_aug=False)
                        _ = model.encode_neural(X_t[s, st : st + 256, 0], A_t[s, st : st + 256, 0], sess_idx=None, apply_aug=False)
    model.eval()
    del raw_t, X_t, A_t, O_t
    return model


def train_neuroclip_crossmouse(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    packs_by_mouse: Dict[str, dict],  # {m: {"X_tr": list, "Aux_tr": list, "shifts": (S,2)}}
    O_dir: np.ndarray,
    ocf_beta: float = 0.30,
    tau_ocf: float = 7.5,
    n2n_weight: float = 0.15,
    sess_drop_prob: float = 0.35,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> NeuroCLIPCrossMouseNet:
    """Jointly trains `NeuroCLIPCrossMouseNet` across BOTH mice (`212` units!) with clean `apply_aug=False` BN refresh."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    mice = list(packs_by_mouse.keys())
    mouse_specs = {
        m: (int(packs_by_mouse[m]["X_tr"][0].shape[3]), int(packs_by_mouse[m]["X_tr"][0].shape[4]), len(packs_by_mouse[m]["X_tr"]))
        for m in mice
    }
    N = packs_by_mouse[mice[0]]["X_tr"][0].shape[0]
    model = NeuroCLIPCrossMouseNet(mouse_specs=mouse_specs, in_ch_vis=fe_dog.out_ch, emb_dim=256, d_model=256).to(device)
    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    O_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
    gpu_m = {}
    for m in mice:
        pk = packs_by_mouse[m]
        gpu_m[m] = {
            "S": len(pk["X_tr"]),
            "R": pk["X_tr"][0].shape[1],
            "X_t": torch.stack([torch.as_tensor(x, dtype=torch.float32, device=device) for x in pk["X_tr"]], dim=0),
            "A_t": torch.stack([torch.as_tensor(a, dtype=torch.float32, device=device) for a in pk["Aux_tr"]], dim=0),
            "sh_t": torch.as_tensor(pk["shifts"][:, :2], dtype=torch.float32, device=device),
        }

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    ema_p = None
    ema_start = int(epochs * 0.55)
    rng = np.random.default_rng(seed + 1777)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            bs = len(idx)
            if bs < 16:
                continue
            rb = raw_t[idx]
            O_b = O_t[idx][:, idx]
            eye_b = torch.eye(bs, dtype=torch.float32, device=device)
            tgt_n2v = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b / float(tau_ocf), dim=1)
            tgt_v2n = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b.T / float(tau_ocf), dim=1)

            opt.zero_grad(set_to_none=True)
            w_m = 1.0 / float(len(mice))
            for m in mice:
                gm = gpu_m[m]
                S, R = gm["S"], gm["R"]
                scale = model.logit_scales[m].exp().clamp(max=50.0)
                loss_m = 0.0
                for s in range(S):
                    jy = torch.randint(-1, 2, (bs,), device=device).float()
                    jx = torch.randint(-1, 2, (bs,), device=device).float()
                    xb_v = fe_dog(warp_raw_bicubic(rb, gm["sh_t"][s, 0] + jy, gm["sh_t"][s, 1] + jx))

                    r1 = torch.randint(0, R, (bs,), device=device)
                    r2 = (r1 + torch.randint(1, R, (bs,), device=device)) % R
                    xn1 = gm["X_t"][s, idx, r1]
                    an1 = gm["A_t"][s, idx, r1]
                    if rng.random() < 0.25:
                        xn1 = 0.5 * (xn1 + gm["X_t"][s, idx, r2])
                        an1 = 0.5 * (an1 + gm["A_t"][s, idx, r2])
                    s_use = None if (rng.random() < sess_drop_prob) else s

                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        zv = model.encode_visual(xb_v, mouse=m)
                        zn1 = model.encode_neural(xn1, an1, mouse=m, sess_idx=s_use, apply_aug=True)
                    logits = scale * (zn1.float() @ zv.float().T)
                    l_s = 0.5 * (
                        -(tgt_n2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                        - (tgt_v2n * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
                    )
                    if n2n_weight > 0.0 and R >= 2:
                        xn2 = gm["X_t"][s, idx, r2]
                        an2 = gm["A_t"][s, idx, r2]
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            zn2 = model.encode_neural(xn2, an2, mouse=m, sess_idx=s_use, apply_aug=True)
                        l_nn = scale * (zn1.float() @ zn2.float().T)
                        l_cons = 0.5 * (
                            -(tgt_n2v * F.log_softmax(l_nn, dim=1)).sum(dim=1).mean()
                            - (tgt_v2n * F.log_softmax(l_nn.T, dim=1)).sum(dim=1).mean()
                        )
                        l_s = l_s + n2n_weight * l_cons
                    loss_m = loss_m + l_s / float(S)
                # Backprop per mouse to keep peak VRAM <= 2.4 GB!
                (w_m * loss_m).backward()
            model.reg_loss().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_p is None:
                        ema_p = [p.detach().clone() for p in model.parameters()]
                    else:
                        for e_p, p in zip(ema_p, model.parameters()):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)

    if ema_p is not None:
        with torch.no_grad():
            for p, e_p in zip(model.parameters(), ema_p):
                p.copy_(e_p)
            model.train()
            for mod in model.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    mod.reset_running_stats()
                    mod.momentum = None
            for m in mice:
                gm = gpu_m[m]
                for s in range(gm["S"]):
                    for st in range(0, N, 256):
                        rb = raw_t[st : st + 256]
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            _ = model.encode_visual(fe_dog(warp_raw_bicubic(rb, gm["sh_t"][s, 0], gm["sh_t"][s, 1])), mouse=m)
                            for r_i in range(gm["R"]):
                                _ = model.encode_neural(gm["X_t"][s, st : st + 256, r_i], gm["A_t"][s, st : st + 256, r_i], mouse=m, sess_idx=s, apply_aug=False)
                            _ = model.encode_neural(gm["X_t"][s, st : st + 256, 0], gm["A_t"][s, st : st + 256, 0], mouse=m, sess_idx=None, apply_aug=False)
    model.eval()
    del raw_t, O_t, gpu_m
    return model


@torch.inference_mode()
def extract_neuroclip_embs_generic_tta(
    models: list,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_eval: np.ndarray,
    Aux_eval: np.ndarray,
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    mouse: Optional[str] = None,
    tta: bool = True,
    device: str = "cuda:0",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], np.ndarray]:
    """Unified 9-shift TTA extractor for `NeuroCLIPNet`, `NeuroCLIPPow75Net`, and `NeuroCLIPCrossMouseNet`."""
    N, R = X_eval.shape[:2]
    shifts = GRID_9_1PX if tta else [(0.0, 0.0)]
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_g = torch.as_tensor(X_eval, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_eval, dtype=torch.float32, device=device)

    zv_list, zn_list, sc_list = [], [], []
    ll_acc = np.zeros((N, len(raw_1ch)), dtype=np.float32)

    for m in models:
        m.eval()
        zv_sum = torch.zeros((len(raw_1ch), m.emb_dim), dtype=torch.float32, device=device)
        for oy, ox in shifts:
            dy_t = torch.tensor(float(dy + oy), dtype=torch.float32, device=device)
            dx_t = torch.tensor(float(dx + ox), dtype=torch.float32, device=device)
            for st in range(0, len(raw_1ch), 256):
                rb = raw_gpu[st : st + 256]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    xb = fe_dog(warp_raw_bicubic(rb, dy_t, dx_t))
                    zv_b = m.encode_visual(xb, mouse=mouse) if mouse is not None else m.encode_visual(xb)
                zv_sum[st : st + 256] += zv_b.float()
        zv = F.normalize(zv_sum, dim=-1)

        zn_sum = torch.zeros((N, m.emb_dim), dtype=torch.float32, device=device)
        if mouse is not None and hasattr(m, "logit_scales"):
            sc = float(m.logit_scales[mouse].exp().clamp(max=50.0).item())
        else:
            sc = float(m.logit_scale.exp().clamp(max=50.0).item())
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if mouse is not None:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], mouse=mouse, sess_idx=sess_idx)
                    else:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], sess_idx=sess_idx)
                zn_sum[st : st + 256] += zn_b.float() / float(R)
        zn = F.normalize(zn_sum, dim=-1)
        ll_m = (sc * (zn @ zv.T)).cpu().numpy().astype(np.float32)
        ll_acc += ll_m / float(len(models))
        zv_list.append(zv.cpu().numpy().astype(np.float32))
        zn_list.append(zn.cpu().numpy().astype(np.float32))
        sc_list.append(sc)

    del raw_gpu, X_g, A_g
    return zv_list, zn_list, sc_list, ll_acc


# =============================================================================
# 3. STRICT ZERO-LEAKAGE EVALUATORS (T3 & T2)
# =============================================================================
def eval_t3_standalone_and_fusion(
    label: str,
    nc_lls: Dict[str, List[np.ndarray]],
    nc_lls_up: Optional[Dict[str, List[np.ndarray]]],
    base_10v: dict,
    O_dir: np.ndarray,
    O_exp: np.ndarray,
    all_chars: np.ndarray,
    w_grid: Tuple[float, ...] = (0.0, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40),
    device: str = "cuda:0",
) -> dict:
    """Strict zero-leakage ALL-8 T3 standalone + v7.1 fusion + 100% strict Nested-LOFO + TRUE Unit-Perm SG."""
    st_o, st_d, st_mi, st_up = [], [], [], []
    nc_ts = {}
    for mouse in ("mice1", "mice2"):
        lls_m = nc_lls[mouse]
        nc_ts[mouse] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_m]
        ts_sk = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_m]
        for vs in range(4):
            cs = [s for s in range(4) if s != vs]
            tc = float(np.mean([ts_sk[j] for j in cs]))
            r = eval_ll_exact_analytical(lls_m[vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
            st_o.append(r["OCF"]); st_d.append(r["ex_dSG"]); st_mi.append(r["MI"])
            if nc_lls_up is not None:
                ru = eval_ll_exact_analytical(nc_lls_up[mouse][vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
                st_up.append(ru["OCF"])

    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]
    fold_o = {w: [] for w in w_grid}
    fold_d = {w: [] for w in w_grid}
    fold_mi = {w: [] for w in w_grid}
    for w_nc in w_grid:
        for mouse in ("mice1", "mice2"):
            mult = 0.85 if mouse == "mice1" else 0.95
            oof_lls, oof_ts = base_10v[mouse]
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                if w_nc == 0.0:
                    ws = ws_10v
                    lls_s = [oof_lls[k][s] for k in keys_10v]
                    t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v]
                else:
                    ws = [w * (1.0 - w_nc) for w in ws_10v] + [w_nc]
                    lls_s = [oof_lls[k][s] for k in keys_10v] + [nc_lls[mouse][s]]
                    t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v] + [float(np.mean([nc_ts[mouse][cs] for cs in cal_ss]))]
                ll_f = fuse_calibrated_lls(lls_s, ws, t_cal)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            for vs in range(4):
                cal_ss = [cs for cs in range(4) if cs != vs]
                tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
                P = sinkhorn_log(fused_s[vs], temp=tc * mult, n_iters=50, device=device)
                act = mbr_select(P, O_exp, device=device)
                ocf = float(O_exp[act, all_chars].mean())
                ex_n = float(O_exp[act].mean())
                r_mi = eval_ll_exact_analytical(fused_s[vs], all_chars, O_dir, sink_temp=tc * mult, device=device)
                fold_o[w_nc].append(ocf); fold_d[w_nc].append(ocf - ex_n); fold_mi[w_nc].append(r_mi["MI"])

    # 100% strict Nested-LOFO
    no, nd, nmi, ch = [], [], [], []
    for mi, mouse in enumerate(("mice1", "mice2")):
        mult = 0.85 if mouse == "mice1" else 0.95
        oof_lls, oof_ts = base_10v[mouse]
        for vs in range(4):
            fi = mi * 4 + vs
            cal_ss = [s for s in range(4) if s != vs]
            bw, bsc = 0.0, -1e9
            for w_nc in w_grid:
                in_f, in_t = {}, {}
                for cs in cal_ss:
                    in_cal = [k for k in cal_ss if k != cs]
                    if w_nc == 0.0:
                        ws = ws_10v
                        lls_c = [oof_lls[k][cs] for k in keys_10v]
                        tc_in = [float(np.mean([oof_ts[k][kk] for kk in in_cal])) for k in keys_10v]
                    else:
                        ws = [w * (1.0 - w_nc) for w in ws_10v] + [w_nc]
                        lls_c = [oof_lls[k][cs] for k in keys_10v] + [nc_lls[mouse][cs]]
                        tc_in = [float(np.mean([oof_ts[k][kk] for kk in in_cal])) for k in keys_10v] + [float(np.mean([nc_ts[mouse][kk] for kk in in_cal]))]
                    lf_c = fuse_calibrated_lls(lls_c, ws, tc_in)
                    in_f[cs] = lf_c
                    in_t[cs] = fit_sinkhorn_temp_nll(lf_c, all_chars, n_iters=40, device=device)
                sc_w = [
                    float(O_exp[mbr_select(sinkhorn_log(in_f[cs], temp=float(np.mean([in_t[kk] for kk in cal_ss if kk != cs])) * mult, n_iters=50, device=device), O_exp, device=device), all_chars].mean())
                    for cs in cal_ss
                ]
                if float(np.mean(sc_w)) > bsc:
                    bsc, bw = float(np.mean(sc_w)), w_nc
            ch.append(bw)
            no.append(fold_o[bw][fi]); nd.append(fold_d[bw][fi]); nmi.append(fold_mi[bw][fi])

    best_w = max(w_grid[1:], key=lambda w: float(np.mean(fold_o[w])))
    res = {
        "standalone": {
            "ALL8": round(float(np.mean(st_o)), 4),
            "ex_dSG": round(float(np.mean(st_d)), 4),
            "MI": round(float(np.mean(st_mi)), 4),
            "m1": round(float(np.mean(st_o[:4])), 3),
            "m2": round(float(np.mean(st_o[4:])), 3),
            "TrueUnitSG": round(float(np.mean(st_up)), 3) if st_up else None,
        },
        "best_fixed": {
            "w": best_w,
            "ALL8": round(float(np.mean(fold_o[best_w])), 4),
            "d_vs_v71": round(float(np.mean(fold_o[best_w])) - 25.434, 4),
            "ex_dSG": round(float(np.mean(fold_d[best_w])), 4),
            "MI": round(float(np.mean(fold_mi[best_w])), 4),
            "m1": round(float(np.mean(fold_o[best_w][:4])), 3),
            "m2": round(float(np.mean(fold_o[best_w][4:])), 3),
        },
        "nested_lofo": {
            "ALL8": round(float(np.mean(no)), 4),
            "d_vs_v71": round(float(np.mean(no)) - 25.434, 4),
            "ex_dSG": round(float(np.mean(nd)), 4),
            "MI": round(float(np.mean(nmi)), 4),
            "m1": round(float(np.mean(no[:4])), 3),
            "m2": round(float(np.mean(no[4:])), 3),
            "chosen_w": ch,
        },
    }
    up_s = f" TrueUnitSG={res['standalone']['TrueUnitSG']:.2f}" if st_up else ""
    print(
        f"  [T3 {label:28s}] Std={res['standalone']['ALL8']:6.3f} (MI={res['standalone']['MI']:.3f}b, m1={res['standalone']['m1']:5.2f}, m2={res['standalone']['m2']:5.2f}{up_s}) "
        f"| +v7.1 Best(w={best_w:.2f})={res['best_fixed']['ALL8']:6.3f} ({res['best_fixed']['d_vs_v71']:+5.3f}, dSG={res['best_fixed']['ex_dSG']:+6.3f}, MI={res['best_fixed']['MI']:.3f}b) "
        f"| Nested={res['nested_lofo']['ALL8']:6.3f} (dSG={res['nested_lofo']['ex_dSG']:+6.3f}, MI={res['nested_lofo']['MI']:.3f}b)",
        flush=True,
    )
    return res


def eval_t2_standalone_and_v81_fusion(
    label: str,
    t2_recs: List[dict],
    ll_nc_list: List[np.ndarray],
    ll_nc_up_list: Optional[List[np.ndarray]],
    ts_v81: List[float],
    ts_v8_raw: List[float],
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    w_grid: Tuple[float, ...] = (0.0, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40),
    run_pregw: bool = True,
    device: str = "cuda:0",
) -> dict:
    """Strict zero-leakage ALL-8 T2 standalone + post_zs + preGW_zs_LOFO + Strict Nested-LOFO + 8/8 3-Way TRUE Unit-Perm SG."""
    ts_nc = [fit_global_temp_nll(ll, all_chars, device=device) for ll in ll_nc_list]
    st_o, st_d, st_mi, st_t1, st_up = [], [], [], [], []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        tc = float(np.mean([ts_nc[j] for j in cjs]))
        ev = eval_ll_exact_analytical(ll_nc_list[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
        st_o.append(ev["OCF"]); st_d.append(ev["ex_dSG"]); st_mi.append(ev["MI"]); st_t1.append(ev["Top1"])
        if ll_nc_up_list is not None:
            ru = eval_ll_exact_analytical(ll_nc_up_list[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            st_up.append(ru["OCF"])

    # Attach temporary key to recs for strict_nested_two_view_fuse_t2
    for fi, rec in enumerate(t2_recs):
        rec["_nc_cur"] = ll_nc_list[fi]
    fixed_post, nested_post, ch_post = strict_nested_two_view_fuse_t2(
        t2_recs, "ll_v81", "_nc_cur", ts_v81, ts_nc, w_grid, O_dir, all_chars, device=device
    )
    best_wp = max(w_grid[1:], key=lambda w: fixed_post[w]["ALL8"])

    # 8/8 3-Way Strict TRUE Unit-Perm SG on post_zs Nested
    e2e_o, e2e_t1, uc_o, uc_t1 = [], [], [], []
    if ll_nc_up_list is not None:
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            bw = ch_post[fi]
            tc = nested_post["chosen_tcs"][fi]
            tb = float(np.mean([ts_v81[j] for j in cjs]))
            tn = float(np.mean([ts_nc[j] for j in cjs]))
            ll_sg = ll_nc_list[fi][rec["perm_sg"]]
            ll_uc = ll_nc_up_list[fi][:, rec["perm_c"]]
            re = eval_ll_exact_analytical(fuse_calibrated_lls([rec["ll_v81_sg"], ll_sg], [1.0 - bw, bw], [tb, tn]), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ru = eval_ll_exact_analytical(fuse_calibrated_lls([rec["ll_v81_sg"], ll_uc], [1.0 - bw, bw], [tb, tn]), all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            e2e_o.append(re["OCF"]); e2e_t1.append(re["Top1"]); uc_o.append(ru["OCF"]); uc_t1.append(ru["Top1"])

    out = {
        "standalone": {
            "ALL8": round(float(np.mean(st_o)), 4),
            "ex_dSG": round(float(np.mean(st_d)), 4),
            "MI": round(float(np.mean(st_mi)), 4),
            "Top1": round(float(np.mean(st_t1)), 2),
            "m1": round(float(np.mean(st_o[:4])), 3),
            "m2": round(float(np.mean(st_o[4:])), 3),
            "TrueUnitSG": round(float(np.mean(st_up)), 3) if st_up else None,
        },
        "post_zs_best": {k: v for k, v in fixed_post[best_wp].items() if k not in ("ll_f_all", "t_f_all")},
        "post_zs_best_w": best_wp,
        "post_zs_nested": {k: v for k, v in nested_post.items() if k != "chosen_tcs"},
    }
    if e2e_o:
        out["post_zs_nested"].update({
            "E2E_SG": round(float(np.mean(e2e_o)), 2), "E2E_SG_maxT1": round(float(np.max(e2e_t1)), 2),
            "TrueUC_SG": round(float(np.mean(uc_o)), 2), "TrueUC_SG_maxT1": round(float(np.max(uc_t1)), 2),
        })

    pregw_str = ""
    if run_pregw:
        w_pre_grid = (0.0, 0.24, 0.28, 0.32, 0.36, 0.40)
        pre_cache = {}
        best_pre_w, best_pre_sc = 0.0, -1e9
        best_pre_rec = None
        for wp in w_pre_grid:
            ll_u_all, ts_u_all = [], []
            for fi, rec in enumerate(t2_recs):
                bm = 0 if fi < 4 else 4
                cjs = [j for j in range(bm, bm + 4) if j != fi]
                tr8 = float(np.mean([ts_v8_raw[j] for j in cjs]))
                tnc = float(np.mean([ts_nc[j] for j in cjs]))
                lu = rec["ll_v8_raw"] if wp == 0.0 else fuse_calibrated_lls([rec["ll_v8_raw"], ll_nc_list[fi]], [1.0 - wp, wp], [tr8, tnc])
                ll_u_all.append(lu)
                ts_u_all.append(fit_global_temp_nll(lu, all_chars, device=device))
            ll_pg_all, t_pg_all = [], []
            for fi, rec in enumerate(t2_recs):
                bm = 0 if fi < 4 else 4
                cjs = [j for j in range(bm, bm + 4) if j != fi]
                tc_u_lofo = float(np.mean([ts_u_all[j] for j in cjs]))
                Zp = [(rec["Z4_a"].to(device), rec["Zm_a"].to(device), rec["ww_a"].to(device)), (rec["Z4_p"].to(device), rec["Zm_p"].to(device), rec["ww_p"].to(device))]
                lp = run_post_em_dual_gw(ll_u_all[fi], tc_u_lofo, Zp, torch.as_tensor(rec["B_em"], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
                ll_pg_all.append(lp)
                t_pg_all.append(fit_global_temp_nll(lp, all_chars, device=device))
                del Zp
            pre_cache[wp] = (ll_pg_all, t_pg_all, ts_u_all)
            ocfs, dsgs, mis = [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                cjs = [j for j in range(bm, bm + 4) if j != fi]
                tc = float(np.mean([t_pg_all[j] for j in cjs]))
                ev = eval_ll_exact_analytical(ll_pg_all[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"])
            if wp > 0.0 and float(np.mean(ocfs)) > best_pre_sc:
                best_pre_sc = float(np.mean(ocfs))
                best_pre_w = wp
                best_pre_rec = {
                    "w": wp, "ALL8": round(float(np.mean(ocfs)), 4), "d_vs_v81": round(float(np.mean(ocfs)) - 50.755, 4),
                    "ex_dSG": round(float(np.mean(dsgs)), 4), "MI": round(float(np.mean(mis)), 4),
                    "m1": round(float(np.mean(ocfs[:4])), 3), "m2": round(float(np.mean(ocfs[4:])), 3),
                }
        # Strict Nested-LOFO for preGW_zs_LOFO (inner folds NEVER touch fi!)
        no_p, nd_p, nmi_p, ch_p = [], [], [], []
        uc_p, uc_t1_p = [], []
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            bw, bsc = 0.0, -1e9
            for wp in w_pre_grid:
                in_u, in_tu = {}, {}
                for cj in cjs:
                    in_cal = [k for k in cjs if k != cj]
                    tr8_i = float(np.mean([ts_v8_raw[k] for k in in_cal]))
                    tnc_i = float(np.mean([ts_nc[k] for k in in_cal]))
                    lu = t2_recs[cj]["ll_v8_raw"] if wp == 0.0 else fuse_calibrated_lls([t2_recs[cj]["ll_v8_raw"], ll_nc_list[cj]], [1.0 - wp, wp], [tr8_i, tnc_i])
                    in_u[cj] = lu; in_tu[cj] = fit_global_temp_nll(lu, all_chars, device=device)
                in_pg, in_tpg = {}, {}
                for cj in cjs:
                    in_cal = [k for k in cjs if k != cj]
                    tc_u_i = float(np.mean([in_tu[k] for k in in_cal]))
                    rc = t2_recs[cj]
                    Zp_i = [(rc["Z4_a"].to(device), rc["Zm_a"].to(device), rc["ww_a"].to(device)), (rc["Z4_p"].to(device), rc["Zm_p"].to(device), rc["ww_p"].to(device))]
                    lp = run_post_em_dual_gw(in_u[cj], tc_u_i, Zp_i, torch.as_tensor(rc["B_em"], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
                    in_pg[cj] = lp; in_tpg[cj] = fit_global_temp_nll(lp, all_chars, device=device)
                    del Zp_i
                sc_w = [
                    eval_ll_exact_analytical(in_pg[cj], all_chars, O_dir, sink_temp=float(np.mean([in_tpg[k] for k in cjs if k != cj])) * 0.65, device=device)["OCF"]
                    for cj in cjs
                ]
                if float(np.mean(sc_w)) > bsc:
                    bsc, bw = float(np.mean(sc_w)), wp
            ch_p.append(bw)
            ll_pg_all, t_pg_all, ts_u_all = pre_cache[bw]
            tc_out = float(np.mean([t_pg_all[j] for j in cjs]))
            ev = eval_ll_exact_analytical(ll_pg_all[fi], all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
            no_p.append(ev["OCF"]); nd_p.append(ev["ex_dSG"]); nmi_p.append(ev["MI"])
            if ll_nc_up_list is not None:
                tc_u_lofo = float(np.mean([ts_u_all[j] for j in cjs]))
                tr8 = float(np.mean([ts_v8_raw[j] for j in cjs]))
                tnc = float(np.mean([ts_nc[j] for j in cjs]))
                pc_t = torch.as_tensor(rec["perm_c"], dtype=torch.long, device=device)
                ll_u_uc = fuse_calibrated_lls([rec["ll_v8_raw_sg"], ll_nc_up_list[fi][:, rec["perm_c"]]], [1.0 - bw, bw], [tr8, tnc]) if bw > 0 else rec["ll_v8_raw_sg"]
                Z_uc = [(rec["Z4_a_up"].to(device), rec["Zm_a_up"].to(device), rec["ww_a_up"].to(device)), (rec["Z4_p_up"].to(device), rec["Zm_p_up"].to(device), rec["ww_p_up"].to(device))]
                B_uc = torch.as_tensor(rec["B_em_sg"], dtype=torch.float32, device=device)[pc_t]
                ll_pg_uc = run_post_em_dual_gw(ll_u_uc, tc_u_lofo, Z_uc, B_uc, lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
                ru = eval_ll_exact_analytical(ll_pg_uc, all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
                uc_p.append(ru["OCF"]); uc_t1_p.append(ru["Top1"])
                del Z_uc, B_uc

        out["preGW_zs_best"] = best_pre_rec
        out["preGW_zs_nested"] = {
            "ALL8": round(float(np.mean(no_p)), 4),
            "d_vs_v81_nested": round(float(np.mean(no_p)) - 50.697, 4),
            "ex_dSG": round(float(np.mean(nd_p)), 4),
            "MI": round(float(np.mean(nmi_p)), 4),
            "m1": round(float(np.mean(no_p[:4])), 3),
            "m2": round(float(np.mean(no_p[4:])), 3),
            "chosen_w": ch_p,
        }
        if uc_p:
            out["preGW_zs_nested"]["TrueUC_SG"] = round(float(np.mean(uc_p)), 2)
            out["preGW_zs_nested"]["TrueUC_SG_maxT1"] = round(float(np.max(uc_t1_p)), 2)
        uc_s = f" TrueUC={out['preGW_zs_nested']['TrueUC_SG']:.2f}({out['preGW_zs_nested']['TrueUC_SG_maxT1']:.2f}%)" if uc_p else ""
        pregw_str = (
            f" | preGW Best(w={best_pre_w:.2f})={best_pre_rec['ALL8']:6.3f} (MI={best_pre_rec['MI']:.3f}b)"
            f" Nested={out['preGW_zs_nested']['ALL8']:6.3f} (m1={out['preGW_zs_nested']['m1']:5.2f}, m2={out['preGW_zs_nested']['m2']:5.2f}, MI={out['preGW_zs_nested']['MI']:.3f}b{uc_s})"
        )

    up_s = f" TrueUnitSG={out['standalone']['TrueUnitSG']:.2f}" if st_up else ""
    print(
        f"  [T2 {label:28s}] Std={out['standalone']['ALL8']:6.3f} (MI={out['standalone']['MI']:.3f}b, m1={out['standalone']['m1']:5.2f}, m2={out['standalone']['m2']:5.2f}{up_s}) "
        f"| postZS Nested={out['post_zs_nested']['ALL8']:6.3f} (MI={out['post_zs_nested']['MI']:.3f}b){pregw_str}",
        flush=True,
    )
    return out


# =============================================================================
# 4. SHARED DATA LOADERS FOR T3 & T2 CACHED BASELINES
# =============================================================================
def load_t3_base_10v(raw_1ch: np.ndarray, ref_stats: dict, all_chars: np.ndarray, device: str = "cuda:0") -> dict:
    base_10v = {}
    for mouse in ("mice1", "mice2"):
        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / mouse
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        oof_lls["C_v5"] = [np.load(PROD_V5_DIR / mouse / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        oof_lls["D_white_gated_v6"] = [np.load(PROD_V6_DIR / mouse / "D_white_gated_v6" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]
        base_10v[mouse] = (oof_lls, oof_ts)
    return base_10v


def load_t2_v81_base_records(all_chars: np.ndarray, device: str = "cuda:0") -> Tuple[List[dict], List[float], List[float]]:
    v8_cdir = PROD_V8_DIR / "t2_v8_cv"
    t2_recs = []
    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B_bins = ev_a.shape[-1]
        D = U * B_bins
        v8_lls, v8_sg_lls, v8_B_em, v8_B_em_sg = [], [], [], []
        for s in range(4):
            with np.load(v8_cdir / f"{mouse}_s{s+1}.npz", allow_pickle=False) as zc:
                v8_lls.append(zc["ll_in_gw"].astype(np.float32))
                v8_sg_lls.append(zc["ll_in_gw_sg"].astype(np.float32))
                v8_B_em.append(zc["B_all_em_gw"].astype(np.float32))
                v8_B_em_sg.append(zc["B_all_em_gw_sg"].astype(np.float32))
        ts_v8_raw_m = [fit_global_temp_nll(ll, all_chars, device=device) for ll in v8_lls]

        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            _, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            _, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            Z_pairs = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]
            tc_u = float(np.mean([ts_v8_raw_m[j] for j in tr_ss]))
            B_em_t = torch.as_tensor(v8_B_em[val_s], dtype=torch.float32, device=device)
            ll_v81 = run_post_em_dual_gw(v8_lls[val_s], tc_u, Z_pairs, B_em_t, lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)

            perm_sg = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
            Z_pairs_sg = [(Z4_a[sp_t], Zm_a[sp_t], ww_a), (Z4_p[sp_t], Zm_p[sp_t], ww_p)]
            ll_v81_sg = run_post_em_dual_gw(v8_sg_lls[val_s], tc_u, Z_pairs_sg, torch.as_tensor(v8_B_em_sg[val_s], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)

            perm_c = np.random.default_rng(9910 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            pu = np.random.default_rng(9940 + val_s + (0 if mouse == "mice1" else 50)).permutation(U)
            Ya_up = Y_val_a[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, D)
            Yp_up = Y_val_p[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, D)
            Z4_a_up, Zm_a_up, ww_a_up = build_unsupervised_signal_subspace_4rep(Ya_up, alpha=0.45, max_rank=160, device=device)
            Z4_p_up, Zm_p_up, ww_p_up = build_unsupervised_signal_subspace_4rep(Yp_up, alpha=0.45, max_rank=160, device=device)

            t2_recs.append({
                "mouse": mouse, "val_s": val_s, "U": U, "B_bins": B_bins, "tc_u": tc_u,
                "perm_sg": perm_sg, "perm_c": perm_c, "pu": pu,
                "ll_v8_raw": v8_lls[val_s], "ll_v8_raw_sg": v8_sg_lls[val_s],
                "B_em": v8_B_em[val_s], "B_em_sg": v8_B_em_sg[val_s],
                "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                "Z4_a_up": Z4_a_up.cpu(), "Zm_a_up": Zm_a_up.cpu(), "ww_a_up": ww_a_up.cpu(),
                "Z4_p_up": Z4_p_up.cpu(), "Zm_p_up": Zm_p_up.cpu(), "ww_p_up": ww_p_up.cpu(),
                "ll_v81": ll_v81, "ll_v81_sg": ll_v81_sg,
            })
            del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, Z4_a_up, Zm_a_up, ww_a_up, Z4_p_up, Zm_p_up, ww_p_up, Z_pairs, Z_pairs_sg, B_em_t
            torch.cuda.empty_cache()

    ts_v81 = [fit_global_temp_nll(r["ll_v81"], all_chars, device=device) for r in t2_recs]
    ts_v8_raw = [fit_global_temp_nll(r["ll_v8_raw"], all_chars, device=device) for r in t2_recs]
    return t2_recs, ts_v81, ts_v8_raw


def fuse_nc_views_lofo_t3(
    nc_dict_list: List[Dict[str, List[np.ndarray]]],
    weights: List[float],
    all_chars: np.ndarray,
    device: str = "cuda:0",
    nc_up_list: Optional[List[Dict[str, List[np.ndarray]]]] = None,
) -> Tuple[Dict[str, List[np.ndarray]], Optional[Dict[str, List[np.ndarray]]]]:
    out = {"mice1": [], "mice2": []}
    out_up = {"mice1": [], "mice2": []} if nc_up_list is not None else None
    for mouse in ("mice1", "mice2"):
        ts_views = [[fit_global_temp_nll(ll, all_chars, device=device) for ll in d[mouse]] for d in nc_dict_list]
        for s in range(4):
            cal_ss = [cs for cs in range(4) if cs != s]
            t_cal = [float(np.mean([ts_v[cs] for cs in cal_ss])) for ts_v in ts_views]
            out[mouse].append(fuse_calibrated_lls([d[mouse][s] for d in nc_dict_list], weights, t_cal))
            if out_up is not None:
                out_up[mouse].append(fuse_calibrated_lls([d[mouse][s] for d in nc_up_list], weights, t_cal))
    return out, out_up


def fuse_nc_views_lofo_t2(
    nc_list_views: List[List[np.ndarray]],
    weights: List[float],
    all_chars: np.ndarray,
    device: str = "cuda:0",
    nc_up_views: Optional[List[List[np.ndarray]]] = None,
) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    ts_views = [[fit_global_temp_nll(ll, all_chars, device=device) for ll in v] for v in nc_list_views]
    out, out_up = [], ([] if nc_up_views is not None else None)
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        t_cal = [float(np.mean([ts_v[j] for j in cjs])) for ts_v in ts_views]
        out.append(fuse_calibrated_lls([v[fi] for v in nc_list_views], weights, t_cal))
        if out_up is not None:
            out_up.append(fuse_calibrated_lls([v[fi] for v in nc_up_views], weights, t_cal))
    return out, out_up


# =============================================================================
# 5. MAIN DRIVER: PART A (`mg`) + PART B (`v2`)
# =============================================================================
def run_part_mg(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    O_dir: np.ndarray,
    O_exp: np.ndarray,
    base_10v: dict,
    t2_recs: List[dict],
    ts_v81: List[float],
    ts_v8_raw: List[float],
    all_chars: np.ndarray,
    device: str = "cuda:0",
) -> dict:
    print("\n" + "=" * 124)
    print("TRACK 10.1A: NEUROCLIP VISUAL-TOWER PER-TRIAL MICROGAZE (`MG25 +-2px` / `MG49 +-3px`) vs `9-shift TTA` (T3 & T2)")
    print("=" * 124, flush=True)
    res = {"t3": {}, "t2": {}}

    # --- 1) ALL-8 Task 3 (strict `rep 0..2`-only saved checkpoints!) ---
    mg_cfgs_t3 = [
        ("mg25_t0.5_p0.15", "mg25", 0.5, 0.15, "per_rep"),
        ("mg25_t1.0_p0.15", "mg25", 1.0, 0.15, "per_rep"),
        ("mg25_t1.5_p0.15", "mg25", 1.5, 0.15, "per_rep"),
        ("mg25_t2.5_p0.15", "mg25", 2.5, 0.15, "per_rep"),
        ("mg25_t1.0_p0.08", "mg25", 1.0, 0.08, "per_rep"),
        ("mg25_t1.0_p0.30", "mg25", 1.0, 0.30, "per_rep"),
        ("mg49_t0.5_p0.15", "mg49", 0.5, 0.15, "per_rep"),
        ("mg49_t1.0_p0.15", "mg49", 1.0, 0.15, "per_rep"),
        ("mg49_t1.5_p0.15", "mg49", 1.5, 0.15, "per_rep"),
        ("mg49_t2.5_p0.15", "mg49", 2.5, 0.15, "per_rep"),
    ]
    all_keys_t3 = ["tta9"] + [c[0] for c in mg_cfgs_t3]
    t3_lls = {k: {"mice1": [], "mice2": []} for k in all_keys_t3}
    t3_lls_up = {k: {"mice1": [], "mice2": []} for k in all_keys_t3}

    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        sh_t3 = np.mean([load_v5_v1_checkpoint(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)], axis=0).astype(np.float32)
        Y_tr_l, Y_val_l, Aux_val = [], [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_l.append(yt); Y_val_l.append(yv)
            av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
            Aux_val.append(av)
        W_u = fit_unit_spatial_whitener(Y_tr_l, alpha=0.45)
        X_val = [make_dual_channel_neural(y, W_u) for y in Y_val_l]

        ms = []
        for sd in range(3):
            ck = torch.load(NC_AUD_DIR / f"nc_t3_strict_{mouse}_sd{sd}.pt", map_location="cpu", weights_only=False)
            mc = NeuroCLIPNet(U, ev_r.shape[-1], 4, in_ch_vis=fe_dog.out_ch).to(device)
            mc.load_state_dict(ck["state_dict"]); mc.eval(); ms.append(mc)

        for s in range(4):
            d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_val[s], Aux_val[s], float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, mg_configs=mg_cfgs_t3, device=device)
            pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(U)
            X_up = make_dual_channel_neural(Y_val_l[s][:, :, pu, :], W_u)
            A_up = Aux_val[s][:, :, pu, :]
            d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_up, A_up, float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, mg_configs=mg_cfgs_t3, device=device)
            for k in all_keys_t3:
                t3_lls[k][mouse].append(d_r[k])
                t3_lls_up[k][mouse].append(d_u[k])
        for mc in ms:
            del mc
        torch.cuda.empty_cache()

    print("\n  --- PART 10.1A-1: ALL-8 TASK 3 MICROGAZE BENCHMARK (Strict `rep 0..2`-only) ---", flush=True)
    for k in all_keys_t3:
        res["t3"][k] = eval_t3_standalone_and_fusion(k, t3_lls[k], t3_lls_up[k], base_10v, O_dir, O_exp, all_chars, device=device)

    # --- 2) ALL-8 Task 2 LOSO (per-repeat AND emb-mean MG25/MG49!) ---
    mg_cfgs_t2 = [
        ("mg25_pr_t0.5_p0.15", "mg25", 0.5, 0.15, "per_rep"),
        ("mg25_pr_t1.0_p0.15", "mg25", 1.0, 0.15, "per_rep"),
        ("mg25_pr_t1.5_p0.15", "mg25", 1.5, 0.15, "per_rep"),
        ("mg25_pr_t2.5_p0.15", "mg25", 2.5, 0.15, "per_rep"),
        ("mg49_pr_t1.0_p0.15", "mg49", 1.0, 0.15, "per_rep"),
        ("mg49_pr_t1.5_p0.15", "mg49", 1.5, 0.15, "per_rep"),
        ("mg25_em_t1.0_p0.15", "mg25", 1.0, 0.15, "emb_mean"),
        ("mg49_em_t1.0_p0.15", "mg49", 1.0, 0.15, "emb_mean"),
    ]
    all_keys_t2 = ["tta9"] + [c[0] for c in mg_cfgs_t2]
    t2_lls = {k: [] for k in all_keys_t2}
    t2_lls_up = {k: [] for k in all_keys_t2}

    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B_bins = ev_a.shape[-1]
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        for val_s in range(4):
            fi = (0 if mouse == "mice1" else 4) + val_s
            tr_ss = [os for os in range(4) if os != val_s]
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            W_u = fit_unit_spatial_whitener(Y_tr_a, alpha=0.45)
            X_val = make_dual_channel_neural(Y_val_a, W_u)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
            ms = []
            for sd in range(3):
                ck = torch.load(NC_POC_DIR / f"neuroclip_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                mc = NeuroCLIPNet(U, B_bins, 3, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval(); ms.append(mc)
            d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_val, aux_z[val_s], val_sh[0], val_sh[1], sess_idx=None, mg_configs=mg_cfgs_t2, device=device)
            pu = t2_recs[fi]["pu"]
            X_up = make_dual_channel_neural(Y_val_a[:, :, pu, :], W_u)
            A_up = aux_z[val_s][:, :, pu, :]
            d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_up, A_up, val_sh[0], val_sh[1], sess_idx=None, mg_configs=mg_cfgs_t2, device=device)
            for k in all_keys_t2:
                t2_lls[k].append(d_r[k])
                t2_lls_up[k].append(d_u[k])
            for mc in ms:
                del mc
            torch.cuda.empty_cache()

    print("\n  --- PART 10.1A-2: ALL-8 TASK 2 LOSO MICROGAZE BENCHMARK (Per-Repeat & Emb-Mean vs 9-shift TTA) ---", flush=True)
    # First evaluate standalone + post_zs for all keys, then run full preGW_zs_LOFO + TrueUC_SG for tta9 + top MG configs!
    scored_t2 = {}
    for k in all_keys_t2:
        scored_t2[k] = eval_t2_standalone_and_v81_fusion(
            k, t2_recs, t2_lls[k], t2_lls_up[k], ts_v81, ts_v8_raw, O_dir, all_chars,
            run_pregw=(k in ("tta9", "mg25_pr_t1.0_p0.15", "mg49_pr_t1.0_p0.15", "mg25_em_t1.0_p0.15")),
            device=device,
        )
    # Also run preGW for the best post_zs MG config if not already run!
    best_mg_k = max([k for k in all_keys_t2 if k != "tta9"], key=lambda k: scored_t2[k]["post_zs_nested"]["ALL8"])
    if "preGW_zs_nested" not in scored_t2[best_mg_k]:
        scored_t2[best_mg_k] = eval_t2_standalone_and_v81_fusion(
            best_mg_k + "_FULL", t2_recs, t2_lls[best_mg_k], t2_lls_up[best_mg_k], ts_v81, ts_v8_raw, O_dir, all_chars,
            run_pregw=True, device=device,
        )
    res["t2"] = scored_t2
    return res


def run_part_v2(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    O_dir: np.ndarray,
    O_exp: np.ndarray,
    base_10v: dict,
    t2_recs: List[dict],
    ts_v81: List[float],
    ts_v8_raw: List[float],
    all_chars: np.ndarray,
    device: str = "cuda:0",
) -> dict:
    print("\n" + "=" * 124)
    print("TRACK 10.1B: NEUROCLIP V2 DIVERSITY POC — `NeuroCLIP_Pow75` & `NeuroCLIP_CrossMouse` (3 seeds, clean apply_aug=False BN)")
    print("=" * 124, flush=True)
    POW75_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    n_seeds = 3
    res = {"t3": {}, "t2": {}}

    # =========================================================================
    # B-1) ALL-8 TASK 3 (STRICT `rep 0..2`-ONLY!)
    # =========================================================================
    print("\n--- PART 10.1B-1: ALL-8 TASK 3 (Strict `rep 0..2`-only: Anscombe vs Pow75 vs CrossMouse + Ensembles) ---", flush=True)
    t3_data = {"anscombe": {}, "pow75": {}}
    sh_t3_by_m = {}
    for mouse in ("mice1", "mice2"):
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        sh_t3 = np.mean([load_v5_v1_checkpoint(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)], axis=0).astype(np.float32)
        sh_t3_by_m[mouse] = sh_t3
        Aux_tr, Aux_val = [], []
        for s in range(4):
            at, _, _ = zscore_session(aux_raw[s, :, :3], ref=aux_raw[s, :, :3])
            av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
            Aux_tr.append(at); Aux_val.append(av)
        for tf in ("anscombe", "pow75"):
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf)
            Y_tr_l, Y_val_l = [], []
            for s in range(4):
                yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                Y_tr_l.append(yt); Y_val_l.append(yv)
            W_u = fit_unit_spatial_whitener(Y_tr_l, alpha=0.45)
            t3_data[tf][mouse] = {
                "U": U, "B": ev_r.shape[-1], "W_u": W_u, "Y_val_l": Y_val_l,
                "X_tr": [make_dual_channel_neural(y, W_u) for y in Y_tr_l],
                "X_val": [make_dual_channel_neural(y, W_u) for y in Y_val_l],
                "Aux_tr": Aux_tr, "Aux_val": Aux_val, "shifts": sh_t3,
            }

    # 1) Load Anscombe baseline T3 LLs (reuse strict purity checkpoints) — BOTH tta9 AND MG49!
    mg_t3_v2 = [("mg49_t0.5_p0.15", "mg49", 0.5, 0.15, "per_rep"), ("mg49_t1.0_p0.15", "mg49", 1.0, 0.15, "per_rep")]
    ansc_t3, ansc_t3_up = {"mice1": [], "mice2": []}, {"mice1": [], "mice2": []}
    ansc_t3_mg, ansc_t3_mg_up = {"mice1": [], "mice2": []}, {"mice1": [], "mice2": []}
    for mouse in ("mice1", "mice2"):
        dm = t3_data["anscombe"][mouse]
        ms = []
        for sd in range(n_seeds):
            ck = torch.load(NC_AUD_DIR / f"nc_t3_strict_{mouse}_sd{sd}.pt", map_location="cpu", weights_only=False)
            mc = NeuroCLIPNet(dm["U"], dm["B"], 4, in_ch_vis=fe_dog.out_ch).to(device)
            mc.load_state_dict(ck["state_dict"]); mc.eval(); ms.append(mc)
        for s in range(4):
            d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val"][s], dm["Aux_val"][s], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mg_configs=mg_t3_v2, device=device)
            pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(dm["U"])
            X_up = make_dual_channel_neural(dm["Y_val_l"][s][:, :, pu, :], dm["W_u"])
            d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_up, dm["Aux_val"][s][:, :, pu, :], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mg_configs=mg_t3_v2, device=device)
            ansc_t3[mouse].append(d_r["tta9"]); ansc_t3_up[mouse].append(d_u["tta9"])
            ansc_t3_mg[mouse].append(d_r["mg49_t0.5_p0.15"]); ansc_t3_mg_up[mouse].append(d_u["mg49_t0.5_p0.15"])
        for mc in ms:
            del mc
        torch.cuda.empty_cache()

    # 2) Train/Load 3-seed `NeuroCLIP_Pow75` T3
    pow75_t3, pow75_t3_up = {"mice1": [], "mice2": []}, {"mice1": [], "mice2": []}
    pow75_t3_mg, pow75_t3_mg_up = {"mice1": [], "mice2": []}, {"mice1": [], "mice2": []}
    for mouse in ("mice1", "mice2"):
        dm = t3_data["pow75"][mouse]
        ms = []
        for sd in range(n_seeds):
            ck_p = POW75_DIR / f"nc_pow75_t3_{mouse}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mc = NeuroCLIPPow75Net(dm["U"], dm["B"], 4, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval()
            else:
                t_s = time.time()
                wait_for_free_vram(2.2)
                mc = NeuroCLIPPow75Net(dm["U"], dm["B"], 4, in_ch_vis=fe_dog.out_ch)
                mc = train_neuroclip_generic(mc, raw_1ch, fe_dog, dm["X_tr"], dm["Aux_tr"], dm["shifts"], O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10100 + sd * 31 + (0 if mouse == "mice1" else 500), device=device)
                torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "W_u": dm["W_u"]}, ck_p)
                print(f"    [Trained Pow75 T3 {mouse} sd{sd}] in {(time.time()-t_s)/60.0:.2f}m", flush=True)
            ms.append(mc)
        for s in range(4):
            d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val"][s], dm["Aux_val"][s], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mg_configs=mg_t3_v2, device=device)
            pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(dm["U"])
            X_up = make_dual_channel_neural(dm["Y_val_l"][s][:, :, pu, :], dm["W_u"])
            d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_up, dm["Aux_val"][s][:, :, pu, :], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mg_configs=mg_t3_v2, device=device)
            pow75_t3[mouse].append(d_r["tta9"]); pow75_t3_up[mouse].append(d_u["tta9"])
            pow75_t3_mg[mouse].append(d_r["mg49_t0.5_p0.15"]); pow75_t3_mg_up[mouse].append(d_u["mg49_t0.5_p0.15"])
        for mc in ms:
            del mc
        torch.cuda.empty_cache()

    # 3) Train/Load 3-seed `NeuroCLIP_CrossMouse` T3 (jointly trained across mice1 + mice2 = 212 units!)
    cm_t3, cm_t3_up = {"mice1": [], "mice2": []}, {"mice1": [], "mice2": []}
    cm_t3_mg, cm_t3_mg_up = {"mice1": [], "mice2": []}, {"mice1": [], "mice2": []}
    ms_cm = []
    for sd in range(n_seeds):
        ck_p = CM_DIR / f"nc_cm_t3_joint_sd{sd}.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
            mc.load_state_dict(ck["state_dict"]); mc.eval()
        else:
            t_s = time.time()
            wait_for_free_vram(2.5)
            mc = train_neuroclip_crossmouse(raw_1ch, fe_dog, t3_data["anscombe"], O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10200 + sd * 37, device=device)
            torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "mouse_specs": mc.mouse_specs}, ck_p)
            print(f"    [Trained CrossMouse T3 joint sd{sd}] in {(time.time()-t_s)/60.0:.2f}m", flush=True)
        ms_cm.append(mc)
    for mouse in ("mice1", "mice2"):
        dm = t3_data["anscombe"][mouse]
        for s in range(4):
            d_r = score_neuroclip_microgaze_multi_gpu(ms_cm, raw_1ch, fe_dog, dm["X_val"][s], dm["Aux_val"][s], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mouse=mouse, mg_configs=mg_t3_v2, device=device)
            pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(dm["U"])
            X_up = make_dual_channel_neural(dm["Y_val_l"][s][:, :, pu, :], dm["W_u"])
            d_u = score_neuroclip_microgaze_multi_gpu(ms_cm, raw_1ch, fe_dog, X_up, dm["Aux_val"][s][:, :, pu, :], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mouse=mouse, mg_configs=mg_t3_v2, device=device)
            cm_t3[mouse].append(d_r["tta9"]); cm_t3_up[mouse].append(d_u["tta9"])
            cm_t3_mg[mouse].append(d_r["mg49_t0.5_p0.15"]); cm_t3_mg_up[mouse].append(d_u["mg49_t0.5_p0.15"])
    for mc in ms_cm:
        del mc
    torch.cuda.empty_cache()

    # Evaluate T3 standalone + pairwise & 3-way ensembles (tta9 AND MG49)!
    ens_ap_t3, ens_ap_t3_up = fuse_nc_views_lofo_t3([ansc_t3, pow75_t3], [0.5, 0.5], all_chars, device=device, nc_up_list=[ansc_t3_up, pow75_t3_up])
    ens_ac_t3, ens_ac_t3_up = fuse_nc_views_lofo_t3([ansc_t3, cm_t3], [0.5, 0.5], all_chars, device=device, nc_up_list=[ansc_t3_up, cm_t3_up])
    ens_3_t3, ens_3_t3_up = fuse_nc_views_lofo_t3([ansc_t3, pow75_t3, cm_t3], [1 / 3, 1 / 3, 1 / 3], all_chars, device=device, nc_up_list=[ansc_t3_up, pow75_t3_up, cm_t3_up])
    ens_ap_t3_mg, ens_ap_t3_mg_up = fuse_nc_views_lofo_t3([ansc_t3_mg, pow75_t3_mg], [0.5, 0.5], all_chars, device=device, nc_up_list=[ansc_t3_mg_up, pow75_t3_mg_up])
    ens_3_t3_mg, ens_3_t3_mg_up = fuse_nc_views_lofo_t3([ansc_t3_mg, pow75_t3_mg, cm_t3_mg], [1 / 3, 1 / 3, 1 / 3], all_chars, device=device, nc_up_list=[ansc_t3_mg_up, pow75_t3_mg_up, cm_t3_mg_up])

    for nm, ll_d, up_d in (
        ("NC_Anscombe_3sd_tta9", ansc_t3, ansc_t3_up),
        ("NC_Pow75_3sd_tta9", pow75_t3, pow75_t3_up),
        ("NC_CrossMouse_3sd_tta9", cm_t3, cm_t3_up),
        ("NC_Ansc+Pow75_tta9", ens_ap_t3, ens_ap_t3_up),
        ("NC_Ansc+CrossMouse_tta9", ens_ac_t3, ens_ac_t3_up),
        ("NC_Ansc+Pow75+CM_tta9", ens_3_t3, ens_3_t3_up),
        ("NC_Ansc+Pow75_MG49", ens_ap_t3_mg, ens_ap_t3_mg_up),
        ("NC_Ansc+Pow75+CM_MG49", ens_3_t3_mg, ens_3_t3_mg_up),
    ):
        res["t3"][nm] = eval_t3_standalone_and_fusion(nm, ll_d, up_d, base_10v, O_dir, O_exp, all_chars, w_grid=(0.0, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44), device=device)

    # =========================================================================
    # B-2) ALL-8 TASK 2 LOSO (STRICT 3-SESSION -> HELD-OUT DAY!)
    # =========================================================================
    print("\n--- PART 10.1B-2: ALL-8 TASK 2 LOSO (Anscombe vs Pow75 vs CrossMouse + Ensembles + MG49 + 8/8 TRUE Unit-SG) ---", flush=True)
    mg_t2_v2 = [("mg49_pr_t0.5_p0.15", "mg49", 0.5, 0.15, "per_rep"), ("mg49_pr_t1.0_p0.15", "mg49", 1.0, 0.15, "per_rep")]
    raw_by_tf_m = {
        tf: {m: load_mouse_train_tensors(m, rep_name="rc12", transform=tf) for m in ("mice1", "mice2")}
        for tf in ("anscombe", "pow75")
    }
    aux_z_by_m = {m: [zscore_session(load_mouse_fine_train(m)[1][s])[0] for s in range(4)] for m in ("mice1", "mice2")}

    ansc_t2, ansc_t2_up = [None] * 8, [None] * 8
    ansc_t2_mg05, ansc_t2_mg05_up = [None] * 8, [None] * 8
    ansc_t2_mg10, ansc_t2_mg10_up = [None] * 8, [None] * 8
    pow75_t2, pow75_t2_up = [None] * 8, [None] * 8
    pow75_t2_mg05, pow75_t2_mg05_up = [None] * 8, [None] * 8
    pow75_t2_mg10, pow75_t2_mg10_up = [None] * 8, [None] * 8
    cm_t2, cm_t2_up = [None] * 8, [None] * 8
    cm_t2_mg05, cm_t2_mg05_up = [None] * 8, [None] * 8
    cm_t2_mg10, cm_t2_mg10_up = [None] * 8, [None] * 8

    for val_s in range(4):
        tr_ss = [os for os in range(4) if os != val_s]
        fold_packs_ansc = {}
        fold_packs_pow75 = {}
        for mouse in ("mice1", "mice2"):
            fi = (0 if mouse == "mice1" else 4) + val_s
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                tr_sh = zm["tr_shifts"].astype(np.float32)
                val_sh = tuple(float(x) for x in zm["val_shift"])
            Aux_tr = [aux_z_by_m[mouse][os] for os in tr_ss]
            Aux_val = aux_z_by_m[mouse][val_s]
            pu = t2_recs[fi]["pu"]
            for tf, pack_dst in (("anscombe", fold_packs_ansc), ("pow75", fold_packs_pow75)):
                ev_r, pre_r, U = raw_by_tf_m[tf][mouse]
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                W_u = fit_unit_spatial_whitener(Y_tr, alpha=0.45)
                pack_dst[mouse] = {
                    "U": U, "B": ev_r.shape[-1], "W_u": W_u, "Y_val": Y_val, "pu": pu,
                    "X_tr": [make_dual_channel_neural(y, W_u) for y in Y_tr],
                    "X_val": make_dual_channel_neural(Y_val, W_u),
                    "X_val_up": make_dual_channel_neural(Y_val[:, :, pu, :], W_u),
                    "Aux_tr": Aux_tr, "Aux_val": Aux_val, "Aux_val_up": Aux_val[:, :, pu, :],
                    "shifts": tr_sh, "val_sh": val_sh,
                }

        # 1) Anscombe 3-sd baseline (tta9 + mg49 t0.5/t1.0)
        for mouse in ("mice1", "mice2"):
            fi = (0 if mouse == "mice1" else 4) + val_s
            dm = fold_packs_ansc[mouse]
            ms = []
            for sd in range(n_seeds):
                ck = torch.load(NC_POC_DIR / f"neuroclip_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                mc = NeuroCLIPNet(dm["U"], dm["B"], 3, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval(); ms.append(mc)
            d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val"], dm["Aux_val"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mg_configs=mg_t2_v2, device=device)
            d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val_up"], dm["Aux_val_up"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mg_configs=mg_t2_v2, device=device)
            ansc_t2[fi] = d_r["tta9"]; ansc_t2_up[fi] = d_u["tta9"]
            ansc_t2_mg05[fi] = d_r["mg49_pr_t0.5_p0.15"]; ansc_t2_mg05_up[fi] = d_u["mg49_pr_t0.5_p0.15"]
            ansc_t2_mg10[fi] = d_r["mg49_pr_t1.0_p0.15"]; ansc_t2_mg10_up[fi] = d_u["mg49_pr_t1.0_p0.15"]
            for mc in ms:
                del mc
            torch.cuda.empty_cache()

        # 2) Pow75 3-sd (tta9 + mg49 t0.5/t1.0)
        for mouse in ("mice1", "mice2"):
            fi = (0 if mouse == "mice1" else 4) + val_s
            dm = fold_packs_pow75[mouse]
            ms = []
            for sd in range(n_seeds):
                ck_p = POW75_DIR / f"nc_pow75_t2_{mouse}_s{val_s+1}_sd{sd}.pt"
                if ck_p.exists():
                    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                    mc = NeuroCLIPPow75Net(dm["U"], dm["B"], 3, in_ch_vis=fe_dog.out_ch).to(device)
                    mc.load_state_dict(ck["state_dict"]); mc.eval()
                else:
                    t_s = time.time()
                    wait_for_free_vram(2.2)
                    mc = NeuroCLIPPow75Net(dm["U"], dm["B"], 3, in_ch_vis=fe_dog.out_ch)
                    mc = train_neuroclip_generic(mc, raw_1ch, fe_dog, dm["X_tr"], dm["Aux_tr"], dm["shifts"], O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10300 + val_s * 50 + sd * 13 + (0 if mouse == "mice1" else 500), device=device)
                    torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "W_u": dm["W_u"]}, ck_p)
                    print(f"    [Trained Pow75 T2 {mouse} s{val_s+1} sd{sd}] in {(time.time()-t_s)/60.0:.2f}m", flush=True)
                ms.append(mc)
            d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val"], dm["Aux_val"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mg_configs=mg_t2_v2, device=device)
            d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val_up"], dm["Aux_val_up"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mg_configs=mg_t2_v2, device=device)
            pow75_t2[fi] = d_r["tta9"]; pow75_t2_up[fi] = d_u["tta9"]
            pow75_t2_mg05[fi] = d_r["mg49_pr_t0.5_p0.15"]; pow75_t2_mg05_up[fi] = d_u["mg49_pr_t0.5_p0.15"]
            pow75_t2_mg10[fi] = d_r["mg49_pr_t1.0_p0.15"]; pow75_t2_mg10_up[fi] = d_u["mg49_pr_t1.0_p0.15"]
            for mc in ms:
                del mc
            torch.cuda.empty_cache()

        # 3) CrossMouse 3-sd (joint LOSO fold s{val_s+1}!)
        ms_cm = []
        for sd in range(n_seeds):
            ck_p = CM_DIR / f"nc_cm_t2_joint_s{val_s+1}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval()
            else:
                t_s = time.time()
                wait_for_free_vram(2.5)
                mc = train_neuroclip_crossmouse(raw_1ch, fe_dog, fold_packs_ansc, O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10500 + val_s * 50 + sd * 17, device=device)
                torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "mouse_specs": mc.mouse_specs}, ck_p)
                print(f"    [Trained CrossMouse T2 joint s{val_s+1} sd{sd}] in {(time.time()-t_s)/60.0:.2f}m", flush=True)
            ms_cm.append(mc)
        for mouse in ("mice1", "mice2"):
            fi = (0 if mouse == "mice1" else 4) + val_s
            dm = fold_packs_ansc[mouse]
            d_r = score_neuroclip_microgaze_multi_gpu(ms_cm, raw_1ch, fe_dog, dm["X_val"], dm["Aux_val"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mouse=mouse, mg_configs=mg_t2_v2, device=device)
            d_u = score_neuroclip_microgaze_multi_gpu(ms_cm, raw_1ch, fe_dog, dm["X_val_up"], dm["Aux_val_up"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mouse=mouse, mg_configs=mg_t2_v2, device=device)
            cm_t2[fi] = d_r["tta9"]; cm_t2_up[fi] = d_u["tta9"]
            cm_t2_mg05[fi] = d_r["mg49_pr_t0.5_p0.15"]; cm_t2_mg05_up[fi] = d_u["mg49_pr_t0.5_p0.15"]
            cm_t2_mg10[fi] = d_r["mg49_pr_t1.0_p0.15"]; cm_t2_mg10_up[fi] = d_u["mg49_pr_t1.0_p0.15"]
        for mc in ms_cm:
            del mc
        torch.cuda.empty_cache()

    ens_ap_t2, ens_ap_t2_up = fuse_nc_views_lofo_t2([ansc_t2, pow75_t2], [0.5, 0.5], all_chars, device=device, nc_up_views=[ansc_t2_up, pow75_t2_up])
    ens_ac_t2, ens_ac_t2_up = fuse_nc_views_lofo_t2([ansc_t2, cm_t2], [0.5, 0.5], all_chars, device=device, nc_up_views=[ansc_t2_up, cm_t2_up])
    ens_3_t2, ens_3_t2_up = fuse_nc_views_lofo_t2([ansc_t2, pow75_t2, cm_t2], [1 / 3, 1 / 3, 1 / 3], all_chars, device=device, nc_up_views=[ansc_t2_up, pow75_t2_up, cm_t2_up])
    ens_ap_mg05, ens_ap_mg05_up = fuse_nc_views_lofo_t2([ansc_t2_mg05, pow75_t2_mg05], [0.5, 0.5], all_chars, device=device, nc_up_views=[ansc_t2_mg05_up, pow75_t2_mg05_up])
    ens_ap_mg10, ens_ap_mg10_up = fuse_nc_views_lofo_t2([ansc_t2_mg10, pow75_t2_mg10], [0.5, 0.5], all_chars, device=device, nc_up_views=[ansc_t2_mg10_up, pow75_t2_mg10_up])
    ens_3_mg05, ens_3_mg05_up = fuse_nc_views_lofo_t2([ansc_t2_mg05, pow75_t2_mg05, cm_t2_mg05], [1 / 3, 1 / 3, 1 / 3], all_chars, device=device, nc_up_views=[ansc_t2_mg05_up, pow75_t2_mg05_up, cm_t2_mg05_up])
    ens_3_mg10, ens_3_mg10_up = fuse_nc_views_lofo_t2([ansc_t2_mg10, pow75_t2_mg10, cm_t2_mg10], [1 / 3, 1 / 3, 1 / 3], all_chars, device=device, nc_up_views=[ansc_t2_mg10_up, pow75_t2_mg10_up, cm_t2_mg10_up])

    for nm, lls, ups in (
        ("NC_Anscombe_3sd_tta9", ansc_t2, ansc_t2_up),
        ("NC_Anscombe_3sd_MG49_t05", ansc_t2_mg05, ansc_t2_mg05_up),
        ("NC_Pow75_3sd_tta9", pow75_t2, pow75_t2_up),
        ("NC_Pow75_3sd_MG49_t05", pow75_t2_mg05, pow75_t2_mg05_up),
        ("NC_CrossMouse_3sd_tta9", cm_t2, cm_t2_up),
        ("NC_CrossMouse_3sd_MG49_t05", cm_t2_mg05, cm_t2_mg05_up),
        ("NC_Ansc+Pow75_tta9", ens_ap_t2, ens_ap_t2_up),
        ("NC_Ansc+CrossMouse_tta9", ens_ac_t2, ens_ac_t2_up),
        ("NC_Ansc+Pow75+CM_tta9", ens_3_t2, ens_3_t2_up),
        ("NC_Ansc+Pow75_MG49_t05", ens_ap_mg05, ens_ap_mg05_up),
        ("NC_Ansc+Pow75_MG49_t10", ens_ap_mg10, ens_ap_mg10_up),
        ("NC_Ansc+Pow75+CM_MG49_t05", ens_3_mg05, ens_3_mg05_up),
        ("NC_Ansc+Pow75+CM_MG49_t10", ens_3_mg10, ens_3_mg10_up),
    ):
        res["t2"][nm] = eval_t2_standalone_and_v81_fusion(
            nm, t2_recs, lls, ups, ts_v81, ts_v8_raw, O_dir, all_chars,
            w_grid=(0.0, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44),
            run_pregw=True, device=device,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="mg,v2")
    args = ap.parse_args()
    parts = set(p.strip() for p in args.parts.split(",") if p.strip())

    t0 = time.time()
    POC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    all_chars = np.arange(N_CHARS_TRAIN)

    base_10v = load_t3_base_10v(raw_1ch, ref_stats, all_chars, device=device)
    t2_recs, ts_v81, ts_v8_raw = load_t2_v81_base_records(all_chars, device=device)

    sum_p = POC_OUT_DIR / "r10_1_neuroclip_v2_poc_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}

    if "mg" in parts:
        summary["part_a_microgaze"] = run_part_mg(raw_1ch, fe_dog, O_dir, O_exp, base_10v, t2_recs, ts_v81, ts_v8_raw, all_chars, device=device)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "v2" in parts:
        summary["part_b_v2_diversity"] = run_part_v2(raw_1ch, fe_dog, O_dir, O_exp, base_10v, t2_recs, ts_v81, ts_v8_raw, all_chars, device=device)
        summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n>>> TRACK 10.1 COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {sum_p} <<<", flush=True)


if __name__ == "__main__":
    main()
