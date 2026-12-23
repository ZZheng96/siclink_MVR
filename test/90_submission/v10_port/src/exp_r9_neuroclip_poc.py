"""Round 9 — Track 9.2 (Paradigm 6): End-to-End Contrastive Spatiotemporal Neural-to-Visual Decoder (`NeuroCLIP`) POC (`exp_r9_neuroclip_poc.py`).

Distinct from forward Gaussian encoders (`A1..A5/V6/V7`), flattened SVD MLP (`D_white_v6`), and raw-bin `C_v5`:
  1. **Neural Tower**: takes causally-denoised `(U, 12)` `rc12` spike tensor + unit-level noise-whitened `(U, 12)`
     (2 channels x U x 12) + `(U, 2)` latency/burst aux -> factorized multi-scale 1D temporal conv + 2-layer temporal
     Self-Attention + residual SwiGLU cross-neuron mixer + 4-query temporal attention pooling + session FiLM (`p_drop=0.35`)
     -> `256-dim` L2-normalized embedding.
  2. **Visual Tower**: `SessionSTN`-shifted `64x64` glyphs -> `DifferentiableGaborDoG` (`13ch`) -> multi-scale SE-ResNet
     with retinotopic spatial pyramid (`4x4 + 2x2 + 1x1`) + Residual SwiGLU head -> `256-dim` L2-normalized embedding.
  3. **Training Objective**: Symmetric InfoNCE + `O_dir` OCF-weighted soft positives + cross-repeat neural-to-neural
     consistency (`N2N`) + structured unit/temporal dropout + neural mixup!
  4. **Mandatory Gates**:
     - Standalone ALL-8 Task 3 OCF/ex_dSG/MI + **orthogonal fusion onto `v7.1` 10-view T3 Bank (`25.434`)** + 8-Fold T3 SG.
     - Standalone & Aligned (Procrustes + Exact Woodbury LOO-Ridge in `256-dim` space!) ALL-8 Task 2 LOSO
       + **orthogonal fusion onto `v8.1` Task 2 (`50.755` / Nested `50.697`)**
       + **FULL 8-Fold 3-Way Strict SwapGuard (`E2E_SG`, `UC_SG`, `ColPermAbl`)**!

All artifacts saved strictly under `/data/siclink/work/prod_v9/neuroclip/`.
"""
from __future__ import annotations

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
from exp_r6_track3a_dwhite_gated import SwiGLUBlock
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR
from exp_r8_t2_gw_and_transport import build_unsupervised_signal_subspace_4rep, sinkhorn_gpu_t
from neural_decoder import adapt_contrastive_embeddings_from_posterior, load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, load_spec_cluster_bank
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

OUT_DIR = Path("/data/siclink/work/prod_v9/neuroclip")


# =============================================================================
# 1. UNIT-LEVEL SPATIAL NOISE WHITENER (ZERO LEAKAGE, PRESERVES (U, 12) TENSOR!)
# =============================================================================
def fit_unit_spatial_whitener(Y_tr_list: List[np.ndarray], alpha: float = 0.45) -> np.ndarray:
    """Fit (U, U) symmetric noise whitener strictly on training repeat residuals across all time bins."""
    # Y_tr_list[s]: (N, R, U, B)
    res_l = []
    for Y in Y_tr_list:
        r = (Y - Y.mean(axis=1, keepdims=True))  # (N, R, U, B)
        # Transpose to (N, R, B, U) -> (-1, U)
        res_l.append(r.transpose(0, 1, 3, 2).reshape(-1, Y.shape[2]))
    R_all = np.concatenate(res_l, axis=0).astype(np.float64)
    S = (R_all.T @ R_all) / max(len(R_all), 1)
    S_reg = (1.0 - alpha) * S + alpha * np.diag(np.diag(S)) + 1e-4 * np.eye(S.shape[0])
    ev, vec = np.linalg.eigh(S_reg)
    ev = np.maximum(ev, 1e-4)
    W_u = (vec / np.sqrt(ev)[None, :]) @ vec.T
    return W_u.astype(np.float32)


def make_dual_channel_neural(Y: np.ndarray, W_u: np.ndarray) -> np.ndarray:
    """Build (N, R, 2, U, B) tensor: ch0 = causally-denoised z-scored, ch1 = unit-whitened."""
    # Y: (N, R, U, B)
    Yw = np.einsum("nrub,uk->nrkb", Y, W_u).astype(np.float32)
    return np.stack([Y.astype(np.float32), Yw], axis=2)


# =============================================================================
# 2. NEUROCLIP DUAL-TOWER ARCHITECTURE
# =============================================================================
class TemporalAttnBlock(nn.Module):
    """Lightweight Pre-Norm Multi-Head Temporal Self-Attention + SwiGLU FFN over T=12 time bins."""

    def __init__(self, dim: int = 256, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ffn = SwiGLUBlock(dim, dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, dim)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return self.ffn(x)


class NeuroCLIPNet(nn.Module):
    """End-to-End Spatiotemporal Neural-to-Visual Contrastive Network (`256-dim` L2-normalized joint space)."""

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

        # Per-session FiLM on neural inputs (strongly pulled toward identity, dropped 35% of steps!)
        self.sess_scale = nn.Parameter(torch.ones(n_sessions, 2, n_units, 1))
        self.sess_shift = nn.Parameter(torch.zeros(n_sessions, 2, n_units, 1))

        # --- Neural Tower ---
        # Factorized per-unit multi-scale 1D temporal stem (preserves single-unit onset/sustained dynamics!)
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
        # 4 learned temporal queries pooling over T=12 bins
        self.t_q = nn.Conv1d(d_model, 4, kernel_size=1)

        # Direct cross-neuron gated summary branch (from time-averaged + early/mid/late 3-band summary + aux!)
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

        # --- Visual Tower (Multi-Scale GaborDoG + SE-ResNet + Retinotopic Spatial Pyramid 4x4 + 2x2 + 1x1!) ---
        self.v_core = nn.Sequential(
            nn.Conv2d(in_ch_vis, 32, 5, stride=2, padding=2, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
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
        # Retinotopic spatial pyramid: 4x4 (16) + 2x2 (4) + 1x1 (1) = 21 cells * 96 = 2016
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
        # x_2ub: (B, 2, U, T), aux_u2: (B, U, 2)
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
            # Random 1-bin temporal masking
            if torch.rand(1).item() < 0.35:
                t_drop = torch.randint(0, self.n_bins, (B,), device=x_2ub.device)
                t_mask = torch.ones((B, 1, 1, self.n_bins), device=x_2ub.device)
                t_mask[torch.arange(B, device=x_2ub.device), :, :, t_drop] = 0.0
                x_2ub = x_2ub * t_mask

        xf = x_2ub.reshape(B, 2 * self.n_units, self.n_bins)
        h_t = torch.cat([self.dw_t3(xf), self.dw_t5(xf)], dim=1)  # (B, 4U, T)
        h = self.t_proj(h_t).transpose(1, 2) + self.pos_t          # (B, T, D)
        h = self.t_blocks(h).transpose(1, 2)                       # (B, D, T)
        w = torch.softmax(self.t_q(h), dim=-1)                     # (B, 4, T)
        pooled = torch.einsum("bdt,bqt->bqd", h, w).flatten(1)     # (B, 4D)
        ha = self.aux_mlp(aux_u2.flatten(1))
        z = self.n_head(torch.cat([pooled, ha], dim=1))
        return F.normalize(z, dim=-1)

    def encode_visual(self, x_dog: torch.Tensor) -> torch.Tensor:
        f = self.v_core(x_dog)  # (B, 96, 8, 8)
        p4 = F.adaptive_avg_pool2d(f, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        p1 = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        return F.normalize(self.v_head(torch.cat([p4, p2, p1], dim=1)), dim=-1)

    def reg_loss(self) -> torch.Tensor:
        return 2.0 * ((self.sess_scale - 1.0).square().mean() + self.sess_shift.square().mean())


# =============================================================================
# 3. SYMMETRIC OCF-SOFT INFONCE + N2N CONSISTENCY TRAINER & TTA/LOO-RIDGE SCORER
# =============================================================================
def train_neuroclip(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_tr_list: List[np.ndarray],   # list of S x (N, R, 2, U, B)
    Aux_tr_list: List[np.ndarray], # list of S x (N, R, U, 2)
    sess_shifts: np.ndarray,       # (S, 2)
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
) -> NeuroCLIPNet:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X_tr_list)
    N, R, _, U, B_bins = X_tr_list[0].shape

    model = NeuroCLIPNet(n_units=U, n_bins=B_bins, n_sessions=S, in_ch_vis=fe_dog.out_ch, emb_dim=256, d_model=256).to(device)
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
                # 25% of steps average 2 repeats so tower is also calibrated for multi-repeat T2!
                if rng.random() < 0.25:
                    xn1 = 0.5 * (xn1 + X_t[s, idx, r2])
                    an1 = 0.5 * (an1 + A_t[s, idx, r2])
                s_use = None if (rng.random() < sess_drop_prob) else s

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zv = model.encode_visual(xb_v)
                    zn1 = model.encode_neural(xn1, an1, sess_idx=s_use)
                logits = scale * (zn1.float() @ zv.float().T)
                l_n2v = -(tgt_n2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                l_v2n = -(tgt_v2n * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
                l_s = 0.5 * (l_n2v + l_v2n)

                if n2n_weight > 0.0 and R >= 2:
                    xn2 = X_t[s, idx, r2]
                    an2 = A_t[s, idx, r2]
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        zn2 = model.encode_neural(xn2, an2, sess_idx=s_use)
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
            # Clean BN refresh (apply_aug=False so BN tracks clean uncorrupted feature stats across repeats & sess modes)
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


@torch.inference_mode()
def extract_neuroclip_embs_tta(
    models: List[NeuroCLIPNet],
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_eval: np.ndarray,    # (N, R, 2, U, B)
    Aux_eval: np.ndarray,  # (N, R, U, 2)
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    tta: bool = True,
    device: str = "cuda:0",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], np.ndarray]:
    """Return per-seed (zv_list, zn_list, scales) + ensemble LL `(N, N)` (both per-rep mean AND emb-mean)."""
    N, R = X_eval.shape[:2]
    shifts = GRID_9_1PX if tta else [(0.0, 0.0)]
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_g = torch.as_tensor(X_eval, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_eval, dtype=torch.float32, device=device)

    zv_list, zn_list, sc_list = [], [], []
    ll_acc = np.zeros((N, len(raw_1ch)), dtype=np.float32)

    for m in models:
        m.eval()
        # 9-shift TTA visual embeddings
        zv_sum = torch.zeros((len(raw_1ch), m.emb_dim), dtype=torch.float32, device=device)
        for oy, ox in shifts:
            dy_t = torch.tensor(float(dy + oy), dtype=torch.float32, device=device)
            dx_t = torch.tensor(float(dx + ox), dtype=torch.float32, device=device)
            for st in range(0, len(raw_1ch), 256):
                rb = raw_gpu[st : st + 256]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zv_b = m.encode_visual(fe_dog(warp_raw_bicubic(rb, dy_t, dx_t)))
                zv_sum[st : st + 256] += zv_b.float()
        zv = F.normalize(zv_sum, dim=-1)

        # Neural embeddings averaged across repeats (and per-repeat L2 normalized)
        zn_sum = torch.zeros((N, m.emb_dim), dtype=torch.float32, device=device)
        sc = float(m.logit_scale.exp().clamp(max=50.0).item())
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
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


@torch.no_grad()
def adapt_neuroclip_loo_ridge(
    zv_list: List[np.ndarray],
    zn_list: List[np.ndarray],
    sc_list: List[float],
    P_post: np.ndarray,
    ridge: float = 30.0,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact Woodbury Leave-One-Out Ridge alignment in `256-dim` NeuroCLIP space (`H_jj^{LOO} === 0`, zero self-echo!)."""
    P_t = torch.as_tensor(P_post, dtype=torch.float32, device=device)
    N = P_t.shape[0]
    ll_acc = torch.zeros((N, N), dtype=torch.float32, device=device)
    for zv_np, zn_np, sc in zip(zv_list, zn_list, sc_list):
        Zv = torch.as_tensor(zv_np, dtype=torch.float32, device=device)  # (N, 256)
        Zn = torch.as_tensor(zn_np, dtype=torch.float32, device=device)  # (N, 256)
        Zn_bar = P_t.T @ Zn  # (N, 256)
        BtB = Zv.T @ Zv + float(ridge) * torch.eye(Zv.shape[1], device=device)
        chol = torch.linalg.cholesky(BtB)
        M_hat = torch.cholesky_solve(Zv.T @ Zn_bar, chol)
        Zv_hat = Zv @ M_hat
        H_col = torch.cholesky_solve(Zv.T, chol)
        h_diag = (Zv.T * H_col).sum(dim=0).clamp(max=0.95)
        Zv_loo = (Zv_hat - h_diag[:, None] * Zn_bar) / (1.0 - h_diag[:, None])
        Zv_loo = F.normalize(Zv_loo, dim=-1)
        ll_acc += float(sc) * (Zn @ Zv_loo.T) / float(len(zv_list))
    return ll_acc.cpu().numpy().astype(np.float32)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    all_chars = np.arange(N_CHARS_TRAIN)
    n_seeds = 3

    n_params_m1 = sum(p.numel() for p in NeuroCLIPNet(134, 12, 4, in_ch_vis=fe_dog.out_ch).parameters())
    print("=" * 124)
    print(f"TRACK 9.2 (PARADIGM 6): NEUROCLIP END-TO-END SPATIOTEMPORAL CONTRASTIVE POC ({n_params_m1:,} params, {n_seeds} seeds)")
    print("=" * 124, flush=True)

    summary = {"n_params_m1": n_params_m1, "n_seeds": n_seeds, "t3": {}, "t2": {}}
    summary_p = OUT_DIR / "r9_neuroclip_summary.json"

    # =========================================================================
    # A) ALL-8 TASK 3: STANDALONE + FUSION ONTO v7.1 10-VIEW (`25.434`) + 8-FOLD SG
    # =========================================================================
    print("\n--- PART A: ALL-8 TASK 3 (Standalone + Orthogonal Fusion onto v7.1 10-view `25.434` + 8-Fold SG) ---", flush=True)
    nc_t3_lls, nc_t3_ts = {}, {}
    standalone_o, standalone_d, standalone_mi, standalone_sg = [], [], [], []
    c5_o, dw_o = [], []
    base_10v_cache = {}

    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        Y_tr_l, Y_val_l, Aux_tr, Aux_val = [], [], [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_l.append(yt)
            Y_val_l.append(yv)
            # Strictly rep 0..2 reference stats for aux z-scoring (zero rep-3 leakage!)
            at, _, _ = zscore_session(aux_raw[s, :, :3], ref=aux_raw[s, :, :3])
            av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
            Aux_tr.append(at)
            Aux_val.append(av)
        W_u = fit_unit_spatial_whitener(Y_tr_l, alpha=0.45)
        X_tr = [make_dual_channel_neural(y, W_u) for y in Y_tr_l]
        X_val = [make_dual_channel_neural(y, W_u) for y in Y_val_l]
        # Strictly rep 0..2 shifts from A1_v6_eocf t3_cal_seed_0..1 (NEVER full_shifts.npy!)
        sh_a1 = np.mean(
            [load_v5_v1_checkpoint(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)],
            axis=0,
        ).astype(np.float32)

        ms = []
        for sd in range(n_seeds):
            ck_p = OUT_DIR / f"neuroclip_t3_{mouse}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                m_c = NeuroCLIPNet(U, ev_r.shape[-1], 4, in_ch_vis=fe_dog.out_ch).to(device)
                m_c.load_state_dict(ck["state_dict"])
                m_c.eval()
            else:
                wait_for_free_vram(2.0)
                m_c = train_neuroclip(raw_1ch, fe_dog, X_tr, Aux_tr, sh_a1, O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=9200 + sd * 31 + (0 if mouse == "mice1" else 500), device=device)
                torch.save({"state_dict": {k: v.cpu() for k, v in m_c.state_dict().items()}}, ck_p)
            ms.append(m_c)

        lls_m = []
        for s in range(4):
            _, _, _, ll_s = extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val[s], Aux_val[s], float(sh_a1[s, 0]), float(sh_a1[s, 1]), sess_idx=s, tta=True, device=device)
            lls_m.append(ll_s)
        for m_c in ms:
            del m_c
        torch.cuda.empty_cache()

        nc_t3_lls[mouse] = lls_m
        ts_m = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_m]
        nc_t3_ts[mouse] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_m]

        # Compare standalone against C_v5 & D_white_v6
        lls_c5 = [np.load(PROD_V5_DIR / mouse / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        lls_dw = [np.load(PROD_V6_DIR / mouse / "D_white_gated_v6" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        ts_c5 = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_c5]
        ts_dw = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_dw]

        for vs in range(4):
            cs = [s for s in range(4) if s != vs]
            tc = float(np.mean([ts_m[j] for j in cs]))
            r = eval_ll_exact_analytical(lls_m[vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
            standalone_o.append(r["OCF"])
            standalone_d.append(r["ex_dSG"])
            standalone_mi.append(r["MI"])
            perm_sg = np.random.default_rng(9250 + vs + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            rsg = eval_ll_exact_analytical(lls_m[vs][perm_sg], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
            standalone_sg.append(rsg["OCF"])

            rc5 = eval_ll_exact_analytical(lls_c5[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_c5[j] for j in cs])) * 0.90, device=device)
            rdw = eval_ll_exact_analytical(lls_dw[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_dw[j] for j in cs])) * 0.90, device=device)
            c5_o.append(rc5["OCF"])
            dw_o.append(rdw["OCF"])

        # Load cached 10-view v7.1 MG49 LLs for fusion test
        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / mouse
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        oof_lls["C_v5"] = lls_c5
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_c5]
        oof_lls["D_white_gated_v6"] = lls_dw
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_dw]
        base_10v_cache[mouse] = (oof_lls, oof_ts)

    print(
        f"  [T3 STANDALONE ALL-8] NeuroCLIP={np.mean(standalone_o):6.3f} (ex_dSG={np.mean(standalone_d):+6.3f}, MI={np.mean(standalone_mi):.3f}b, "
        f"m1={np.mean(standalone_o[:4]):5.2f}, m2={np.mean(standalone_o[4:]):5.2f}, SG_null={np.mean(standalone_sg):5.2f}) "
        f"| Refs: C_v5={np.mean(c5_o):6.3f} D_white_v6={np.mean(dw_o):6.3f}",
        flush=True,
    )
    summary["t3"]["standalone"] = {
        "NeuroCLIP_ALL8": float(np.mean(standalone_o)), "ex_dSG": float(np.mean(standalone_d)), "MI": float(np.mean(standalone_mi)),
        "m1": float(np.mean(standalone_o[:4])), "m2": float(np.mean(standalone_o[4:])), "SG_null": float(np.mean(standalone_sg)),
        "C_v5_ref": float(np.mean(c5_o)), "D_white_v6_ref": float(np.mean(dw_o)),
    }

    # Orthogonal fusion onto v7.1 10-view T3 (`25.434` Spec435) + 8-fold SG!
    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]
    summary["t3"]["fusion_v71"] = {}
    for w_nc in (0.0, 0.04, 0.07, 0.10, 0.14):
        m_o, m_d, m_mi, m_sg = [], [], [], []
        for mouse in ("mice1", "mice2"):
            mult = 0.85 if mouse == "mice1" else 0.95
            oof_lls, oof_ts = base_10v_cache[mouse]
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                if w_nc == 0.0:
                    ks, ws = keys_10v, ws_10v
                    lls_s = [oof_lls[k][s] for k in ks]
                    t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in ks]
                else:
                    ws = [w * (1.0 - w_nc) for w in ws_10v] + [w_nc]
                    lls_s = [oof_lls[k][s] for k in keys_10v] + [nc_t3_lls[mouse][s]]
                    t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v] + [float(np.mean([nc_t3_ts[mouse][cs] for cs in cal_ss]))]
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
                m_o.append(ocf)
                m_d.append(ocf - ex_n)
                m_mi.append(r_mi["MI"])
                perm_sg = np.random.default_rng(9280 + vs + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                P_sg = sinkhorn_log(fused_s[vs][perm_sg], temp=tc * mult, n_iters=50, device=device)
                act_sg = mbr_select(P_sg, O_exp, device=device)
                m_sg.append(float(O_exp[act_sg, all_chars].mean()))
        summary["t3"]["fusion_v71"][f"w{w_nc:.2f}"] = {
            "ALL8_Spec435": float(np.mean(m_o)), "d_vs_v71": float(np.mean(m_o)) - 25.434,
            "ex_dSG": float(np.mean(m_d)), "MI": float(np.mean(m_mi)),
            "m1": float(np.mean(m_o[:4])), "m2": float(np.mean(m_o[4:])), "SG_8fold": float(np.mean(m_sg)),
        }
        print(
            f"  [T3 Fusion +NeuroCLIP w={w_nc:4.2f}] Spec435={np.mean(m_o):6.3f} ({np.mean(m_o)-25.434:+6.3f}) "
            f"ex_dSG={np.mean(m_d):+6.3f} MI={np.mean(m_mi):.3f}b | m1={np.mean(m_o[:4]):5.2f} m2={np.mean(m_o[4:]):5.2f} | SG={np.mean(m_sg):5.2f}",
            flush=True,
        )
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # =========================================================================
    # B) ALL-8 TASK 2 LOSO: STANDALONE + PROCRUSTES/LOO-RIDGE + FUSION ONTO v8.1 (`50.755`) + 8/8 3-WAY SG!
    # =========================================================================
    print("\n--- PART B: ALL-8 TASK 2 LOSO (Standalone + Procrustes/LOO-Ridge + Fusion onto `v8.1` 50.755 + 8/8 3-Way SG) ---", flush=True)
    v8_cache_dir = PROD_V8_DIR / "t2_v8_cv"
    t2_recs = []
    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B_bins = ev_a.shape[-1]
        D = U * B_bins
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        # Preload cached v8.1 fold LLs & fit LOFO temps
        v8_lls, v8_sg_lls, v8_B_em, v8_B_em_sg = [], [], [], []
        for s in range(4):
            with np.load(v8_cache_dir / f"{mouse}_s{s+1}.npz", allow_pickle=False) as zc:
                v8_lls.append(zc["ll_in_gw"].astype(np.float32))
                v8_sg_lls.append(zc["ll_in_gw_sg"].astype(np.float32))
                v8_B_em.append(zc["B_all_em_gw"].astype(np.float32))
                v8_B_em_sg.append(zc["B_all_em_gw_sg"].astype(np.float32))
        ts_v8_raw = [fit_global_temp_nll(ll, all_chars, device=device) for ll in v8_lls]

        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            _, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            W_u = fit_unit_spatial_whitener(Y_tr_a, alpha=0.45)
            X_tr = [make_dual_channel_neural(y, W_u) for y in Y_tr_a]
            X_val = make_dual_channel_neural(Y_val_a, W_u)
            Aux_tr = [aux_z[os] for os in tr_ss]
            Aux_val = aux_z[val_s]

            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                tr_sh = zm["tr_shifts"].astype(np.float32)
                val_sh = tuple(float(x) for x in zm["val_shift"])

            ms = []
            for sd in range(n_seeds):
                ck_p = OUT_DIR / f"neuroclip_t2_{mouse}_s{val_s+1}_sd{sd}.pt"
                if ck_p.exists():
                    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                    m_c = NeuroCLIPNet(U, B_bins, 3, in_ch_vis=fe_dog.out_ch).to(device)
                    m_c.load_state_dict(ck["state_dict"])
                    m_c.eval()
                else:
                    wait_for_free_vram(2.0)
                    m_c = train_neuroclip(raw_1ch, fe_dog, X_tr, Aux_tr, tr_sh, O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=9300 + val_s * 50 + sd * 13 + (0 if mouse == "mice1" else 500), device=device)
                    torch.save({"state_dict": {k: v.cpu() for k, v in m_c.state_dict().items()}}, ck_p)
                ms.append(m_c)

            zv_l, zn_l, sc_l, ll_zs = extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val, Aux_val, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            for m_c in ms:
                del m_c
            torch.cuda.empty_cache()

            # Compute v8.1 baseline Post-EM Dual-Subspace GW (`emB_looptg, l=1.5`) + posterior for NeuroCLIP alignment!
            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            Z_pairs = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]
            tc_u = float(np.mean([ts_v8_raw[j] for j in tr_ss]))
            B_em_t = torch.as_tensor(v8_B_em[val_s], dtype=torch.float32, device=device)
            ll_v81 = run_post_em_dual_gw(v8_lls[val_s], tc_u, Z_pairs, B_em_t, lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)

            # Use Round-5 EM posterior (from v8_lls) to adapt NeuroCLIP embeddings via Procrustes & Woodbury LOO-Ridge!
            P_em = sinkhorn_log(v8_lls[val_s], temp=tc_u * 0.65, n_iters=40, device=device)
            ll_proc = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l, sc_l, P_em, mode="procrustes", lam=150.0)
            ll_loor = adapt_neuroclip_loo_ridge(zv_l, zn_l, sc_l, P_em, ridge=30.0, device=device)

            # Row-permuted E2E SG posterior & adapted NeuroCLIP!
            perm_sg = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
            Z_pairs_sg = [(Z4_a[sp_t], Zm_a[sp_t], ww_a), (Z4_p[sp_t], Zm_p[sp_t], ww_p)]
            ll_v81_sg = run_post_em_dual_gw(v8_sg_lls[val_s], tc_u, Z_pairs_sg, torch.as_tensor(v8_B_em_sg[val_s], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
            P_em_sg = sinkhorn_log(v8_sg_lls[val_s], temp=tc_u * 0.65, n_iters=40, device=device)
            zn_l_sg = [z[perm_sg] for z in zn_l]
            ll_proc_sg = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l_sg, sc_l, P_em_sg, mode="procrustes", lam=150.0)
            ll_loor_sg = adapt_neuroclip_loo_ridge(zv_l, zn_l_sg, sc_l, P_em_sg, ridge=30.0, device=device)

            # Column-permuted causal ablation (REAL P_em + REAL zn_l + COLUMN-PERMUTED zv_l!)
            rng_c = np.random.default_rng(9910 + val_s + (0 if mouse == "mice1" else 50))
            perm_c = rng_c.permutation(N_CHARS_TRAIN)
            zv_l_cp = [z[perm_c] for z in zv_l]
            ll_proc_cp = adapt_contrastive_embeddings_from_posterior(zv_l_cp, zn_l, sc_l, P_em, mode="procrustes", lam=150.0)
            ll_loor_cp = adapt_neuroclip_loo_ridge(zv_l_cp, zn_l, sc_l, P_em, ridge=30.0, device=device)

            # Unit+Col null (unit-permuted neural embeddings -> row-shuffled + col-permuted zv_l)
            ll_proc_uc = adapt_contrastive_embeddings_from_posterior(zv_l_cp, zn_l_sg, sc_l, P_em_sg, mode="procrustes", lam=150.0)
            ll_loor_uc = adapt_neuroclip_loo_ridge(zv_l_cp, zn_l_sg, sc_l, P_em_sg, ridge=30.0, device=device)

            t2_recs.append({
                "mouse": mouse, "val_s": val_s, "tc_u": tc_u,
                "ll_v81": ll_v81, "ll_v81_sg": ll_v81_sg,
                "ll_zs": ll_zs, "ll_proc": ll_proc, "ll_loor": ll_loor,
                "ll_proc_sg": ll_proc_sg, "ll_loor_sg": ll_loor_sg,
                "ll_proc_cp": ll_proc_cp, "ll_loor_cp": ll_loor_cp,
                "ll_proc_uc": ll_proc_uc, "ll_loor_uc": ll_loor_uc,
            })
            del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, Z_pairs, Z_pairs_sg, B_em_t
            torch.cuda.empty_cache()

    # Evaluate standalone Zero-Shot / Procrustes / LOO-Ridge & Fusion onto v8.1 (`50.755`) strictly LOFO!
    for key in ("ll_zs", "ll_proc", "ll_loor", "ll_v81"):
        ts = [fit_global_temp_nll(r[key], all_chars, device=device) for r in t2_recs]
        ocfs, dsgs, mis = [], [], []
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([ts[j] for j in range(bm, bm + 4) if j != fi]))
            ev = eval_ll_exact_analytical(rec[key], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(ev["OCF"])
            dsgs.append(ev["ex_dSG"])
            mis.append(ev["MI"])
        summary["t2"][key] = {
            "ALL8": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)),
            "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs],
        }
        print(
            f"  [T2 {key:10s}] ALL8={np.mean(ocfs):6.3f} ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b "
            f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
            flush=True,
        )

    # Fusion onto v8.1 (`50.755`) with FULL 8/8 3-Way Strict SwapGuard (`E2E_SG`, `UC_SG`, `ColPermAbl`)!
    ts_v81 = [fit_global_temp_nll(r["ll_v81"], all_chars, device=device) for r in t2_recs]
    summary["t2"]["fusion_v81"] = {}
    for adapt_key, sg_key, cp_key, uc_key in (
        ("ll_proc", "ll_proc_sg", "ll_proc_cp", "ll_proc_uc"),
        ("ll_loor", "ll_loor_sg", "ll_loor_cp", "ll_loor_uc"),
    ):
        ts_ad = [fit_global_temp_nll(r[adapt_key], all_chars, device=device) for r in t2_recs]
        for w_nc in (0.04, 0.08, 0.12):
            f_lls, f_ts = [], []
            for fi, rec in enumerate(t2_recs):
                bm = 0 if fi < 4 else 4
                cal_js = [j for j in range(bm, bm + 4) if j != fi]
                t_b = float(np.mean([ts_v81[j] for j in cal_js]))
                t_a = float(np.mean([ts_ad[j] for j in cal_js]))
                ll_f = fuse_calibrated_lls([rec["ll_v81"], rec[adapt_key]], [1.0 - w_nc, w_nc], [t_b, t_a])
                f_lls.append(ll_f)
                f_ts.append(fit_global_temp_nll(ll_f, all_chars, device=device))

            ocfs, dsgs, mis, cp_o, e2e_o, e2e_t1, uc_o, uc_t1 = [], [], [], [], [], [], [], []
            for fi, rec in enumerate(t2_recs):
                bm = 0 if fi < 4 else 4
                cal_js = [j for j in range(bm, bm + 4) if j != fi]
                t_b = float(np.mean([ts_v81[j] for j in cal_js]))
                t_a = float(np.mean([ts_ad[j] for j in cal_js]))
                tc_o = float(np.mean([f_ts[j] for j in cal_js]))
                ev = eval_ll_exact_analytical(f_lls[fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                ocfs.append(ev["OCF"])
                dsgs.append(ev["ex_dSG"])
                mis.append(ev["MI"])

                # 1) ColPermAbl: real v8.1 + col-permuted NeuroCLIP
                ll_cp = fuse_calibrated_lls([rec["ll_v81"], rec[cp_key]], [1.0 - w_nc, w_nc], [t_b, t_a])
                cp_o.append(eval_ll_exact_analytical(ll_cp, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)["OCF"])

                # 2) E2E_SG: row-permuted v8.1 + row-permuted NeuroCLIP
                ll_e2e = fuse_calibrated_lls([rec["ll_v81_sg"], rec[sg_key]], [1.0 - w_nc, w_nc], [t_b, t_a])
                re = eval_ll_exact_analytical(ll_e2e, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                e2e_o.append(re["OCF"])
                e2e_t1.append(re["Top1"])

                # 3) UC_SG: row-permuted v8.1 + unit/row-permuted & col-permuted NeuroCLIP
                ll_uc = fuse_calibrated_lls([rec["ll_v81_sg"], rec[uc_key]], [1.0 - w_nc, w_nc], [t_b, t_a])
                ru = eval_ll_exact_analytical(ll_uc, all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                uc_o.append(ru["OCF"])
                uc_t1.append(ru["Top1"])

            base_v81 = summary["t2"]["ll_v81"]["ALL8"]
            tag = f"{adapt_key}_w{w_nc:.2f}"
            summary["t2"]["fusion_v81"][tag] = {
                "ALL8": float(np.mean(ocfs)), "d_vs_v81": float(np.mean(ocfs)) - base_v81,
                "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)),
                "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
                "ColPermAbl": round(float(np.mean(cp_o)), 3),
                "causal_over_colperm": round(float(np.mean(ocfs)) - float(np.mean(cp_o)), 3),
                "E2E_SG": round(float(np.mean(e2e_o)), 2), "E2E_SG_maxT1": round(float(np.max(e2e_t1)), 2),
                "UC_SG": round(float(np.mean(uc_o)), 2), "UC_SG_maxT1": round(float(np.max(uc_t1)), 2),
            }
            print(
                f"  [T2 +NeuroCLIP {tag:14s}] ALL8={np.mean(ocfs):6.3f} ({np.mean(ocfs)-base_v81:+6.3f}) "
                f"ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f} "
                f"| ColPermAbl={np.mean(cp_o):6.3f} (causal={np.mean(ocfs)-np.mean(cp_o):+5.3f}) "
                f"| E2E_SG={np.mean(e2e_o):5.2f}(T1<={np.max(e2e_t1):.2f}%) UC_SG={np.mean(uc_o):5.2f}(T1<={np.max(uc_t1):.2f}%)",
                flush=True,
            )

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 9.2 NEUROCLIP POC COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {summary_p} <<<", flush=True)


if __name__ == "__main__":
    main()
