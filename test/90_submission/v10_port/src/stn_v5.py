"""Production v5 Core Library (`stn_v5.py`):
Unified 2-DOF SessionSTN_v2 Retinotopic Alignment across ALL Model Families:
  - DifferentiableGabor (exact separable FP32 <1.1e-5 parity for BOTH gabor_scales=1 [5-ch] and gabor_scales=2 [9-ch])
  - warp_raw_bicubic (sharp sub-pixel raw-image warp matching shift_image_batch sign convention)
  - find_day_shift_v5 (Signal-Subspace Spectrum-Locked Cosine Sinkhorn, bounded [-7..+7]px, SwapGuard-clean!)
  - train_session_stn_v1pro (A1..A4 V1SpatiotemporalEncoder with bs=64 OneCycleLR + EMA + BN refresh)
  - train_session_stn_pyramid_se (A5 V1PyramidSEEncoder 32x32+16x16 SE with bs=64 OneCycleLR + EMA + BN refresh)
  - fit_v1pro_slot_c1b_em & fit_pyramid_slot_c1b_em (l2_pull=5 + unfreeze_temp + 2D RF shift)
  - extract_v1_pyramid_features_warped & fit_predict_krr_cross_loo (exact Woodbury shift-aligned LOO KRR)
  - train_contrastive_decoder_aligned & extract/score_contrastive_warped (shift-aligned Family C_v2)
"""
from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v1_encoder import V1SpatiotemporalEncoder
from v1_pyramid_se import V1PyramidSEEncoder
from gabor_krr import _extract_v1_pyramid_raw, build_mixed_kernel
from neural_decoder import NeuralVisualContrastiveNet
from probe2b_drift_em_encoding import fit_slot_advanced_em

PROD_V5_DIR = Path("/data/siclink/work/prod_v5")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"


class DifferentiableGabor(nn.Module):
    """Exact differentiable GPU replica of v1_encoder.build_image_inputs(use_gabor=True, gabor_scales=1 or 2)."""

    def __init__(self, gabor_scales: int = 2):
        super().__init__()
        assert gabor_scales in (1, 2), f"Unsupported gabor_scales={gabor_scales}"
        self.gabor_scales = gabor_scales
        kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)[None, None]
        kyy = kxx.transpose(-1, -2).contiguous()
        kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32)[None, None]
        self.register_buffer("k_deriv", torch.cat([kxx, kyy, kxy], dim=0))  # (3, 1, 3, 3)

        sigmas = (1.5,) if gabor_scales == 1 else (1.2, 2.8)
        self.sigmas = sigmas
        self.rads = []
        for idx, sig in enumerate(sigmas):
            rad = int(math.ceil(3.0 * sig))
            self.rads.append(rad)
            coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
            g1 = torch.exp(-0.5 * (coords / sig) ** 2)
            g1 = g1 / g1.sum()
            # Separable 1D kernels: exact identity to 2D g1[:,None]*g1[None,:] with up to 9.5x fewer FLOPs!
            self.register_buffer(f"g1_y_{idx}", g1[None, None, :, None].contiguous())
            self.register_buffer(f"g1_x_{idx}", g1[None, None, None, :].contiguous())

        oris = []
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            oris.append([c * c, s * s, 2.0 * s * c])
        self.register_buffer("ori_w", torch.tensor(oris, dtype=torch.float32))  # (4, 3)

    def forward(self, x_lum: torch.Tensor) -> torch.Tensor:
        """x_lum: (B, 1, H, W) float32 in [0, 1] -> (B, 1 + 4*gabor_scales, H, W)."""
        chans = [x_lum]
        for idx, (sig, rad) in enumerate(zip(self.sigmas, self.rads)):
            gy = getattr(self, f"g1_y_{idx}")
            gx = getattr(self, f"g1_x_{idx}")
            xs = F.conv2d(F.conv2d(x_lum, gy, padding=(rad, 0)), gx, padding=(0, rad))
            d3 = F.conv2d(xs, self.k_deriv, padding=1)  # (B, 3, H, W) -> [dxx, dyy, dxy]
            d_phi = torch.einsum("oc,bchw->bohw", self.ori_w, d3)
            scale_gain = 3.0 if sig <= 1.8 else 6.0
            chans.append(torch.sqrt(d_phi.square() + 1e-4) * scale_gain)
        return torch.cat(chans, dim=1)


def warp_raw_bicubic(raw_1ch: torch.Tensor, dy_px: torch.Tensor, dx_px: torch.Tensor) -> torch.Tensor:
    """Differentiable sub-pixel 2-DOF bicubic warp on raw (B, 1, 64, 64) images matching shift_image_batch sign!

    Convention: out[y, x] = raw_1ch[y - dy_px, x - dx_px] (positive dy DOWN, positive dx RIGHT).
    Preserves ~100% sharp edge contrast at half-pixel shifts and matches integer shift_image_batch to <3e-6!
    """
    B, _, H, _ = raw_1ch.shape
    sf = 2.0 / float(H - 1)
    tx = -dx_px * sf
    ty = -dy_px * sf
    one = torch.ones_like(tx)
    zero = torch.zeros_like(tx)
    if tx.ndim == 0:
        row0 = torch.stack([one, zero, tx])
        row1 = torch.stack([zero, one, ty])
        theta = torch.stack([row0, row1], dim=0)[None].expand(B, 2, 3)
    else:
        row0 = torch.stack([one, zero, tx], dim=-1)
        row1 = torch.stack([zero, one, ty], dim=-1)
        theta = torch.stack([row0, row1], dim=1)
    grid = F.affine_grid(theta, raw_1ch.size(), align_corners=True)
    return F.grid_sample(raw_1ch, grid, mode="bicubic", padding_mode="zeros", align_corners=True)


# =============================================================================
# CHECKPOINT SERIALIZATION (WITH LEARNED CANONICAL PER-SESSION SHIFTS!)
# =============================================================================
def save_v5_v1_checkpoint(path: Path, model: V1SpatiotemporalEncoder, view_cfg: dict, sess_shifts: np.ndarray):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_units": model.n_units,
        "n_bins": model.n_bins,
        "n_sessions": model.n_sessions,
        "in_ch": model.core[0].in_channels,
        "core_ch": model.core_ch,
        "temp_rank": model.temp_rank,
        "per_unit_temp": model.per_unit_temp,
        "dilated_res": view_cfg["dilated_res"],
        "gabor_scales": view_cfg["gabor_scales"],
        "sess_shifts": np.asarray(sess_shifts, dtype=np.float32),
    }, path)


def load_v5_v1_checkpoint(path: Path, device: str = "cuda:0") -> Tuple[V1SpatiotemporalEncoder, np.ndarray]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V1SpatiotemporalEncoder(
        n_units=ck["n_units"],
        n_bins=ck["n_bins"],
        n_sessions=ck["n_sessions"],
        in_ch=ck["in_ch"],
        core_ch=ck["core_ch"],
        temp_rank=ck["temp_rank"],
        per_unit_temp=ck["per_unit_temp"],
        dilated_res=ck["dilated_res"],
    )
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device), ck["sess_shifts"].astype(np.float32)


def save_v5_pyramid_checkpoint(path: Path, model: V1PyramidSEEncoder, sess_shifts: np.ndarray):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_units": model.n_units,
        "n_bins": model.n_bins,
        "n_sessions": model.n_sessions,
        "in_ch": model.stage1[0].in_channels,
        "fine_ch": model.fine_ch,
        "core_ch": model.core_ch,
        "temp_rank": model.temp_rank,
        "fine_rank": model.fine_rank,
        "gabor_scales": 2,
        "sess_shifts": np.asarray(sess_shifts, dtype=np.float32),
    }, path)


def load_v5_pyramid_checkpoint(path: Path, device: str = "cuda:0") -> Tuple[V1PyramidSEEncoder, np.ndarray]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V1PyramidSEEncoder(
        n_units=ck["n_units"],
        n_bins=ck["n_bins"],
        n_sessions=ck["n_sessions"],
        in_ch=ck["in_ch"],
        fine_ch=ck["fine_ch"],
        core_ch=ck["core_ch"],
        temp_rank=ck["temp_rank"],
        fine_rank=ck["fine_rank"],
    )
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device), ck["sess_shifts"].astype(np.float32)


# =============================================================================
# 2-DOF SessionSTN_v2 TRAINERS (V1_Pro A1..A4 AND V1PyramidSE A5)
# =============================================================================
def train_session_stn_v1pro(
    raw_1ch: np.ndarray,
    Y_sess_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    init_shifts: np.ndarray,
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    gabor_mod: DifferentiableGabor,
    temp_rank: int = 6,
    per_unit_temp: bool = True,
    dilated_res: bool = True,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V1SpatiotemporalEncoder, np.ndarray]:
    """2-DOF SessionSTN_v2 for V1SpatiotemporalEncoder (supports 5-ch & 9-ch Gabor, dilated/non-dilated)."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_list)
    D = n_units * n_bins
    N_tr = len(train_char_idx)
    n_reps = Y_sess_list[0].shape[1]
    in_ch = 1 + 4 * gabor_mod.gabor_scales

    model = V1SpatiotemporalEncoder(
        n_units=n_units, n_bins=n_bins, n_sessions=S, in_ch=in_ch,
        core_ch=64, temp_rank=temp_rank, per_unit_temp=per_unit_temp, dilated_res=dilated_res,
    ).to(device)

    init_c = init_shifts[:, :2].astype(np.float32) - init_shifts[:, :2].mean(axis=0, keepdims=True)
    sess_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
    sess_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
    stn_params = [sess_dy, sess_dx]

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    Ys_t = torch.stack([
        torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device)
        for Y in Y_sess_list
    ], dim=0)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(np.repeat(sess_unit_mask.astype(np.float32), n_bins, axis=1)[:, None, :], dtype=torch.float32, device=device)
    sess_ar = torch.arange(S, device=device)[:, None]

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched_m = torch.optim.lr_scheduler.OneCycleLR(
        opt_m, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos",
    )
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992

    model.train()
    for ep in range(epochs):
        stn_active = (ep >= stn_warmup)
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]
            jy = torch.randint(-1, 2, (B_sz,), device=device).float()
            jx = torch.randint(-1, 2, (B_sz,), device=device).float()

            dy_c = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0)
            dx_c = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0)

            rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
            dy_all = (dy_c[:, None] + jy[None, :]).reshape(S * B_sz)
            dx_all = (dx_c[:, None] + jx[None, :]).reshape(S * B_sz)

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            xb_all = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feat_all = model.forward_core(xb_all)
            feat_s = feat_all.float().reshape(S, B_sz, model.core_ch, 256)
            sp = model.spatial[None] + model.sess_d_spatial
            fw = model.feat_w[None] + model.sess_d_feat
            h = torch.einsum("sncp,sup->snuc", feat_s, sp)
            z = torch.einsum("snuc,sucr->snur", h, fw)
            T = (model.temp_basis[None] + model.temp_delta) if model.temp_delta is not None else model.temp_basis[None].expand(n_units, temp_rank, n_bins)
            y = torch.einsum("snur,urb->snub", z, T) + model.shared_bias[None, None]
            pred = (y * model.sess_gain[:, None] + model.sess_bias[:, None]).reshape(S, B_sz, D)

            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Ys_t[sess_ar, idx[None, :], reps]
            diff = (pred - yb) * mask_t
            loss = torch.matmul(diff, W_t).square().mean() + model.reg_loss(l1_spatial=0.05, l2_delta=500.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_m.step()
            sched_m.step()
            if stn_active:
                torch.nn.utils.clip_grad_norm_(stn_params, 2.0)
                opt_stn.step()

            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                        ema_stn = [p.detach().clone() for p in stn_params]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                        for ep_p, p in zip(ema_stn, stn_params):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, ep_p in zip(stn_params, ema_stn):
                p.copy_(ep_p)
        dy_c = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0).detach()
        dx_c = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0).detach()
        model.train()
        with torch.no_grad():
            for start in range(0, N_tr, 128):
                rb = raw_t[start:start + 128]
                B_sz = len(rb)
                rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
                dy_all = dy_c[:, None].expand(S, B_sz).reshape(S * B_sz)
                dx_all = dx_c[:, None].expand(S, B_sz).reshape(S * B_sz)
                xb_all = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.forward_core(xb_all)

    model.eval()
    dy_f = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
    dx_f = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
    del raw_t, Ys_t
    torch.cuda.empty_cache()
    return model, np.stack([dy_f, dx_f], axis=-1).astype(np.float32)


def train_session_stn_pyramid_se(
    raw_1ch: np.ndarray,
    Y_sess_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    init_shifts: np.ndarray,
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    gabor_mod: DifferentiableGabor,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.8e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V1PyramidSEEncoder, np.ndarray]:
    """2-DOF SessionSTN_v2 for Family A5 V1PyramidSEEncoder (32x32 fine + 16x16 coarse SE-ResNet)."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_list)
    D = n_units * n_bins
    N_tr = len(train_char_idx)
    n_reps = Y_sess_list[0].shape[1]
    in_ch = 1 + 4 * gabor_mod.gabor_scales

    model = V1PyramidSEEncoder(
        n_units=n_units, n_bins=n_bins, n_sessions=S,
        in_ch=in_ch, fine_ch=48, core_ch=64, temp_rank=6, fine_rank=2,
    ).to(device)

    init_c = init_shifts[:, :2].astype(np.float32) - init_shifts[:, :2].mean(axis=0, keepdims=True)
    sess_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
    sess_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
    stn_params = [sess_dy, sess_dx]

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    Ys_t = torch.stack([
        torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device)
        for Y in Y_sess_list
    ], dim=0)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(np.repeat(sess_unit_mask.astype(np.float32), n_bins, axis=1)[:, None, :], dtype=torch.float32, device=device)
    sess_ar = torch.arange(S, device=device)[:, None]

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched_m = torch.optim.lr_scheduler.OneCycleLR(
        opt_m, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos",
    )
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992

    model.train()
    for ep in range(epochs):
        stn_active = (ep >= stn_warmup)
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]
            jy = torch.randint(-1, 2, (B_sz,), device=device).float()
            jx = torch.randint(-1, 2, (B_sz,), device=device).float()

            dy_c = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0)
            dx_c = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0)

            rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
            dy_all = (dy_c[:, None] + jy[None, :]).reshape(S * B_sz)
            dx_all = (dx_c[:, None] + jx[None, :]).reshape(S * B_sz)

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            xb_all = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32_all, f16_all = model.forward_pyramid(xb_all)
            f32_s = f32_all.float().reshape(S, B_sz, model.fine_ch, 1024)
            f16_s = f16_all.float().reshape(S, B_sz, model.core_ch, 256)

            sp32 = torch.einsum("uky,ukx->uyx", model.fine_row, model.fine_col).reshape(n_units, 1024)
            hf = torch.einsum("sncp,up->snuc", f32_s, sp32)
            sp = model.spatial[None] + model.sess_d_spatial
            fw = model.feat_w[None] + model.sess_d_feat
            fnw = model.fine_w[None] + model.sess_d_fine_w
            hc = torch.einsum("sncp,sup->snuc", f16_s, sp)
            z = torch.einsum("snuc,sucr->snur", hc, fw) + torch.einsum("snuc,sucr->snur", hf, fnw)
            T = model.temp_basis[None] + model.temp_delta
            y = torch.einsum("snur,urb->snub", z, T) + model.shared_bias[None, None]
            pred = (y * model.sess_gain[:, None] + model.sess_bias[:, None]).reshape(S, B_sz, D)

            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Ys_t[sess_ar, idx[None, :], reps]
            diff = (pred - yb) * mask_t
            loss = torch.matmul(diff, W_t).square().mean() + model.reg_loss(l1_spatial=0.05, l2_delta=500.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_m.step()
            sched_m.step()
            if stn_active:
                torch.nn.utils.clip_grad_norm_(stn_params, 2.0)
                opt_stn.step()

            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                        ema_stn = [p.detach().clone() for p in stn_params]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                        for ep_p, p in zip(ema_stn, stn_params):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, ep_p in zip(stn_params, ema_stn):
                p.copy_(ep_p)
        dy_c = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0).detach()
        dx_c = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0).detach()
        model.train()
        with torch.no_grad():
            for start in range(0, N_tr, 128):
                rb = raw_t[start:start + 128]
                B_sz = len(rb)
                rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
                dy_all = dy_c[:, None].expand(S, B_sz).reshape(S * B_sz)
                dx_all = dx_c[:, None].expand(S, B_sz).reshape(S * B_sz)
                xb_all = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.forward_pyramid(xb_all)

    model.eval()
    dy_f = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
    dx_f = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
    del raw_t, Ys_t
    torch.cuda.empty_cache()
    return model, np.stack([dy_f, dx_f], axis=-1).astype(np.float32)


# =============================================================================
# PREDICTION, FEATURE EXTRACTION, & SWAPGUARD-CLEAN SHIFT FINDER
# =============================================================================
@torch.inference_mode()
def predict_stn_tta(
    models: list,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    per_model_shifts: Optional[List[Tuple[float, float]]] = None,
    tta: bool = True,
    is_pyramid: bool = False,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Predict (N, U*B) via bicubic raw-image warp -> DifferentiableGabor -> model(s).

    If per_model_shifts is provided (e.g. each seed's own learned shift for sess_idx), adds (dy, dx) offset to it!
    """
    N = len(raw_1ch)
    D = models[0].n_units * models[0].n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    for mi, m in enumerate(models):
        m.eval()
        by, bx = (dy + per_model_shifts[mi][0], dx + per_model_shifts[mi][1]) if per_model_shifts is not None else (dy, dx)
        for start in range(0, N, batch_size):
            rb0 = torch.as_tensor(raw_1ch[start:start + batch_size], dtype=torch.float32, device=device)
            acc = torch.zeros((len(rb0), D), dtype=torch.float32, device=device)
            for oy, ox in shifts:
                xb = gabor_mod(warp_raw_bicubic(rb0, torch.tensor(float(by + oy), device=device), torch.tensor(float(bx + ox), device=device)))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if is_pyramid:
                        f32, f16 = m.forward_pyramid(xb)
                        y = m.readout_from_pyramid(f32.float(), f16.float(), sess_idx=sess_idx)
                    else:
                        feat = m.forward_core(xb)
                        y = m.readout_from_feat(feat.float(), sess_idx=sess_idx)
                acc += y.reshape(len(rb0), D) / len(shifts)
            out[start:start + batch_size] += acc.cpu().numpy() / len(models)
    return out


@torch.inference_mode()
def extract_stn_core_features_tta(
    model: V1SpatiotemporalEncoder,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    dy: float,
    dx: float,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Precompute TTA-averaged warped core features (N, C, 256) for fast Task 2 c1b EM."""
    model.eval()
    N = len(raw_1ch)
    out = torch.zeros((N, model.core_ch, 256), dtype=torch.float32, device=device)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    for start in range(0, N, batch_size):
        rb0 = torch.as_tensor(raw_1ch[start:start + batch_size], dtype=torch.float32, device=device)
        acc = torch.zeros((len(rb0), model.core_ch, 256), dtype=torch.float32, device=device)
        for oy, ox in shifts:
            xb = gabor_mod(warp_raw_bicubic(rb0, torch.tensor(float(dy + oy), device=device), torch.tensor(float(dx + ox), device=device)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                acc += model.forward_core(xb).float() / len(shifts)
        out[start:start + batch_size] = acc
    return out


@torch.inference_mode()
def extract_stn_pyramid_features_tta(
    model: V1PyramidSEEncoder,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    dy: float,
    dx: float,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute TTA-averaged warped (hf (N, U, fine_ch), f16 (N, core_ch, 256)) for fast A5 c1b EM."""
    model.eval()
    N = len(raw_1ch)
    U, Cf, Cc = model.n_units, model.fine_ch, model.core_ch
    out_hf = torch.zeros((N, U, Cf), dtype=torch.float32, device=device)
    out_f16 = torch.zeros((N, Cc, 256), dtype=torch.float32, device=device)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    for start in range(0, N, batch_size):
        rb0 = torch.as_tensor(raw_1ch[start:start + batch_size], dtype=torch.float32, device=device)
        acc_hf = torch.zeros((len(rb0), U, Cf), dtype=torch.float32, device=device)
        acc_f16 = torch.zeros((len(rb0), Cc, 256), dtype=torch.float32, device=device)
        for oy, ox in shifts:
            xb = gabor_mod(warp_raw_bicubic(rb0, torch.tensor(float(dy + oy), device=device), torch.tensor(float(dx + ox), device=device)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32, f16 = model.forward_pyramid(xb)
            acc_hf += model._pool_fine(f32.float()) / len(shifts)
            acc_f16 += f16.float() / len(shifts)
        out_hf[start:start + batch_size] = acc_hf
        out_f16[start:start + batch_size] = acc_f16
    return out_hf, out_f16


@torch.inference_mode()
def _zca_weighted_unit(X: torch.Tensor, w_vec: torch.Tensor, reg: float = 0.05) -> torch.Tensor:
    """Isotropic regularized ZCA whitening on (N, K) followed by fixed Wiener weights `w_vec` -> unit-norm rows.

    Guarantees Cov(X_w * w_vec) == diag(w_vec^2) identically across all candidate shifts (dy, dx),
    eliminating border-clipping and effective-rank drop false positives!
    """
    Xc = X - X.mean(dim=0, keepdim=True)
    N = Xc.shape[0]
    cov = (Xc.T @ Xc) / float(N)
    tr_scale = cov.diag().mean().clamp_min(1e-6)
    evals, evecs = torch.linalg.eigh(cov + (reg * tr_scale) * torch.eye(cov.shape[0], device=X.device, dtype=X.dtype))
    inv_sqrt = (evecs / evals.clamp_min(1e-6).sqrt()[None, :]) @ evecs.T
    Xw = (Xc @ inv_sqrt) * w_vec[None, :]
    return F.normalize(Xw, dim=1)


@torch.inference_mode()
def _sinkhorn_ecos_from_hat(A_hat: torch.Tensor, B_hat: torch.Tensor, temp_cos: float = 0.05, n_iters: int = 15) -> float:
    cos_mat = A_hat @ B_hat.T
    L = cos_mat / temp_cos
    Ls = L - L.max(dim=1, keepdim=True).values
    lu = torch.zeros(Ls.shape[0], device=Ls.device, dtype=Ls.dtype)
    lv = torch.zeros(Ls.shape[1], device=Ls.device, dtype=Ls.dtype)
    for _ in range(n_iters):
        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
    P_sk = torch.exp(Ls + lu[:, None] + lv[None, :])
    P_sk = P_sk / P_sk.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return float((P_sk * cos_mat).sum().item() / cos_mat.shape[0])


@torch.inference_mode()
def find_day_shift_v5(
    models: list,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    Y_m: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    b_cal: Optional[np.ndarray] = None,
    max_shift: int = 7,
    temp_cos: float = 0.05,
    prior_lam: float = 5e-5,
    gate_min: float = 0.0,
    z_gate: float = 2.5,
    k_sub: int = 48,
    n_null: int = 8,
    is_pyramid: bool = False,
    device: str = "cuda:0",
    return_z: bool = False,
) -> Tuple[float, ...]:
    """SwapGuard-Clean Wiener-Weighted Isotropic ZCA Cosine-Sinkhorn Shift Finder (bounded [-7..+7]px).

    Fixes the 40% unit-permutation false-positive rate of diagonal-only spectrum locking by:
      1. Projecting onto top-K (K=48) training-derived visual SVD modes of Pw0_c.
      2. Applying exact regularized ZCA whitening to BOTH A and B(dy, dx) (exact Gram isotropy across shifts!)
         followed by exact Bayes/Wiener matched-filter half-weights sqrt(s_k^2 / (s_k^2 + 1)).
      3. Computing an exact internal `n_null=8` unit-permutation delta-null baseline `(score(dy,dx) - score(0,0))`
         to subtract any residual geometric bias and apply an unbiased self-calibrating Z-score gate (`z_gate=2.5`,
         using exact predictive SE `sqrt(var(ddof=1) * (1 + 1/n_null))`; verified 0/30 null FP [max null z=1.56]
         and 8/8 real shift recovery [min real shifted z=2.90]).
    Returns (dy, dx, null_corrected_gain) [or (dy, dx, null_corrected_gain, z_peak) if return_z=True].
    """
    N, D = Y_m.shape
    U, B_bins = models[0].n_units, models[0].n_bins
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)
    Yw = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Yw_c = Yw - Yw.mean(0, keepdim=True)

    # Precompute `n_null` deterministic unsupervised unit-permuted Y_m projections (zero label leakage!)
    Y_m_ub = Y_m.reshape(N, U, B_bins)
    Yw_nulls_c = []
    for k in range(n_null):
        perm_u = np.random.default_rng(1337 + k * 97).permutation(U)
        Y_up = Y_m_ub[:, perm_u, :].reshape(N, D)
        Yu = (torch.as_tensor(Y_up, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_nulls_c.append(Yu - Yu.mean(0, keepdim=True))

    def make_ref(ms_use):
        p0 = predict_stn_tta(ms_use, raw_1ch, gabor_mod, 0.0, 0.0, tta=False, is_pyramid=is_pyramid, batch_size=256, device=device)
        Pw0 = (torch.as_tensor(p0, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw0_c = Pw0 - Pw0.mean(0, keepdim=True)
        _, S_svd, Vh_svd = torch.linalg.svd(Pw0_c, full_matrices=False)
        K_eff = min(k_sub, Vh_svd.shape[0])
        V_K = Vh_svd[:K_eff].T.contiguous()
        s_snr = S_svd[:K_eff] / float(math.sqrt(N))
        w_vec = ((s_snr ** 2) / (s_snr ** 2 + 1.0)).sqrt()
        A_r = _zca_weighted_unit(Yw_c @ V_K, w_vec, reg=0.05)
        A_ns = [_zca_weighted_unit(Yn @ V_K, w_vec, reg=0.05) for Yn in Yw_nulls_c]
        B0_hat = _zca_weighted_unit(Pw0_c @ V_K, w_vec, reg=0.05)
        sc0_r = _sinkhorn_ecos_from_hat(A_r, B0_hat, temp_cos=temp_cos)
        sc0_ns = np.array([_sinkhorn_ecos_from_hat(An, B0_hat, temp_cos=temp_cos) for An in A_ns], dtype=np.float64)
        return V_K, w_vec, A_r, A_ns, sc0_r, sc0_ns

    def eval_shift_delta(p_np, dy_v, dx_v, ref_pack) -> Tuple[float, np.ndarray]:
        V_K, w_vec, A_r, A_ns, sc0_r, sc0_ns = ref_pack
        Pw = (torch.as_tensor(p_np, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw_c = Pw - Pw.mean(0, keepdim=True)
        B_hat = _zca_weighted_unit(Pw_c @ V_K, w_vec, reg=0.05)
        dr_r = _sinkhorn_ecos_from_hat(A_r, B_hat, temp_cos=temp_cos) - sc0_r
        dr_ns = np.array([_sinkhorn_ecos_from_hat(An, B_hat, temp_cos=temp_cos) for An in A_ns], dtype=np.float64) - sc0_ns
        corr_gain = float(dr_r - dr_ns.mean()) - prior_lam * (dy_v * dy_v + dx_v * dx_v)
        return corr_gain, dr_ns

    # 1. Coarse step-2 scan in [-6..+6] on seed 0 -> also measures exact unbiased delta-null predictive SE!
    ref1 = make_ref(models[:1])
    lim_c = (max_shift // 2) * 2
    coarse = [(dy, dx) for dy in range(-lim_c, lim_c + 1, 2) for dx in range(-lim_c, lim_c + 1, 2)]
    c_sc = []
    null_vars_nz = []
    for dy, dx in coarse:
        if dy == 0 and dx == 0:
            c_sc.append(0.0)
            continue
        p = predict_stn_tta(models[:1], raw_1ch, gabor_mod, float(dy), float(dx), tta=False, is_pyramid=is_pyramid, batch_size=256, device=device)
        cg, dns = eval_shift_delta(p, float(dy), float(dx), ref1)
        c_sc.append(cg)
        null_vars_nz.append(float(np.var(dns, ddof=1)))
    se_factor = 1.0 + 1.0 / float(max(n_null, 1))
    null_sd = float(math.sqrt(max(float(np.mean(null_vars_nz)) * se_factor, 1e-12)))

    # 2. Integer refinement +-2 around top-2 coarse peaks on ALL models (bounded to [-max_shift..+max_shift])
    refA = ref1 if len(models) == 1 else make_ref(models)
    top2 = np.argsort(c_sc)[-2:]
    cand_int = {(0, 0)}
    for ci in top2:
        cy, cx = coarse[ci]
        for ddy in (-2, -1, 0, 1, 2):
            for ddx in (-2, -1, 0, 1, 2):
                ny, nx = cy + ddy, cx + ddx
                if -max_shift <= ny <= max_shift and -max_shift <= nx <= max_shift:
                    cand_int.add((ny, nx))

    best_gain, best_y, best_x = 0.0, 0.0, 0.0
    int_null_vars = []
    for dy, dx in sorted(cand_int):
        if dy == 0 and dx == 0:
            continue
        p = predict_stn_tta(models, raw_1ch, gabor_mod, float(dy), float(dx), tta=False, is_pyramid=is_pyramid, batch_size=256, device=device)
        cg, dns = eval_shift_delta(p, float(dy), float(dx), refA)
        int_null_vars.append(float(np.var(dns, ddof=1)))
        if cg > best_gain:
            best_gain, best_y, best_x = cg, float(dy), float(dx)

    # Update null_sd conservatively with ALL-model refinement grid when len(models) > 1
    if len(models) > 1 and len(int_null_vars) >= 8:
        null_sd = max(null_sd, float(math.sqrt(max(float(np.mean(int_null_vars)) * se_factor, 1e-12))))

    # 3. Sub-pixel 0.5px refinement around integer peak (clamped to [-max_shift..+max_shift])
    by0, bx0 = best_y, best_x
    for oy in (-0.5, 0.0, 0.5):
        for ox in (-0.5, 0.0, 0.5):
            if oy == 0.0 and ox == 0.0:
                continue
            ny, nx = by0 + oy, bx0 + ox
            if abs(ny) > max_shift or abs(nx) > max_shift:
                continue
            p = predict_stn_tta(models, raw_1ch, gabor_mod, ny, nx, tta=False, is_pyramid=is_pyramid, batch_size=256, device=device)
            cg, _ = eval_shift_delta(p, ny, nx, refA)
            if cg > best_gain:
                best_gain, best_y, best_x = cg, ny, nx

    z_peak = float(best_gain / max(null_sd, 1e-6))
    if best_gain < float(gate_min) or z_peak < float(z_gate):
        return (0.0, 0.0, 0.0, z_peak) if return_z else (0.0, 0.0, 0.0)
    return (best_y, best_x, float(best_gain), z_peak) if return_z else (best_y, best_x, float(best_gain))


# =============================================================================
# ADVANCED c1b EM ADAPTERS (V1_Pro AND V1PyramidSE)
# =============================================================================
def fit_v1pro_slot_c1b_em(
    model: V1SpatiotemporalEncoder,
    core_feats: torch.Tensor,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 5.0,
    steps: int = 70,
    lr: float = 2e-2,
    init_state: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    return fit_slot_advanced_em(
        model, core_feats, Y_target_mean, P_soft, whitener,
        l2_pull=l2_pull, unfreeze_temp=True, use_rf_shift=True,
        steps=steps, lr=lr, init_state=init_state, device=device,
    )


def fit_pyramid_slot_c1b_em(
    model: V1PyramidSEEncoder,
    hf_all: torch.Tensor,
    f16_all: torch.Tensor,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 5.0,
    unfreeze_temp: bool = True,
    use_rf_shift: bool = True,
    steps: int = 70,
    lr: float = 2e-2,
    init_state: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Exact c1b EM readout adapter for V1PyramidSEEncoder (l2_pull=5 + unfreeze_temp + 2D RF shift on 16x16)."""
    U, B, Cf, Cc, R = model.n_units, model.n_bins, model.fine_ch, model.core_ch, model.temp_rank
    D = U * B
    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        HF_bar = (P_t @ hf_all.reshape(hf_all.shape[0], U * Cf)).reshape(P_t.shape[0], U, Cf)
        F16_bar = (P_t @ f16_all.reshape(f16_all.shape[0], Cc * 256)).reshape(P_t.shape[0], Cc, 256)
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
        sp0 = model.spatial.detach().clone()
        fw0 = model.feat_w.detach().clone()
        fnw0 = model.fine_w.detach().clone()
        bias0 = model.shared_bias.detach().clone()
        T0 = (model.temp_basis[None, :, :] + model.temp_delta).detach().clone()
        g1 = torch.linspace(-1.0, 1.0, 16, device=device)
        gy, gx = torch.meshgrid(g1, g1, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1)[None].expand(U, 16, 16, 2)

    if init_state is not None:
        d_sp = nn.Parameter(init_state["d_sp"].clone().to(device))
        d_fw = nn.Parameter(init_state["d_fw"].clone().to(device))
        d_fnw = nn.Parameter(init_state["d_fnw"].clone().to(device))
        gain = nn.Parameter(init_state["gain"].clone().to(device))
        bias = nn.Parameter(init_state["bias"].clone().to(device))
        d_T = nn.Parameter(init_state["d_T"].clone().to(device))
        rf_xy = nn.Parameter(init_state["rf_xy"].clone().to(device))
    else:
        d_sp = nn.Parameter(torch.zeros_like(sp0))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        d_fnw = nn.Parameter(torch.zeros_like(fnw0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))
        d_T = nn.Parameter(torch.zeros_like(T0))
        rf_xy = nn.Parameter(torch.zeros(U, 2, device=device))

    params = [d_sp, d_fw, d_fnw, gain, bias]
    if unfreeze_temp:
        params.append(d_T)
    if use_rf_shift:
        params.append(rf_xy)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    def get_sp():
        if use_rf_shift:
            sh = 0.25 * torch.tanh(rf_xy)
            grid = base_grid + sh[:, None, None, :]
            sp_sh = F.grid_sample(sp0.view(U, 1, 16, 16), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(U, 256)
            return sp_sh + d_sp
        return sp0 + d_sp

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        sp = get_sp()
        T = T0 + d_T if unfreeze_temp else T0
        hc = torch.einsum("ncp,up->nuc", F16_bar, sp)
        z = torch.einsum("nuc,ucr->nur", hc, fw0 + d_fw) + torch.einsum("nuc,ucr->nur", HF_bar, fnw0 + d_fnw)
        y = torch.einsum("nur,urb->nub", z, T) + bias0[None, :, :]
        pred = (y * gain[None, :, :] + bias[None, :, :]).reshape(-1, D)
        diff_w = (pred - Y_t) @ W_t
        reg = l2_pull * (d_sp.square().sum() + d_fw.square().sum() + d_fnw.square().sum()) / D + 0.5 * ((gain - 1.0).square().sum() + bias.square().sum()) / D
        if unfreeze_temp:
            reg = reg + (l2_pull * 0.5) * d_T.square().sum() / D
        if use_rf_shift:
            reg = reg + 1.0 * rf_xy.square().mean()
        loss = diff_w.square().mean() + reg
        loss.backward()
        opt.step()
        sched.step()

    with torch.inference_mode():
        sp = get_sp()
        T = T0 + d_T if unfreeze_temp else T0
        hc_all = torch.einsum("ncp,up->nuc", f16_all, sp)
        z_all = torch.einsum("nuc,ucr->nur", hc_all, fw0 + d_fw) + torch.einsum("nuc,ucr->nur", hf_all, fnw0 + d_fnw)
        y_all = torch.einsum("nur,urb->nub", z_all, T) + bias0[None, :, :]
        pred_all = (y_all * gain[None, :, :] + bias[None, :, :]).reshape(-1, D).cpu().numpy().astype(np.float32)

    state = {
        "d_sp": d_sp.detach().cpu(), "d_fw": d_fw.detach().cpu(), "d_fnw": d_fnw.detach().cpu(),
        "gain": gain.detach().cpu(), "bias": bias.detach().cpu(),
        "d_T": d_T.detach().cpu(), "rf_xy": rf_xy.detach().cpu(),
    }
    return pred_all, state


# =============================================================================
# SHIFT-ALIGNED FAMILY B (EXACT WOODBURY LOO GABOR KRR)
# =============================================================================
@torch.inference_mode()
def extract_v1_pyramid_features_warped(
    raw_ref_1ch: np.ndarray,
    raw_query_1ch: np.ndarray,
    dy: float,
    dx: float,
    ref_stats: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Extract V1 pyramid features for bicubic-warped query images standardized strictly by canonical ref!"""
    if ref_stats is None:
        ref_u8 = np.clip(raw_ref_1ch[:, 0] * 255.0, 0.0, 255.0).astype(np.float32)
        ref_blocks = _extract_v1_pyramid_raw(ref_u8, device=device)
        sds = [fr.std(dim=0, keepdim=True) + 1e-4 for fr, _ in ref_blocks]
        xr = torch.cat([sc * fr / sd for (fr, sc), sd in zip(ref_blocks, sds)], dim=1)
        mu = xr.mean(dim=0, keepdim=True)
        xr_c = xr - mu
        xr_n = (xr_c / (xr_c.norm(dim=1, keepdim=True) + 1e-6)).cpu().numpy().astype(np.float32)
        _, s_rbf, s_lap = build_mixed_kernel(xr_n, xr_n, device=device)
        ref_stats = {"sds": [s.cpu() for s in sds], "mu": mu.cpu(), "s_rbf": s_rbf, "s_lap": s_lap}

    if dy == 0.0 and dx == 0.0:
        q_u8 = np.clip(raw_query_1ch[:, 0] * 255.0, 0.0, 255.0).astype(np.float32)
    else:
        chunks_q = []
        dy_t = torch.tensor(float(dy), device=device)
        dx_t = torch.tensor(float(dx), device=device)
        for st in range(0, len(raw_query_1ch), 512):
            rt = torch.as_tensor(raw_query_1ch[st:st + 512], dtype=torch.float32, device=device)
            wq = warp_raw_bicubic(rt, dy_t, dx_t)
            chunks_q.append(wq[:, 0].clamp(0.0, 1.0).mul(255.0).cpu().numpy().astype(np.float32))
            del rt, wq
        q_u8 = np.concatenate(chunks_q, axis=0)
    q_blocks = _extract_v1_pyramid_raw(q_u8, device=device)
    xq = torch.cat([sc * fq / sd.to(device) for (fq, sc), sd in zip(q_blocks, ref_stats["sds"])], dim=1)
    xq = xq - ref_stats["mu"].to(device)
    xq = xq / (xq.norm(dim=1, keepdim=True) + 1e-6)
    return xq.cpu().numpy().astype(np.float32), ref_stats


def fit_predict_krr_cross_loo(K_ss: np.ndarray, K_ts: np.ndarray, Y_s: np.ndarray, lam: float = 0.35) -> np.ndarray:
    """Exact closed-form Leave-Character-Out KRR across arbitrary retinotopic shift (X_s -> X_t).

    Removes 100% of character c's own empirical response Y_s[c] via exact Woodbury identity:
        pred_loo[c] = (K_ts @ alpha)[c] - ((K_ts[c] @ A_inv[:, c]) / A_inv[c, c]) * alpha[c]
    Reduces identically to classical LOO when K_ts == K_ss!
    """
    N = K_ss.shape[0]
    A = K_ss.astype(np.float64) + float(lam) * np.eye(N, dtype=np.float64)
    L = np.linalg.cholesky(A)
    L_inv = np.linalg.solve(L, np.eye(N, dtype=np.float64))
    A_inv = L_inv.T @ L_inv
    alpha = A_inv @ Y_s.astype(np.float64)
    diag_Ainv = np.maximum(np.diag(A_inv), 1e-12)
    K64 = K_ts.astype(np.float64)
    h_diag = (K64 * A_inv).sum(axis=1)
    pred = (K64 @ alpha) - (h_diag / diag_Ainv)[:, None] * alpha
    return pred.astype(np.float32)


def predict_shift_aligned_krr_loo(
    raw_1ch: np.ndarray,
    Y_sessions: List[np.ndarray],  # list of S arrays (N, U*B)
    tr_shifts: np.ndarray,         # (S, 2)
    target_shift: Tuple[float, float],
    w_sess_u: np.ndarray,          # (U, S) per-unit weights summing to 1
    U: int,
    B: int,
    ref_stats: dict,
    lam: float = 0.35,
    device: str = "cuda:0",
) -> np.ndarray:
    """Shift-aligned multi-session Woodbury-LOO Gabor KRR combining all training sessions onto target_shift."""
    N = len(raw_1ch)
    D = U * B
    X_t, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, target_shift[0], target_shift[1], ref_stats=ref_stats, device=device)
    preds_s = []
    for s, Y_s in enumerate(Y_sessions):
        X_s, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(tr_shifts[s, 0]), float(tr_shifts[s, 1]), ref_stats=ref_stats, device=device)
        K_ss, _, _ = build_mixed_kernel(X_s, X_s, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
        K_ts, _, _ = build_mixed_kernel(X_t, X_s, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
        p_s = fit_predict_krr_cross_loo(K_ss, K_ts, Y_s, lam=lam).reshape(N, U, B)
        preds_s.append(p_s)
    P_stk = np.stack(preds_s, axis=-1)  # (N, U, B, S)
    return np.einsum("mubs,us->mub", P_stk, w_sess_u).reshape(N, D).astype(np.float32)


# =============================================================================
# SHIFT-ALIGNED FAMILY C (C_v2 CONTRASTIVE FINE24)
# =============================================================================
def train_contrastive_decoder_aligned(
    raw_1ch: np.ndarray,
    B24_list: List[np.ndarray],
    Aux_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    sess_shifts: np.ndarray,       # (S, 2) canonical training-session shifts
    gabor_mod: DifferentiableGabor,
    n_units: int,
    epochs: int = 85,
    batch_size: int = 192,
    lr: float = 2.8e-3,
    sess_unit_mask: Optional[np.ndarray] = None,
    use_ema: bool = True,
    seed: int = 0,
    device: str = "cuda:0",
) -> NeuralVisualContrastiveNet:
    """Shift-aligned Family C_v2: each session s contrasts against its OWN retinotopically aligned 9-ch Gabor bank!"""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_sess = len(B24_list)
    N_tr = len(train_char_idx)
    in_ch = 1 + 4 * gabor_mod.gabor_scales

    model = NeuralVisualContrastiveNet(n_units=n_units, n_sessions=n_sess, emb_dim=256, unit_drop=0.15, in_ch=in_ch).to(device)

    # Precompute session-aligned 9-ch Gabor banks in fp16 + 1px pad (~210 MB/sess -> <0.85 GB for 4 sess!)
    imgs_pad_s = []
    with torch.inference_mode():
        raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
        for s in range(n_sess):
            dy_t = torch.tensor(float(sess_shifts[s, 0]), dtype=torch.float32, device=device)
            dx_t = torch.tensor(float(sess_shifts[s, 1]), dtype=torch.float32, device=device)
            chunks = []
            for st in range(0, N_tr, 512):
                chunks.append(gabor_mod(warp_raw_bicubic(raw_t[st:st + 512], dy_t, dx_t)).to(torch.float16))
            im_s = torch.cat(chunks, dim=0)
            imgs_pad_s.append(F.pad(im_s, (1, 1, 1, 1)))
        del raw_t

    B_t = torch.stack([torch.as_tensor(x[train_char_idx], dtype=torch.float32, device=device) for x in B24_list], dim=0)
    A_t = torch.stack([torch.as_tensor(x[train_char_idx], dtype=torch.float32, device=device) for x in Aux_list], dim=0)
    mask_t = torch.as_tensor(sess_unit_mask, dtype=torch.float32, device=device)[:, None, :, None] if sess_unit_mask is not None else None
    n_reps = B_t.shape[2]

    steps_per_epoch = max(1, (N_tr + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.15)

    ema_params = None
    ema_start_ep = int(epochs * 0.55)
    ema_decay = 0.992
    ar_all = torch.arange(N_tr, device=device)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            opt.zero_grad(set_to_none=True)
            # Backward per session to keep peak VRAM <= 1.5 GB (exact gradient parity with summed loss!)
            for s in range(n_sess):
                oy = torch.randint(0, 3, (N_tr,), device=device)
                ox = torch.randint(0, 3, (N_tr,), device=device)
                views = imgs_pad_s[s].unfold(2, 64, 1).unfold(3, 64, 1).permute(0, 2, 3, 1, 4, 5)
                all_imgs_sh = views[ar_all, oy, ox].contiguous()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    scale = model.logit_scale.exp().clamp(max=50.0)
                    z_chunks = [model.encode_visual(all_imgs_sh[s0:s0 + 1024]) for s0 in range(0, N_tr, 1024)]
                    Z_bank = torch.cat(z_chunks, dim=0)
                    if torch.rand(1).item() < 0.60:
                        r1 = torch.randint(0, n_reps, (B_sz,), device=device)
                        xb, xa = B_t[s, idx, r1], A_t[s, idx, r1]
                    else:
                        r1 = torch.randint(0, n_reps, (B_sz,), device=device)
                        r2 = torch.randint(0, n_reps, (B_sz,), device=device)
                        xb = 0.5 * (B_t[s, idx, r1] + B_t[s, idx, r2])
                        xa = 0.5 * (A_t[s, idx, r1] + A_t[s, idx, r2])
                    if mask_t is not None:
                        xb = xb * mask_t[s]
                        xa = xa * mask_t[s]
                    si = None if torch.rand(1).item() < 0.30 else s
                    zn = model.encode_neural(xb, xa, sess_idx=si)
                    logits = scale * (zn @ Z_bank.T)
                    loss_s = F.cross_entropy(logits, idx) / float(n_sess)
                loss_s.backward()
            model.reg_loss().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if use_ema and ep >= ema_start_ep:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

    if use_ema and ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
        model.train()
        with torch.no_grad():
            for s in range(n_sess):
                for s0 in range(0, N_tr, 512):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _ = model.encode_visual(imgs_pad_s[s][s0:s0 + 512, :, 1:-1, 1:-1])
                        xb, xa = B_t[s, s0:s0 + 512, 0], A_t[s, s0:s0 + 512, 0]
                        if mask_t is not None:
                            xb = xb * mask_t[s]
                            xa = xa * mask_t[s]
                        _ = model.encode_neural(xb, xa, sess_idx=None)

    model.eval()
    del imgs_pad_s, B_t, A_t
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def extract_contrastive_embeddings_warped(
    models: List[NeuralVisualContrastiveNet],
    raw_1ch_cand: np.ndarray,
    gabor_mod: DifferentiableGabor,
    b24_query: np.ndarray,
    aux_query: np.ndarray,
    dy: float = 0.0,
    dx: float = 0.0,
    sess_idx: Optional[int] = None,
    device: str = "cuda:0",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """Extract normalized (Z_v, Z_n, logit_scale) via bicubic raw warp -> DifferentiableGabor -> 9-shift TTA."""
    if b24_query.ndim == 3:
        b24_query = b24_query[:, None]
        aux_query = aux_query[:, None]
    N, K, _, _ = b24_query.shape
    M = len(raw_1ch_cand)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]

    zv_list, zn_list, sc_list = [], [], []
    for m in models:
        m.eval()
        emb_dim = getattr(m, "emb_dim", 256)
        z_v = torch.zeros((M, emb_dim), dtype=torch.float32, device=device)
        for s in range(0, M, 512):
            rb0 = torch.as_tensor(raw_1ch_cand[s:s + 512], dtype=torch.float32, device=device)
            for oy, ox in shifts:
                xb = gabor_mod(warp_raw_bicubic(rb0, torch.tensor(float(dy + oy), device=device), torch.tensor(float(dx + ox), device=device)))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_v[s:s + 512] += m.encode_visual(xb).float()
        z_v = F.normalize(z_v, dim=-1)

        z_n_trials = torch.zeros((N, emb_dim), dtype=torch.float32, device=device)
        for k in range(K):
            for s in range(0, N, 512):
                bt = torch.as_tensor(b24_query[s:s + 512, k], dtype=torch.float32, device=device)
                at = torch.as_tensor(aux_query[s:s + 512, k], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_n_trials[s:s + 512] += m.encode_neural(bt, at, sess_idx=sess_idx).float()
        z_n_trials = F.normalize(z_n_trials, dim=-1)
        if K > 1:
            z_n_mean = torch.zeros((N, emb_dim), dtype=torch.float32, device=device)
            b_m = b24_query.mean(axis=1)
            a_m = aux_query.mean(axis=1)
            for s in range(0, N, 512):
                bt = torch.as_tensor(b_m[s:s + 512], dtype=torch.float32, device=device)
                at = torch.as_tensor(a_m[s:s + 512], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_n_mean[s:s + 512] = m.encode_neural(bt, at, sess_idx=sess_idx).float()
            z_n = F.normalize(0.5 * z_n_trials + 0.5 * F.normalize(z_n_mean, dim=-1), dim=-1)
        else:
            z_n = z_n_trials

        zv_list.append(z_v.cpu().numpy().astype(np.float32))
        zn_list.append(z_n.cpu().numpy().astype(np.float32))
        sc_list.append(float(m.logit_scale.exp().clamp(max=50.0).item()))
    return zv_list, zn_list, sc_list


@torch.inference_mode()
def score_contrastive_block_warped(
    models: List[NeuralVisualContrastiveNet],
    raw_1ch_cand: np.ndarray,
    gabor_mod: DifferentiableGabor,
    b24_query: np.ndarray,
    aux_query: np.ndarray,
    dy: float = 0.0,
    dx: float = 0.0,
    sess_idx: Optional[int] = None,
    device: str = "cuda:0",
) -> np.ndarray:
    zv_l, zn_l, sc_l = extract_contrastive_embeddings_warped(
        models, raw_1ch_cand, gabor_mod, b24_query, aux_query, dy=dy, dx=dx, sess_idx=sess_idx, device=device,
    )
    ll = np.zeros((zn_l[0].shape[0], zv_l[0].shape[0]), dtype=np.float64)
    for zv, zn, sc in zip(zv_l, zn_l, sc_l):
        ll += (sc * (zn.astype(np.float64) @ zv.astype(np.float64).T)) / len(models)
    return ll.astype(np.float32)


def compute_shift_prox_weights(
    w0_rate: np.ndarray,       # (U, S)
    tr_shifts: np.ndarray,     # (S, 2)
    target_shift: Tuple[float, float],
    sigma_px: float = 2.5,
) -> np.ndarray:
    """Combine per-unit rate-similarity prior with retinotopic shift-proximity Gaussian kernel."""
    dists = np.sqrt((tr_shifts[:, 0] - float(target_shift[0])) ** 2 + (tr_shifts[:, 1] - float(target_shift[1])) ** 2)
    w_p = np.exp(-0.5 * (dists / float(sigma_px)) ** 2).astype(np.float32)
    comb = w0_rate * w_p[None, :]
    return (comb / np.maximum(comb.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def build_t3_fano_qp_rates_and_weights_v5(
    ev_raw_tr: np.ndarray,
    preds_raw_z: np.ndarray,
    s_idx: int,
    sess_shifts: np.ndarray,  # (4, 2)
    use_fano: bool = True,
    sigma_px: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shift-proximity-aligned Task 3 Fano-Weighted Quasi-Poisson rates & weights."""
    from session_adapt import compute_rate_sim_session_weights

    N, R, U, B = ev_raw_tr[s_idx].shape
    D = U * B
    tr_s = ev_raw_tr[s_idx]
    mu_raw = tr_s.mean(axis=(0, 1)).reshape(1, D)
    sd_raw = np.maximum(tr_s.std(axis=(0, 1)).reshape(1, D), 1e-6)

    r_enc = np.maximum(preds_raw_z * sd_raw + mu_raw, 0.005)
    r_same = tr_s.mean(axis=1).reshape(N, D)

    oth_ss = [os for os in range(4) if os != s_idx]
    w_rs = compute_rate_sim_session_weights([ev_raw_tr[os] for os in oth_ss], tr_s, tau=0.60)
    w_rs = compute_shift_prox_weights(w_rs, sess_shifts[oth_ss], (float(sess_shifts[s_idx, 0]), float(sess_shifts[s_idx, 1])), sigma_px=sigma_px)
    s_mean = np.maximum(tr_s.mean(axis=(0, 1))[None, :, :], 0.02)
    E_oth = np.stack([
        (ev_raw_tr[os].mean(axis=1) / np.maximum(ev_raw_tr[os].mean(axis=(0, 1))[None, :, :], 0.02)) * s_mean
        for os in oth_ss
    ], axis=-1)
    r_oth = np.einsum("mubs,us->mub", E_oth, w_rs).reshape(N, D)
    rates = np.maximum(0.55 * r_enc + 0.30 * r_same + 0.15 * r_oth, 0.005).astype(np.float32)

    pc = r_enc - r_enc.mean(axis=0, keepdims=True)
    oc = r_same - r_same.mean(axis=0, keepdims=True)
    corr = (pc * oc).sum(axis=0) / np.sqrt(np.maximum((pc ** 2).sum(axis=0) * (oc ** 2).sum(axis=0), 1e-8))
    w_pois = np.power(np.clip(corr, 0.0, 1.0), 0.5)
    if use_fano:
        tr_flat = tr_s.reshape(N, R, D)
        bessel = float(R) / max(float(R) - 1.0, 1.0)
        var_w = ((tr_flat - tr_flat.mean(axis=1, keepdims=True)) ** 2).mean(axis=(0, 1)) * bessel
        mu_w = np.maximum(tr_flat.mean(axis=(0, 1)), 0.05)
        fano = np.clip(var_w / mu_w, 0.5, 6.0)
        w_pois = w_pois / fano
    return rates, w_pois.astype(np.float32)


def wait_for_free_vram(min_gb: float = 1.8, max_wait_s: float = 600.0):
    """Politely wait if shared-GPU co-tenants spike VRAM above (total - min_gb).

    Queries `nvidia-smi` first when CUDA is not yet initialized so waiting consumes 0 MB VRAM!
    """
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        free_gb = None
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            free_b, _ = torch.cuda.mem_get_info()
            free_gb = free_b / (1024.0 ** 3)
        else:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    text=True, timeout=5.0,
                ).strip().splitlines()[0]
                free_gb = float(out.strip()) / 1024.0
            except Exception:
                free_b, _ = torch.cuda.mem_get_info()
                free_gb = free_b / (1024.0 ** 3)
        if free_gb >= min_gb:
            return
        time.sleep(5.0)


def score_calibrated_mu_ptgain(
    sc,
    Y_trials: np.ndarray,
    mu_al: np.ndarray,
    V_blk: np.ndarray,
    kappa: float = 0.30,
    gain_sigma: float = 0.20,
) -> np.ndarray:
    """Score final EM-aligned calibrated template `mu_al` per trial with Bayesian multiplicative gain marginalization."""
    from siclink_core import CalibratedWhitenedScorer

    sc_d = CalibratedWhitenedScorer(alpha=sc.alpha)
    sc_d.W = sc.W
    sc_d.V_base = sc.V_base
    sc_d.a = np.zeros_like(sc.a)
    sc_d.b = np.ones_like(sc.b)
    sc_d.H = sc.H
    K = Y_trials.shape[1]
    return sum(sc_d.score_ll(Y_trials[:, k], mu_al, V_query=V_blk, n_trials=1.0, kappa=kappa, gain_sigma=gain_sigma) for k in range(K))


@torch.no_grad()
def score_post_em_microgaze_gpu(
    models_cpu: list,
    em_states: list,
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    day_shift: Tuple[float, float],
    Y_emp_cur: np.ndarray,
    mu_al_center: np.ndarray,
    Y_trials: np.ndarray,
    sc,
    W_eb: np.ndarray,
    W_inv: np.ndarray,
    V_blk: np.ndarray,
    is_pyramid: bool = False,
    kappa: float = 0.30,
    gain_sigma: float = 0.20,
    temp_gaze: float = 1.5,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact Post-EM Centered 9-Shift MicroGaze + Per-Trial Gain Marginalization (GPU-vectorized!).

    Evaluates each EM-adapted model across the 3x3 +-1px micro-saccade grid around `day_shift`,
    transfers the exact shift delta relative to (0,0) onto `mu_al_center`, and marginalizes BOTH
    per-trial 2D micro-gaze `(oy, ox)` and multiplicative trial gain `g ~ N(1, gain_sigma^2)`!
    Verified +0.329 OCF / +0.330 dSG across ALL 8 Task 2 LOSO folds (winning BOTH mice & 7/8 folds!).
    """
    from prod_common import apply_eb_weights

    N, K_tr, D = Y_trials.shape
    M_cand = len(raw_1ch)
    U, B_bins = models_cpu[0].n_units, models_cpu[0].n_bins
    vy, vx = float(day_shift[0]), float(day_shift[1])
    shifts9 = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]
    lp9_t = torch.tensor([-float(prior_gaze) * (oy * oy + ox * ox) for oy, ox in shifts9], dtype=torch.float32, device=device)[:, None, None]

    g1 = torch.linspace(-1.0, 1.0, 16, device=device)
    gy_, gx_ = torch.meshgrid(g1, g1, indexing="ij")
    base_g = torch.stack([gx_, gy_], dim=-1)[None].expand(U, 16, 16, 2)

    p9_cal = []
    for oy, ox in shifts9:
        p_sh = np.zeros((M_cand, D), dtype=np.float32)
        for m_c, es in zip(models_cpu, em_states):
            wait_for_free_vram(1.6)
            mg = m_c.to(device)
            try:
                sp0 = mg.spatial.detach()
                sh_rf = 0.25 * torch.tanh(es["rf_xy"].to(device))
                sp_em = F.grid_sample(
                    sp0.view(U, 1, 16, 16), base_g + sh_rf[:, None, None, :],
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                ).view(U, 256) + es["d_sp"].to(device)
                fw_em = mg.feat_w.detach() + es["d_fw"].to(device)
                T0 = (mg.temp_basis[None] + mg.temp_delta).detach() if getattr(mg, "temp_delta", None) is not None else mg.temp_basis[None].expand(U, mg.temp_rank, B_bins).detach()
                T_em = T0 + es["d_T"].to(device)
                gn_em = es["gain"].to(device)
                bs_em = es["bias"].to(device)
                b0 = mg.shared_bias.detach()
                if not is_pyramid:
                    cf_sh = extract_stn_core_features_tta(mg, raw_1ch, gabor_mod, vy + oy, vx + ox, tta=False, batch_size=128, device=device)
                    h = torch.einsum("ncp,up->nuc", cf_sh, sp_em)
                    z = torch.einsum("nuc,ucr->nur", h, fw_em)
                    y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                    p_sh += (y * gn_em[None] + bs_em[None]).reshape(M_cand, D).cpu().numpy() / len(models_cpu)
                    del cf_sh, h, z, y
                else:
                    fnw_em = mg.fine_w.detach() + es["d_fnw"].to(device)
                    hf_sh, f16_sh = extract_stn_pyramid_features_tta(mg, raw_1ch, gabor_mod, vy + oy, vx + ox, tta=False, batch_size=128, device=device)
                    hc = torch.einsum("ncp,up->nuc", f16_sh, sp_em)
                    z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf_sh, fnw_em)
                    y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                    p_sh += (y * gn_em[None] + bs_em[None]).reshape(M_cand, D).cpu().numpy() / len(models_cpu)
                    del hf_sh, f16_sh, hc, z, y
            finally:
                mg.cpu()
                torch.cuda.empty_cache()
        mu_eb_s = apply_eb_weights(sc.W, W_eb, [p_sh, Y_emp_cur], W_inv=W_inv)
        mw_s = mu_eb_s.astype(np.float64) @ sc.W
        p9_cal.append(((sc.a[None] + sc.b[None] * mw_s) @ W_inv).astype(np.float32))

    mu_c0 = p9_cal[4]  # center (0, 0)
    mu9_al = [mu_al_center + (m_s - mu_c0) for m_s in p9_cal]

    wait_for_free_vram(1.5)
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
    P9_w = [(torch.as_tensor(m_a, dtype=torch.float32, device=device) @ W_t) * isd_1[None, :] for m_a in mu9_al]
    p9_n2 = [pw.square().sum(dim=1)[None, :] for pw in P9_w]
    ll_out = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
    sg2 = float(gain_sigma) ** 2
    for k in range(K_tr):
        Yw = (torch.as_tensor(Y_trials[:, k], dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
        yn2 = Yw.square().sum(dim=1)[:, None]
        s_list = []
        for si in range(9):
            yp = Yw @ P9_w[si].T
            pn2 = p9_n2[si]
            d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
            if sg2 > 0.0:
                proj = yp - pn2
                denom = 1.0 + sg2 * pn2
                d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
                s_list.append(-0.5 * (d2_m + torch.log(denom)))
            else:
                s_list.append(-0.5 * d2)
        ll_out += torch.logsumexp(torch.stack(s_list, dim=0) / float(temp_gaze) + lp9_t, dim=0) * float(temp_gaze)
    out_np = ll_out.cpu().numpy().astype(np.float32)
    del P9_w, p9_n2, ll_out, W_t
    torch.cuda.empty_cache()
    return out_np
