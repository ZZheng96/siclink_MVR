"""Compact Bio-Plausible Spatiotemporal Mouse V1 Encoding Model & 6-Cell SwapGuard Benchmark.

Features:
- Compact multiscale spatial CNN core (Conv9 -> Conv7 -> Pool -> Conv5 -> Conv5 -> Pool -> 2x ResBlock3)
- Optional explicit oriented steerable/Gabor contour-energy input channels (V1 simple/complex cell prior)
- Factorized per-unit 16x16 spatial RF mask (L1 sparse) + per-unit spatiotemporal readout
  with shared temporal basis + L2-regularized per-unit temporal deltas (captures individual latency coding!)
- Per-session affine gain/bias + L2-pulled spatial & channel deltas (absorbs day drift cleanly)
- Noise-whitened MSE loss + +/-1px micro-saccade shift augmentation + 9-shift TTA
- 3-source Empirical-Bayes shrinkage templates (Encoder + Same-Session + Other-Sessions)
- Calibrated error-aware whitened likelihood + Sinkhorn + MBR + Mandatory SwapGuard audit!
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    PROXY_T3_HELD_REP,
    eval_ll_with_swapguard,
    fit_apply_causal_pre_cond,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)


def build_image_inputs(pics_u8: np.ndarray, use_gabor: bool = False, gabor_scales: int = 1) -> np.ndarray:
    """Convert (N, 64, 64) uint8 glyphs to float32 (N, C, 64, 64) encoder inputs.

    If use_gabor=True:
      - gabor_scales=1: 5ch = luminance + 4 oriented 2nd-deriv contour energy channels at sigma=1.5
      - gabor_scales=2: 9ch = luminance + 4 fine (sigma=1.2) + 4 coarse (sigma=2.8) V1 complex-cell contour channels
    """
    x = pics_u8.astype(np.float32) / 255.0  # (N, 64, 64)
    if not use_gabor:
        return x[:, None, :, :]

    xt = torch.from_numpy(x[:, None, :, :])
    kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)[None, None]
    kyy = kxx.transpose(-1, -2)
    kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32)[None, None]

    sigmas = (1.5,) if gabor_scales == 1 else (1.2, 2.8)
    chans = [xt]
    for sig in sigmas:
        rad = int(math.ceil(3.0 * sig))
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (coords / sig) ** 2)
        g1 = g1 / g1.sum()
        g2 = g1[:, None] * g1[None, :]
        xs = F.conv2d(xt, g2[None, None], padding=rad)
        dxx = F.conv2d(xs, kxx, padding=1)
        dyy = F.conv2d(xs, kyy, padding=1)
        dxy = F.conv2d(xs, kxy, padding=1)
        scale_gain = 3.0 if sig <= 1.8 else 6.0
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            d_phi = c * c * dxx + 2.0 * s * c * dxy + s * s * dyy
            chans.append(torch.sqrt(d_phi.square() + 1e-4) * scale_gain)
    return torch.cat(chans, dim=1).numpy().astype(np.float32)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.ELU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ELU(inplace=True)

    def forward(self, x):
        return self.act(x + self.net(x))


class V1SpatiotemporalEncoder(nn.Module):
    """Compact multiscale V1 encoder predicting (N, U, B) spike responses from (N, C_in, 64, 64) images."""

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        in_ch: int = 1,
        core_ch: int = 64,
        temp_rank: int = 6,
        per_unit_temp: bool = True,
        dilated_res: bool = False,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.per_unit_temp = per_unit_temp

        self.core = nn.Sequential(
            nn.Conv2d(in_ch, 32, 9, padding=4, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 48, 7, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 32x32
            nn.Conv2d(48, core_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(core_ch),
            nn.ELU(inplace=True),
            nn.Conv2d(core_ch, core_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(core_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 16x16
            ResBlock2D(core_ch, dilation=1),
            ResBlock2D(core_ch, dilation=2 if dilated_res else 1),
        )

        # Shared spatial masks (U, 16*16) and channel weights (U, core_ch, R)
        self.spatial = nn.Parameter(torch.randn(n_units, 256) * 0.02)
        self.feat_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * (1.0 / math.sqrt(core_ch)))
        # Shared temporal basis (R, B) + optional per-unit temporal delta (U, R, B)
        self.temp_basis = nn.Parameter(torch.randn(temp_rank, n_bins) * (1.0 / math.sqrt(temp_rank)))
        if per_unit_temp:
            self.temp_delta = nn.Parameter(torch.zeros(n_units, temp_rank, n_bins))
        else:
            self.register_parameter("temp_delta", None)
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        # Per-session adaptation slots (gain, bias, delta_spatial, delta_feat_w)
        self.sess_gain = nn.Parameter(torch.ones(n_sessions, n_units, n_bins))
        self.sess_bias = nn.Parameter(torch.zeros(n_sessions, n_units, n_bins))
        self.sess_d_spatial = nn.Parameter(torch.zeros(n_sessions, n_units, 256))
        self.sess_d_feat = nn.Parameter(torch.zeros(n_sessions, n_units, core_ch, temp_rank))

    def forward_core(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.core(imgs).flatten(2)  # (N, C, 256)

    def readout_from_feat(self, feat: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        """Readout (N, U, B) from core features (N, C, 256). sess_idx=None uses shared day-invariant readout."""
        if sess_idx is None:
            sp = self.spatial
            fw = self.feat_w
        else:
            sp = self.spatial + self.sess_d_spatial[sess_idx]
            fw = self.feat_w + self.sess_d_feat[sess_idx]

        # Spatial pooling per unit: (N, C, 256) x (U, 256) -> (N, U, C)
        h = torch.einsum("ncp,up->nuc", feat, sp)
        # Channel projection to rank R: (N, U, C) x (U, C, R) -> (N, U, R)
        z = torch.einsum("nuc,ucr->nur", h, fw)
        if self.temp_delta is not None:
            T = self.temp_basis[None, :, :] + self.temp_delta  # (U, R, B)
            y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None, :, :]
        else:
            y = torch.einsum("nur,rb->nub", z, self.temp_basis) + self.shared_bias[None, :, :]

        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None, :, :] + self.sess_bias[sess_idx][None, :, :]
        return y

    def readout_all_sessions(self, feat: torch.Tensor) -> torch.Tensor:
        """Vectorized readout across all S sessions at once -> (S, N, U, B)."""
        # sp: (S, U, 256), fw: (S, U, C, R)
        sp = self.spatial[None, :, :] + self.sess_d_spatial
        fw = self.feat_w[None, :, :, :] + self.sess_d_feat
        # feat: (N, C, 256) -> h: (S, N, U, C)
        h = torch.einsum("ncp,sup->snuc", feat, sp)
        z = torch.einsum("snuc,sucr->snur", h, fw)
        if self.temp_delta is not None:
            T = self.temp_basis[None, :, :] + self.temp_delta  # (U, R, B)
            y = torch.einsum("snur,urb->snub", z, T) + self.shared_bias[None, None, :, :]
        else:
            y = torch.einsum("snur,rb->snub", z, self.temp_basis) + self.shared_bias[None, None, :, :]
        return y * self.sess_gain[:, None, :, :] + self.sess_bias[:, None, :, :]

    def reg_loss(self, l1_spatial: float = 1e-3, l2_delta: float = 3.0, l2_temp_delta: float = 0.2) -> torch.Tensor:
        loss = l1_spatial * self.spatial.abs().mean()
        loss = loss + l2_delta * (
            self.sess_d_spatial.square().mean() + self.sess_d_feat.square().mean()
        )
        loss = loss + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
        if self.temp_delta is not None:
            loss = loss + l2_temp_delta * self.temp_delta.square().mean()
        return loss


def compute_whitener(residuals: np.ndarray, alpha: float = 0.60, eps: float = 1e-3) -> np.ndarray:
    """Compute Sigma_a^{-1/2} where Sigma_a = (1 - alpha) * S + alpha * diag(S)."""
    D = residuals.shape[1]
    S = (residuals.T.astype(np.float64) @ residuals.astype(np.float64)) / max(len(residuals), 1)
    Sigma = (1.0 - alpha) * S + alpha * np.diag(np.diag(S)) + eps * np.eye(D)
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, eps)
    inv_sqrt = (evecs / np.sqrt(evals)[None, :]) @ evecs.T
    return inv_sqrt.astype(np.float32)


def shift_image_batch(imgs: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Zero-padded integer pixel shift of (N, C, H, W)."""
    if dy == 0 and dx == 0:
        return imgs
    N, C, H, W = imgs.shape
    out = torch.zeros_like(imgs)
    y_src = slice(max(0, -dy), min(H, H - dy))
    y_dst = slice(max(0, dy), min(H, H + dy))
    x_src = slice(max(0, -dx), min(W, W - dx))
    x_dst = slice(max(0, dx), min(W, W + dx))
    out[:, :, y_dst, x_dst] = imgs[:, :, y_src, x_src]
    return out


def random_shift_batch_lowmem(imgs_pad: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Zero-sync, zero-extra-VRAM O(1) strided-view per-sample random +/-1px shift from (N_total, C, 66, 66)."""
    xb_pad = imgs_pad[idx]  # (B, C, H+2, W+2)
    B, C, Hp, Wp = xb_pad.shape
    H, W = Hp - 2, Wp - 2
    ar = torch.arange(B, device=idx.device)
    oy = torch.randint(0, 3, (B,), device=idx.device)
    ox = torch.randint(0, 3, (B,), device=idx.device)
    # O(1) strided view: (B, C, 3, 3, H, W) -> permute to (B, 3, 3, C, H, W) -> single GPU gather -> (B, C, H, W)
    views = xb_pad.unfold(2, H, 1).unfold(3, W, 1).permute(0, 2, 3, 1, 4, 5)
    return views[ar, oy, ox].contiguous()


def train_v1_encoder(
    img_inputs: np.ndarray,
    Y_sess_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    n_units: int,
    n_bins: int,
    epochs: int = 90,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    temp_rank: int = 6,
    per_unit_temp: bool = True,
    l1_spatial: float = 1e-3,
    l2_delta: float = 3.0,
    l2_temp_delta: float = 0.2,
    dilated_res: bool = False,
    use_ema: bool = False,
    sess_unit_mask: Optional[np.ndarray] = None,
    seed: int = 0,
    device: str = "cuda:0",
) -> V1SpatiotemporalEncoder:
    """Train one compact V1SpatiotemporalEncoder on specified sessions & characters (low-VRAM vectorized GPU path)."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_sess = len(Y_sess_list)
    in_ch = img_inputs.shape[1]
    D = n_units * n_bins

    model = V1SpatiotemporalEncoder(
        n_units=n_units,
        n_bins=n_bins,
        n_sessions=n_sess,
        in_ch=in_ch,
        core_ch=64,
        temp_rank=temp_rank,
        per_unit_temp=per_unit_temp,
        dilated_res=dilated_res,
    ).to(device)

    # Store ONLY single 1px-padded tensor on GPU (~9x less VRAM than 9-shift stack!)
    imgs0 = torch.as_tensor(img_inputs[train_char_idx], dtype=torch.float32, device=device)
    imgs_pad = F.pad(imgs0, (1, 1, 1, 1))
    del imgs0
    # Stack Y into (S, N_tr, R, D)
    Ys_t = torch.stack([
        torch.as_tensor(Y[train_char_idx].reshape(len(train_char_idx), Y.shape[1], D), dtype=torch.float32, device=device)
        for Y in Y_sess_list
    ], dim=0)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)  # (D, D)
    if sess_unit_mask is not None:
        # (S, U) -> (S, 1, U*B)
        mask_d = np.repeat(sess_unit_mask.astype(np.float32), n_bins, axis=1)
        mask_t = torch.as_tensor(mask_d[:, None, :], dtype=torch.float32, device=device)
    else:
        mask_t = None

    N_tr = len(train_char_idx)
    n_reps = Ys_t.shape[2]
    steps_per_epoch = max(1, (N_tr + batch_size - 1) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, anneal_strategy="cos",
    )
    sess_arange = torch.arange(n_sess, device=device)[:, None]

    ema_params = None
    ema_start_ep = int(epochs * 0.55)
    ema_decay = 0.992

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            xb = random_shift_batch_lowmem(imgs_pad, idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feat = model.forward_core(xb)
            pred = model.readout_all_sessions(feat.float()).reshape(n_sess, B_sz, D)
            reps = torch.randint(0, n_reps, (n_sess, B_sz), device=device)
            yb = Ys_t[sess_arange, idx[None, :], reps]  # (S, B_sz, D)
            diff = (pred - yb) * mask_t if mask_t is not None else (pred - yb)
            diff_w = torch.matmul(diff, W_t)
            loss = diff_w.square().mean() + model.reg_loss(
                l1_spatial=l1_spatial, l2_delta=l2_delta, l2_temp_delta=l2_temp_delta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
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
        # Refresh BatchNorm running stats on clean images with EMA weights!
        model.train()
        with torch.no_grad():
            for start in range(0, N_tr, 256):
                xb = imgs_pad[start:start + 256, :, 1:-1, 1:-1]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.forward_core(xb)
    model.eval()
    del imgs_pad, Ys_t
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def predict_encoder_tta(
    model: V1SpatiotemporalEncoder,
    img_inputs: np.ndarray,
    sess_idx: Optional[int] = None,
    tta_shifts: bool = True,
    global_shift: Tuple[int, int] = (0, 0),
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Predict (N, U*B) with optional 9-shift TTA and optional global (dy, dx) offset."""
    model.eval()
    N = len(img_inputs)
    D = model.n_units * model.n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] if tta_shifts else [(0, 0)]
    gy, gx = global_shift
    for start in range(0, N, batch_size):
        xb0 = torch.as_tensor(img_inputs[start:start + batch_size], dtype=torch.float32, device=device)
        acc = torch.zeros((len(xb0), D), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(xb0, gy + dy, gx + dx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feat = model.forward_core(xb)
            pred = model.readout_from_feat(feat.float(), sess_idx=sess_idx).reshape(len(xb0), D)
            acc += pred
        out[start:start + batch_size] = (acc / len(shifts)).cpu().numpy()
    return out


def optimal_eb_templates(
    mu_enc: np.ndarray,
    y_emp_list: List[np.ndarray],
    scorer: CalibratedWhitenedScorer,
    Y_cal: np.ndarray,
    mu_enc_cal: np.ndarray,
    y_emp_cal_list: List[np.ndarray],
    ridge_w: float = 10.0,
) -> np.ndarray:
    """Exact per-eigen-direction Empirical Bayes linear shrinkage combining encoder + empirical means!

    In the whitened eigenbasis, fits per-direction weights w_k = [w_enc, w_emp1, ...] strictly
    on held-out calibration proxy Y_cal (ridge-regularized toward [1, 0, ...]), then applies
    to full candidate set! Zero leakage, optimal Stein/Wiener shrinkage per neural mode!
    """
    K_src = 1 + len(y_emp_list)
    D = mu_enc.shape[1]
    W = scorer.W  # (D, D)

    Yw = Y_cal.astype(np.float64) @ W  # (N_cal, D)
    srcs_cal = [mu_enc_cal.astype(np.float64) @ W] + [e.astype(np.float64) @ W for e in y_emp_cal_list]
    srcs_full = [mu_enc.astype(np.float64) @ W] + [e.astype(np.float64) @ W for e in y_emp_list]

    # Stack (K_src, N_cal, D) -> solve tiny (K_src x K_src) system per eigen-direction d!
    S_cal = np.stack(srcs_cal, axis=0)  # (K, N, D)
    S_full = np.stack(srcs_full, axis=0)  # (K, M, D)
    prior_w = np.zeros(K_src, dtype=np.float64)
    prior_w[0] = 1.0  # shrink toward encoder when SNR is low

    out_w = np.empty_like(S_full[0])  # (M, D)
    reg = ridge_w * np.eye(K_src, dtype=np.float64)
    for d in range(D):
        X = S_cal[:, :, d].T  # (N, K)
        y = Yw[:, d]
        w = np.linalg.solve(X.T @ X + reg, X.T @ y + ridge_w * prior_w)
        # Keep non-negative to prevent cancellation overfit
        w = np.maximum(w, 0.0)
        out_w[:, d] = S_full[:, :, d].T @ w
    # Map back to original space via W^{-1}
    W_inv = np.linalg.inv(W)
    return (out_w @ W_inv).astype(np.float32)
