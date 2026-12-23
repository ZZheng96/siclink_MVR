"""Compact Multi-Scale 32x32 + 16x16 Squeeze-and-Excitation V1 Pyramidal Encoder (Family A5).

Neurophysiological motivation:
  - Existing V1_Pro (A1..A4) reads out exclusively from a 16x16 spatial grid (4px/cell).
  - Fine single-stroke Chinese character distinctions (土/士, 日/曰, 未/末, 大/太) require 2px (32x32)
    simple-cell spatial resolution in addition to 16x16 complex/surround context!
  - Uses a low-DOF rank-2 separable spatial mask on 32x32 (only 128 spatial params/unit, zero overfit!)
    combined with the 16x16 readout + Squeeze-and-Excitation channel gating + EMA weights.
  - Also exposes `forward_core` / `readout_from_feat` compatible with Soft-Sinkhorn EM readout adaptation!
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v1_encoder import random_shift_batch_lowmem, shift_image_batch


class SEBlock2D(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.ELU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x)[:, :, None, None]
        return x * w


class SEResBlock2D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.ELU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            SEBlock2D(ch, reduction=4),
        )
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class V1PyramidSEEncoder(nn.Module):
    """Multi-scale (32x32 fine rank-2 separable + 16x16 coarse full) SE-ResNet V1 Encoder."""

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        in_ch: int = 9,
        fine_ch: int = 48,
        core_ch: int = 64,
        temp_rank: int = 6,
        fine_rank: int = 2,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.fine_rank = fine_rank

        # Stage 1: 64x64 -> 32x32 fine-stroke contour representation
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_ch, 32, 7, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, fine_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(fine_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 32x32
            SEResBlock2D(fine_ch, dilation=1),
        )
        # Stage 2: 32x32 -> 16x16 surround/complex representation
        self.stage2 = nn.Sequential(
            nn.Conv2d(fine_ch, core_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(core_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 16x16
            SEResBlock2D(core_ch, dilation=1),
            SEResBlock2D(core_ch, dilation=2),
        )

        # Coarse 16x16 readout parameters (identical interface to V1SpatiotemporalEncoder!)
        self.spatial = nn.Parameter(torch.randn(n_units, 256) * 0.02)
        self.feat_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * (1.0 / math.sqrt(core_ch)))

        # Fine 32x32 rank-2 separable spatial mask: sum_k row[u,k,y] * col[u,k,x] -> (U, 32, 32) with only 128 params/unit!
        self.fine_row = nn.Parameter(torch.randn(n_units, fine_rank, 32) * 0.15)
        self.fine_col = nn.Parameter(torch.randn(n_units, fine_rank, 32) * 0.15)
        self.fine_w = nn.Parameter(torch.randn(n_units, fine_ch, temp_rank) * (0.5 / math.sqrt(fine_ch)))

        self.temp_basis = nn.Parameter(torch.randn(temp_rank, n_bins) * (1.0 / math.sqrt(temp_rank)))
        self.temp_delta = nn.Parameter(torch.zeros(n_units, temp_rank, n_bins))
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        # Per-session adaptation slots (gain, bias, coarse d_spatial, coarse d_feat, fine d_w)
        self.sess_gain = nn.Parameter(torch.ones(n_sessions, n_units, n_bins))
        self.sess_bias = nn.Parameter(torch.zeros(n_sessions, n_units, n_bins))
        self.sess_d_spatial = nn.Parameter(torch.zeros(n_sessions, n_units, 256))
        self.sess_d_feat = nn.Parameter(torch.zeros(n_sessions, n_units, core_ch, temp_rank))
        self.sess_d_fine_w = nn.Parameter(torch.zeros(n_sessions, n_units, fine_ch, temp_rank))

    def forward_pyramid(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f32 = self.stage1(imgs)           # (N, fine_ch, 32, 32)
        f16 = self.stage2(f32).flatten(2) # (N, core_ch, 256)
        return f32, f16

    def _pool_fine(self, f32: torch.Tensor) -> torch.Tensor:
        # Factorized 32x32 spatial pooling: (N, C_f, 32, 32) x (U, K, 32) x (U, K, 32) -> (N, U, C_f)
        # Step 1: contract height y -> (N, C_f, U, K, 32)
        # Even faster: build sp32 (U, 32, 32) = einsum("uky,ukx->uyx", fine_row, fine_col) -> (U, 1024)
        sp32 = torch.einsum("uky,ukx->uyx", self.fine_row, self.fine_col).reshape(self.n_units, 1024)
        return torch.einsum("ncp,up->nuc", f32.flatten(2), sp32)  # (N, U, C_f)

    def readout_from_pyramid(self, f32: torch.Tensor, f16: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        hf = self._pool_fine(f32)  # (N, U, fine_ch)
        if sess_idx is None:
            sp = self.spatial
            fw = self.feat_w
            fnw = self.fine_w
        else:
            sp = self.spatial + self.sess_d_spatial[sess_idx]
            fw = self.feat_w + self.sess_d_feat[sess_idx]
            fnw = self.fine_w + self.sess_d_fine_w[sess_idx]
        hc = torch.einsum("ncp,up->nuc", f16, sp)
        z = torch.einsum("nuc,ucr->nur", hc, fw) + torch.einsum("nuc,ucr->nur", hf, fnw)
        T = self.temp_basis[None, :, :] + self.temp_delta
        y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None, :, :]
        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None, :, :] + self.sess_bias[sess_idx][None, :, :]
        return y

    def readout_all_sessions(self, f32: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        hf = self._pool_fine(f32)  # (N, U, fine_ch)
        sp = self.spatial[None, :, :] + self.sess_d_spatial
        fw = self.feat_w[None, :, :, :] + self.sess_d_feat
        fnw = self.fine_w[None, :, :, :] + self.sess_d_fine_w
        hc = torch.einsum("ncp,sup->snuc", f16, sp)
        z = torch.einsum("snuc,sucr->snur", hc, fw) + torch.einsum("nuc,sucr->snur", hf, fnw)
        T = self.temp_basis[None, :, :] + self.temp_delta
        y = torch.einsum("snur,urb->snub", z, T) + self.shared_bias[None, None, :, :]
        return y * self.sess_gain[:, None, :, :] + self.sess_bias[:, None, :, :]

    def reg_loss(self, l1_spatial: float = 0.05, l2_delta: float = 500.0, l2_temp_delta: float = 0.2) -> torch.Tensor:
        sp32 = torch.einsum("uky,ukx->uyx", self.fine_row, self.fine_col)
        loss = l1_spatial * (self.spatial.abs().mean() + 0.5 * sp32.abs().mean())
        loss = loss + l2_delta * (
            self.sess_d_spatial.square().mean()
            + self.sess_d_feat.square().mean()
            + self.sess_d_fine_w.square().mean()
        )
        loss = loss + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
        loss = loss + l2_temp_delta * self.temp_delta.square().mean()
        return loss


def train_v1_pyramid_se(
    img_inputs: np.ndarray,
    Y_sess_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    n_units: int,
    n_bins: int,
    epochs: int = 95,
    batch_size: int = 64,
    lr: float = 2.8e-3,
    weight_decay: float = 1e-4,
    temp_rank: int = 6,
    l1_spatial: float = 0.05,
    l2_delta: float = 500.0,
    sess_unit_mask: Optional[np.ndarray] = None,
    seed: int = 0,
    device: str = "cuda:0",
) -> V1PyramidSEEncoder:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_sess = len(Y_sess_list)
    in_ch = img_inputs.shape[1]
    D = n_units * n_bins

    model = V1PyramidSEEncoder(
        n_units=n_units, n_bins=n_bins, n_sessions=n_sess,
        in_ch=in_ch, fine_ch=48, core_ch=64, temp_rank=temp_rank, fine_rank=2,
    ).to(device)

    imgs0 = torch.as_tensor(img_inputs[train_char_idx], dtype=torch.float32, device=device)
    imgs_pad = F.pad(imgs0, (1, 1, 1, 1))
    del imgs0
    Ys_t = torch.stack([
        torch.as_tensor(Y[train_char_idx].reshape(len(train_char_idx), Y.shape[1], D), dtype=torch.float32, device=device)
        for Y in Y_sess_list
    ], dim=0)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    if sess_unit_mask is not None:
        mask_d = np.repeat(sess_unit_mask.astype(np.float32), n_bins, axis=1)
        mask_t = torch.as_tensor(mask_d[:, None, :], dtype=torch.float32, device=device)
    else:
        mask_t = None

    N_tr = len(train_char_idx)
    n_reps = Ys_t.shape[2]
    steps_per_epoch = max(1, (N_tr + batch_size - 1) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.15, anneal_strategy="cos",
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
                f32, f16 = model.forward_pyramid(xb)
            pred = model.readout_all_sessions(f32.float(), f16.float()).reshape(n_sess, B_sz, D)
            reps = torch.randint(0, n_reps, (n_sess, B_sz), device=device)
            yb = Ys_t[sess_arange, idx[None, :], reps]
            diff = (pred - yb) * mask_t if mask_t is not None else (pred - yb)
            diff_w = torch.matmul(diff, W_t)
            loss = diff_w.square().mean() + model.reg_loss(l1_spatial=l1_spatial, l2_delta=l2_delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            if ep >= ema_start_ep:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
        model.train()
        with torch.no_grad():
            for start in range(0, N_tr, 256):
                xb = imgs_pad[start:start + 256, :, 1:-1, 1:-1]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.forward_pyramid(xb)
    model.eval()
    del imgs_pad, Ys_t
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def predict_pyramid_tta(
    model: V1PyramidSEEncoder,
    img_inputs: np.ndarray,
    sess_idx: Optional[int] = None,
    tta_shifts: bool = True,
    global_shift: Tuple[int, int] = (0, 0),
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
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
                f32, f16 = model.forward_pyramid(xb)
            pred = model.readout_from_pyramid(f32.float(), f16.float(), sess_idx=sess_idx).reshape(len(xb0), D)
            acc += pred
        out[start:start + batch_size] = (acc / len(shifts)).cpu().numpy()
    return out


@torch.inference_mode()
def extract_pyramid_features_tta(
    model: V1PyramidSEEncoder,
    img_inputs: np.ndarray,
    global_shift: Tuple[int, int] = (0, 0),
    tta_shifts: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute TTA-averaged (hf_pooled (N, U, fine_ch), f16 (N, core_ch, 256)) for fast EM slot adaptation!"""
    model.eval()
    N = len(img_inputs)
    U, Cf, Cc = model.n_units, model.fine_ch, model.core_ch
    out_hf = torch.zeros((N, U, Cf), dtype=torch.float32, device=device)
    out_f16 = torch.zeros((N, Cc, 256), dtype=torch.float32, device=device)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] if tta_shifts else [(0, 0)]
    gy, gx = global_shift
    for start in range(0, N, batch_size):
        xb0 = torch.as_tensor(img_inputs[start:start + batch_size], dtype=torch.float32, device=device)
        acc_hf = torch.zeros((len(xb0), U, Cf), dtype=torch.float32, device=device)
        acc_f16 = torch.zeros((len(xb0), Cc, 256), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(xb0, gy + dy, gx + dx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32, f16 = model.forward_pyramid(xb)
            acc_hf += model._pool_fine(f32.float())
            acc_f16 += f16.float()
        out_hf[start:start + batch_size] = acc_hf / len(shifts)
        out_f16[start:start + batch_size] = acc_f16 / len(shifts)
    return out_hf, out_f16


def fit_pyramid_session_slot_from_posterior(
    model: V1PyramidSEEncoder,
    hf_all: torch.Tensor,
    f16_all: torch.Tensor,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 15.0,
    steps: int = 70,
    lr: float = 2e-2,
    init_state: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Exact linear-in-features Soft-Sinkhorn EM readout slot adaptation for V1PyramidSEEncoder!"""
    U, B, Cf, Cc, R = model.n_units, model.n_bins, model.fine_ch, model.core_ch, model.temp_rank
    D = U * B
    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        HF_bar = (P_t @ hf_all.reshape(hf_all.shape[0], U * Cf)).reshape(P_t.shape[0], U, Cf)
        F16_bar = (P_t @ f16_all.reshape(f16_all.shape[0], Cc * 256)).reshape(P_t.shape[0], Cc, 256)
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
        sp0 = model.spatial.detach()
        fw0 = model.feat_w.detach()
        fnw0 = model.fine_w.detach()
        bias0 = model.shared_bias.detach()
        T0 = (model.temp_basis[None, :, :] + model.temp_delta).detach()

    if init_state is not None:
        d_sp = nn.Parameter(init_state["d_sp"].clone().to(device))
        d_fw = nn.Parameter(init_state["d_fw"].clone().to(device))
        d_fnw = nn.Parameter(init_state["d_fnw"].clone().to(device))
        gain = nn.Parameter(init_state["gain"].clone().to(device))
        bias = nn.Parameter(init_state["bias"].clone().to(device))
    else:
        d_sp = nn.Parameter(torch.zeros_like(sp0))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        d_fnw = nn.Parameter(torch.zeros_like(fnw0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))

    opt = torch.optim.Adam([d_sp, d_fw, d_fnw, gain, bias], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        hc = torch.einsum("ncp,up->nuc", F16_bar, sp0 + d_sp)
        z = torch.einsum("nuc,ucr->nur", hc, fw0 + d_fw) + torch.einsum("nuc,ucr->nur", HF_bar, fnw0 + d_fnw)
        y = torch.einsum("nur,urb->nub", z, T0) + bias0[None, :, :]
        pred = (y * gain[None, :, :] + bias[None, :, :]).reshape(-1, D)
        diff_w = (pred - Y_t) @ W_t
        reg = l2_pull * (d_sp.square().sum() + d_fw.square().sum() + d_fnw.square().sum()) / D + 0.5 * ((gain - 1.0).square().sum() + bias.square().sum()) / D
        loss = diff_w.square().mean() + reg
        loss.backward()
        opt.step()
        sched.step()

    with torch.inference_mode():
        hc_all = torch.einsum("ncp,up->nuc", f16_all, sp0 + d_sp)
        z_all = torch.einsum("nuc,ucr->nur", hc_all, fw0 + d_fw) + torch.einsum("nuc,ucr->nur", hf_all, fnw0 + d_fnw)
        y_all = torch.einsum("nur,urb->nub", z_all, T0) + bias0[None, :, :]
        pred_all = (y_all * gain[None, :, :] + bias[None, :, :]).reshape(-1, D).cpu().numpy().astype(np.float32)

    state = {
        "d_sp": d_sp.detach().cpu(), "d_fw": d_fw.detach().cpu(), "d_fnw": d_fnw.detach().cpu(),
        "gain": gain.detach().cpu(), "bias": bias.detach().cpu(),
    }
    return pred_all, state
