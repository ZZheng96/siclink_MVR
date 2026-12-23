"""Round 7 — Fast-Knife 3 (`exp_r7_fk3_encoder_poc.py`):
Encoder Architecture & Noise-Model Breakthrough POC — Directly Attacking the 70%-88% Lost `modes 20..100` Whitened FEV!

Structure:
  0. Baseline Diagnostic (`--parts diag`):
     - Measures exact unbiased Whitened FEV split into `modes 0..20` vs `modes 20..100` vs `modes 100..250`
       on cached `prod_v6` `A5_v6_eocf` and `V6_CrossMouse` (both under fixed canonical `W_ref` AND own `W`).
  1. Controlled 1-Seed POC on `V6_CrossMouse` (BOTH mice jointly, strict zero-leakage splits!):
     - `v6_base`      : Exact `V6_CrossMouse` (`eocf_t6 lam=50`, blind `randint(-1,2)` jitter, raw `W/V_base`, 1-pt Gaussian2D)
     - `fix1_mix5x5`  : Remove blind `randint(-1,2)` jitter + Zero-Mean `sess_d_mu` across sessions
                        + End-to-End `5x5 (+-2px)` Soft Mixture-of-Shifts (`logsumexp`) training!
     - `fix2_degaze`  : Soft-De-Gazed Noise Covariance `V_base` & Whitener `W` from soft-de-gazed repeat residuals
                        (tested BOTH scoring-only on `fix1` AND retrained with `W_degazed`, plus null control!)
     - `fix3_hires4`  : High-Res `64x64 + 32x32` Multi-Subunit (`K=4` continuous bilinear RF sample points/unit) Readout
                        (tested cleanly alone on `v6_base` training AND combined with Fix 1 + Fix 2 -> `fix123_all`!)
  2. Full Multi-Task Verification:
     - Whitened FEV (`modes 0..20`, `modes 20..100`) on fixed canonical `W_ref` AND own `W`
     - ALL-8 Task 3 OCF (`Bin2748` TTA & `MG25+ptGain`) + exact `ex_dSG` + `MI`
     - Task 1 `unseen_340` (`s1..s4 x 2m`) OCF + `ex_dSG` + `MI` + unbiased 4-repeat `unseen_340` FEV!
     - ALL-8 Task 2 LOSO Pre-EM & Post-EM (`c1b EM + ptGain`) OCF + `ex_dSG` + `MI` + 4-repeat cross-day FEV!

All outputs saved strictly under `/data/siclink/work/prod_v7/fk3/`.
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

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical, fit_bilinear_with_A_U
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, GRID_25_2PX, score_grid_microgaze_gpu
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    _sinkhorn_ecos_from_hat,
    _zca_weighted_unit,
    compute_shift_prox_weights,
    load_v5_pyramid_checkpoint,
    predict_stn_tta,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_encoder import compute_whitener
from v1_pyramid_se import SEResBlock2D, V1PyramidSEEncoder
from v6_cross_mouse import (
    ConvNeXtSEBlock2D,
    DifferentiableGaborDoG,
    _eocf_aux_loss_v6,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
)

FK3_DIR = Path("/data/siclink/work/prod_v7/fk3")


# =============================================================================
# 1. UNBIASED WHITENED-FEV DIAGNOSTIC HELPER (modes 0..20 vs 20..100 vs 100..250)
# =============================================================================
def compute_unbiased_fev_bands_t3(
    Y_tr_3_list: List[np.ndarray],
    Y_val_3_list: List[np.ndarray],
    preds_4: np.ndarray,
    W_basis: np.ndarray,
    bands: Tuple[Tuple[str, int, int], ...] = (("0..20", 0, 20), ("20..100", 20, 100), ("100..250", 100, 250)),
) -> Dict[str, float]:
    """Exact unbiased noise-cancelled Whitened FEV on strictly held-out rep=3 across 4 sessions (LOFO calibrated!).

    Because `Y_val_3` (rep=3) is strictly independent of `Y_tr_3` (rep=0..2) conditioned on character:
      - Unbiased true signal variance per mode k: sigma2_sig[k] = Cov(Z_val[:, k], Z_tr_mean[:, k])
      - Unbiased explained variance of LOFO-calibrated prediction Z_hat:
            exp_var[k] = Var(Z_val[:, k]) - MSE(Z_val[:, k], Z_hat[:, k])
        (exact cancellation of rep=3 noise variance sigma2_noise[k]!)
      - Band FEV(k1..k2) = sum_{k1..k2} exp_var[k] / sum_{k1..k2} max(sigma2_sig[k], 0).
    """
    S = len(Y_val_3_list)
    D = W_basis.shape[1]
    N = Y_val_3_list[0].shape[0]
    W64 = W_basis.astype(np.float64)

    Zv = [Y_val_3_list[s].astype(np.float64) @ W64 for s in range(S)]
    Zm = [Y_tr_3_list[s].mean(1).reshape(N, D).astype(np.float64) @ W64 for s in range(S)]
    Zp = [preds_4[s].astype(np.float64) @ W64 for s in range(S)]

    exp_acc = np.zeros(D, dtype=np.float64)
    sig_acc = np.zeros(D, dtype=np.float64)
    for vs in range(S):
        cal_ss = [s for s in range(S) if s != vs]
        yc = np.concatenate([Zv[cs] for cs in cal_ss], axis=0)
        pc = np.concatenate([Zp[cs] for cs in cal_ss], axis=0)
        ym, pm = yc.mean(0), pc.mean(0)
        vp = ((pc - pm) ** 2).mean(0)
        b = np.where(vp > 1e-8, ((yc - ym) * (pc - pm)).mean(0) / vp, 0.0)
        b = np.maximum(b, 0.0)
        a = ym - b * pm
        zhat = a[None, :] + b[None, :] * Zp[vs]

        yv = Zv[vs]
        ytr = Zm[vs]
        yv_c = yv - yv.mean(0, keepdims=True)
        ytr_c = ytr - ytr.mean(0, keepdims=True)
        sig_k = (yv_c * ytr_c).mean(0)
        var_v = (yv_c ** 2).mean(0)
        mse_k = ((yv - zhat) ** 2).mean(0)
        exp_acc += (var_v - mse_k) / float(S)
        sig_acc += np.maximum(sig_k, 0.0) / float(S)

    out = {}
    for bnm, k1, k2 in bands:
        k2c = min(k2, D)
        den = float(sig_acc[k1:k2c].sum())
        num = float(exp_acc[k1:k2c].sum())
        out[f"FEV_{bnm}"] = round(100.0 * num / max(den, 1e-12), 2)
    out["sig_ratio_20_100_to_0_20"] = round(float(sig_acc[20:min(100, D)].sum() / max(sig_acc[0:20].sum(), 1e-12)), 3)
    return out


def compute_unbiased_fev_bands_4rep(
    Y_4rep_list: List[np.ndarray],
    preds_list: List[np.ndarray],
    W_basis: np.ndarray,
    bands: Tuple[Tuple[str, int, int], ...] = (("0..20", 0, 20), ("20..100", 20, 100), ("100..250", 100, 250)),
) -> Dict[str, float]:
    """Exact unbiased 4-repeat Whitened FEV (for unseen_340 T1 or cross-day LOSO T2, strictly LOFO calibrated!)."""
    S = len(Y_4rep_list)
    D = W_basis.shape[1]
    W64 = W_basis.astype(np.float64)

    Z_4 = [Y.reshape(Y.shape[0], 4, D).astype(np.float64) @ W64 for Y in Y_4rep_list]
    Zm = [z.mean(1) for z in Z_4]
    Zp = [p.astype(np.float64) @ W64 for p in preds_list]

    exp_acc = np.zeros(D, dtype=np.float64)
    sig_acc = np.zeros(D, dtype=np.float64)
    for vs in range(S):
        cal_ss = [s for s in range(S) if s != vs]
        yc = np.concatenate([Zm[cs] for cs in cal_ss], axis=0)
        pc = np.concatenate([Zp[cs] for cs in cal_ss], axis=0)
        ym, pm = yc.mean(0), pc.mean(0)
        vp = ((pc - pm) ** 2).mean(0)
        b = np.where(vp > 1e-8, ((yc - ym) * (pc - pm)).mean(0) / vp, 0.0)
        b = np.maximum(b, 0.0)
        a = ym - b * pm
        zhat = a[None, :] + b[None, :] * Zp[vs]

        # Exact unbiased signal variance from 4 repeats: Var(Z_mean) - Var_within / 4
        z_cur = Z_4[vs]  # (N, 4, D)
        zm_cur = Zm[vs]
        var_m = ((zm_cur - zm_cur.mean(0, keepdims=True)) ** 2).mean(0)
        var_w = ((z_cur - zm_cur[:, None, :]) ** 2).mean(axis=(0, 1)) * (4.0 / 3.0)
        sig_k = var_m - var_w / 4.0
        mse_k = ((zm_cur - zhat) ** 2).mean(0)
        exp_acc += (var_m - mse_k) / float(S)
        sig_acc += np.maximum(sig_k, 0.0) / float(S)

    out = {}
    for bnm, k1, k2 in bands:
        k2c = min(k2, D)
        den = float(sig_acc[k1:k2c].sum())
        num = float(exp_acc[k1:k2c].sum())
        out[f"FEV_{bnm}"] = round(100.0 * num / max(den, 1e-12), 2)
    return out


# =============================================================================
# 2. V7 ARCHITECTURE: HIGH-RES 64x64 + 32x32 + 16x16 CORE & K=4 SUBUNIT READOUT
# =============================================================================
class SharedVisualCoreV7(nn.Module):
    """Multi-scale 64->32->16 visual backbone exposing crisp 64x64 (`high_ch=32`) + 32x32 (`fine_ch=64`) + 16x16 (`core_ch=128`)."""

    def __init__(self, in_ch: int = 13, high_ch: int = 32, fine_ch: int = 64, core_ch: int = 128, use_high64: bool = True):
        super().__init__()
        self.in_ch = in_ch
        self.high_ch = high_ch if use_high64 else 0
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.use_high64 = use_high64

        if use_high64:
            # Crisp 3x3 fine branch at full 64x64 resolution (1 px/cell, no 7x7 blur!)
            self.high_branch = nn.Sequential(
                nn.Conv2d(in_ch, high_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(high_ch),
                nn.ELU(inplace=True),
                SEResBlock2D(high_ch, dilation=1),
            )
        else:
            self.high_branch = None

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_ch, 48, 7, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.Conv2d(48, fine_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(fine_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 32x32
            ConvNeXtSEBlock2D(fine_ch, dw_k=7, exp=2),
            SEResBlock2D(fine_ch, dilation=1),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(fine_ch, core_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(core_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 16x16
            ConvNeXtSEBlock2D(core_ch, dw_k=7, exp=2),
            SEResBlock2D(core_ch, dilation=1),
            SEResBlock2D(core_ch, dilation=2),
        )

    def forward(self, imgs: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        f64 = self.high_branch(imgs) if self.use_high64 else None
        f32 = self.stage1(imgs)            # (N, fine_ch, 32, 32)
        f16 = self.stage2(f32).flatten(2)  # (N, core_ch, 256)
        return f64, f32, f16


class MultiSubunitMouseReadoutV7(nn.Module):
    """Unified V6/V7 Mouse Readout supporting:
      - Exact zero-mean `sess_d_mu` across sessions (Fix 1)
      - Exact shift-offset evaluation `(oy_px, ox_px)` for fast 5x5 Soft Mixture-of-Shifts training (Fix 1)
      - Optional High-Res `64x64 + 32x32` Multi-Subunit (`K=4` continuous bilinear RF sample points/unit) Readout (Fix 3)
    """

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        high_ch: int = 32,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        use_surround: bool = True,
        use_sp_resid: bool = True,
        zero_mean_dmu: bool = True,
        use_multisubunit: bool = False,
        n_subunits: int = 4,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.high_ch = high_ch if use_multisubunit else 0
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.use_surround = use_surround
        self.use_sp_resid = use_sp_resid
        self.zero_mean_dmu = zero_mean_dmu
        self.use_multisubunit = use_multisubunit
        self.n_subunits = n_subunits if use_multisubunit else 0

        for sz in (32, 16):
            g1 = torch.linspace(-1.0, 1.0, sz)
            gy, gx = torch.meshgrid(g1, g1, indexing="ij")
            self.register_buffer(f"gy_{sz}", gy.reshape(1, sz * sz))
            self.register_buffer(f"gx_{sz}", gx.reshape(1, sz * sz))

        self.raw_mu = nn.Parameter(torch.randn(n_units, 2) * 0.05)
        self.raw_sig = nn.Parameter(torch.full((n_units, 2), 0.05))
        self.raw_rho = nn.Parameter(torch.zeros(n_units))
        self.raw_dmu2 = nn.Parameter(torch.zeros(n_units, 2)) if use_surround else None
        self.raw_sig2 = nn.Parameter(torch.full((n_units, 2), 0.30)) if use_surround else None
        self.surr_w = nn.Parameter(torch.zeros(n_units)) if use_surround else None
        self.sp16_resid = nn.Parameter(torch.zeros(n_units, 256)) if use_sp_resid else None

        self.feat_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * (1.0 / math.sqrt(core_ch)))
        if not use_multisubunit:
            self.fine_w = nn.Parameter(torch.randn(n_units, fine_ch, temp_rank) * (0.5 / math.sqrt(fine_ch)))
            self.sess_d_fine = nn.Parameter(torch.zeros(n_sessions, n_units, fine_ch, temp_rank))
        else:
            # K=4 learnable continuous bilinear RF subunit offsets around mu_u (init small +-1.5px diamond!)
            diamond = torch.tensor([[-0.22, 0.0], [0.22, 0.0], [0.0, -0.22], [0.0, 0.22]], dtype=torch.float32)
            if n_subunits != 4:
                ang = torch.linspace(0, 2 * math.pi, n_subunits + 1)[:-1]
                diamond = torch.stack([0.22 * torch.sin(ang), 0.22 * torch.cos(ang)], dim=-1)
            self.raw_sub_dmu = nn.Parameter(diamond[None].repeat(n_units, 1, 1) + torch.randn(n_units, n_subunits, 2) * 0.03)
            # Factorized compact subunit weights on 64x64 (high_ch=32) & 32x32 (fine_ch=64)
            self.sub64_w = nn.Parameter(torch.randn(n_units, n_subunits, high_ch, temp_rank) * (0.35 / math.sqrt(high_ch * n_subunits)))
            self.sub32_w = nn.Parameter(torch.randn(n_units, n_subunits, fine_ch, temp_rank) * (0.35 / math.sqrt(fine_ch * n_subunits)))
            self.sess_d_sub64 = nn.Parameter(torch.zeros(n_sessions, n_units, n_subunits, high_ch, temp_rank))
            self.sess_d_sub32 = nn.Parameter(torch.zeros(n_sessions, n_units, n_subunits, fine_ch, temp_rank))

        self.temp_basis = nn.Parameter(torch.randn(temp_rank, n_bins) * (1.0 / math.sqrt(temp_rank)))
        self.temp_delta = nn.Parameter(torch.zeros(n_units, temp_rank, n_bins))
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        self.sess_d_mu = nn.Parameter(torch.zeros(n_sessions, n_units, 2))
        self.sess_d_feat = nn.Parameter(torch.zeros(n_sessions, n_units, core_ch, temp_rank))
        self.sess_gain = nn.Parameter(torch.ones(n_sessions, n_units, n_bins))
        self.sess_bias = nn.Parameter(torch.zeros(n_sessions, n_units, n_bins))

    def _gaussian_masks(self, mu: torch.Tensor, sig: torch.Tensor, rho: torch.Tensor, sz: int) -> torch.Tensor:
        gy = getattr(self, f"gy_{sz}")
        gx = getattr(self, f"gx_{sz}")
        dy = (gy - mu[..., 0:1]) / sig[..., 0:1]
        dx = (gx - mu[..., 1:2]) / sig[..., 1:2]
        r = rho[..., None]
        inv_omr2 = 1.0 / (1.0 - r * r).clamp_min(0.25)
        q = (dy * dy - 2.0 * r * dy * dx + dx * dx) * inv_omr2
        return torch.softmax(-0.5 * q, dim=-1)

    def get_effective_d_mu(self, sess_idx: Optional[int] = None, d_mu_override: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        if d_mu_override is not None:
            return d_mu_override
        if sess_idx is None:
            return None
        if self.zero_mean_dmu:
            return self.sess_d_mu[sess_idx] - self.sess_d_mu.mean(dim=0)
        return self.sess_d_mu[sess_idx]

    def get_rf_params(
        self,
        d_mu: Optional[torch.Tensor] = None,
        d_raw_sig: Optional[torch.Tensor] = None,
        shift_px: Optional[Tuple[float, float]] = None,
    ):
        mu0 = 0.90 * torch.tanh(self.raw_mu)
        mu = (mu0 + 0.25 * torch.tanh(d_mu)) if d_mu is not None else mu0
        if shift_px is not None:
            # Convention: warp_raw_bicubic(dy, dx) moves stroke DOWN by +dy, RIGHT by +dx;
            # sampling unshifted feature map at mu - (dy, dx)*(2/63) sees the exact same shifted stroke!
            oy, ox = float(shift_px[0]), float(shift_px[1])
            off = torch.tensor([-oy * (2.0 / 63.0), -ox * (2.0 / 63.0)], dtype=mu.dtype, device=mu.device)
            mu = mu + off[None, :]
        mu = mu.clamp(-0.96, 0.96)
        rs = self.raw_sig + d_raw_sig if d_raw_sig is not None else self.raw_sig
        sig = (F.softplus(rs) + 0.05).clamp(max=1.10)
        rho = 0.65 * torch.tanh(self.raw_rho)
        return mu, sig, rho

    def _sample_subunits(self, feat_map: torch.Tensor, mu_u: torch.Tensor, d_sub_override: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Continuous bilinear sampling of `feat_map (N, C, H, W)` at `U x K` subunit points -> `(N, U, K, C)`."""
        N, C, _, _ = feat_map.shape
        raw_s = (self.raw_sub_dmu + d_sub_override) if d_sub_override is not None else self.raw_sub_dmu
        sub_off = 0.22 * torch.tanh(raw_s)  # up to +-7 px around unit RF center
        pts = (mu_u[:, None, :] + sub_off).clamp(-0.98, 0.98)  # (U, K, 2) in (y, x)
        # F.grid_sample expects (x, y) order!
        grid = torch.stack([pts[..., 1], pts[..., 0]], dim=-1)[None].expand(N, -1, -1, -1)  # (N, U, K, 2)
        sampled = F.grid_sample(feat_map, grid, mode="bilinear", padding_mode="zeros", align_corners=True)  # (N, C, U, K)
        return sampled.permute(0, 2, 3, 1).contiguous()  # (N, U, K, C)

    def forward_single(
        self,
        f64: Optional[torch.Tensor],
        f32: torch.Tensor,
        f16: torch.Tensor,
        sess_idx: Optional[int] = None,
        shift_px: Optional[Tuple[float, float]] = None,
    ) -> torch.Tensor:
        d_mu = self.get_effective_d_mu(sess_idx=sess_idx)
        mu, sig, rho = self.get_rf_params(d_mu=d_mu, shift_px=shift_px)
        g16 = self._gaussian_masks(mu, sig, rho, 16)
        if self.use_surround:
            mu2 = (mu + 0.35 * torch.tanh(self.raw_dmu2)).clamp(-0.96, 0.96)
            sig2 = (F.softplus(self.raw_sig2) + 0.08).clamp(max=1.4)
            sp16 = g16 + self.surr_w[:, None] * self._gaussian_masks(mu2, sig2, rho, 16)
        else:
            sp16 = g16
        if self.use_sp_resid:
            # Only apply static 16x16 residual cleanly when unshifted (or shift it via grid_sample!)
            if shift_px is None or (shift_px[0] == 0.0 and shift_px[1] == 0.0):
                sp16 = sp16 + self.sp16_resid
            else:
                oy, ox = float(shift_px[0]), float(shift_px[1])
                ty = -oy * (2.0 / 63.0); tx = -ox * (2.0 / 63.0)
                gy16 = self.gy_16.view(1, 16, 16) - ty
                gx16 = self.gx_16.view(1, 16, 16) - tx
                g_res = torch.stack([gx16, gy16], dim=-1).expand(self.n_units, 16, 16, 2)
                res_sh = F.grid_sample(self.sp16_resid.view(self.n_units, 1, 16, 16), g_res, mode="bilinear", padding_mode="zeros", align_corners=True).view(self.n_units, 256)
                sp16 = sp16 + res_sh

        hc = torch.einsum("ncp,up->nuc", f16, sp16)
        fw = self.feat_w if sess_idx is None else (self.feat_w + self.sess_d_feat[sess_idx])
        z = torch.einsum("nuc,ucr->nur", hc, fw)

        if not self.use_multisubunit:
            g32 = self._gaussian_masks(mu, (sig * 0.55).clamp(min=0.04), rho, 32)
            hf = torch.einsum("ncp,up->nuc", f32.flatten(2), g32)
            fnw = self.fine_w if sess_idx is None else (self.fine_w + self.sess_d_fine[sess_idx])
            z = z + torch.einsum("nuc,ucr->nur", hf, fnw)
        else:
            h64 = self._sample_subunits(f64, mu)  # (N, U, K, high_ch)
            h32 = self._sample_subunits(f32, mu)  # (N, U, K, fine_ch)
            w64 = self.sub64_w if sess_idx is None else (self.sub64_w + self.sess_d_sub64[sess_idx])
            w32 = self.sub32_w if sess_idx is None else (self.sub32_w + self.sess_d_sub32[sess_idx])
            z = z + torch.einsum("nukc,ukcr->nur", h64, w64) + torch.einsum("nukc,ukcr->nur", h32, w32)

        T = self.temp_basis[None] + self.temp_delta
        y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None] + self.sess_bias[sess_idx][None]
        return y

    def reg_loss(self, l2_delta: float = 800.0, l2_temp_delta: float = 0.2) -> torch.Tensor:
        d_mu_c = (self.sess_d_mu - self.sess_d_mu.mean(dim=0, keepdim=True)) if self.zero_mean_dmu else self.sess_d_mu
        loss = l2_delta * self.sess_d_feat.square().mean() + 2.0 * d_mu_c.square().mean()
        if not self.use_multisubunit:
            loss = loss + l2_delta * self.sess_d_fine.square().mean()
        else:
            loss = loss + l2_delta * (self.sess_d_sub64.square().mean() + self.sess_d_sub32.square().mean())
            loss = loss + 0.02 * self.raw_sub_dmu.square().mean()
            loss = loss + 0.02 * (self.sub64_w.square().mean() + self.sub32_w.square().mean())
        loss = loss + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
        loss = loss + l2_temp_delta * self.temp_delta.square().mean()
        if self.use_surround:
            loss = loss + 0.02 * self.surr_w.square().mean()
        if self.use_sp_resid:
            loss = loss + 0.08 * self.sp16_resid.abs().mean() + 2.0 * self.sp16_resid.square().mean()
        return loss


class V7CrossMouseModel(nn.Module):
    def __init__(
        self,
        mouse_specs: Dict[str, Tuple[int, int, int]],
        in_ch: int = 13,
        high_ch: int = 32,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        use_surround: bool = True,
        use_sp_resid: bool = True,
        zero_mean_dmu: bool = True,
        use_multisubunit: bool = False,
        n_subunits: int = 4,
    ):
        super().__init__()
        self.mouse_specs = dict(mouse_specs)
        self.use_multisubunit = use_multisubunit
        self.core = SharedVisualCoreV7(
            in_ch=in_ch, high_ch=high_ch, fine_ch=fine_ch, core_ch=core_ch, use_high64=use_multisubunit,
        )
        self.readouts = nn.ModuleDict({
            m: MultiSubunitMouseReadoutV7(
                n_units=U, n_bins=B, n_sessions=S,
                high_ch=high_ch, fine_ch=fine_ch, core_ch=core_ch, temp_rank=temp_rank,
                use_surround=use_surround, use_sp_resid=use_sp_resid,
                zero_mean_dmu=zero_mean_dmu, use_multisubunit=use_multisubunit, n_subunits=n_subunits,
            )
            for m, (U, B, S) in mouse_specs.items()
        })


# =============================================================================
# 3. TRAINER (FIX 1: 5x5 SOFT MIXTURE-OF-SHIFTS + NO BLIND JITTER + ZERO-MEAN d_mu)
# =============================================================================
def train_v7_cross_mouse(
    raw_1ch: np.ndarray,
    mouse_train_packs: Dict[str, dict],
    train_char_idx: np.ndarray,
    frontend: DifferentiableGaborDoG,
    O_dir: Optional[np.ndarray] = None,
    lam_aux: float = 50.0,
    tau_m: float = 6.0,
    use_mix5x5: bool = False,
    zero_mean_dmu: bool = True,
    use_multisubunit: bool = False,
    use_jitter: Optional[bool] = None,
    use_jitter_warmup: bool = False,
    freeze_stn_on_mix: bool = False,
    tau_sh: float = 1.5,
    prior_sh: float = 0.25,
    mix_warmup: int = 15,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V7CrossMouseModel, Dict[str, np.ndarray]]:
    """Unified controlled trainer supporting exact `v6_base`, `v6_zmdmu`, `fix1`, `fix2`, `fix3_hires4`, and combined!"""
    if use_jitter is None:
        use_jitter = not use_mix5x5
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    mice = list(mouse_train_packs.keys())
    N_tr = len(train_char_idx)
    mouse_specs = {
        m: (int(mouse_train_packs[m]["U"]), int(mouse_train_packs[m]["B"]), len(mouse_train_packs[m]["Y_list"]))
        for m in mice
    }
    model = V7CrossMouseModel(
        mouse_specs=mouse_specs, in_ch=frontend.out_ch,
        high_ch=32, fine_ch=64, core_ch=128, temp_rank=6,
        use_surround=True, use_sp_resid=True,
        zero_mean_dmu=zero_mean_dmu, use_multisubunit=use_multisubunit, n_subunits=4,
    ).to(device)

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    O_tr_t = (
        torch.as_tensor(O_dir[np.ix_(train_char_idx, train_char_idx)], dtype=torch.float32, device=device)
        if (O_dir is not None and lam_aux > 0.0) else None
    )

    gpu_m = {}
    stn_params = []
    for m in mice:
        pk = mouse_train_packs[m]
        U, B, S = mouse_specs[m]
        D = U * B
        n_reps = pk["Y_list"][0].shape[1]
        init_c = pk["init_shifts"][:, :2].astype(np.float32) - pk["init_shifts"][:, :2].mean(axis=0, keepdims=True)
        s_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
        s_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
        stn_params.extend([s_dy, s_dx])
        Ys_t = torch.stack([
            torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device)
            for Y in pk["Y_list"]
        ], dim=0)
        W_t = torch.as_tensor(pk["W"], dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(np.repeat(pk["su_mask"].astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
        # Empirical whitened noise variance per dim under W_t (ensures exact chi-squared scale for logsumexp!)
        with torch.no_grad():
            res_sample = (Ys_t[:, :512] - Ys_t[:, :512].mean(dim=2, keepdim=True)).reshape(-1, D)
            v_w_scale = float((res_sample @ W_t).square().mean().item()) * (n_reps / max(n_reps - 1.0, 1.0))
        gpu_m[m] = {
            "U": U, "B": B, "S": S, "D": D, "n_reps": n_reps,
            "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t,
            "v_w_scale": max(v_w_scale, 0.25),
        }

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    rf_params, other_params = [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("raw_mu", "raw_sig", "raw_rho", "raw_dmu2", "raw_sig2", "surr_w", "raw_sub_dmu")):
            rf_params.append(p)
        else:
            other_params.append(p)
    opt_m = torch.optim.AdamW([
        {"params": other_params, "lr": lr, "weight_decay": 1e-4},
        {"params": rf_params, "lr": lr * 3.0, "weight_decay": 0.0},
    ])
    sched_m = torch.optim.lr_scheduler.OneCycleLR(
        opt_m, max_lr=[lr, lr * 3.0], epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos",
    )
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992
    w_mouse = 1.0 / float(len(mice))
    r2_25 = torch.tensor([float(oy * oy + ox * ox) for oy, ox in GRID_25_2PX], dtype=torch.float32, device=device)

    model.train()
    q_ent_logs = []
    for ep in range(epochs):
        mix_active = use_mix5x5 and (ep >= mix_warmup)
        stn_active = (ep >= stn_warmup) and not (freeze_stn_on_mix and mix_active)
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            for m in mice:
                gm = gpu_m[m]
                S, D = gm["S"], gm["D"]
                w_ms = w_mouse / float(S)
                apply_jit = (use_jitter and not mix_active) or (use_mix5x5 and use_jitter_warmup and not mix_active)
                if apply_jit:
                    jy = torch.randint(-1, 2, (B_sz,), device=device).float()
                    jx = torch.randint(-1, 2, (B_sz,), device=device).float()
                else:
                    jy = None; jx = None

                for s in range(S):
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    if apply_jit:
                        xb_s = frontend(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                    else:
                        xb_s = frontend(warp_raw_bicubic(rb, dy_c[s], dx_c[s]))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f64_s, f32_s, f16_s = model.core(xb_s)
                    f64_f = f64_s.float() if f64_s is not None else None
                    f32_f = f32_s.float()
                    f16_f = f16_s.float()

                    reps_s = torch.randint(0, gm["n_reps"], (B_sz,), device=device)
                    yb_s = gm["Ys_t"][s, idx, reps_s]
                    m_s = gm["mask_t"][s]
                    yb_w = torch.matmul(yb_s * m_s, gm["W_t"])

                    if not mix_active:
                        pred_s = model.readouts[m].forward_single(f64_f, f32_f, f16_f, sess_idx=s).reshape(B_sz, D)
                        pred_w = torch.matmul(pred_s * m_s, gm["W_t"])
                        loss_ms = (pred_w - yb_w).square().mean()
                        if O_tr_t is not None and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                            loss_ms = loss_ms + _eocf_aux_loss_v6(pred_w[None], yb_w[None], O_tr_t, idx, tau_m, lam_aux, D)
                    else:
                        # End-to-End 5x5 (+-2px) Soft Mixture-of-Shifts (logsumexp) over whitened likelihood + gentle Gaussian prior!
                        ro = model.readouts[m]
                        pw_list = []
                        for oy, ox in GRID_25_2PX:
                            ps = ro.forward_single(f64_f, f32_f, f16_f, sess_idx=s, shift_px=(oy, ox)).reshape(B_sz, D)
                            pw_list.append(torch.matmul(ps * m_s, gm["W_t"]))
                        pw_25 = torch.stack(pw_list, dim=0)  # (25, B_sz, D)
                        d2_25 = (pw_25 - yb_w[None]).square().sum(dim=-1)  # (25, B_sz)
                        t_eff = float(tau_sh) * gm["v_w_scale"]
                        ell = -0.5 * d2_25 / t_eff - float(prior_sh) * r2_25[:, None]
                        # Exact scale-matched negative marginal log-likelihood!
                        loss_ms = -(2.0 * t_eff / float(D)) * torch.logsumexp(ell, dim=0).mean()
                        q_sh = torch.softmax(ell.detach(), dim=0)  # (25, B_sz)
                        if start == 0 and s == 0 and ep in (mix_warmup, epochs - 1):
                            ent_b = float((-(q_sh * torch.log2(q_sh.clamp_min(1e-12))).sum(dim=0)).mean().item())
                            maxq_b = float(q_sh.max(dim=0).values.mean().item())
                            q_ent_logs.append((m, ep, round(ent_b, 3), round(maxq_b, 3)))
                        if O_tr_t is not None and lam_aux > 0.0 and B_sz >= 8:
                            pred_w_exp = torch.einsum("kb,kbd->bd", q_sh, pw_25)
                            loss_ms = loss_ms + _eocf_aux_loss_v6(pred_w_exp[None], yb_w[None], O_tr_t, idx, tau_m, lam_aux, D)
                    (w_ms * loss_ms).backward()
                (w_mouse * model.readouts[m].reg_loss(l2_delta=800.0)).backward()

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
                        for es_p, p in zip(ema_stn, stn_params):
                            es_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, es_p in zip(stn_params, ema_stn):
                p.copy_(es_p)

    shifts_out = {}
    with torch.no_grad():
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.reset_running_stats()
                mod.momentum = None
        for m in mice:
            gm = gpu_m[m]
            S = gm["S"]
            dy_f = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
            dx_f = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
            shifts_out[m] = torch.stack([dy_f, dx_f], dim=1).cpu().numpy().astype(np.float32)
            for s in range(S):
                for start in range(0, N_tr, 128):
                    rb = raw_t[start:start + 128]
                    xb = frontend(warp_raw_bicubic(rb, dy_f[s], dx_f[s]))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        model.core(xb)
        model.eval()

    if q_ent_logs:
        print(f"    [Mix5x5 q_sh diag (mouse, ep, H_bits/4.64, max_q)] {q_ent_logs}", flush=True)
    del raw_t, gpu_m
    if O_tr_t is not None:
        del O_tr_t
    torch.cuda.empty_cache()
    return model, shifts_out


# =============================================================================
# 4. V7 PREDICTION, SHIFT-GRID, SOFT-DE-GAZED RESIDUALS & c1b EM ADAPTER
# =============================================================================
@torch.inference_mode()
def predict_v7_grid(
    model: V7CrossMouseModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    base_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    sess_idx: Optional[int] = None,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact image-warped shift-grid predictions (S_grid, N, D) for V7CrossMouseModel."""
    model.eval()
    ro = model.readouts[mouse]
    N = len(raw_1ch)
    D = ro.n_units * ro.n_bins
    by, bx = float(base_shift[0]), float(base_shift[1])
    out = np.zeros((len(shift_coords), N, D), dtype=np.float32)
    for si, (oy, ox) in enumerate(shift_coords):
        dy_t = torch.tensor(by + float(oy), dtype=torch.float32, device=device)
        dx_t = torch.tensor(bx + float(ox), dtype=torch.float32, device=device)
        for st in range(0, N, batch_size):
            rb = torch.as_tensor(raw_1ch[st:st + batch_size], dtype=torch.float32, device=device)
            xb = frontend(warp_raw_bicubic(rb, dy_t, dx_t))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f64, f32, f16 = model.core(xb)
            y = ro.forward_single(f64.float() if f64 is not None else None, f32.float(), f16.float(), sess_idx=sess_idx)
            out[si, st:st + batch_size] = y.reshape(len(rb), D).cpu().numpy()
    return out


@torch.no_grad()
def compute_soft_degazed_residuals(
    Y_sess_list: List[np.ndarray],
    preds_grid_list: List[np.ndarray],
    shift_coords: List[Tuple[float, float]],
    W_ref: np.ndarray,
    train_char_idx: Optional[np.ndarray] = None,
    gain_sigma: float = 0.20,
    temp_gaze: float = 1.0,
    prior_gaze: float = 0.25,
    shuffle_chars_null: bool = False,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Fix 2: Compute exact repeat-centered Soft-De-Gazed repeat residuals strictly on training data!

    For each training trial (s, i, r) with known training character c_i:
      1. Closed-form MAP trial gain g_hat(delta) = (y_w . mu_w + 1/sg^2) / (||mu_w||^2 + 1/sg^2)
      2. Soft shift posterior q_{i,r}(delta) = softmax(-0.5 * d2_marg(delta) / temp_gaze - prior_gaze * ||delta||^2)
      3. Soft-de-gazed expected response mu_tilde_{i,r} = sum_delta q_{i,r}(delta) * g_hat(delta) * mu_{c_i}(delta)
      4. Repeat-centered de-gazed residual (exact static model-error cancellation!):
             r_degazed_{i,r} = sqrt(R / (R-1)) * ( (y_{i,r} - y_bar_i) - (mu_tilde_{i,r} - mu_tilde_bar_i) )
    """
    S = len(Y_sess_list)
    N_all, R, U, B = Y_sess_list[0].shape
    D = U * B
    idx_use = np.arange(N_all) if train_char_idx is None else np.asarray(train_char_idx)
    N = len(idx_use)
    bessel = math.sqrt(float(R) / max(float(R) - 1.0, 1.0))

    W_t = torch.as_tensor(W_ref, dtype=torch.float32, device=device)
    # Estimate per-dim base variance under W_ref so temperature is exact chi-squared!
    raw_res_list = [((Y[idx_use] - Y[idx_use].mean(1, keepdims=True)).reshape(-1, D) * bessel).astype(np.float32) for Y in Y_sess_list]
    raw_res_all = np.concatenate(raw_res_list, axis=0)
    with torch.no_grad():
        raw_w = torch.as_tensor(raw_res_all[::2], dtype=torch.float32, device=device) @ W_t
        v_w = raw_w.square().mean(dim=0).clamp_min(1e-4)  # (D,)
        isd_t = 1.0 / torch.sqrt(v_w)
        del raw_w

    inv_sg2 = 1.0 / max(float(gain_sigma) ** 2, 1e-6)
    r2_t = torch.tensor([float(oy * oy + ox * ox) for oy, ox in shift_coords], dtype=torch.float32, device=device)
    S_grid = len(shift_coords)

    degazed_list = []
    rng = np.random.default_rng(31415)
    for s in range(S):
        Ys = Y_sess_list[s][idx_use].reshape(N, R, D)
        pg = preds_grid_list[s][:, idx_use, :]  # (S_grid, N, D)
        if shuffle_chars_null:
            perm = rng.permutation(N)
            pg = pg[:, perm, :]

        # Compute per-shift whitened templates (S_grid, N, D) & norms (S_grid, N)
        # Process in chunks of 512 chars to stay < 1.2 GB VRAM!
        mu_tilde = np.zeros((N, R, D), dtype=np.float32)
        for st in range(0, N, 512):
            en = min(st + 512, N)
            nc = en - st
            # (S_grid, nc, D)
            P_d = torch.as_tensor(pg[:, st:en, :], dtype=torch.float32, device=device)
            P_w = (P_d @ W_t) * isd_t[None, None, :]  # (S_grid, nc, D)
            pn2 = P_w.square().sum(dim=-1)  # (S_grid, nc)

            for r_i in range(R):
                Y_r = torch.as_tensor(Ys[st:en, r_i, :], dtype=torch.float32, device=device)  # (nc, D)
                Y_w = (Y_r @ W_t) * isd_t[None, :]  # (nc, D)
                yn2 = Y_w.square().sum(dim=-1)[None, :]  # (1, nc)
                yp = (P_w * Y_w[None, :, :]).sum(dim=-1)  # (S_grid, nc)
                d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
                # Closed-form marginal likelihood & MAP gain g_hat(delta)
                denom = 1.0 + (gain_sigma ** 2) * pn2
                proj = yp - pn2
                d2_m = (d2 - ((gain_sigma ** 2) * proj.square()) / denom).clamp_min(0.0)
                s_i = -0.5 * (d2_m + torch.log(denom))
                q = torch.softmax(s_i / float(temp_gaze) - float(prior_gaze) * r2_t[:, None], dim=0)  # (S_grid, nc)
                g_hat = ((yp + inv_sg2) / (pn2 + inv_sg2)).clamp(0.4, 1.8)  # (S_grid, nc)
                # Soft-de-gazed expected template in D-space!
                mt = torch.einsum("kn,knd->nd", q * g_hat, P_d)
                mu_tilde[st:en, r_i, :] = mt.cpu().numpy()
            del P_d, P_w, pn2

        # Exact repeat-centered soft-de-gazed residual!
        y_c = Ys - Ys.mean(axis=1, keepdims=True)
        m_c = mu_tilde - mu_tilde.mean(axis=1, keepdims=True)
        r_dg = ((y_c - m_c) * bessel).reshape(-1, D).astype(np.float32)
        degazed_list.append(r_dg)

    res_degazed = np.concatenate(degazed_list, axis=0)
    # Diagnostic: variance reduction ratio in W_ref modes 0..20 vs 20..100 vs 100..250!
    v_raw = ((raw_res_all.astype(np.float64) @ W_ref.astype(np.float64)) ** 2).mean(axis=0)
    v_dg = ((res_degazed.astype(np.float64) @ W_ref.astype(np.float64)) ** 2).mean(axis=0)
    diag = {
        "ratio_0_20": round(float(v_dg[:20].mean() / max(v_raw[:20].mean(), 1e-12)), 4),
        "ratio_20_100": round(float(v_dg[20:100].mean() / max(v_raw[20:100].mean(), 1e-12)), 4),
        "ratio_100_250": round(float(v_dg[100:min(250, D)].mean() / max(v_raw[100:min(250, D)].mean(), 1e-12)), 4),
        "ratio_all": round(float(v_dg.mean() / max(v_raw.mean(), 1e-12)), 4),
    }
    del W_t, v_w, isd_t
    torch.cuda.empty_cache()
    return res_degazed, diag


@torch.inference_mode()
def extract_v7_em_features(
    model: V7CrossMouseModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> dict:
    """Extract core features for fast Task 2 c1b EM for BOTH single-pt and K=4 multi-subunit V7 models."""
    model.eval()
    ro = model.readouts[mouse]
    N = len(raw_1ch)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    mu0, sig0, rho0 = ro.get_rf_params(d_mu=None)

    out_f16 = torch.zeros((N, ro.core_ch, 256), dtype=torch.float32, device=device)
    if not ro.use_multisubunit:
        g32 = ro._gaussian_masks(mu0, (sig0 * 0.55).clamp(min=0.04), rho0, 32)
        out_hf = torch.zeros((N, ro.n_units, ro.fine_ch), dtype=torch.float32, device=device)
        out_h64, out_h32 = None, None
    else:
        out_hf = None
        out_h64 = torch.zeros((N, ro.n_units, ro.n_subunits, ro.high_ch), dtype=torch.float32, device=device)
        out_h32 = torch.zeros((N, ro.n_units, ro.n_subunits, ro.fine_ch), dtype=torch.float32, device=device)

    for st in range(0, N, batch_size):
        rb0 = torch.as_tensor(raw_1ch[st:st + batch_size], dtype=torch.float32, device=device)
        en = st + len(rb0)
        for oy, ox in shifts:
            xb = frontend(warp_raw_bicubic(rb0, torch.tensor(float(dy + oy), device=device), torch.tensor(float(dx + ox), device=device)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f64, f32, f16 = model.core(xb)
            out_f16[st:en] += f16.float() / len(shifts)
            if not ro.use_multisubunit:
                out_hf[st:en] += torch.einsum("ncp,up->nuc", f32.float().flatten(2), g32) / len(shifts)
            else:
                out_h64[st:en] += ro._sample_subunits(f64.float(), mu0) / len(shifts)
                out_h32[st:en] += ro._sample_subunits(f32.float(), mu0) / len(shifts)
    return {"f16": out_f16, "hf": out_hf, "h64": out_h64, "h32": out_h32}


def fit_v7_slot_c1b_em(
    model: V7CrossMouseModel,
    mouse: str,
    feats: dict,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 5.0,
    steps: int = 70,
    lr: float = 2e-2,
    init_state: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Fast c1b EM readout adapter for V7CrossMouseModel (both single-pt and K=4 multi-subunit, with init_state warm-start)."""
    ro = model.readouts[mouse]
    U, B, Cc = ro.n_units, ro.n_bins, ro.core_ch
    D = U * B
    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        F16_bar = (P_t @ feats["f16"].reshape(feats["f16"].shape[0], Cc * 256)).reshape(P_t.shape[0], Cc, 256)
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
        fw0 = ro.feat_w.detach().clone()
        bias0 = ro.shared_bias.detach().clone()
        T0 = (ro.temp_basis[None] + ro.temp_delta).detach().clone()
        if not ro.use_multisubunit:
            HF_bar = (P_t @ feats["hf"].reshape(feats["hf"].shape[0], U * ro.fine_ch)).reshape(P_t.shape[0], U, ro.fine_ch)
            fnw0 = ro.fine_w.detach().clone()
        else:
            K = ro.n_subunits
            H64_bar = (P_t @ feats["h64"].reshape(feats["h64"].shape[0], U * K * ro.high_ch)).reshape(P_t.shape[0], U, K, ro.high_ch)
            H32_bar = (P_t @ feats["h32"].reshape(feats["h32"].shape[0], U * K * ro.fine_ch)).reshape(P_t.shape[0], U, K, ro.fine_ch)
            w64_0 = ro.sub64_w.detach().clone()
            w32_0 = ro.sub32_w.detach().clone()

    if init_state is not None:
        d_mu = nn.Parameter(init_state["d_mu"].clone().to(device))
        d_sig = nn.Parameter(init_state["d_sig"].clone().to(device))
        d_surr = nn.Parameter(init_state["d_surr"].clone().to(device))
        d_fw = nn.Parameter(init_state["d_fw"].clone().to(device))
        d_T = nn.Parameter(init_state["d_T"].clone().to(device))
        gain = nn.Parameter(init_state["gain"].clone().to(device))
        bias = nn.Parameter(init_state["bias"].clone().to(device))
    else:
        d_mu = nn.Parameter(torch.zeros(U, 2, device=device))
        d_sig = nn.Parameter(torch.zeros(U, 2, device=device))
        d_surr = nn.Parameter(torch.zeros(U, device=device))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        d_T = nn.Parameter(torch.zeros_like(T0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))
    params = [d_mu, d_sig, d_surr, d_fw, d_T, gain, bias]
    if not ro.use_multisubunit:
        d_fnw = nn.Parameter(init_state["d_fnw"].clone().to(device) if init_state is not None else torch.zeros_like(fnw0))
        params.append(d_fnw)
    else:
        d_w64 = nn.Parameter(init_state["d_w64"].clone().to(device) if init_state is not None else torch.zeros_like(w64_0))
        d_w32 = nn.Parameter(init_state["d_w32"].clone().to(device) if init_state is not None else torch.zeros_like(w32_0))
        params.extend([d_w64, d_w32])

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        mu, sig, rho = ro.get_rf_params(d_mu=d_mu, d_raw_sig=d_sig)
        g16 = ro._gaussian_masks(mu, sig, rho, 16)
        if ro.use_surround:
            mu2 = (mu + 0.35 * torch.tanh(ro.raw_dmu2)).clamp(-0.96, 0.96)
            sig2 = (F.softplus(ro.raw_sig2) + 0.08).clamp(max=1.4)
            sp16 = g16 + (ro.surr_w + d_surr)[:, None] * ro._gaussian_masks(mu2, sig2, rho, 16)
        else:
            sp16 = g16
        if ro.use_sp_resid:
            sp16 = sp16 + ro.sp16_resid
        hc = torch.einsum("ncp,up->nuc", F16_bar, sp16)
        z = torch.einsum("nuc,ucr->nur", hc, fw0 + d_fw)
        if not ro.use_multisubunit:
            z = z + torch.einsum("nuc,ucr->nur", HF_bar, fnw0 + d_fnw)
            reg_f = d_fnw.square().sum()
        else:
            z = z + torch.einsum("nukc,ukcr->nur", H64_bar, w64_0 + d_w64) + torch.einsum("nukc,ukcr->nur", H32_bar, w32_0 + d_w32)
            reg_f = d_w64.square().sum() + d_w32.square().sum()
        y = torch.einsum("nur,urb->nub", z, T0 + d_T) + bias0[None]
        pred = (y * gain[None] + bias[None]).reshape(-1, D)
        diff_w = (pred - Y_t) @ W_t
        reg = (
            l2_pull * (d_fw.square().sum() + reg_f) / D
            + (l2_pull * 0.5) * d_T.square().sum() / D
            + 0.5 * ((gain - 1.0).square().sum() + bias.square().sum()) / D
            + 1.0 * (d_mu.square().mean() + d_sig.square().mean() + 0.5 * d_surr.square().mean())
        )
        (diff_w.square().mean() + reg).backward()
        opt.step()
        sched.step()

    with torch.inference_mode():
        mu, sig, rho = ro.get_rf_params(d_mu=d_mu, d_raw_sig=d_sig)
        g16 = ro._gaussian_masks(mu, sig, rho, 16)
        if ro.use_surround:
            mu2 = (mu + 0.35 * torch.tanh(ro.raw_dmu2)).clamp(-0.96, 0.96)
            sig2 = (F.softplus(ro.raw_sig2) + 0.08).clamp(max=1.4)
            sp16 = g16 + (ro.surr_w + d_surr)[:, None] * ro._gaussian_masks(mu2, sig2, rho, 16)
        else:
            sp16 = g16
        if ro.use_sp_resid:
            sp16 = sp16 + ro.sp16_resid
        hc_all = torch.einsum("ncp,up->nuc", feats["f16"], sp16)
        z_all = torch.einsum("nuc,ucr->nur", hc_all, fw0 + d_fw)
        if not ro.use_multisubunit:
            z_all = z_all + torch.einsum("nuc,ucr->nur", feats["hf"], fnw0 + d_fnw)
        else:
            z_all = z_all + torch.einsum("nukc,ukcr->nur", feats["h64"], w64_0 + d_w64) + torch.einsum("nukc,ukcr->nur", feats["h32"], w32_0 + d_w32)
        y_all = torch.einsum("nur,urb->nub", z_all, T0 + d_T) + bias0[None]
        pred_all = (y_all * gain[None] + bias[None]).reshape(-1, D).cpu().numpy().astype(np.float32)

    state = {
        "d_mu": d_mu.detach().cpu(), "d_sig": d_sig.detach().cpu(), "d_surr": d_surr.detach().cpu(),
        "d_fw": d_fw.detach().cpu(), "d_T": d_T.detach().cpu(), "gain": gain.detach().cpu(), "bias": bias.detach().cpu(),
    }
    if not ro.use_multisubunit:
        state["d_fnw"] = d_fnw.detach().cpu()
    else:
        state["d_w64"] = d_w64.detach().cpu()
        state["d_w32"] = d_w32.detach().cpu()
    return pred_all, state


@torch.inference_mode()
def find_day_shift_v7(
    model: V7CrossMouseModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    Y_m: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    max_shift: int = 7,
    temp_cos: float = 0.05,
    prior_lam: float = 5e-5,
    gate_min: float = 0.0,
    z_gate: float = 2.5,
    k_sub: int = 48,
    n_null: int = 8,
    device: str = "cuda:0",
    return_z: bool = True,
) -> Tuple[float, ...]:
    """SwapGuard-Clean Wiener-Weighted Isotropic ZCA Cosine-Sinkhorn Shift Finder for V7CrossMouseModel (exact parity with find_day_shift_v5)."""
    N, D = Y_m.shape
    ro = model.readouts[mouse]
    U, B_bins = ro.n_units, ro.n_bins
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)
    Yw = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Yw_c = Yw - Yw.mean(0, keepdim=True)

    Y_m_ub = Y_m.reshape(N, U, B_bins)
    Yw_nulls_c = []
    for k in range(n_null):
        perm_u = np.random.default_rng(1337 + k * 97).permutation(U)
        Y_up = Y_m_ub[:, perm_u, :].reshape(N, D)
        Yu = (torch.as_tensor(Y_up, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_nulls_c.append(Yu - Yu.mean(0, keepdim=True))

    def pred_one(dy_v: float, dx_v: float) -> np.ndarray:
        return predict_v7_grid(model, mouse, raw_1ch, frontend, (dy_v, dx_v), [(0.0, 0.0)], sess_idx=None, batch_size=256, device=device)[0]

    p0 = pred_one(0.0, 0.0)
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

    def eval_delta(p_np: np.ndarray, dy_v: float, dx_v: float) -> Tuple[float, np.ndarray]:
        Pw = (torch.as_tensor(p_np, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw_c = Pw - Pw.mean(0, keepdim=True)
        B_hat = _zca_weighted_unit(Pw_c @ V_K, w_vec, reg=0.05)
        dr_r = _sinkhorn_ecos_from_hat(A_r, B_hat, temp_cos=temp_cos) - sc0_r
        dr_ns = np.array([_sinkhorn_ecos_from_hat(An, B_hat, temp_cos=temp_cos) for An in A_ns], dtype=np.float64) - sc0_ns
        return float(dr_r - dr_ns.mean()) - prior_lam * (dy_v * dy_v + dx_v * dx_v), dr_ns

    lim_c = (max_shift // 2) * 2
    coarse = [(dy, dx) for dy in range(-lim_c, lim_c + 1, 2) for dx in range(-lim_c, lim_c + 1, 2)]
    c_sc, null_vars_nz = [], []
    for dy, dx in coarse:
        if dy == 0 and dx == 0:
            c_sc.append(0.0); continue
        cg, dns = eval_delta(pred_one(float(dy), float(dx)), float(dy), float(dx))
        c_sc.append(cg); null_vars_nz.append(float(np.var(dns, ddof=1)))
    se_factor = 1.0 + 1.0 / float(max(n_null, 1))
    null_sd = float(math.sqrt(max(float(np.mean(null_vars_nz)) * se_factor, 1e-12)))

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
    for dy, dx in sorted(cand_int):
        if dy == 0 and dx == 0:
            continue
        cg, _ = eval_delta(pred_one(float(dy), float(dx)), float(dy), float(dx))
        if cg > best_gain:
            best_gain, best_y, best_x = cg, float(dy), float(dx)

    by0, bx0 = best_y, best_x
    for oy in (-0.5, 0.0, 0.5):
        for ox in (-0.5, 0.0, 0.5):
            if oy == 0.0 and ox == 0.0:
                continue
            ny, nx = by0 + oy, bx0 + ox
            if abs(ny) > max_shift or abs(nx) > max_shift:
                continue
            cg, _ = eval_delta(pred_one(ny, nx), ny, nx)
            if cg > best_gain:
                best_gain, best_y, best_x = cg, ny, nx

    z_peak = float(best_gain / max(null_sd, 1e-6))
    if best_gain < float(gate_min) or z_peak < float(z_gate):
        return (0.0, 0.0, 0.0, z_peak) if return_z else (0.0, 0.0, 0.0)
    return (best_y, best_x, float(best_gain), z_peak) if return_z else (best_y, best_x, float(best_gain))


# =============================================================================
# 5. BASELINE WHITENED-FEV DIAGNOSTIC ON SAVED PROD_V6 MODELS
# =============================================================================
def run_baseline_fev_diag(raw_1ch: np.ndarray, g2: DifferentiableGabor, fe_dog: DifferentiableGaborDoG, device: str = "cuda:0") -> Tuple[dict, Dict[str, np.ndarray]]:
    """Measure exact unbiased Whitened FEV (modes 0..20 vs 20..100 vs 100..250) on saved prod_v6 A5_v6_eocf & V6_CrossMouse!

    Also returns fixed canonical `W_ref_by_mouse` (from V6_CrossMouse raw res_3) so ALL Fast-Knife 3 variants are
    compared on the EXACT SAME canonical eigenmode basis `0..20` vs `20..100`!
    """
    print("\n" + "=" * 124)
    print("FAST-KNIFE 3 DIAGNOSTIC: BASELINE WHITENED FEV (`modes 0..20` vs `20..100` vs `100..250`) ON SAVED PROD_V6 MODELS")
    print("=" * 124, flush=True)
    diag_out = {}
    W_ref_by_mouse = {}

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

        # Evaluate V6_CrossMouse (t3_joint_seed_0..1) and build canonical W_ref from it!
        wait_for_free_vram(1.6)
        cm_ms, cm_shs = [], []
        for sd in range(2):
            m, shm, _ = load_v6_crossmouse_ckpt(PROD_V6_DIR / "V6_CrossMouse" / f"t3_joint_seed_{sd}.pt", device=device)
            cm_ms.append(m); cm_shs.append(shm[mouse])
        preds_cm = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in cm_shs]
            preds_cm[s] = predict_v6_tta(cm_ms, mouse, raw_1ch, fe_dog, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)
        for m in cm_ms:
            del m
        torch.cuda.empty_cache()

        sc_ref = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_cm.mean(0))
        W_ref_by_mouse[mouse] = sc_ref.W.copy()
        fev_cm = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_cm, sc_ref.W)

        # Evaluate A5_v6_eocf (t3_cal_seed_0..1) on the EXACT SAME canonical W_ref!
        wait_for_free_vram(1.6)
        a5_ms, a5_shs = [], []
        for sd in range(2):
            m, sh = load_v5_pyramid_checkpoint(PROD_V6_DIR / mouse / "A5_v6_eocf" / f"t3_cal_seed_{sd}.pt", device=device)
            a5_ms.append(m); a5_shs.append(sh)
        preds_a5 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in a5_shs]
            preds_a5[s] = predict_stn_tta(a5_ms, raw_1ch, g2, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, is_pyramid=True, device=device)
        for m in a5_ms:
            del m
        torch.cuda.empty_cache()
        fev_a5 = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_a5, sc_ref.W)

        diag_out[mouse] = {"V6_CrossMouse_2sd": fev_cm, "A5_v6_eocf_2sd": fev_a5}
        print(f"  [{mouse}] V6_CrossMouse (2sd, canonical W_ref): {fev_cm}", flush=True)
        print(f"  [{mouse}] A5_v6_eocf    (2sd, canonical W_ref): {fev_a5}", flush=True)

    return diag_out, W_ref_by_mouse


# =============================================================================
# 6. CONTROLLED 1-SEED ABLATIONS ON TASK 3, TASK 1 UNSEEN-340, & TASK 2 LOSO
# =============================================================================
def eval_v7_t3_full(
    model: V7CrossMouseModel,
    shifts_by_m: Dict[str, np.ndarray],
    data_m: dict,
    W_ref_by_m: Dict[str, np.ndarray],
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    res_override_by_m: Optional[Dict[str, np.ndarray]] = None,
    device: str = "cuda:0",
) -> Tuple[dict, Dict[str, np.ndarray]]:
    """Evaluate 1-seed V7 model on ALL-8 Task 3 (Whitened FEV on canonical W_ref & own W, TTA OCF, MG25+ptGain OCF, ex_dSG, MI)."""
    all_chars = np.arange(N_CHARS_TRAIN)
    idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
    c0_idx = GRID_25_2PX.index((0.0, 0.0))
    out_m = {}
    preds_grid_by_m = {}

    for mouse in ("mice1", "mice2"):
        dm = data_m[mouse]
        D = dm["D"]; Y_tr_3 = dm["Y_tr_3"]; Y_val_3 = dm["Y_val_3"]
        res_use = dm["res_3"] if (res_override_by_m is None or mouse not in res_override_by_m) else res_override_by_m[mouse]
        sh = shifts_by_m[mouse]

        pg_all = []
        preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_c0 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pg_s = predict_v7_grid(model, mouse, raw_1ch, fe_dog, (float(sh[s, 0]), float(sh[s, 1])), GRID_25_2PX, sess_idx=s, batch_size=256, device=device)
            pg_all.append(pg_s)
            preds_tta[s] = pg_s[idx_9].mean(axis=0)
            preds_c0[s] = pg_s[c0_idx]
        preds_grid_by_m[mouse] = pg_all

        # Unbiased Whitened FEV on canonical W_ref (both TTA & sharp center c0!) AND own W
        fev_ref_tta = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_tta, W_ref_by_m[mouse])
        fev_ref_c0 = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_c0, W_ref_by_m[mouse])

        same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
        oth_l = []
        for s in range(4):
            oths = [os for os in range(4) if os != s]
            ds = np.sqrt((sh[oths, 0] - sh[s, 0]) ** 2 + (sh[oths, 1] - sh[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
            oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

        sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_use, preds_tta.mean(0))
        W_inv = np.linalg.inv(sc3.W)
        V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        fev_own = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_tta, sc3.W)

        # Evaluate BOTH standard TTA OCF AND MG25+ptGain OCF with strict LOFO temperatures!
        lls_tta, lls_mg25 = [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
            srcs_c = [np.concatenate([preds_tta[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
            Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
            ll_tta = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds_tta[val_s], same_l[val_s], oth_l[val_s]], W_inv=W_inv), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
            lls_tta.append(ll_tta)

            W_gpu = torch.as_tensor(sc_cv.W, dtype=torch.float32, device=device)
            b_gpu = torch.as_tensor(sc_cv.b, dtype=torch.float32, device=device)
            w0_g = torch.as_tensor(Web[:, 0], dtype=torch.float32, device=device)
            w1_g = torch.as_tensor(Web[:, 1], dtype=torch.float32, device=device)
            w2_g = torch.as_tensor(Web[:, 2], dtype=torch.float32, device=device)
            base_w_g = (torch.as_tensor(same_l[val_s], dtype=torch.float32, device=device) @ W_gpu) * w1_g[None, :] + (torch.as_tensor(oth_l[val_s], dtype=torch.float32, device=device) @ W_gpu) * w2_g[None, :]
            mu_g_w = [
                (b_gpu[None, :] * ((torch.as_tensor(pg_all[val_s][si], dtype=torch.float32, device=device) @ W_gpu) * w0_g[None, :] + base_w_g)).cpu().numpy().astype(np.float32)
                for si in range(len(GRID_25_2PX))
            ]
            del W_gpu, b_gpu, w0_g, w1_g, w2_g, base_w_g
            ll_mg = score_grid_microgaze_gpu(Y_val_3[val_s], mu_g_w, GRID_25_2PX, sc_cv, V_s3[val_s], kappa=0.5, gain_sigma=0.20, temp_gaze=0.80, prior_gaze=0.25, device=device, templates_in_w_space=True)
            lls_mg25.append(ll_mg)

        ts_tta = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_tta]
        ts_mg = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_mg25]
        r_tta_l, r_mg_l = [], []
        for vs in range(4):
            cal_ss = [s for s in range(4) if s != vs]
            r_tta_l.append(eval_ll_exact_analytical(lls_tta[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_tta[cs] for cs in cal_ss])) * 0.90, device=device))
            r_mg_l.append(eval_ll_exact_analytical(lls_mg25[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_mg[cs] for cs in cal_ss])) * 0.90, device=device))

        sh_span = [round(float(sh[:, 0].max() - sh[:, 0].min()), 2), round(float(sh[:, 1].max() - sh[:, 1].min()), 2)]
        out_m[mouse] = {
            "fev_ref_tta": fev_ref_tta,
            "fev_ref_c0": fev_ref_c0,
            "fev_own": fev_own,
            "tta_OCF": float(np.mean([r["OCF"] for r in r_tta_l])),
            "tta_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_tta_l])),
            "tta_MI": float(np.mean([r["MI"] for r in r_tta_l])),
            "mg25_OCF": float(np.mean([r["OCF"] for r in r_mg_l])),
            "mg25_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_mg_l])),
            "mg25_MI": float(np.mean([r["MI"] for r in r_mg_l])),
            "mg25_Top1": float(np.mean([r["Top1"] for r in r_mg_l])),
            "shift_span_yx": sh_span,
        }
    return out_m, preds_grid_by_m


def unit_test_shift_coordinate_sign(fe_dog: DifferentiableGaborDoG, raw_1ch: np.ndarray, device: str = "cuda:0") -> None:
    """Verify exact sign parity between `warp_raw_bicubic(img, oy, ox)` and readout coordinate offset `shift_px=(oy, ox)` on 64x64!"""
    torch.manual_seed(0)
    m = V7CrossMouseModel({"mice1": (32, 4, 2)}, in_ch=fe_dog.out_ch, use_multisubunit=True, zero_mean_dmu=True).to(device).eval()
    rb = torch.as_tensor(raw_1ch[:32], dtype=torch.float32, device=device)
    with torch.no_grad():
        f64_0, f32_0, f16_0 = m.core(fe_dog(rb))
        ro = m.readouts["mice1"]
        # Compare f64 subunit sampling directly (100% translation-equivariant at 64x64!)
        for oy, ox in ((2.0, 0.0), (0.0, -2.0), (-1.0, 2.0)):
            f64_w, _, _ = m.core(fe_dog(warp_raw_bicubic(rb, torch.tensor(oy, device=device), torch.tensor(ox, device=device))))
            mu0, _, _ = ro.get_rf_params(shift_px=None)
            mu_sh, _, _ = ro.get_rf_params(shift_px=(oy, ox))
            h_img = ro._sample_subunits(f64_w, mu0)
            h_crd = ro._sample_subunits(f64_0, mu_sh)
            # Check correlation for right sign vs flipped sign
            mu_bad, _, _ = ro.get_rf_params(shift_px=(-oy, -ox))
            h_bad = ro._sample_subunits(f64_0, mu_bad)
            c_ok = float(torch.corrcoef(torch.stack([h_img.flatten(), h_crd.flatten()]))[0, 1].item())
            c_bad = float(torch.corrcoef(torch.stack([h_img.flatten(), h_bad.flatten()]))[0, 1].item())
            assert c_ok > 0.99 and c_ok > c_bad + 0.3, f"Shift sign test FAIL ({oy},{ox}): c_ok={c_ok:.4f}, c_bad={c_bad:.4f}"
        # Also test full forward_single (including sp16_resid & Gaussian2D) with non-zero sp16_resid!
        ro.sp16_resid.data.normal_(0, 0.2)
        f64_w, f32_w, f16_w = m.core(fe_dog(warp_raw_bicubic(rb, torch.tensor(2.0, device=device), torch.tensor(-2.0, device=device))))
        y_img = ro.forward_single(f64_w, f32_w, f16_w)
        y_ok = ro.forward_single(f64_0, f32_0, f16_0, shift_px=(2.0, -2.0))
        y_bad = ro.forward_single(f64_0, f32_0, f16_0, shift_px=(-2.0, 2.0))
        cf_ok = float(torch.corrcoef(torch.stack([y_img.flatten(), y_ok.flatten()]))[0, 1].item())
        cf_bad = float(torch.corrcoef(torch.stack([y_img.flatten(), y_bad.flatten()]))[0, 1].item())
        assert cf_ok > 0.88 and cf_ok > cf_bad + 0.30, f"Full forward shift sign FAIL: cf_ok={cf_ok:.4f}, cf_bad={cf_bad:.4f}"
    print(f"[UNIT TEST PASS] Shift-coordinate sign verified (f64 corr={c_ok:.5f}, full corr={cf_ok:.4f} vs wrong={cf_bad:.4f})", flush=True)
    del m
    torch.cuda.empty_cache()


def run_t3_and_t1_and_t2_poc(
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    W_ref_by_m: Dict[str, np.ndarray],
    run_t2_loso: bool = True,
    device: str = "cuda:0",
) -> dict:
    all_chars = np.arange(N_CHARS_TRAIN)
    FK3_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare Task 3 raw data packs once
    packs_t3, data_t3 = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t3.npy")
        packs_t3[mouse] = {"Y_list": Y_tr_3, "W": W_3, "init_shifts": init_sh3, "su_mask": su_3, "U": U, "B": B}
        data_t3[mouse] = {"Y_tr_3": Y_tr_3, "Y_val_3": Y_val_3, "res_3": res_3, "U": U, "B": B, "D": D}

    results = {"t3_poc": {}, "degaze_diag": {}, "t1_poc": {}, "t2_poc": {}}

    # =========================================================================
    # A. CONTROLLED 1-SEED TASK 3 ABLATIONS (v6_base, fix1, fix2, fix3, fix123)
    # =========================================================================
    print("\n" + "=" * 124)
    print("FAST-KNIFE 3A: CONTROLLED 1-SEED TASK 3 ABLATIONS (Whitened FEV 0..20 / 20..100 + ALL-8 T3 OCF & ex_dSG)")
    print("=" * 124, flush=True)

    def _print_t3(tag: str, r: dict, base_r: Optional[dict] = None):
        m1, m2 = r["mice1"], r["mice2"]
        o_mg = 0.5 * (m1["mg25_OCF"] + m2["mg25_OCF"])
        d_mg = 0.5 * (m1["mg25_ex_dSG"] + m2["mg25_ex_dSG"])
        mi_mg = 0.5 * (m1["mg25_MI"] + m2["mg25_MI"])
        o_tta = 0.5 * (m1["tta_OCF"] + m2["tta_OCF"])
        b_mg = 0.5 * (base_r["mice1"]["mg25_OCF"] + base_r["mice2"]["mg25_OCF"]) if base_r else o_mg
        print(
            f"  [{tag:18s}] MG25={o_mg:6.3f} ({o_mg-b_mg:+6.3f}) ex_dSG={d_mg:+6.3f} MI={mi_mg:.3f}b | TTA={o_tta:6.3f} "
            f"| m1 FEV(0..20/20..100)={m1['fev_ref_c0']['FEV_0..20']:5.1f}/{m1['fev_ref_c0']['FEV_20..100']:5.1f}% (tta {m1['fev_ref_tta']['FEV_20..100']:4.1f}%) "
            f"| m2 FEV={m2['fev_ref_c0']['FEV_0..20']:5.1f}/{m2['fev_ref_c0']['FEV_20..100']:5.1f}% | sh_span={m1['shift_span_yx']}/{m2['shift_span_yx']}",
            flush=True,
        )

    # 1) v6_base (exact baseline control)
    wait_for_free_vram(1.6)
    t_s = time.time()
    m_base, sh_base = train_v7_cross_mouse(
        raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
        use_mix5x5=False, zero_mean_dmu=False, use_multisubunit=False, epochs=90, seed=7300, device=device,
    )
    r_base, _ = eval_v7_t3_full(m_base, sh_base, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, device=device)
    results["t3_poc"]["v6_base"] = r_base
    _print_t3("v6_base", r_base)
    del m_base; torch.cuda.empty_cache()

    # 2) fix1_mix5x5 (NO blind jitter + zero-mean sess_d_mu + 5x5 Soft Mixture-of-Shifts!)
    wait_for_free_vram(1.6)
    m_f1, sh_f1 = train_v7_cross_mouse(
        raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
        use_mix5x5=True, zero_mean_dmu=True, use_multisubunit=False, tau_sh=1.5, prior_sh=0.25, epochs=90, seed=7300, device=device,
    )
    r_f1, pg_f1 = eval_v7_t3_full(m_f1, sh_f1, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, device=device)
    results["t3_poc"]["fix1_mix5x5"] = r_f1
    _print_t3("fix1_mix5x5", r_f1, r_base)

    # 3) Fix 2: Compute Soft-De-Gazed Residuals strictly on rep=0..2 training data using sharp `fix1_mix5x5`!
    res_dg_by_m, packs_t3_dg = {}, {}
    for mouse in ("mice1", "mice2"):
        r_dg, d_real = compute_soft_degazed_residuals(
            data_t3[mouse]["Y_tr_3"], pg_f1[mouse], GRID_25_2PX, W_ref_by_m[mouse],
            gain_sigma=0.20, temp_gaze=1.0, prior_gaze=0.25, shuffle_chars_null=False, device=device,
        )
        _, d_null = compute_soft_degazed_residuals(
            data_t3[mouse]["Y_tr_3"], pg_f1[mouse], GRID_25_2PX, W_ref_by_m[mouse],
            gain_sigma=0.20, temp_gaze=1.0, prior_gaze=0.25, shuffle_chars_null=True, device=device,
        )
        res_dg_by_m[mouse] = r_dg
        results["degaze_diag"][mouse] = {"real": d_real, "null": d_null}
        print(f"  [Fix 2 DeGaze Diag {mouse}] REAL V_dg/V_raw={d_real} | NULL V_dg/V_raw={d_null}", flush=True)
        packs_t3_dg[mouse] = {**packs_t3[mouse], "W": compute_whitener(r_dg, alpha=0.60)}

    # 3a) Fix 2 scoring-only on fix1_mix5x5
    r_f1_dgsc, _ = eval_v7_t3_full(m_f1, sh_f1, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, res_override_by_m=res_dg_by_m, device=device)
    results["t3_poc"]["fix1+fix2_score"] = r_f1_dgsc
    _print_t3("fix1+fix2_score", r_f1_dgsc, r_base)
    del m_f1, pg_f1; torch.cuda.empty_cache()

    # 3b) Fix 1 + Fix 2 retrained with W_degazed!
    wait_for_free_vram(1.6)
    m_f12, sh_f12 = train_v7_cross_mouse(
        raw_1ch, packs_t3_dg, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
        use_mix5x5=True, zero_mean_dmu=True, use_multisubunit=False, tau_sh=1.5, prior_sh=0.25, epochs=90, seed=7300, device=device,
    )
    r_f12, _ = eval_v7_t3_full(m_f12, sh_f12, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, res_override_by_m=res_dg_by_m, device=device)
    results["t3_poc"]["fix1+fix2_full"] = r_f12
    _print_t3("fix1+fix2_full", r_f12, r_base)
    del m_f12; torch.cuda.empty_cache()

    # 4) Fix 3 alone: High-Res 64x64 + 32x32 K=4 Multi-Subunit Readout (on baseline training!)
    wait_for_free_vram(1.6)
    m_f3, sh_f3 = train_v7_cross_mouse(
        raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
        use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=True, epochs=90, seed=7300, device=device,
    )
    r_f3, _ = eval_v7_t3_full(m_f3, sh_f3, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, device=device)
    results["t3_poc"]["fix3_hires4"] = r_f3
    _print_t3("fix3_hires4", r_f3, r_base)
    del m_f3; torch.cuda.empty_cache()

    # 5) Fix 1 + Fix 3 (5x5 mix + High-Res K=4 Subunit, raw W) & Fix 1 + Fix 2 + Fix 3 (ALL combined!)
    wait_for_free_vram(1.6)
    m_f13, sh_f13 = train_v7_cross_mouse(
        raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
        use_mix5x5=True, zero_mean_dmu=True, use_multisubunit=True, tau_sh=1.5, prior_sh=0.25, epochs=90, seed=7300, device=device,
    )
    r_f13, _ = eval_v7_t3_full(m_f13, sh_f13, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, device=device)
    results["t3_poc"]["fix1+fix3"] = r_f13
    _print_t3("fix1+fix3", r_f13, r_base)
    del m_f13; torch.cuda.empty_cache()

    wait_for_free_vram(1.6)
    m_f123, sh_f123 = train_v7_cross_mouse(
        raw_1ch, packs_t3_dg, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
        use_mix5x5=True, zero_mean_dmu=True, use_multisubunit=True, tau_sh=1.5, prior_sh=0.25, epochs=90, seed=7300, device=device,
    )
    r_f123, _ = eval_v7_t3_full(m_f123, sh_f123, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, res_override_by_m=res_dg_by_m, device=device)
    results["t3_poc"]["fix123_all"] = r_f123
    _print_t3("fix123_all", r_f123, r_base)
    del m_f123; torch.cuda.empty_cache()
    (FK3_DIR / "fk3_t3_poc_partial.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Determine best winning T3 configuration for T1 & T2 head-to-head vs v6_base!
    cand_tags = ["fix1_mix5x5", "fix1+fix2_full", "fix3_hires4", "fix1+fix3", "fix123_all"]
    best_tag = max(cand_tags, key=lambda t: 0.5 * (results["t3_poc"][t]["mice1"]["mg25_OCF"] + results["t3_poc"][t]["mice2"]["mg25_OCF"]))
    print(f"\n  >>> Best FK3 T3 variant: `{best_tag}` (advancing `{best_tag}` + `fix123_all` vs `v6_base` to T1 unseen_340 & T2 ALL-8 LOSO!) <<<", flush=True)
    eval_tags = ["v6_base", best_tag] if best_tag == "fix123_all" else ["v6_base", best_tag, "fix123_all"]

    def _tag_flags(tag: str) -> Tuple[bool, bool, bool, bool]:
        # (use_mix5x5, use_degaze, use_multisubunit, zero_mean_dmu)
        if tag == "v6_base":
            return (False, False, False, False)
        if tag == "fix1_mix5x5":
            return (True, False, False, True)
        if tag == "fix1+fix2_full":
            return (True, True, False, True)
        if tag == "fix3_hires4":
            return (False, False, True, True)
        if tag == "fix1+fix3":
            return (True, False, True, True)
        return (True, True, True, True)  # fix123_all

    # =========================================================================
    # B. TASK 1 `unseen_340` STRICT CHARACTER-DISJOINT CHECK (WITH 4-REP FEV!)
    # =========================================================================
    print("\n" + "=" * 124)
    print(f"FAST-KNIFE 3B: TASK 1 UNSEEN-340 HEAD-TO-HEAD ({eval_tags}) + UNBIASED 4-REPEAT CHARACTER-DISJOINT FEV!")
    print("=" * 124, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    gt_un = np.arange(len(unseen_idx))

    packs_t1, data_t1 = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_t1 = []
        for s in range(4):
            tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = ev_s.copy(); arr[seen_idx] = tr_s; Y_t1.append(arr)
        res_t1 = np.concatenate([(Y_t1[s][seen_idx] - Y_t1[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)
        su_1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)
        init_sh1 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy")
        packs_t1[mouse] = {"Y_list": Y_t1, "W": W_t1, "init_shifts": init_sh1, "su_mask": su_1, "U": U, "B": B}
        data_t1[mouse] = {"Y_t1": Y_t1, "res_t1": res_t1, "D": D}

    idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
    c0_idx = GRID_25_2PX.index((0.0, 0.0))
    res_t1_dg = None

    for tag in eval_tags:
        use_mix, use_dg, use_ms, zm_dmu = _tag_flags(tag)
        pk_use = packs_t1
        if use_dg:
            if res_t1_dg is None:
                # Fit quick sharp fix1 on seen_idx ONLY to compute strictly seen_2408 de-gazed residuals!
                wait_for_free_vram(1.6)
                m_tmp, sh_tmp = train_v7_cross_mouse(
                    raw_1ch, packs_t1, seen_idx, fe_dog, O_dir=O_dir, lam_aux=50.0,
                    use_mix5x5=True, zero_mean_dmu=True, use_multisubunit=False, epochs=70, seed=7400, device=device,
                )
                res_t1_dg = {}
                for mouse in ("mice1", "mice2"):
                    pg_s_l = [predict_v7_grid(m_tmp, mouse, raw_1ch, fe_dog, (float(sh_tmp[mouse][s, 0]), float(sh_tmp[mouse][s, 1])), GRID_25_2PX, sess_idx=s, device=device) for s in range(4)]
                    r_dg1, _ = compute_soft_degazed_residuals(data_t1[mouse]["Y_t1"], pg_s_l, GRID_25_2PX, W_ref_by_m[mouse], train_char_idx=seen_idx, device=device)
                    res_t1_dg[mouse] = r_dg1
                del m_tmp; torch.cuda.empty_cache()
            pk_use = {m: {**packs_t1[m], "W": compute_whitener(res_t1_dg[m], alpha=0.60)} for m in ("mice1", "mice2")}

        wait_for_free_vram(1.6)
        mt1, sht1 = train_v7_cross_mouse(
            raw_1ch, pk_use, seen_idx, fe_dog, O_dir=O_dir, lam_aux=50.0,
            use_mix5x5=use_mix, zero_mean_dmu=zm_dmu, use_multisubunit=use_ms, epochs=90, seed=7400, device=device,
        )
        t1_m = {}
        for mouse in ("mice1", "mice2"):
            dm = data_t1[mouse]; D = dm["D"]; Y_t1 = dm["Y_t1"]; sh = sht1[mouse]
            res_sc = res_t1_dg[mouse] if use_dg else dm["res_t1"]
            preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            preds_c0 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                pg_s = predict_v7_grid(mt1, mouse, raw_1ch, fe_dog, (float(sh[s, 0]), float(sh[s, 1])), GRID_9_1PX, sess_idx=s, device=device)
                preds_tta[s] = pg_s.mean(axis=0)
                preds_c0[s] = pg_s[GRID_9_1PX.index((0.0, 0.0))]
            fev_un = compute_unbiased_fev_bands_4rep([Y_t1[s][unseen_idx] for s in range(4)], [preds_c0[s, unseen_idx] for s in range(4)], W_ref_by_m[mouse])
            sc1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_sc, preds_tta[:, seen_idx].mean(0))
            Y_un_m = [Y_t1[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)]
            V_un = [sc1.estimate_trial_var_from_block(Y_t1[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)]
            ocfs, dsgs, mis, t1s = [], [], [], []
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                sc_cv = CalibratedWhitenedScorer(alpha=0.30); sc_cv.W = sc1.W.copy(); sc_cv.V_base = sc1.V_base.copy()
                sc_cv.fit_calibration(np.concatenate([Y_un_m[cs] for cs in cs_l], 0), np.concatenate([preds_tta[cs, unseen_idx] for cs in cs_l], 0), V_cal=np.mean([V_un[cs] for cs in cs_l], 0), n_trials=4.0)
                t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_un_m[cs], preds_tta[cs, unseen_idx], V_query=V_un[cs], n_trials=4.0, kappa=0.30), gt_un, device=device) for cs in cs_l]))
                ll_v = sc_cv.score_ll(Y_un_m[vs], preds_tta[vs, unseen_idx], V_query=V_un[vs], n_trials=4.0, kappa=0.30)
                r = eval_ll_exact_analytical(ll_v, gt_un, O_un, sink_temp=t_c * 0.85, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
            t1_m[mouse] = {"OCF": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)), "fev_unseen_c0": fev_un}
        results["t1_poc"][tag] = t1_m
        print(
            f"  [T1 {tag:14s}] m1={t1_m['mice1']['OCF']:6.2f} (MI={t1_m['mice1']['MI']:.3f}b, FEV={t1_m['mice1']['fev_unseen_c0']['FEV_0..20']:4.1f}/{t1_m['mice1']['fev_unseen_c0']['FEV_20..100']:4.1f}%) "
            f"| m2={t1_m['mice2']['OCF']:6.2f} (MI={t1_m['mice2']['MI']:.3f}b, FEV={t1_m['mice2']['fev_unseen_c0']['FEV_0..20']:4.1f}/{t1_m['mice2']['fev_unseen_c0']['FEV_20..100']:4.1f}%)",
            flush=True,
        )
        del mt1; torch.cuda.empty_cache()
    (FK3_DIR / "fk3_t3_t1_poc_partial.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # =========================================================================
    # C. TASK 2 ALL-8 JOINT LOSO (FIXED 2-PASS OOF CALIB + NATIVE find_day_shift_v7 + 8-FOLD EM-SG!)
    # =========================================================================
    if run_t2_loso:
        results["t2_poc"] = run_t2_loso_fixed(raw_1ch, O_dir, fe_dog, W_ref_by_m, eval_tags, device=device)

    return results


def _tag_flags_v7(tag: str) -> Tuple[bool, bool, bool, bool]:
    """Return (use_mix5x5, use_degaze, use_multisubunit, zero_mean_dmu) for any named FK3 tag."""
    if tag == "v6_base":
        return (False, False, False, False)
    if tag == "v6_zmdmu":
        return (False, False, False, True)
    if tag == "fix1_mix5x5":
        return (True, False, False, True)
    if tag == "fix1+fix2_full":
        return (True, True, False, True)
    if tag == "fix3_hires4":
        return (False, False, True, True)
    if tag == "fix1+fix3":
        return (True, False, True, True)
    return (True, True, True, True)


def run_t2_loso_fixed(
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    W_ref_by_m: Dict[str, np.ndarray],
    eval_tags: List[str],
    device: str = "cuda:0",
) -> dict:
    """Bug-fixed Task 2 ALL-8 Joint LOSO benchmark:
      1) Native per-model SwapGuard-clean `find_day_shift_v7` in each model's own coordinate frame (+ Shift-SG audit!)
      2) Strict 2-pass OUT-OF-FOLD LOFO calibration for `W_eb`, `sc_f (a, b, H)`, and `T_opt` (fixes the -10.5 OCF in-sample calibration bug!)
      3) 5-round warm-started `c1b` EM + `A_U` bilinear drift + `ptGain` + FULL 8-Fold EM-SwapGuard!
    """
    all_chars = np.arange(N_CHARS_TRAIN)
    print("\n" + "=" * 124)
    print(f"FAST-KNIFE 3C (FIXED 2-PASS OOF + NATIVE SHIFT + 8-FOLD EM-SG): TASK 2 ALL-8 JOINT LOSO ({eval_tags})")
    print("=" * 124, flush=True)
    raw_by_m = {m: load_mouse_train_tensors(m, rep_name="rc12", transform="pow75") for m in ("mice1", "mice2")}
    ckpt_root = FK3_DIR / "t2_fixed_ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    t2_out = {}

    for tag in eval_tags:
        use_mix, use_dg, use_ms, zm_dmu = _tag_flags_v7(tag)
        tag_dir = ckpt_root / tag
        tag_dir.mkdir(parents=True, exist_ok=True)

        # PASS 1: Train (or load cached) 4 LOSO joint models + native find_day_shift_v7 + precompute pred_al & Y_emp0!
        folds_by_m = {"mice1": [], "mice2": []}
        shift_sg_logs = []
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            packs_f, fdata = {}, {}
            for m in ("mice1", "mice2"):
                ev_r, pre_r, U = raw_by_m[m]
                B = ev_r.shape[-1]; D = U * B
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
                W_tr = compute_whitener(res_tr, alpha=0.60)
                su_m = detect_train_sess_unit_mask([ev_r[os] for os in tr_ss], ratio_thresh=4.0)
                init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / f"init_t2_s{val_s+1}.npy")
                packs_f[m] = {"Y_list": Y_tr, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
                fdata[m] = {"Y_tr": Y_tr, "Y_val": Y_val, "res_tr": res_tr, "W_tr": W_tr, "U": U, "B": B, "D": D, "ev_tr": [ev_r[os] for os in tr_ss], "ev_val": ev_r[val_s]}

            ck_p = tag_dir / f"loso_s{val_s+1}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mf = V7CrossMouseModel(
                    mouse_specs=ck["mouse_specs"], in_ch=fe_dog.out_ch,
                    high_ch=32, fine_ch=64, core_ch=128, temp_rank=6,
                    use_surround=True, use_sp_resid=True,
                    zero_mean_dmu=zm_dmu, use_multisubunit=use_ms, n_subunits=4,
                ).to(device)
                mf.load_state_dict(ck["state_dict"]); mf.eval()
                shf = ck["shifts_by_mouse"]
            else:
                wait_for_free_vram(1.6)
                mf, shf = train_v7_cross_mouse(
                    raw_1ch, packs_f, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
                    use_mix5x5=use_mix, zero_mean_dmu=zm_dmu, use_multisubunit=use_ms,
                    epochs=90, seed=7600 + val_s, device=device,
                )
                torch.save({
                    "state_dict": {k: v.cpu() for k, v in mf.state_dict().items()},
                    "mouse_specs": mf.mouse_specs, "shifts_by_mouse": shf,
                }, ck_p)

            for m in ("mice1", "mice2"):
                fd = fdata[m]; U, B, D = fd["U"], fd["B"], fd["D"]
                Y_val_tr = fd["Y_val"].reshape(N_CHARS_TRAIN, 4, D)
                Y_val_m = Y_val_tr.mean(1)
                meta_p = tag_dir / f"meta_{m}_s{val_s+1}.npz"
                if meta_p.exists():
                    with np.load(meta_p, allow_pickle=False) as zm:
                        vsh = tuple(float(x) for x in zm["val_shift"])
                        vg = float(zm["shift_gain"])
                        vz = float(zm["shift_z"])
                        pred0 = zm["pred0"].astype(np.float32)
                        pred_c0 = zm["pred_c0"].astype(np.float32)
                        w0_prox = zm["w0_prox"].astype(np.float32)
                else:
                    p0 = predict_v7_grid(mf, m, raw_1ch, fe_dog, (0.0, 0.0), [(0.0, 0.0)], sess_idx=None, device=device)[0]
                    sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fd["res_tr"], p0)
                    V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
                    isd_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
                    vy, vx, vg, vz = find_day_shift_v7(mf, m, raw_1ch, fe_dog, Y_val_m, sc_tmp.W, isd_tmp, max_shift=7, device=device, return_z=True)
                    vsh = (float(vy), float(vx))
                    # Shift-SG NULL audit on s1 (unit-permuted Y_val_m MUST collapse to (0,0)!)
                    if val_s == 0:
                        perm_u = np.random.default_rng(9100 + (0 if m == "mice1" else 50)).permutation(U)
                        Y_null_m = Y_val_m.reshape(N_CHARS_TRAIN, U, B)[:, perm_u, :].reshape(N_CHARS_TRAIN, D)
                        ny, nx, ng, nz = find_day_shift_v7(mf, m, raw_1ch, fe_dog, Y_null_m, sc_tmp.W, isd_tmp, max_shift=7, device=device, return_z=True)
                        shift_sg_logs.append({"mouse": m, "s": 1, "null_sh": [ny, nx], "null_z": round(nz, 2)})
                        print(f"    [Shift-SG NULL {tag} {m} s1] shift=({ny:+.1f},{nx:+.1f}) z={nz:.2f}", flush=True)
                    pg9 = predict_v7_grid(mf, m, raw_1ch, fe_dog, vsh, GRID_9_1PX, sess_idx=None, device=device)
                    pred0 = pg9.mean(axis=0)
                    pred_c0 = pg9[GRID_9_1PX.index((0.0, 0.0))]
                    w0_rate = compute_rate_sim_session_weights(fd["ev_tr"], fd["ev_val"], tau=0.60)
                    w0_prox = compute_shift_prox_weights(w0_rate, shf[m], vsh, sigma_px=2.5)
                    np.savez(meta_p, val_shift=np.array(vsh, np.float32), shift_gain=np.array(vg, np.float32), shift_z=np.array(vz, np.float32), pred0=pred0, pred_c0=pred_c0, w0_prox=w0_prox)
                print(f"  [{tag:12s} {m} s{val_s+1}] native_shift=({vsh[0]:+.1f},{vsh[1]:+.1f}) z={vz:.2f}", flush=True)
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in fd["Y_tr"]]
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in fd["Y_tr"]], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                folds_by_m[m].append({
                    "val_s": val_s, "vsh": vsh, "vz": vz, "res_tr": fd["res_tr"], "W_tr": fd["W_tr"],
                    "U": U, "B": B, "D": D, "pred0": pred0, "pred_c0": pred_c0,
                    "w0_prox": w0_prox, "Y_emp_s": Y_emp_s, "Y_emp0": Y_emp0,
                    "Y_val_m": Y_val_m, "Y_val_tr": Y_val_tr, "Y_val_4d": fd["Y_val"], "ck_p": ck_p,
                })
            del mf; torch.cuda.empty_cache()

        # PASS 2: Strict 2-pass OUT-OF-FOLD LOFO calibration (100% matched to prod_train_v6.py:235-269!)
        # PASS 3: 5-round warm-started c1b EM + A_U + ptGain + FULL 8-Fold EM-SwapGuard!
        t2_m = {}
        for m in ("mice1", "mice2"):
            lam_u = 2500.0 if m == "mice1" else 3500.0
            flds = folds_by_m[m]
            pre_lls, pre_g_lls, post_lls, post_sg_nulls = [], [], [], []
            fold_cal = []

            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                fp = flds[val_s]
                sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_tr"], fp["pred0"])
                W_inv = np.linalg.inv(sc_f.W)
                Yc = np.concatenate([flds[cs]["Y_val_m"] for cs in cal_ss], 0)
                Pc = np.concatenate([flds[cs]["pred0"] for cs in cal_ss], 0)
                Ec = np.concatenate([flds[cs]["Y_emp0"] for cs in cal_ss], 0)
                Vc = np.mean([sc_f.estimate_trial_var_from_block(flds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
                W_eb = fit_eb_weights(sc_f.W, Yc, [Pc, Ec], ridge_w=50.0)
                sc_f.fit_calibration(Yc, apply_eb_weights(sc_f.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)

                V_blk = sc_f.estimate_trial_var_from_block(fp["Y_val_tr"])
                mu0 = apply_eb_weights(sc_f.W, W_eb, [fp["pred0"], fp["Y_emp0"]], W_inv=W_inv)
                ll_pre = sc_f.score_ll(fp["Y_val_m"], mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                ll_pre_g = sum(sc_f.score_ll(fp["Y_val_tr"][:, k], mu0, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                pre_lls.append(ll_pre); pre_g_lls.append(ll_pre_g)
                fold_cal.append((sc_f, W_inv, W_eb, V_blk, mu0))

            ts_pre = [fit_global_temp_nll(ll, all_chars, device=device) for ll in pre_lls]
            ts_pre_g = [fit_global_temp_nll(ll, all_chars, device=device) for ll in pre_g_lls]

            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                t_oof = float(np.mean([ts_pre[cs] for cs in cal_ss]))
                fp = flds[val_s]
                sc_f, W_inv, W_eb, V_blk, mu0 = fold_cal[val_s]
                ck = torch.load(fp["ck_p"], map_location="cpu", weights_only=False)
                mf = V7CrossMouseModel(
                    mouse_specs=ck["mouse_specs"], in_ch=fe_dog.out_ch,
                    high_ch=32, fine_ch=64, core_ch=128, temp_rank=6,
                    use_surround=True, use_sp_resid=True,
                    zero_mean_dmu=zm_dmu, use_multisubunit=use_ms, n_subunits=4,
                ).to(device)
                mf.load_state_dict(ck["state_dict"]); mf.eval()
                feats_em = extract_v7_em_features(mf, m, raw_1ch, fe_dog, fp["vsh"][0], fp["vsh"][1], tta=True, device=device)

                def _run_5rd_em(shuffle_perm=None):
                    Y_tr_u = fp["Y_val_tr"][shuffle_perm] if shuffle_perm is not None else fp["Y_val_tr"]
                    Y_m_u = Y_tr_u.mean(1)
                    V_b_u = sc_f.estimate_trial_var_from_block(Y_tr_u)
                    ll_c = sc_f.score_ll(Y_m_u, mu0, V_query=V_b_u, n_trials=4.0, kappa=0.30, use_calibration=True)
                    em_st = None
                    mu_al = None
                    for mult in (2.2, 1.7, 1.35, 1.10, 0.90):
                        P_s = sinkhorn_log(ll_c, temp=t_oof * mult, n_iters=35, device=device)
                        pred_em, em_st = fit_v7_slot_c1b_em(mf, m, feats_em, Y_m_u, P_s, fp["W_tr"], l2_pull=5.0, steps=70, lr=2e-2, init_state=em_st, device=device)
                        Y_emp_em, _ = _fit_per_unit_session_weights(fp["Y_emp_s"], Y_m_u, P_s, fp["U"], fp["B"], ridge_w=500.0, prior_w=fp["w0_prox"])
                        mu_eb = apply_eb_weights(sc_f.W, W_eb, [pred_em, Y_emp_em], W_inv=W_inv)
                        mw = mu_eb.astype(np.float64) @ sc_f.W
                        mu_cal0 = ((sc_f.a[None] + sc_f.b[None] * mw) @ W_inv).astype(np.float32)
                        mu_al, _ = fit_bilinear_with_A_U(mu_cal0, Y_m_u, P_s, fp["U"], fp["B"], lam_u=lam_u)
                        ll_c = _score_calibrated_mu_direct(sc_f, Y_m_u, mu_al, V_b_u, n_trials=4.0, kappa=0.30)
                    return score_calibrated_mu_ptgain(sc_f, Y_tr_u, mu_al, V_b_u, kappa=0.30, gain_sigma=0.20)

                ll_post = _run_5rd_em(shuffle_perm=None)
                post_lls.append(ll_post)
                # Mandatory EM-SwapGuard on EVERY fold!
                perm_sg = np.random.default_rng(9500 + val_s + (0 if m == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                ll_sg = _run_5rd_em(shuffle_perm=perm_sg)
                r_sg = eval_ll_exact_analytical(ll_sg, all_chars, O_dir, sink_temp=t_oof * 0.65, device=device)
                post_sg_nulls.append({"s": val_s + 1, "null_ocf": round(r_sg["OCF"], 2), "null_t1": round(r_sg["Top1"], 2)})
                del feats_em, mf; torch.cuda.empty_cache()

            ts_post = [fit_global_temp_nll(ll, all_chars, device=device) for ll in post_lls]
            r_pre, r_preg, r_post = [], [], []
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                r_pre.append(eval_ll_exact_analytical(pre_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_pre[cs] for cs in cs_l])) * 0.65, device=device))
                r_preg.append(eval_ll_exact_analytical(pre_g_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_pre_g[cs] for cs in cs_l])) * 0.65, device=device))
                r_post.append(eval_ll_exact_analytical(post_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_post[cs] for cs in cs_l])) * 0.65, device=device))
            fev_cd = compute_unbiased_fev_bands_4rep([fp["Y_val_4d"] for fp in flds], [fp["pred_c0"] for fp in flds], W_ref_by_m[m])
            t2_m[m] = {
                "pre_OCF": float(np.mean([r["OCF"] for r in r_pre])),
                "pre_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_pre])),
                "pre_MI": float(np.mean([r["MI"] for r in r_pre])),
                "pre_folds": [round(r["OCF"], 2) for r in r_pre],
                "preg_OCF": float(np.mean([r["OCF"] for r in r_preg])),
                "post_OCF": float(np.mean([r["OCF"] for r in r_post])),
                "post_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_post])),
                "post_MI": float(np.mean([r["MI"] for r in r_post])),
                "post_Top1": float(np.mean([r["Top1"] for r in r_post])),
                "post_folds": [round(r["OCF"], 2) for r in r_post],
                "em_sg_nulls": post_sg_nulls,
                "shifts": [list(fp["vsh"]) for fp in flds],
                "fev_xday_c0": fev_cd,
            }
        t2_m["shift_sg_nulls"] = shift_sg_logs
        t2_out[tag] = t2_m
        o_pre = 0.5 * (t2_m["mice1"]["pre_OCF"] + t2_m["mice2"]["pre_OCF"])
        o_post = 0.5 * (t2_m["mice1"]["post_OCF"] + t2_m["mice2"]["post_OCF"])
        d_post = 0.5 * (t2_m["mice1"]["post_ex_dSG"] + t2_m["mice2"]["post_ex_dSG"])
        mi_post = 0.5 * (t2_m["mice1"]["post_MI"] + t2_m["mice2"]["post_MI"])
        sg_max = max(x["null_ocf"] for m in ("mice1", "mice2") for x in t2_m[m]["em_sg_nulls"])
        sg_t1 = max(x["null_t1"] for m in ("mice1", "mice2") for x in t2_m[m]["em_sg_nulls"])
        print(
            f"  [T2-FIXED {tag:12s}] Pre={o_pre:6.3f} (m1={t2_m['mice1']['pre_OCF']:5.2f}, m2={t2_m['mice2']['pre_OCF']:5.2f}) "
            f"| PostEM5+G={o_post:6.3f} (ex_dSG={d_post:+6.3f}, MI={mi_post:.3f}b, m1={t2_m['mice1']['post_OCF']:5.2f}, m2={t2_m['mice2']['post_OCF']:5.2f}) "
            f"| FEV m1={t2_m['mice1']['fev_xday_c0']['FEV_0..20']:4.1f}/{t2_m['mice1']['fev_xday_c0']['FEV_20..100']:4.1f}% "
            f"m2={t2_m['mice2']['fev_xday_c0']['FEV_0..20']:4.1f}/{t2_m['mice2']['fev_xday_c0']['FEV_20..100']:4.1f}% | 8-Fold EM-SG_max={sg_max:.2f} ({sg_t1:.2f}%)",
            flush=True,
        )
    return t2_out


# =============================================================================
# 7. A5 (V1PyramidSE) + 64x64 K=4 MULTI-SUBUNIT READOUT POC
# =============================================================================
class V1PyramidHiRes4Encoder(V1PyramidSEEncoder):
    """Extends A5 V1PyramidSEEncoder with a crisp 64x64 branch + K=4 continuous bilinear RF subunit readout!"""

    def __init__(self, n_units: int, n_bins: int, n_sessions: int, in_ch: int = 9, high_ch: int = 32, fine_ch: int = 48, core_ch: int = 64, temp_rank: int = 6, fine_rank: int = 2, n_subunits: int = 4):
        super().__init__(n_units=n_units, n_bins=n_bins, n_sessions=n_sessions, in_ch=in_ch, fine_ch=fine_ch, core_ch=core_ch, temp_rank=temp_rank, fine_rank=fine_rank)
        self.high_ch = high_ch
        self.n_subunits = n_subunits
        self.high_branch = nn.Sequential(
            nn.Conv2d(in_ch, high_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(high_ch),
            nn.ELU(inplace=True),
            SEResBlock2D(high_ch, dilation=1),
        )
        self.raw_mu64 = nn.Parameter(torch.randn(n_units, 2) * 0.05)
        diamond = torch.tensor([[-0.22, 0.0], [0.22, 0.0], [0.0, -0.22], [0.0, 0.22]], dtype=torch.float32)
        self.raw_sub64 = nn.Parameter(diamond[None].repeat(n_units, 1, 1) + torch.randn(n_units, n_subunits, 2) * 0.03)
        self.sub64_w = nn.Parameter(torch.randn(n_units, n_subunits, high_ch, temp_rank) * (0.35 / math.sqrt(high_ch * n_subunits)))
        self.sess_d_sub64 = nn.Parameter(torch.zeros(n_sessions, n_units, n_subunits, high_ch, temp_rank))

    def _sample64(self, f64: torch.Tensor) -> torch.Tensor:
        N, C, _, _ = f64.shape
        mu_u = 0.90 * torch.tanh(self.raw_mu64)
        sub_off = 0.22 * torch.tanh(self.raw_sub64)
        pts = (mu_u[:, None, :] + sub_off).clamp(-0.98, 0.98)
        grid = torch.stack([pts[..., 1], pts[..., 0]], dim=-1)[None].expand(N, -1, -1, -1)
        return F.grid_sample(f64, grid, mode="bilinear", padding_mode="zeros", align_corners=True).permute(0, 2, 3, 1).contiguous()

    def forward_hires(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f64 = self.high_branch(imgs)
        f32 = self.stage1(imgs)
        f16 = self.stage2(f32).flatten(2)
        return f64, f32, f16

    def readout_hires_single(self, f64: torch.Tensor, f32: torch.Tensor, f16: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        hf = self._pool_fine(f32)
        h64 = self._sample64(f64)
        if sess_idx is None:
            sp, fw, fnw, w64 = self.spatial, self.feat_w, self.fine_w, self.sub64_w
        else:
            sp = self.spatial + self.sess_d_spatial[sess_idx]
            fw = self.feat_w + self.sess_d_feat[sess_idx]
            fnw = self.fine_w + self.sess_d_fine_w[sess_idx]
            w64 = self.sub64_w + self.sess_d_sub64[sess_idx]
        hc = torch.einsum("ncp,up->nuc", f16, sp)
        z = torch.einsum("nuc,ucr->nur", hc, fw) + torch.einsum("nuc,ucr->nur", hf, fnw) + torch.einsum("nukc,ukcr->nur", h64, w64)
        T = self.temp_basis[None] + self.temp_delta
        y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None] + self.sess_bias[sess_idx][None]
        return y

    def reg_loss_hires(self, l1_spatial: float = 0.05, l2_delta: float = 500.0) -> torch.Tensor:
        loss = self.reg_loss(l1_spatial=l1_spatial, l2_delta=l2_delta)
        loss = loss + l2_delta * self.sess_d_sub64.square().mean() + 0.02 * (self.raw_sub64.square().mean() + self.sub64_w.square().mean())
        return loss


def run_a5_hires4_t3_poc(raw_1ch: np.ndarray, O_dir: np.ndarray, g2: DifferentiableGabor, W_ref_by_m: Dict[str, np.ndarray], device: str = "cuda:0") -> dict:
    """Controlled 1-seed Task 3 + Whitened FEV POC: A5_base vs A5_hires4 (adding crisp 64x64 K=4 subunit branch to A5!)."""
    all_chars = np.arange(N_CHARS_TRAIN)
    idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
    c0_idx = GRID_25_2PX.index((0.0, 0.0))
    print("\n" + "=" * 124)
    print("FAST-KNIFE 3 BONUS POC: A5 (V1PyramidSE) BASE vs A5_HiRes4 (64x64 K=4 SUBUNIT) — ALL-8 TASK 3 + WHITENED FEV")
    print("=" * 124, flush=True)
    out = {}

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t3.npy")
        out[mouse] = {}

        for use_hr in (False, True):
            vtag = "A5_hires4" if use_hr else "A5_base"
            torch.manual_seed(7800); np.random.seed(7800)
            wait_for_free_vram(1.6)
            S = 4; n_reps = 3; epochs = 90; batch_size = 64
            if use_hr:
                model = V1PyramidHiRes4Encoder(U, B, S, in_ch=9, high_ch=32, fine_ch=48, core_ch=64, temp_rank=6, fine_rank=2, n_subunits=4).to(device)
            else:
                model = V1PyramidSEEncoder(U, B, S, in_ch=9, fine_ch=48, core_ch=64, temp_rank=6, fine_rank=2).to(device)
            init_c = init_sh3[:, :2].astype(np.float32) - init_sh3[:, :2].mean(0, keepdims=True)
            s_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
            s_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
            raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
            O_tr_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
            Ys_t = torch.stack([torch.as_tensor(Y.reshape(N_CHARS_TRAIN, n_reps, D), dtype=torch.float32, device=device) for Y in Y_tr_3], 0)
            W_t = torch.as_tensor(W_3, dtype=torch.float32, device=device)
            mask_t = torch.as_tensor(np.repeat(su_3.astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)

            rf_ps, oth_ps = [], []
            for nm, p in model.named_parameters():
                (rf_ps if any(k in nm for k in ("raw_mu64", "raw_sub64")) else oth_ps).append(p)
            opt_m = torch.optim.AdamW([{"params": oth_ps, "lr": 2.8e-3, "weight_decay": 1e-4}, {"params": rf_ps, "lr": 8.4e-3, "weight_decay": 0.0}] if rf_ps else [{"params": oth_ps, "lr": 2.8e-3, "weight_decay": 1e-4}])
            steps_ep = (N_CHARS_TRAIN + batch_size - 1) // batch_size
            sched_m = torch.optim.lr_scheduler.OneCycleLR(opt_m, max_lr=[2.8e-3, 8.4e-3] if rf_ps else 2.8e-3, epochs=epochs, steps_per_epoch=steps_ep, pct_start=0.15, anneal_strategy="cos")
            opt_stn = torch.optim.Adam([s_dy, s_dx], lr=1.5e-2)
            sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=epochs - 12, eta_min=5e-4)
            ema_p, ema_s = None, None
            model.train()
            for ep in range(epochs):
                sa = (ep >= 12)
                s_dy.requires_grad_(sa); s_dx.requires_grad_(sa)
                perm = torch.randperm(N_CHARS_TRAIN, device=device)
                for st in range(0, N_CHARS_TRAIN, batch_size):
                    idx = perm[st:st + batch_size]; B_sz = len(idx); rb = raw_t[idx]
                    jy = torch.randint(-1, 2, (B_sz,), device=device).float()
                    jx = torch.randint(-1, 2, (B_sz,), device=device).float()
                    opt_m.zero_grad(set_to_none=True)
                    if sa: opt_stn.zero_grad(set_to_none=True)
                    for s in range(S):
                        dy_c = (s_dy - s_dy.mean()).clamp(-7.0, 7.0); dx_c = (s_dx - s_dx.mean()).clamp(-7.0, 7.0)
                        xb = g2(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            if use_hr:
                                f64, f32, f16 = model.forward_hires(xb)
                            else:
                                f32, f16 = model.forward_pyramid(xb); f64 = None
                        if use_hr:
                            ps = model.readout_hires_single(f64.float(), f32.float(), f16.float(), sess_idx=s).reshape(B_sz, D)
                        else:
                            ps = model.readout_from_pyramid(f32.float(), f16.float(), sess_idx=s).reshape(B_sz, D)
                        reps = torch.randint(0, n_reps, (B_sz,), device=device)
                        yb = Ys_t[s, idx, reps]; ms = mask_t[s]
                        pw = torch.matmul(ps * ms, W_t); yw = torch.matmul(yb * ms, W_t)
                        ls = (pw - yw).square().mean()
                        if ep >= 8 and B_sz >= 8:
                            ls = ls + _eocf_aux_loss_v6(pw[None], yw[None], O_tr_t, idx, 6.0, 50.0, D)
                        (ls / float(S)).backward()
                    (model.reg_loss_hires() if use_hr else model.reg_loss()).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt_m.step(); sched_m.step()
                    if sa:
                        torch.nn.utils.clip_grad_norm_([s_dy, s_dx], 2.0); opt_stn.step()
                    if ep >= int(epochs * 0.55):
                        with torch.no_grad():
                            if ema_p is None:
                                ema_p = [p.detach().clone() for p in model.parameters()]; ema_s = [s_dy.detach().clone(), s_dx.detach().clone()]
                            else:
                                for ep_i, p in zip(ema_p, model.parameters()): ep_i.mul_(0.992).add_(p.detach(), alpha=0.008)
                                ema_s[0].mul_(0.992).add_(s_dy.detach(), alpha=0.008); ema_s[1].mul_(0.992).add_(s_dx.detach(), alpha=0.008)
                if sa: sched_stn.step()
            with torch.no_grad():
                for p, ep_i in zip(model.parameters(), ema_p): p.copy_(ep_i)
                s_dy.copy_(ema_s[0]); s_dx.copy_(ema_s[1])
                dy_f = (s_dy - s_dy.mean()).clamp(-7.0, 7.0); dx_f = (s_dx - s_dx.mean()).clamp(-7.0, 7.0)
                model.train()
                for mod in model.modules():
                    if isinstance(mod, nn.BatchNorm2d): mod.reset_running_stats(); mod.momentum = None
                for s in range(S):
                    for st in range(0, N_CHARS_TRAIN, 128):
                        xb = g2(warp_raw_bicubic(raw_t[st:st + 128], dy_f[s], dx_f[s]))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            _ = model.forward_hires(xb) if use_hr else model.forward_pyramid(xb)
                model.eval()
            sh = torch.stack([dy_f, dx_f], dim=1).cpu().numpy().astype(np.float32)

            # Predict 25-shift grid and evaluate FEV + TTA + MG25!
            pg_all = []
            with torch.inference_mode():
                for s in range(4):
                    pg_s = np.zeros((25, N_CHARS_TRAIN, D), dtype=np.float32)
                    for si, (oy, ox) in enumerate(GRID_25_2PX):
                        dt_y = torch.tensor(float(sh[s, 0] + oy), device=device); dt_x = torch.tensor(float(sh[s, 1] + ox), device=device)
                        for st in range(0, N_CHARS_TRAIN, 256):
                            xb = g2(warp_raw_bicubic(raw_t[st:st + 256], dt_y, dt_x))
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                if use_hr:
                                    f64, f32, f16 = model.forward_hires(xb)
                                else:
                                    f32, f16 = model.forward_pyramid(xb); f64 = None
                            y = model.readout_hires_single(f64.float(), f32.float(), f16.float(), sess_idx=s) if use_hr else model.readout_from_pyramid(f32.float(), f16.float(), sess_idx=s)
                            pg_s[si, st:st + 256] = y.reshape(-1, D).cpu().numpy()
                    pg_all.append(pg_s)
            preds_tta = np.stack([pg[idx_9].mean(0) for pg in pg_all], 0)
            preds_c0 = np.stack([pg[c0_idx] for pg in pg_all], 0)
            fev_c0 = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_c0, W_ref_by_m[mouse])
            fev_tta = compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_tta, W_ref_by_m[mouse])

            same_l = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
            oth_l = []
            for s in range(4):
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((sh[oths, 0] - sh[s, 0]) ** 2 + (sh[oths, 1] - sh[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
                oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))
            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
            W_inv = np.linalg.inv(sc3.W)
            V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
            lls_tta, lls_mg = [], []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
                srcs_c = [np.concatenate([preds_tta[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
                Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                lls_tta.append(sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds_tta[val_s], same_l[val_s], oth_l[val_s]], W_inv=W_inv), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5))
                Wg = torch.as_tensor(sc_cv.W, dtype=torch.float32, device=device); bg = torch.as_tensor(sc_cv.b, dtype=torch.float32, device=device)
                w0, w1, w2 = [torch.as_tensor(Web[:, j], dtype=torch.float32, device=device) for j in range(3)]
                bw = (torch.as_tensor(same_l[val_s], dtype=torch.float32, device=device) @ Wg) * w1[None] + (torch.as_tensor(oth_l[val_s], dtype=torch.float32, device=device) @ Wg) * w2[None]
                mu_w = [(bg[None] * ((torch.as_tensor(pg_all[val_s][si], dtype=torch.float32, device=device) @ Wg) * w0[None] + bw)).cpu().numpy().astype(np.float32) for si in range(25)]
                lls_mg.append(score_grid_microgaze_gpu(Y_val_3[val_s], mu_w, GRID_25_2PX, sc_cv, V_s3[val_s], kappa=0.5, gain_sigma=0.20, temp_gaze=0.80, prior_gaze=0.25, device=device, templates_in_w_space=True))
            ts_t = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_tta]
            ts_m = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_mg]
            rt = [eval_ll_exact_analytical(lls_tta[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_t[cs] for cs in range(4) if cs != vs])) * 0.90, device=device) for vs in range(4)]
            rm = [eval_ll_exact_analytical(lls_mg[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_m[cs] for cs in range(4) if cs != vs])) * 0.90, device=device) for vs in range(4)]
            out[mouse][vtag] = {
                "fev_c0": fev_c0, "fev_tta": fev_tta,
                "tta_OCF": float(np.mean([r["OCF"] for r in rt])),
                "mg25_OCF": float(np.mean([r["OCF"] for r in rm])),
                "mg25_ex_dSG": float(np.mean([r["ex_dSG"] for r in rm])),
                "mg25_MI": float(np.mean([r["MI"] for r in rm])),
            }
            print(
                f"  [{mouse} {vtag:10s}] MG25={out[mouse][vtag]['mg25_OCF']:6.3f} ex_dSG={out[mouse][vtag]['mg25_ex_dSG']:+6.3f} MI={out[mouse][vtag]['mg25_MI']:.3f}b "
                f"| TTA={out[mouse][vtag]['tta_OCF']:6.3f} | FEV c0={fev_c0['FEV_0..20']:5.1f}/{fev_c0['FEV_20..100']:5.1f}% (tta {fev_tta['FEV_20..100']:4.1f}%)",
                flush=True,
            )
            del model, raw_t, O_tr_t, Ys_t, W_t, mask_t; torch.cuda.empty_cache()
    return out


def run_fix1_and_zmdmu_clean_ablation(raw_1ch: np.ndarray, O_dir: np.ndarray, fe_dog: DifferentiableGaborDoG, W_ref_by_m: Dict[str, np.ndarray], device: str = "cuda:0") -> dict:
    """Cleanly isolates: (1) `v6_zmdmu` (zero-mean sess_d_mu alone), (2) `fix1a_nojit` (removing blind jitter alone),
    and (3) `fix1b_mix5x5_late` (5x5 soft mix starting AFTER SessionSTN converges at ep=45, freezing STN, tau_sh=4.0, prior=0.50)."""
    all_chars = np.arange(N_CHARS_TRAIN)
    packs_t3, data_t3 = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t3.npy")
        packs_t3[mouse] = {"Y_list": Y_tr_3, "W": W_3, "init_shifts": init_sh3, "su_mask": su_3, "U": U, "B": B}
        data_t3[mouse] = {"Y_tr_3": Y_tr_3, "Y_val_3": Y_val_3, "res_3": res_3, "U": U, "B": B, "D": D}

    print("\n" + "=" * 124)
    print("FAST-KNIFE 3 CLEAN ISOLATION: `v6_zmdmu`, `fix1a_nojit`, & `fix1b_mix5x5_late` (mix_warmup=45, freeze_stn, tau=4.0, p=0.50)")
    print("=" * 124, flush=True)

    cfgs = [
        ("v6_zmdmu",          dict(use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=False, use_jitter=True)),
        ("fix1a_nojit",       dict(use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=False, use_jitter=False)),
        ("fix1b_mix5x5_late", dict(use_mix5x5=True,  zero_mean_dmu=True, use_multisubunit=False, use_jitter=False, use_jitter_warmup=True, freeze_stn_on_mix=True, mix_warmup=45, tau_sh=4.0, prior_sh=0.50)),
    ]
    out_t3 = {}
    for cname, kw in cfgs:
        wait_for_free_vram(1.6)
        m_c, sh_c = train_v7_cross_mouse(raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0, epochs=90, seed=7300, device=device, **kw)
        r_c, _ = eval_v7_t3_full(m_c, sh_c, data_t3, W_ref_by_m, raw_1ch, O_dir, fe_dog, device=device)
        out_t3[cname] = r_c
        m1, m2 = r_c["mice1"], r_c["mice2"]
        print(
            f"  [{cname:18s}] MG25={0.5*(m1['mg25_OCF']+m2['mg25_OCF']):6.3f} ex_dSG={0.5*(m1['mg25_ex_dSG']+m2['mg25_ex_dSG']):+6.3f} "
            f"MI={0.5*(m1['mg25_MI']+m2['mg25_MI']):.3f}b | TTA={0.5*(m1['tta_OCF']+m2['tta_OCF']):6.3f} "
            f"| m1 FEV={m1['fev_ref_c0']['FEV_0..20']:5.1f}/{m1['fev_ref_c0']['FEV_20..100']:5.1f}% "
            f"| m2 FEV={m2['fev_ref_c0']['FEV_0..20']:5.1f}/{m2['fev_ref_c0']['FEV_20..100']:5.1f}% | sh_span={m1['shift_span_yx']}/{m2['shift_span_yx']}",
            flush=True,
        )
        del m_c; torch.cuda.empty_cache()

    # Also evaluate `v6_zmdmu` on Task 1 unseen_340 (same seed=7400 as prior v6_base & fix3_hires4!)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    gt_un = np.arange(len(unseen_idx))
    packs_t1, data_t1 = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_t1 = []
        for s in range(4):
            tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = ev_s.copy(); arr[seen_idx] = tr_s; Y_t1.append(arr)
        res_t1 = np.concatenate([(Y_t1[s][seen_idx] - Y_t1[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        packs_t1[mouse] = {"Y_list": Y_t1, "W": compute_whitener(res_t1, alpha=0.60), "init_shifts": np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy"), "su_mask": detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0), "U": U, "B": B}
        data_t1[mouse] = {"Y_t1": Y_t1, "res_t1": res_t1, "D": D}
    wait_for_free_vram(1.6)
    mt1, sht1 = train_v7_cross_mouse(raw_1ch, packs_t1, seen_idx, fe_dog, O_dir=O_dir, lam_aux=50.0, use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=False, epochs=90, seed=7400, device=device)
    t1_zm = {}
    for mouse in ("mice1", "mice2"):
        dm = data_t1[mouse]; D = dm["D"]; Y_t1 = dm["Y_t1"]; sh = sht1[mouse]
        preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_c0 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pg_s = predict_v7_grid(mt1, mouse, raw_1ch, fe_dog, (float(sh[s, 0]), float(sh[s, 1])), GRID_9_1PX, sess_idx=s, device=device)
            preds_tta[s] = pg_s.mean(0); preds_c0[s] = pg_s[GRID_9_1PX.index((0.0, 0.0))]
        fev_un = compute_unbiased_fev_bands_4rep([Y_t1[s][unseen_idx] for s in range(4)], [preds_c0[s, unseen_idx] for s in range(4)], W_ref_by_m[mouse])
        sc1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(dm["res_t1"], preds_tta[:, seen_idx].mean(0))
        Y_un_m = [Y_t1[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)]
        V_un = [sc1.estimate_trial_var_from_block(Y_t1[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)]
        ocfs, mis = [], []
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            sc_cv = CalibratedWhitenedScorer(alpha=0.30); sc_cv.W = sc1.W.copy(); sc_cv.V_base = sc1.V_base.copy()
            sc_cv.fit_calibration(np.concatenate([Y_un_m[cs] for cs in cs_l], 0), np.concatenate([preds_tta[cs, unseen_idx] for cs in cs_l], 0), V_cal=np.mean([V_un[cs] for cs in cs_l], 0), n_trials=4.0)
            t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_un_m[cs], preds_tta[cs, unseen_idx], V_query=V_un[cs], n_trials=4.0, kappa=0.30), gt_un, device=device) for cs in cs_l]))
            r = eval_ll_exact_analytical(sc_cv.score_ll(Y_un_m[vs], preds_tta[vs, unseen_idx], V_query=V_un[vs], n_trials=4.0, kappa=0.30), gt_un, O_un, sink_temp=t_c * 0.85, device=device)
            ocfs.append(r["OCF"]); mis.append(r["MI"])
        t1_zm[mouse] = {"OCF": float(np.mean(ocfs)), "MI": float(np.mean(mis)), "fev_unseen_c0": fev_un}
    print(f"  [T1 v6_zmdmu      ] m1={t1_zm['mice1']['OCF']:6.2f} (MI={t1_zm['mice1']['MI']:.3f}b, FEV={t1_zm['mice1']['fev_unseen_c0']['FEV_0..20']:4.1f}/{t1_zm['mice1']['fev_unseen_c0']['FEV_20..100']:4.1f}%) | m2={t1_zm['mice2']['OCF']:6.2f} (MI={t1_zm['mice2']['MI']:.3f}b, FEV={t1_zm['mice2']['fev_unseen_c0']['FEV_0..20']:4.1f}/{t1_zm['mice2']['fev_unseen_c0']['FEV_20..100']:4.1f}%)", flush=True)
    del mt1; torch.cuda.empty_cache()
    return {"t3_clean": out_t3, "t1_v6_zmdmu": t1_zm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="unit,diag,poc")
    ap.add_argument("--t2-tags", type=str, default="v6_base,v6_zmdmu,fix3_hires4")
    ap.add_argument("--skip-t2", action="store_true")
    args = ap.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    FK3_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda:0"

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    g2 = DifferentiableGabor(2).to(device)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)

    if "unit" in parts:
        unit_test_shift_coordinate_sign(fe_dog, raw_1ch, device=device)

    out_all = {}
    W_ref_by_m = None
    if any(p in parts for p in ("diag", "poc", "fix1_clean", "a5_hires4", "t2_fixed")):
        diag_out, W_ref_by_m = run_baseline_fev_diag(raw_1ch, g2, fe_dog, device=device)
        out_all["baseline_fev_diag"] = diag_out
        (FK3_DIR / "fk3_baseline_fev_diag.json").write_text(json.dumps(diag_out, indent=2), encoding="utf-8")

    if "poc" in parts:
        poc_out = run_t3_and_t1_and_t2_poc(raw_1ch, O_dir, fe_dog, W_ref_by_m, run_t2_loso=(not args.skip_t2), device=device)
        out_all["poc"] = poc_out
        (FK3_DIR / "fk3_encoder_poc_summary.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")

    if "fix1_clean" in parts:
        out_all["fix1_clean"] = run_fix1_and_zmdmu_clean_ablation(raw_1ch, O_dir, fe_dog, W_ref_by_m, device=device)
        (FK3_DIR / "fk3_fix1_clean_summary.json").write_text(json.dumps(out_all["fix1_clean"], indent=2), encoding="utf-8")

    if "a5_hires4" in parts:
        out_all["a5_hires4"] = run_a5_hires4_t3_poc(raw_1ch, O_dir, g2, W_ref_by_m, device=device)
        (FK3_DIR / "fk3_a5_hires4_summary.json").write_text(json.dumps(out_all["a5_hires4"], indent=2), encoding="utf-8")

    if "t2_fixed" in parts:
        t2_tags = [t.strip() for t in args.t2_tags.split(",") if t.strip()]
        out_all["t2_fixed"] = run_t2_loso_fixed(raw_1ch, O_dir, fe_dog, W_ref_by_m, t2_tags, device=device)
        (FK3_DIR / "fk3_t2_fixed_summary.json").write_text(json.dumps(out_all["t2_fixed"], indent=2), encoding="utf-8")

    print(f"\n>>> FAST-KNIFE 3 COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
