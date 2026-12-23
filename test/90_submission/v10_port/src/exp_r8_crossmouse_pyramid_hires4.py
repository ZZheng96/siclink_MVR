"""Round 8 — Track 8.2 Architecture & POC (`exp_r8_crossmouse_pyramid_hires4.py`):
`V8_CrossMouse_PyramidHiRes4` — Cross-Mouse Shared `A5`-Style Multi-Scale Pyramid + Complex-Cell Quadrature Energy
+ `64x64 & 32x32` `K=4` Multi-Subunit + Rank-2 Separable `32x32` + Uncrushed `16x16` Spatial Readout!

Motivated directly by Round 7's exact Whitened FEV & Multi-Task diagnostics:
  - `A5_v6_eocf` beat `V6_CrossMouse` by `+5.6%/+9.1%` on `FEV_20..100` (via expressive rank-2 `32x32` + uncrushed `16x16` RF).
  - `V7_CrossMouse_HiRes4` (`K=4` subunits) beat `V6_CrossMouse` by `+3.4%/+4.4%` `FEV_20..100`, `+3.36` T1, `+0.33` T2 Post-EM,
    `+0.054b` T3 MI via 212-unit cross-mouse joint sharing + `64x64 & 32x32` bilinear subunits.
  - `V8_CrossMouse_PyramidHiRes4` fuses BOTH strengths AND adds bio-plausible **Complex-Cell Quadrature Energy** channels
    (`ReLU` simple-cell + paired `sqrt(u^2 + v^2 + eps)` phase-invariant complex-cell energy!) at all 3 scales!

Benchmarks strictly head-to-head (same `seed=42`, same zero-leakage splits, same canonical `W_ref` & fixed 2-pass OOF T2 harness)
against Round 7's `V7_CrossMouse_HiRes4` (`fix3_hires4`) and `A5_v6_eocf`:
  1. Unbiased Whitened FEV (`0..20 / 20..100 / 100..250`) on canonical `W_ref`
  2. ALL-8 Task 3 OCF (`Bin2748` TTA & `MG25+ptGain`) + exact `ex_dSG` + MI
  3. Task 1 `unseen_340` (`s1..s4 x 2m`) OCF + `ex_dSG` + MI + unbiased 4-rep FEV
  4. ALL-8 Task 2 Joint LOSO (fixed 2-pass OOF temp + native shift + Shift-SG + 5-rd `c1b` EM + `ptGain` + 8-Fold EM-SG!)

All outputs saved strictly under `/data/siclink/work/prod_v8/v8_cm_poc/`.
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
from exp_r7_fk3_encoder_poc import (
    FK3_DIR,
    compute_unbiased_fev_bands_4rep,
    compute_unbiased_fev_bands_t3,
)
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
    _sinkhorn_ecos_from_hat,
    _zca_weighted_unit,
    compute_shift_prox_weights,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_encoder import compute_whitener
from v1_pyramid_se import SEBlock2D, SEResBlock2D
from v6_cross_mouse import ConvNeXtSEBlock2D, DifferentiableGaborDoG, _eocf_aux_loss_v6

V8_POC_DIR = Path("/data/siclink/work/prod_v8/v8_cm_poc")


# =============================================================================
# 1. V8 ARCHITECTURE: COMPLEX-CELL QUADRATURE ENERGY + A5-PYRAMID + K=4 SUBUNITS
# =============================================================================
class ComplexCellEnergyBlock2D(nn.Module):
    """V1 Simple + Complex-Cell Quadrature Energy block:
      - Simple half (`C/2`): standard ReLU/GELU phase-sensitive channels
      - Complex half (`C/2`): paired quadrature energy `sqrt(u^2 + v^2 + eps) - sqrt(eps)` (phase-invariant!)
      - Followed by 1x1 mixing + BN + SE gating + residual LayerScale!
    """

    def __init__(self, ch: int, dw_k: int = 5):
        super().__init__()
        assert ch % 4 == 0, f"ch must be divisible by 4, got {ch}"
        self.ch = ch
        self.c_simple = ch // 2
        self.c_quad_in = ch  # ch/2 pairs -> ch/2 quadrature energy channels!
        pad = dw_k // 2
        self.dw = nn.Conv2d(ch, ch, dw_k, padding=pad, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        # Expand to simple (ch/2) + quadrature pairs (ch) = 1.5*ch
        self.pw_in = nn.Conv2d(ch, self.c_simple + self.c_quad_in, 1, bias=True)
        self.pw_out = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SEBlock2D(ch, reduction=4)
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.dw(x))
        z = self.pw_in(h)
        zs = F.gelu(z[:, :self.c_simple])
        zq = z[:, self.c_simple:]  # (B, ch, H, W) -> ch/2 quadrature pairs!
        u = zq[:, 0::2]
        v = zq[:, 1::2]
        # Complex-cell phase-invariant squared-modulus quadrature energy
        zc = torch.sqrt(u * u + v * v + 1e-4) - 1e-2
        cat = torch.cat([zs, zc], dim=1)  # (B, ch, H, W)
        out = self.se(self.bn2(self.pw_out(cat)))
        return x + self.gamma * out


class SharedVisualCoreV8(nn.Module):
    """Cross-Mouse Shared A5-Style Multi-Scale Pyramid + Complex-Cell Energy Backbone (`64 -> 32 -> 16`)."""

    def __init__(self, in_ch: int = 13, high_ch: int = 32, fine_ch: int = 64, core_ch: int = 128, use_complex_energy: bool = True):
        super().__init__()
        self.in_ch = in_ch
        self.high_ch = high_ch
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.use_complex_energy = use_complex_energy

        # Crisp 64x64 simple + complex-cell branch (1 px/cell, zero 7x7 blur!)
        h_layers = [
            nn.Conv2d(in_ch, high_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(high_ch),
            nn.ELU(inplace=True),
            SEResBlock2D(high_ch, dilation=1),
        ]
        if use_complex_energy:
            h_layers.append(ComplexCellEnergyBlock2D(high_ch, dw_k=5))
        self.high_branch = nn.Sequential(*h_layers)

        # 64->32 fine-stroke contour pyramid
        s1_layers = [
            nn.Conv2d(in_ch, 48, 7, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.Conv2d(48, fine_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(fine_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 32x32
            ConvNeXtSEBlock2D(fine_ch, dw_k=7, exp=2),
            SEResBlock2D(fine_ch, dilation=1),
        ]
        if use_complex_energy:
            s1_layers.append(ComplexCellEnergyBlock2D(fine_ch, dw_k=5))
        self.stage1 = nn.Sequential(*s1_layers)

        # 32->16 surround/complex representation
        s2_layers = [
            nn.Conv2d(fine_ch, core_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(core_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 16x16
            ConvNeXtSEBlock2D(core_ch, dw_k=7, exp=2),
            SEResBlock2D(core_ch, dilation=1),
            SEResBlock2D(core_ch, dilation=2),
        ]
        if use_complex_energy:
            s2_layers.append(ComplexCellEnergyBlock2D(core_ch, dw_k=5))
        self.stage2 = nn.Sequential(*s2_layers)

    def forward(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f64 = self.high_branch(imgs)       # (N, high_ch, 64, 64)
        f32 = self.stage1(imgs)            # (N, fine_ch, 32, 32)
        f16 = self.stage2(f32).flatten(2)  # (N, core_ch, 256)
        return f64, f32, f16


class PyramidHiRes4MouseReadoutV8(nn.Module):
    """Fuses V7's K=4 continuous bilinear subunits (64x64 + 32x32) with A5's high-FEV readout expressivity:
      1) 64x64 K=4 continuous bilinear RF subunits anchored at `mu_u`
      2) 32x32 K=4 continuous bilinear RF subunits anchored at `mu_u` + A5-style Rank-2 separable 32x32 signed mask!
      3) 16x16 2-lobe Gaussian2D + UNCRUSHED L1-regularized `sp16_resid` + per-session `sess_d_sp16`!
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
        n_subunits: int = 4,
        fine_rank: int = 2,
        use_sep32: bool = True,
        use_sess_dsp16: bool = True,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.high_ch = high_ch
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.n_subunits = n_subunits
        self.fine_rank = fine_rank
        self.use_sep32 = use_sep32
        self.use_sess_dsp16 = use_sess_dsp16

        g1 = torch.linspace(-1.0, 1.0, 16)
        gy, gx = torch.meshgrid(g1, g1, indexing="ij")
        self.register_buffer("gy_16", gy.reshape(1, 256))
        self.register_buffer("gx_16", gx.reshape(1, 256))

        # 16x16 Gaussian2D + surround + uncrushed L1 residual
        self.raw_mu = nn.Parameter(torch.randn(n_units, 2) * 0.05)
        self.raw_sig = nn.Parameter(torch.full((n_units, 2), 0.05))
        self.raw_rho = nn.Parameter(torch.zeros(n_units))
        self.raw_dmu2 = nn.Parameter(torch.zeros(n_units, 2))
        self.raw_sig2 = nn.Parameter(torch.full((n_units, 2), 0.30))
        self.surr_w = nn.Parameter(torch.zeros(n_units))
        self.sp16_resid = nn.Parameter(torch.zeros(n_units, 256))

        # Coarse 16x16 feature weights
        self.feat_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * (1.0 / math.sqrt(core_ch)))

        # K=4 continuous bilinear RF subunits on 64x64 and 32x32
        diamond = torch.tensor([[-0.22, 0.0], [0.22, 0.0], [0.0, -0.22], [0.0, 0.22]], dtype=torch.float32)
        self.raw_sub_dmu = nn.Parameter(diamond[None].repeat(n_units, 1, 1) + torch.randn(n_units, n_subunits, 2) * 0.03)
        self.sub64_w = nn.Parameter(torch.randn(n_units, n_subunits, high_ch, temp_rank) * (0.35 / math.sqrt(high_ch * n_subunits)))
        self.sub32_w = nn.Parameter(torch.randn(n_units, n_subunits, fine_ch, temp_rank) * (0.35 / math.sqrt(fine_ch * n_subunits)))

        # A5-style Rank-2 separable 32x32 signed mask (captures elongated / non-Gaussian 2px stroke features!)
        if use_sep32:
            self.fine_row = nn.Parameter(torch.randn(n_units, fine_rank, 32) * 0.10)
            self.fine_col = nn.Parameter(torch.randn(n_units, fine_rank, 32) * 0.10)
            self.fine_sep_w = nn.Parameter(torch.randn(n_units, fine_ch, temp_rank) * (0.35 / math.sqrt(fine_ch)))
            self.sess_d_fine_sep = nn.Parameter(torch.zeros(n_sessions, n_units, fine_ch, temp_rank))

        # Temporal basis + per-unit delta
        self.temp_basis = nn.Parameter(torch.randn(temp_rank, n_bins) * (1.0 / math.sqrt(temp_rank)))
        self.temp_delta = nn.Parameter(torch.zeros(n_units, temp_rank, n_bins))
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        # Per-session adaptation slots (strictly zero-mean d_mu across sessions!)
        self.sess_d_mu = nn.Parameter(torch.zeros(n_sessions, n_units, 2))
        self.sess_d_feat = nn.Parameter(torch.zeros(n_sessions, n_units, core_ch, temp_rank))
        self.sess_d_sub64 = nn.Parameter(torch.zeros(n_sessions, n_units, n_subunits, high_ch, temp_rank))
        self.sess_d_sub32 = nn.Parameter(torch.zeros(n_sessions, n_units, n_subunits, fine_ch, temp_rank))
        self.sess_d_sp16 = nn.Parameter(torch.zeros(n_sessions, n_units, 256)) if use_sess_dsp16 else None
        self.sess_gain = nn.Parameter(torch.ones(n_sessions, n_units, n_bins))
        self.sess_bias = nn.Parameter(torch.zeros(n_sessions, n_units, n_bins))

    def _gaussian_16(self, mu: torch.Tensor, sig: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        dy = (self.gy_16 - mu[..., 0:1]) / sig[..., 0:1]
        dx = (self.gx_16 - mu[..., 1:2]) / sig[..., 1:2]
        r = rho[..., None]
        inv_omr2 = 1.0 / (1.0 - r * r).clamp_min(0.25)
        q = (dy * dy - 2.0 * r * dy * dx + dx * dx) * inv_omr2
        return torch.softmax(-0.5 * q, dim=-1)

    def get_effective_d_mu(self, sess_idx: Optional[int] = None, d_mu_override: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        if d_mu_override is not None:
            return d_mu_override
        if sess_idx is None:
            return None
        return self.sess_d_mu[sess_idx] - self.sess_d_mu.mean(dim=0)

    def get_rf_params(self, d_mu: Optional[torch.Tensor] = None, d_raw_sig: Optional[torch.Tensor] = None):
        mu0 = 0.90 * torch.tanh(self.raw_mu)
        mu = (mu0 + 0.25 * torch.tanh(d_mu)).clamp(-0.96, 0.96) if d_mu is not None else mu0
        rs = self.raw_sig + d_raw_sig if d_raw_sig is not None else self.raw_sig
        sig = (F.softplus(rs) + 0.05).clamp(max=1.10)
        rho = 0.65 * torch.tanh(self.raw_rho)
        return mu, sig, rho

    def _sample_subunits(self, feat_map: torch.Tensor, mu_u: torch.Tensor, d_sub_override: Optional[torch.Tensor] = None) -> torch.Tensor:
        N = feat_map.shape[0]
        raw_s = (self.raw_sub_dmu + d_sub_override) if d_sub_override is not None else self.raw_sub_dmu
        sub_off = 0.22 * torch.tanh(raw_s)
        pts = (mu_u[:, None, :] + sub_off).clamp(-0.98, 0.98)
        grid = torch.stack([pts[..., 1], pts[..., 0]], dim=-1)[None].expand(N, -1, -1, -1)
        return F.grid_sample(feat_map, grid, mode="bilinear", padding_mode="zeros", align_corners=True).permute(0, 2, 3, 1).contiguous()

    def _pool_sep32(self, f32: torch.Tensor) -> torch.Tensor:
        sp32 = torch.einsum("uky,ukx->uyx", self.fine_row, self.fine_col).reshape(self.n_units, 1024)
        return torch.einsum("ncp,up->nuc", f32.flatten(2), sp32)

    def build_sp16(
        self,
        sess_idx: Optional[int] = None,
        d_mu_override: Optional[torch.Tensor] = None,
        d_raw_sig_override: Optional[torch.Tensor] = None,
        d_surr_override: Optional[torch.Tensor] = None,
        d_sp16_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_mu = self.get_effective_d_mu(sess_idx=sess_idx, d_mu_override=d_mu_override)
        mu, sig, rho = self.get_rf_params(d_mu=d_mu, d_raw_sig=d_raw_sig_override)
        g16 = self._gaussian_16(mu, sig, rho)
        mu2 = (mu + 0.35 * torch.tanh(self.raw_dmu2)).clamp(-0.96, 0.96)
        sig2 = (F.softplus(self.raw_sig2) + 0.08).clamp(max=1.4)
        sw = (self.surr_w + d_surr_override) if d_surr_override is not None else self.surr_w
        sp16 = g16 + sw[:, None] * self._gaussian_16(mu2, sig2, rho) + self.sp16_resid
        if sess_idx is not None and self.use_sess_dsp16:
            sp16 = sp16 + (self.sess_d_sp16[sess_idx] - self.sess_d_sp16.mean(dim=0))
        if d_sp16_override is not None:
            sp16 = sp16 + d_sp16_override
        return mu, sp16

    def forward_single(self, f64: torch.Tensor, f32: torch.Tensor, f16: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        mu, sp16 = self.build_sp16(sess_idx=sess_idx)
        hc = torch.einsum("ncp,up->nuc", f16, sp16)
        fw = self.feat_w if sess_idx is None else (self.feat_w + self.sess_d_feat[sess_idx])
        z = torch.einsum("nuc,ucr->nur", hc, fw)

        h64 = self._sample_subunits(f64, mu)
        h32 = self._sample_subunits(f32, mu)
        w64 = self.sub64_w if sess_idx is None else (self.sub64_w + self.sess_d_sub64[sess_idx])
        w32 = self.sub32_w if sess_idx is None else (self.sub32_w + self.sess_d_sub32[sess_idx])
        z = z + torch.einsum("nukc,ukcr->nur", h64, w64) + torch.einsum("nukc,ukcr->nur", h32, w32)

        if self.use_sep32:
            h_sep = self._pool_sep32(f32)
            w_sep = self.fine_sep_w if sess_idx is None else (self.fine_sep_w + self.sess_d_fine_sep[sess_idx])
            z = z + torch.einsum("nuc,ucr->nur", h_sep, w_sep)

        T = self.temp_basis[None] + self.temp_delta
        y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None] + self.sess_bias[sess_idx][None]
        return y

    def reg_loss(self, l2_delta: float = 650.0, l2_temp_delta: float = 0.2) -> torch.Tensor:
        d_mu_c = self.sess_d_mu - self.sess_d_mu.mean(dim=0, keepdim=True)
        loss = l2_delta * (self.sess_d_feat.square().mean() + self.sess_d_sub64.square().mean() + self.sess_d_sub32.square().mean())
        loss = loss + 2.0 * d_mu_c.square().mean()
        loss = loss + 0.02 * self.raw_sub_dmu.square().mean() + 0.02 * (self.sub64_w.square().mean() + self.sub32_w.square().mean())
        loss = loss + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
        loss = loss + l2_temp_delta * self.temp_delta.square().mean() + 0.02 * self.surr_w.square().mean()
        # UNCRUSHED A5-style L1 sparsity on sp16_resid (0.04 L1 + gentle 0.15 L2 instead of crushing 2.0 L2!)
        loss = loss + 0.04 * self.sp16_resid.abs().mean() + 0.15 * self.sp16_resid.square().mean()
        if self.use_sess_dsp16:
            d_sp_c = self.sess_d_sp16 - self.sess_d_sp16.mean(dim=0, keepdim=True)
            loss = loss + 500.0 * d_sp_c.square().mean()
        if self.use_sep32:
            sp32 = torch.einsum("uky,ukx->uyx", self.fine_row, self.fine_col)
            loss = loss + 0.03 * sp32.abs().mean() + l2_delta * self.sess_d_fine_sep.square().mean() + 0.01 * self.fine_sep_w.square().mean()
        return loss


class V8CrossMousePyramidModel(nn.Module):
    def __init__(
        self,
        mouse_specs: Dict[str, Tuple[int, int, int]],
        in_ch: int = 13,
        high_ch: int = 32,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        n_subunits: int = 4,
        fine_rank: int = 2,
        use_complex_energy: bool = True,
        use_sep32: bool = True,
        use_sess_dsp16: bool = True,
    ):
        super().__init__()
        self.mouse_specs = dict(mouse_specs)
        self.cfg = dict(
            in_ch=in_ch, high_ch=high_ch, fine_ch=fine_ch, core_ch=core_ch,
            temp_rank=temp_rank, n_subunits=n_subunits, fine_rank=fine_rank,
            use_complex_energy=use_complex_energy, use_sep32=use_sep32, use_sess_dsp16=use_sess_dsp16,
        )
        self.core = SharedVisualCoreV8(in_ch=in_ch, high_ch=high_ch, fine_ch=fine_ch, core_ch=core_ch, use_complex_energy=use_complex_energy)
        self.readouts = nn.ModuleDict({
            m: PyramidHiRes4MouseReadoutV8(
                n_units=U, n_bins=B, n_sessions=S,
                high_ch=high_ch, fine_ch=fine_ch, core_ch=core_ch, temp_rank=temp_rank,
                n_subunits=n_subunits, fine_rank=fine_rank, use_sep32=use_sep32, use_sess_dsp16=use_sess_dsp16,
            )
            for m, (U, B, S) in mouse_specs.items()
        })


def save_v8_ckpt(path: Path, model: V8CrossMousePyramidModel, shifts_by_mouse: Dict[str, np.ndarray]):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mouse_specs": model.mouse_specs,
        "cfg": model.cfg,
        "shifts_by_mouse": {m: np.asarray(sh, dtype=np.float32) for m, sh in shifts_by_mouse.items()},
    }, path)


def load_v8_ckpt(path: Path, device: str = "cuda:0") -> Tuple[V8CrossMousePyramidModel, Dict[str, np.ndarray]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V8CrossMousePyramidModel(mouse_specs=ck["mouse_specs"], **ck["cfg"]).to(device)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["shifts_by_mouse"]


# =============================================================================
# 2. TRAINER, INFERENCE, SHIFT FINDER & c1b EM ADAPTER FOR V8
# =============================================================================
def train_v8_cross_mouse(
    raw_1ch: np.ndarray,
    mouse_train_packs: Dict[str, dict],
    train_char_idx: np.ndarray,
    frontend: DifferentiableGaborDoG,
    O_dir: Optional[np.ndarray] = None,
    lam_aux: float = 50.0,
    tau_m: float = 6.0,
    use_complex_energy: bool = True,
    use_sep32: bool = True,
    use_sess_dsp16: bool = True,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V8CrossMousePyramidModel, Dict[str, np.ndarray]]:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    mice = list(mouse_train_packs.keys())
    N_tr = len(train_char_idx)
    mouse_specs = {m: (int(mouse_train_packs[m]["U"]), int(mouse_train_packs[m]["B"]), len(mouse_train_packs[m]["Y_list"])) for m in mice}
    model = V8CrossMousePyramidModel(
        mouse_specs=mouse_specs, in_ch=frontend.out_ch,
        high_ch=32, fine_ch=64, core_ch=128, temp_rank=6, n_subunits=4, fine_rank=2,
        use_complex_energy=use_complex_energy, use_sep32=use_sep32, use_sess_dsp16=use_sess_dsp16,
    ).to(device)

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    O_tr_t = torch.as_tensor(O_dir[np.ix_(train_char_idx, train_char_idx)], dtype=torch.float32, device=device) if (O_dir is not None and lam_aux > 0.0) else None

    gpu_m, stn_params = {}, []
    for m in mice:
        pk = mouse_train_packs[m]
        U, B, S = mouse_specs[m]; D = U * B; n_reps = pk["Y_list"][0].shape[1]
        init_c = pk["init_shifts"][:, :2].astype(np.float32) - pk["init_shifts"][:, :2].mean(axis=0, keepdims=True)
        s_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
        s_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
        stn_params.extend([s_dy, s_dx])
        Ys_t = torch.stack([torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device) for Y in pk["Y_list"]], dim=0)
        W_t = torch.as_tensor(pk["W"], dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(np.repeat(pk["su_mask"].astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
        gpu_m[m] = {"U": U, "B": B, "S": S, "D": D, "n_reps": n_reps, "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t}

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
    sched_m = torch.optim.lr_scheduler.OneCycleLR(opt_m, max_lr=[lr, lr * 3.0], epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992
    w_mouse = 1.0 / float(len(mice))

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

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            for m in mice:
                gm = gpu_m[m]; S, D = gm["S"], gm["D"]; w_ms = w_mouse / float(S)
                jy = torch.randint(-1, 2, (B_sz,), device=device).float()
                jx = torch.randint(-1, 2, (B_sz,), device=device).float()
                for s in range(S):
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    xb_s = frontend(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f64_s, f32_s, f16_s = model.core(xb_s)
                    reps_s = torch.randint(0, gm["n_reps"], (B_sz,), device=device)
                    yb_s = gm["Ys_t"][s, idx, reps_s]
                    m_s = gm["mask_t"][s]
                    yb_w = torch.matmul(yb_s * m_s, gm["W_t"])

                    pred_s = model.readouts[m].forward_single(f64_s.float(), f32_s.float(), f16_s.float(), sess_idx=s).reshape(B_sz, D)
                    pred_w = torch.matmul(pred_s * m_s, gm["W_t"])
                    loss_ms = (pred_w - yb_w).square().mean()
                    if O_tr_t is not None and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                        loss_ms = loss_ms + _eocf_aux_loss_v6(pred_w[None], yb_w[None], O_tr_t, idx, tau_m, lam_aux, D)
                    if s == 0:
                        loss_ms = loss_ms + model.readouts[m].reg_loss()
                    (loss_ms * w_ms).backward()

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
        model.train()
        with torch.no_grad():
            for m in mice:
                gm = gpu_m[m]
                dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                for s in range(gm["S"]):
                    for start in range(0, N_tr, 128):
                        rb = raw_t[start:start + 128]
                        xb = frontend(warp_raw_bicubic(rb, dy_c[s], dx_c[s]))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            _ = model.core(xb)

    model.eval()
    shifts_out = {}
    for m in mice:
        gm = gpu_m[m]
        dy_f = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
        dx_f = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
        shifts_out[m] = np.stack([dy_f, dx_f], axis=1).astype(np.float32)
    return model, shifts_out


@torch.inference_mode()
def predict_v8_grid(
    model: V8CrossMousePyramidModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    base_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    sess_idx: Optional[int] = None,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    model.eval()
    ro = model.readouts[mouse]
    D = ro.n_units * ro.n_bins
    M = len(raw_1ch)
    S_grid = len(shift_coords)
    vy, vx = float(base_shift[0]), float(base_shift[1])
    out = np.empty((S_grid, M, D), dtype=np.float32)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    for si, (oy, ox) in enumerate(shift_coords):
        dy_t = torch.tensor(float(vy + oy), dtype=torch.float32, device=device)
        dx_t = torch.tensor(float(vx + ox), dtype=torch.float32, device=device)
        for st in range(0, M, batch_size):
            rb = raw_gpu[st:st + batch_size]
            xb = frontend(warp_raw_bicubic(rb, dy_t, dx_t))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f64, f32, f16 = model.core(xb)
            y = ro.forward_single(f64.float(), f32.float(), f16.float(), sess_idx=sess_idx).reshape(len(rb), D)
            out[si, st:st + batch_size] = y.cpu().numpy()
    del raw_gpu
    return out


@torch.inference_mode()
def find_day_shift_v8(
    model: V8CrossMousePyramidModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    Y_m: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    max_shift: int = 7,
    temp_cos: float = 0.05,
    prior_lam: float = 5e-5,
    z_gate: float = 2.5,
    k_sub: int = 48,
    n_null: int = 8,
    device: str = "cuda:0",
) -> Tuple[float, float, float, float]:
    N, D = Y_m.shape
    ro = model.readouts[mouse]
    U, B_bins = ro.n_units, ro.n_bins
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)
    Yw_c = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Yw_c = Yw_c - Yw_c.mean(0, keepdim=True)
    Y_ub = Y_m.reshape(N, U, B_bins)
    Yw_nulls_c = []
    for k in range(n_null):
        pu = np.random.default_rng(1337 + k * 97).permutation(U)
        yu = (torch.as_tensor(Y_ub[:, pu, :].reshape(N, D), dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_nulls_c.append(yu - yu.mean(0, keepdim=True))

    def pred1(dy_v, dx_v):
        return predict_v8_grid(model, mouse, raw_1ch, frontend, (0.0, 0.0), [(float(dy_v), float(dx_v))], sess_idx=None, device=device)[0]

    p0 = pred1(0.0, 0.0)
    Pw0_c = (torch.as_tensor(p0, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Pw0_c = Pw0_c - Pw0_c.mean(0, keepdim=True)
    _, S_svd, Vh = torch.linalg.svd(Pw0_c, full_matrices=False)
    K_eff = min(k_sub, Vh.shape[0])
    V_K = Vh[:K_eff].T.contiguous()
    s_snr = S_svd[:K_eff] / float(math.sqrt(N))
    w_vec = ((s_snr ** 2) / (s_snr ** 2 + 1.0)).sqrt()
    A_r = _zca_weighted_unit(Yw_c @ V_K, w_vec, reg=0.05)
    A_ns = [_zca_weighted_unit(Yn @ V_K, w_vec, reg=0.05) for Yn in Yw_nulls_c]
    B0 = _zca_weighted_unit(Pw0_c @ V_K, w_vec, reg=0.05)
    sc0_r = _sinkhorn_ecos_from_hat(A_r, B0, temp_cos=temp_cos)
    sc0_ns = np.array([_sinkhorn_ecos_from_hat(An, B0, temp_cos=temp_cos) for An in A_ns], dtype=np.float64)

    def eval_sh(dy_v, dx_v):
        p = pred1(dy_v, dx_v)
        Pw_c = (torch.as_tensor(p, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw_c = Pw_c - Pw_c.mean(0, keepdim=True)
        Bh = _zca_weighted_unit(Pw_c @ V_K, w_vec, reg=0.05)
        dr_r = _sinkhorn_ecos_from_hat(A_r, Bh, temp_cos=temp_cos) - sc0_r
        dr_ns = np.array([_sinkhorn_ecos_from_hat(An, Bh, temp_cos=temp_cos) for An in A_ns], dtype=np.float64) - sc0_ns
        return float(dr_r - dr_ns.mean()) - prior_lam * (dy_v * dy_v + dx_v * dx_v), dr_ns

    lim_c = (max_shift // 2) * 2
    coarse = [(dy, dx) for dy in range(-lim_c, lim_c + 1, 2) for dx in range(-lim_c, lim_c + 1, 2)]
    c_sc, nvars = [], []
    for dy, dx in coarse:
        if dy == 0 and dx == 0:
            c_sc.append(0.0); continue
        cg, dns = eval_sh(float(dy), float(dx))
        c_sc.append(cg); nvars.append(float(np.var(dns, ddof=1)))
    null_sd = math.sqrt(max(float(np.mean(nvars)) * (1.0 + 1.0 / n_null), 1e-12))

    top2 = np.argsort(c_sc)[-2:]
    cand = {(0, 0)}
    for ci in top2:
        cy, cx = coarse[ci]
        for ddy in (-2, -1, 0, 1, 2):
            for ddx in (-2, -1, 0, 1, 2):
                ny, nx = cy + ddy, cx + ddx
                if -max_shift <= ny <= max_shift and -max_shift <= nx <= max_shift:
                    cand.add((ny, nx))
    best_g, best_y, best_x = 0.0, 0.0, 0.0
    for dy, dx in sorted(cand):
        if dy == 0 and dx == 0:
            continue
        cg, _ = eval_sh(float(dy), float(dx))
        if cg > best_g:
            best_g, best_y, best_x = cg, float(dy), float(dx)
    by0, bx0 = best_y, best_x
    for oy in (-0.5, 0.0, 0.5):
        for ox in (-0.5, 0.0, 0.5):
            if oy == 0.0 and ox == 0.0:
                continue
            ny, nx = by0 + oy, bx0 + ox
            if abs(ny) <= max_shift and abs(nx) <= max_shift:
                cg, _ = eval_sh(ny, nx)
                if cg > best_g:
                    best_g, best_y, best_x = cg, ny, nx
    z_pk = best_g / null_sd
    if z_pk < z_gate:
        return 0.0, 0.0, 0.0, z_pk
    return best_y, best_x, best_g, z_pk


@torch.inference_mode()
def extract_v8_em_features(
    model: V8CrossMousePyramidModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> dict:
    model.eval()
    ro = model.readouts[mouse]
    N = len(raw_1ch)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    mu0, _, _ = ro.get_rf_params(d_mu=None)

    out_f16 = torch.zeros((N, ro.core_ch, 256), dtype=torch.float32, device=device)
    out_h64 = torch.zeros((N, ro.n_units, ro.n_subunits, ro.high_ch), dtype=torch.float32, device=device)
    out_h32 = torch.zeros((N, ro.n_units, ro.n_subunits, ro.fine_ch), dtype=torch.float32, device=device)
    out_hsep = torch.zeros((N, ro.n_units, ro.fine_ch), dtype=torch.float32, device=device) if ro.use_sep32 else None

    for st in range(0, N, batch_size):
        rb0 = torch.as_tensor(raw_1ch[st:st + batch_size], dtype=torch.float32, device=device)
        en = st + len(rb0)
        for oy, ox in shifts:
            xb = frontend(warp_raw_bicubic(rb0, torch.tensor(float(dy + oy), device=device), torch.tensor(float(dx + ox), device=device)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f64, f32, f16 = model.core(xb)
            f64f, f32f = f64.float(), f32.float()
            out_f16[st:en] += f16.float() / len(shifts)
            out_h64[st:en] += ro._sample_subunits(f64f, mu0) / len(shifts)
            out_h32[st:en] += ro._sample_subunits(f32f, mu0) / len(shifts)
            if ro.use_sep32:
                out_hsep[st:en] += ro._pool_sep32(f32f) / len(shifts)
    return {"f16": out_f16, "h64": out_h64, "h32": out_h32, "hsep": out_hsep}


def fit_v8_slot_c1b_em(
    model: V8CrossMousePyramidModel,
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
    ro = model.readouts[mouse]
    U, B, Cc, K = ro.n_units, ro.n_bins, ro.core_ch, ro.n_subunits
    D = U * B
    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        F16_bar = (P_t @ feats["f16"].reshape(feats["f16"].shape[0], Cc * 256)).reshape(P_t.shape[0], Cc, 256)
        H64_bar = (P_t @ feats["h64"].reshape(feats["h64"].shape[0], U * K * ro.high_ch)).reshape(P_t.shape[0], U, K, ro.high_ch)
        H32_bar = (P_t @ feats["h32"].reshape(feats["h32"].shape[0], U * K * ro.fine_ch)).reshape(P_t.shape[0], U, K, ro.fine_ch)
        Hsep_bar = (P_t @ feats["hsep"].reshape(feats["hsep"].shape[0], U * ro.fine_ch)).reshape(P_t.shape[0], U, ro.fine_ch) if ro.use_sep32 else None
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
        fw0 = ro.feat_w.detach().clone()
        w64_0 = ro.sub64_w.detach().clone()
        w32_0 = ro.sub32_w.detach().clone()
        wsep_0 = ro.fine_sep_w.detach().clone() if ro.use_sep32 else None
        T0 = (ro.temp_basis[None] + ro.temp_delta).detach().clone()
        bias0 = ro.shared_bias.detach().clone()

    if init_state is not None:
        d_mu = nn.Parameter(init_state["d_mu"].to(device).clone())
        d_sig = nn.Parameter(init_state["d_sig"].to(device).clone())
        d_surr = nn.Parameter(init_state["d_surr"].to(device).clone())
        d_sp16 = nn.Parameter(init_state["d_sp16"].to(device).clone())
        d_fw = nn.Parameter(init_state["d_fw"].to(device).clone())
        d_w64 = nn.Parameter(init_state["d_w64"].to(device).clone())
        d_w32 = nn.Parameter(init_state["d_w32"].to(device).clone())
        d_wsep = nn.Parameter(init_state["d_wsep"].to(device).clone()) if ro.use_sep32 else None
        d_T = nn.Parameter(init_state["d_T"].to(device).clone())
        gain = nn.Parameter(init_state["gain"].to(device).clone())
        bias = nn.Parameter(init_state["bias"].to(device).clone())
    else:
        d_mu = nn.Parameter(torch.zeros(U, 2, device=device))
        d_sig = nn.Parameter(torch.zeros(U, 2, device=device))
        d_surr = nn.Parameter(torch.zeros(U, device=device))
        d_sp16 = nn.Parameter(torch.zeros(U, 256, device=device))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        d_w64 = nn.Parameter(torch.zeros_like(w64_0))
        d_w32 = nn.Parameter(torch.zeros_like(w32_0))
        d_wsep = nn.Parameter(torch.zeros_like(wsep_0)) if ro.use_sep32 else None
        d_T = nn.Parameter(torch.zeros_like(T0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))

    params = [d_mu, d_sig, d_surr, d_sp16, d_fw, d_w64, d_w32, d_T, gain, bias] + ([d_wsep] if ro.use_sep32 else [])
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, sp16 = ro.build_sp16(d_mu_override=d_mu, d_raw_sig_override=d_sig, d_surr_override=d_surr, d_sp16_override=d_sp16)
        hc = torch.einsum("ncp,up->nuc", F16_bar, sp16)
        z = (
            torch.einsum("nuc,ucr->nur", hc, fw0 + d_fw)
            + torch.einsum("nukc,ukcr->nur", H64_bar, w64_0 + d_w64)
            + torch.einsum("nukc,ukcr->nur", H32_bar, w32_0 + d_w32)
        )
        if ro.use_sep32:
            z = z + torch.einsum("nuc,ucr->nur", Hsep_bar, wsep_0 + d_wsep)
        y = (torch.einsum("nur,urb->nub", z, T0 + d_T) + bias0[None]) * gain[None] + bias[None]
        loss_mse = torch.matmul(y.reshape(-1, D) - Y_t, W_t).square().mean()
        reg = (
            l2_pull * (d_fw.square().mean() + d_w64.square().mean() + d_w32.square().mean() + d_T.square().mean() + d_sp16.square().mean())
            + 0.5 * (d_mu.square().mean() + d_sig.square().mean() + d_surr.square().mean())
            + 0.05 * ((gain - 1.0).square().mean() + bias.square().mean())
        )
        if ro.use_sep32:
            reg = reg + l2_pull * d_wsep.square().mean()
        (loss_mse + reg).backward()
        opt.step()

    with torch.no_grad():
        _, sp16 = ro.build_sp16(d_mu_override=d_mu, d_raw_sig_override=d_sig, d_surr_override=d_surr, d_sp16_override=d_sp16)
        hc_all = torch.einsum("ncp,up->nuc", feats["f16"], sp16)
        z_all = (
            torch.einsum("nuc,ucr->nur", hc_all, fw0 + d_fw)
            + torch.einsum("nukc,ukcr->nur", feats["h64"], w64_0 + d_w64)
            + torch.einsum("nukc,ukcr->nur", feats["h32"], w32_0 + d_w32)
        )
        if ro.use_sep32:
            z_all = z_all + torch.einsum("nuc,ucr->nur", feats["hsep"], wsep_0 + d_wsep)
        y_all = ((torch.einsum("nur,urb->nub", z_all, T0 + d_T) + bias0[None]) * gain[None] + bias[None]).reshape(-1, D).cpu().numpy()

    state_out = {
        "d_mu": d_mu.detach().cpu(), "d_sig": d_sig.detach().cpu(), "d_surr": d_surr.detach().cpu(),
        "d_sp16": d_sp16.detach().cpu(), "d_fw": d_fw.detach().cpu(), "d_w64": d_w64.detach().cpu(),
        "d_w32": d_w32.detach().cpu(), "d_T": d_T.detach().cpu(), "gain": gain.detach().cpu(), "bias": bias.detach().cpu(),
    }
    if ro.use_sep32:
        state_out["d_wsep"] = d_wsep.detach().cpu()
    return y_all.astype(np.float32), state_out


# =============================================================================
# 3. FULL MULTI-TASK POC BENCHMARK (T3 + FEV + T1 UNSEEN_340 + FIXED T2 LOSO)
# =============================================================================
def run_v8_poc(parts: set, device: str = "cuda:0"):
    t0 = time.time()
    V8_POC_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_2408, unseen_340 = get_unseen_340_split()
    O_unseen = O_dir[np.ix_(unseen_340, unseen_340)]

    # Build canonical W_ref (exact match to exp_r7_fk3_encoder_poc.py!)
    W_ref_by_m = {}
    raw_by_m = {}
    for m in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(m, rep_name="rc12", transform="pow75")
        raw_by_m[m] = (ev_r, pre_r, U)
        D = U * ev_r.shape[-1]
        from prod_common import load_scorer
        sc_ref, _ = load_scorer(PROD_V6_DIR / m / "A5_v6_eocf" / "calib_t3.npz")
        W_ref_by_m[m] = sc_ref.W.astype(np.float32)

    summary_p = V8_POC_DIR / "v8_poc_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    # --- A) TASK 3 + WHITENED FEV (1-seed exact apples-to-apples vs V7 fix3_hires4 & A5_base!) ---
    if "t3" in parts:
        print("=" * 120)
        print("TRACK 8.2A: V8_CrossMouse_PyramidHiRes4 vs V7_HiRes4 & A5_base — ALL-8 TASK 3 + CANONICAL WHITENED FEV")
        print("=" * 120, flush=True)
        packs_t3, t3_data = {}, {}
        for m in ("mice1", "mice2"):
            ev_r, pre_r, U = raw_by_m[m]
            B = ev_r.shape[-1]; D = U * B
            Y_tr_l, Y_val_l = [], []
            for s in range(4):
                yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                Y_tr_l.append(yt); Y_val_l.append(yv[:, 0].reshape(N_CHARS_TRAIN, D))
            res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_l], axis=0) * np.sqrt(3.0 / 2.0)
            W_tr = compute_whitener(res_tr, alpha=0.60)
            su_m = detect_train_sess_unit_mask([ev_r[s, :, :3] for s in range(4)], ratio_thresh=4.0)
            init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / "init_full.npy")
            packs_t3[m] = {"Y_list": Y_tr_l, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
            t3_data[m] = {"Y_tr": Y_tr_l, "Y_val": Y_val_l, "res_tr": res_tr, "U": U, "B": B, "D": D}

        ck_t3 = V8_POC_DIR / "v8_t3_seed42.pt"
        if ck_t3.exists():
            m_t3, sh_t3 = load_v8_ckpt(ck_t3, device=device)
        else:
            wait_for_free_vram(2.0)
            m_t3, sh_t3 = train_v8_cross_mouse(raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0, epochs=90, seed=42, device=device)
            save_v8_ckpt(ck_t3, m_t3, sh_t3)

        idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
        c0_idx = GRID_25_2PX.index((0.0, 0.0))
        t3_res = {}
        for m in ("mice1", "mice2"):
            td = t3_data[m]; D = td["D"]
            preds_tta, preds_c0, preds_g25 = [], [], []
            for s in range(4):
                pg = predict_v8_grid(m_t3, m, raw_1ch, fe_dog, (float(sh_t3[m][s, 0]), float(sh_t3[m][s, 1])), GRID_25_2PX, sess_idx=s, device=device)
                preds_g25.append(pg)
                preds_tta.append(pg[idx_9].mean(axis=0))
                preds_c0.append(pg[c0_idx])
            fev_c0 = compute_unbiased_fev_bands_t3(td["Y_tr"], td["Y_val"], np.stack(preds_c0, axis=0), W_ref_by_m[m])
            fev_tta = compute_unbiased_fev_bands_t3(td["Y_tr"], td["Y_val"], np.stack(preds_tta, axis=0), W_ref_by_m[m])

            # 100% IDENTICAL Task 3 evaluator to exp_r7_fk3_encoder_poc.py (3-source EB + V_s3 + kappa=0.5)!
            sh_m = sh_t3[m]
            same_l = [td["Y_tr"][s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
            oth_l = []
            for s in range(4):
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((sh_m[oths, 0] - sh_m[s, 0]) ** 2 + (sh_m[oths, 1] - sh_m[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(td["res_tr"], np.mean(preds_tta, axis=0))
            W_inv = np.linalg.inv(sc3.W)
            V_s3 = [sc3.estimate_trial_var_from_block(td["Y_tr"][s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

            lls_tta, lls_mg25 = [], []
            for vs in range(4):
                cal_ss = [s for s in range(4) if s != vs]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
                srcs_c = [np.concatenate([preds_tta[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
                Yc = np.concatenate([td["Y_val"][cs] for cs in cal_ss], 0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                lls_tta.append(sc_cv.score_ll(td["Y_val"][vs], apply_eb_weights(sc_cv.W, Web, [preds_tta[vs], same_l[vs], oth_l[vs]], W_inv=W_inv), V_query=V_s3[vs], n_trials=1.0, kappa=0.5))

                W_gpu = torch.as_tensor(sc_cv.W, dtype=torch.float32, device=device)
                b_gpu = torch.as_tensor(sc_cv.b, dtype=torch.float32, device=device)
                w0_g = torch.as_tensor(Web[:, 0], dtype=torch.float32, device=device)
                w1_g = torch.as_tensor(Web[:, 1], dtype=torch.float32, device=device)
                w2_g = torch.as_tensor(Web[:, 2], dtype=torch.float32, device=device)
                base_w_g = (torch.as_tensor(same_l[vs], dtype=torch.float32, device=device) @ W_gpu) * w1_g[None, :] + (torch.as_tensor(oth_l[vs], dtype=torch.float32, device=device) @ W_gpu) * w2_g[None, :]
                mu_g_w = [
                    (b_gpu[None, :] * ((torch.as_tensor(preds_g25[vs][si], dtype=torch.float32, device=device) @ W_gpu) * w0_g[None, :] + base_w_g)).cpu().numpy().astype(np.float32)
                    for si in range(len(GRID_25_2PX))
                ]
                del W_gpu, b_gpu, w0_g, w1_g, w2_g, base_w_g
                lls_mg25.append(score_grid_microgaze_gpu(td["Y_val"][vs], mu_g_w, GRID_25_2PX, sc_cv, V_s3[vs], kappa=0.5, gain_sigma=0.20, temp_gaze=0.80, prior_gaze=0.25, device=device, templates_in_w_space=True))

            ts_tta = [fit_sinkhorn_temp_nll(ll, all_chars, device=device) for ll in lls_tta]
            ts_mg = [fit_sinkhorn_temp_nll(ll, all_chars, device=device) for ll in lls_mg25]
            r_tta, r_mg = [], []
            for vs in range(4):
                cal_ss = [s for s in range(4) if s != vs]
                r_tta.append(eval_ll_exact_analytical(lls_tta[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_tta[cs] for cs in cal_ss])) * 0.90, device=device))
                r_mg.append(eval_ll_exact_analytical(lls_mg25[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_mg[cs] for cs in cal_ss])) * 0.90, device=device))
            t3_res[m] = {
                "FEV_c0": fev_c0, "FEV_tta": fev_tta,
                "TTA_OCF": float(np.mean([r["OCF"] for r in r_tta])), "TTA_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_tta])), "TTA_MI": float(np.mean([r["MI"] for r in r_tta])),
                "MG25_OCF": float(np.mean([r["OCF"] for r in r_mg])), "MG25_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_mg])), "MG25_MI": float(np.mean([r["MI"] for r in r_mg])),
                "MG25_folds": [round(r["OCF"], 2) for r in r_mg],
            }
        del m_t3; torch.cuda.empty_cache()
        all8_tta = 0.5 * (t3_res["mice1"]["TTA_OCF"] + t3_res["mice2"]["TTA_OCF"])
        all8_mg = 0.5 * (t3_res["mice1"]["MG25_OCF"] + t3_res["mice2"]["MG25_OCF"])
        all8_mi = 0.5 * (t3_res["mice1"]["MG25_MI"] + t3_res["mice2"]["MG25_MI"])
        all8_dsg = 0.5 * (t3_res["mice1"]["MG25_ex_dSG"] + t3_res["mice2"]["MG25_ex_dSG"])
        t3_res["ALL8"] = {"TTA_OCF": all8_tta, "MG25_OCF": all8_mg, "MG25_ex_dSG": all8_dsg, "MG25_MI": all8_mi}
        summary["t3_poc"] = t3_res
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"  [V8 T3 1-sd] TTA={all8_tta:6.3f} (vs V7 22.943) | MG25={all8_mg:6.3f} (vs V7 22.959, A5 23.286) "
            f"ex_dSG={all8_dsg:+6.3f} MI={all8_mi:.3f}b (vs V7 2.751b) "
            f"| m1={t3_res['mice1']['MG25_OCF']:5.2f} FEV_tta={t3_res['mice1']['FEV_tta']['FEV_0..20']:.1f}/{t3_res['mice1']['FEV_tta']['FEV_20..100']:.1f}% (c0={t3_res['mice1']['FEV_c0']['FEV_20..100']:.1f}%, V7 84.0/39.3, A5 85.4/41.4) "
            f"| m2={t3_res['mice2']['MG25_OCF']:5.2f} FEV_tta={t3_res['mice2']['FEV_tta']['FEV_0..20']:.1f}/{t3_res['mice2']['FEV_tta']['FEV_20..100']:.1f}% (c0={t3_res['mice2']['FEV_c0']['FEV_20..100']:.1f}%, V7 86.5/21.2, A5 89.5/22.8)",
            flush=True,
        )

    # --- B) TASK 1 UNSEEN_340 (strict char-disjoint seen_2408 -> unseen_340!) ---
    if "t1" in parts:
        print("\n" + "=" * 120)
        print("TRACK 8.2B: V8_CrossMouse_PyramidHiRes4 — TASK 1 STRICT CHAR-DISJOINT UNSEEN_340 (vs V7 78.46/57.99)")
        print("=" * 120, flush=True)
        packs_t1, t1_data = {}, {}
        for m in ("mice1", "mice2"):
            ev_r, pre_r, U = raw_by_m[m]; B = ev_r.shape[-1]; D = U * B
            Y_all_s = []
            for s in range(4):
                yt, _ = preprocess_train_and_test_same_session(ev_r[s, seen_2408], pre_r[s, seen_2408], ev_r[s], pre_r[s])
                # Note: preprocess_train_and_test_same_session returns (tr_c, te_c) -> te_c is all 2748 denoised strictly by seen_2408 stats!
                _, y_full = preprocess_train_and_test_same_session(ev_r[s, seen_2408], pre_r[s, seen_2408], ev_r[s], pre_r[s])
                Y_all_s.append(y_full)
            res_tr = np.concatenate([(Y[seen_2408] - Y[seen_2408].mean(1, keepdims=True)).reshape(-1, D) for Y in Y_all_s], axis=0) * np.sqrt(4.0 / 3.0)
            W_tr = compute_whitener(res_tr, alpha=0.60)
            su_m = detect_train_sess_unit_mask([ev_r[s, seen_2408] for s in range(4)], ratio_thresh=4.0)
            init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / "init_full.npy")
            packs_t1[m] = {"Y_list": Y_all_s, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
            t1_data[m] = {"Y_all": Y_all_s, "res_tr": res_tr, "U": U, "B": B, "D": D}

        ck_t1 = V8_POC_DIR / "v8_t1_seed42.pt"
        if ck_t1.exists():
            m_t1, sh_t1 = load_v8_ckpt(ck_t1, device=device)
        else:
            wait_for_free_vram(2.0)
            m_t1, sh_t1 = train_v8_cross_mouse(raw_1ch, packs_t1, seen_2408, fe_dog, O_dir=O_dir, lam_aux=50.0, epochs=90, seed=42, device=device)
            save_v8_ckpt(ck_t1, m_t1, sh_t1)

        t1_res = {}
        raw_unseen = raw_1ch[unseen_340]
        gt_340 = np.arange(len(unseen_340))
        for m in ("mice1", "mice2"):
            td = t1_data[m]; D = td["D"]
            preds_u, Y_u_4, Y_u_m = [], [], []
            for s in range(4):
                pg9 = predict_v8_grid(m_t1, m, raw_unseen, fe_dog, (float(sh_t1[m][s, 0]), float(sh_t1[m][s, 1])), GRID_9_1PX, sess_idx=s, device=device)
                preds_u.append(pg9.mean(axis=0))
                yu = td["Y_all"][s][unseen_340].reshape(len(unseen_340), 4, D)
                Y_u_4.append(yu); Y_u_m.append(yu.mean(1))
            fev_u = compute_unbiased_fev_bands_4rep([td["Y_all"][s][unseen_340] for s in range(4)], preds_u, W_ref_by_m[m])
            lls_u = []
            for vs in range(4):
                cal_ss = [s for s in range(4) if s != vs]
                sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(td["res_tr"], preds_u[vs])
                Yc = np.concatenate([Y_u_m[cs] for cs in cal_ss], 0)
                Pc = np.concatenate([preds_u[cs] for cs in cal_ss], 0)
                Vc = np.mean([sc_f.estimate_trial_var_from_block(Y_u_4[cs]) for cs in cal_ss], 0)
                sc_f.fit_calibration(Yc, Pc, V_cal=Vc, n_trials=4.0)
                V_b = sc_f.estimate_trial_var_from_block(Y_u_4[vs])
                lls_u.append(sc_f.score_ll(Y_u_m[vs], preds_u[vs], V_query=V_b, n_trials=4.0, kappa=0.30, use_calibration=True))
            ts_u = [fit_global_temp_nll(ll, gt_340, device=device) for ll in lls_u]
            rs = [eval_ll_exact_analytical(lls_u[vs], gt_340, O_unseen, sink_temp=float(np.mean([ts_u[cs] for cs in range(4) if cs != vs])) * 0.65, device=device) for vs in range(4)]
            t1_res[m] = {
                "OCF": float(np.mean([r["OCF"] for r in rs])), "ex_dSG": float(np.mean([r["ex_dSG"] for r in rs])),
                "MI": float(np.mean([r["MI"] for r in rs])), "Top1": float(np.mean([r["Top1"] for r in rs])),
                "FEV_unseen": fev_u, "folds": [round(r["OCF"], 2) for r in rs],
            }
        del m_t1; torch.cuda.empty_cache()
        summary["t1_poc"] = t1_res
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"  [V8 T1 unseen_340 1-sd] m1={t1_res['mice1']['OCF']:5.2f} (MI={t1_res['mice1']['MI']:.3f}b, T1={t1_res['mice1']['Top1']:5.2f}%, FEV={t1_res['mice1']['FEV_unseen']['FEV_0..20']:.1f}/{t1_res['mice1']['FEV_unseen']['FEV_20..100']:.1f}%) [V7 78.46 / 6.456b] "
            f"| m2={t1_res['mice2']['OCF']:5.2f} (MI={t1_res['mice2']['MI']:.3f}b, T1={t1_res['mice2']['Top1']:5.2f}%, FEV={t1_res['mice2']['FEV_unseen']['FEV_0..20']:.1f}/{t1_res['mice2']['FEV_unseen']['FEV_20..100']:.1f}%) [V7 57.99 / 5.234b]",
            flush=True,
        )

    # --- C) TASK 2 ALL-8 JOINT LOSO (FIXED 2-PASS OOF + NATIVE SHIFT + 8-FOLD EM-SG!) ---
    if "t2" in parts:
        print("\n" + "=" * 120)
        print("TRACK 8.2C: V8_CrossMouse_PyramidHiRes4 — FIXED 2-PASS OOF TASK 2 ALL-8 JOINT LOSO + 8-FOLD EM-SG (vs V7 40.936)")
        print("=" * 120, flush=True)
        folds_by_m = {"mice1": [], "mice2": []}
        shift_sg_logs = []
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            packs_f, fdata = {}, {}
            for m in ("mice1", "mice2"):
                ev_r, pre_r, U = raw_by_m[m]; B = ev_r.shape[-1]; D = U * B
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
                W_tr = compute_whitener(res_tr, alpha=0.60)
                su_m = detect_train_sess_unit_mask([ev_r[os] for os in tr_ss], ratio_thresh=4.0)
                init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / f"init_t2_s{val_s+1}.npy")
                packs_f[m] = {"Y_list": Y_tr, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
                fdata[m] = {"Y_tr": Y_tr, "Y_val": Y_val, "res_tr": res_tr, "W_tr": W_tr, "U": U, "B": B, "D": D, "ev_tr": [ev_r[os] for os in tr_ss], "ev_val": ev_r[val_s]}

            ck_p = V8_POC_DIR / f"v8_t2_loso_s{val_s+1}.pt"
            if ck_p.exists():
                mf, shf = load_v8_ckpt(ck_p, device=device)
            else:
                wait_for_free_vram(2.0)
                mf, shf = train_v8_cross_mouse(raw_1ch, packs_f, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0, epochs=90, seed=7600 + val_s, device=device)
                save_v8_ckpt(ck_p, mf, shf)

            for m in ("mice1", "mice2"):
                fd = fdata[m]; U, B, D = fd["U"], fd["B"], fd["D"]
                Y_val_tr = fd["Y_val"].reshape(N_CHARS_TRAIN, 4, D); Y_val_m = Y_val_tr.mean(1)
                meta_p = V8_POC_DIR / f"v8_t2_meta_{m}_s{val_s+1}.npz"
                if meta_p.exists():
                    with np.load(meta_p, allow_pickle=False) as zm:
                        vsh = tuple(float(x) for x in zm["val_shift"]); vz = float(zm["shift_z"])
                        pred0 = zm["pred0"].astype(np.float32); pred_c0 = zm["pred_c0"].astype(np.float32); w0_prox = zm["w0_prox"].astype(np.float32)
                else:
                    p0 = predict_v8_grid(mf, m, raw_1ch, fe_dog, (0.0, 0.0), [(0.0, 0.0)], sess_idx=None, device=device)[0]
                    sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fd["res_tr"], p0)
                    V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
                    isd_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
                    vy, vx, vg, vz = find_day_shift_v8(mf, m, raw_1ch, fe_dog, Y_val_m, sc_tmp.W, isd_tmp, max_shift=7, device=device)
                    vsh = (float(vy), float(vx))
                    if val_s == 0:
                        pu = np.random.default_rng(9100 + (0 if m == "mice1" else 50)).permutation(U)
                        ny, nx, ng, nz = find_day_shift_v8(mf, m, raw_1ch, fe_dog, Y_val_m.reshape(N_CHARS_TRAIN, U, B)[:, pu, :].reshape(N_CHARS_TRAIN, D), sc_tmp.W, isd_tmp, max_shift=7, device=device)
                        shift_sg_logs.append({"mouse": m, "s": 1, "null_sh": [ny, nx], "null_z": round(nz, 2)})
                        print(f"    [V8 Shift-SG NULL {m} s1] shift=({ny:+.1f},{nx:+.1f}) z={nz:.2f}", flush=True)
                    pg9 = predict_v8_grid(mf, m, raw_1ch, fe_dog, vsh, GRID_9_1PX, sess_idx=None, device=device)
                    pred0 = pg9.mean(axis=0); pred_c0 = pg9[GRID_9_1PX.index((0.0, 0.0))]
                    w0_rate = compute_rate_sim_session_weights(fd["ev_tr"], fd["ev_val"], tau=0.60)
                    w0_prox = compute_shift_prox_weights(w0_rate, shf[m], vsh, sigma_px=2.5)
                    np.savez(meta_p, val_shift=np.array(vsh, np.float32), shift_gain=np.array(vg, np.float32), shift_z=np.array(vz, np.float32), pred0=pred0, pred_c0=pred_c0, w0_prox=w0_prox)
                print(f"  [V8 T2 {m} s{val_s+1}] native_shift=({vsh[0]:+.1f},{vsh[1]:+.1f}) z={vz:.2f}", flush=True)
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in fd["Y_tr"]]
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in fd["Y_tr"]], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                folds_by_m[m].append({
                    "val_s": val_s, "vsh": vsh, "res_tr": fd["res_tr"], "W_tr": fd["W_tr"],
                    "U": U, "B": B, "D": D, "pred0": pred0, "pred_c0": pred_c0,
                    "w0_prox": w0_prox, "Y_emp_s": Y_emp_s, "Y_emp0": Y_emp0,
                    "Y_val_m": Y_val_m, "Y_val_tr": Y_val_tr, "Y_val_4d": fd["Y_val"], "ck_p": ck_p,
                })
            del mf; torch.cuda.empty_cache()

        t2_m = {}
        for m in ("mice1", "mice2"):
            lam_u = 2500.0 if m == "mice1" else 3500.0
            flds = folds_by_m[m]
            pre_lls, post_lls, post_sg_nulls, fold_cal = [], [], [], []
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
                pre_lls.append(sc_f.score_ll(fp["Y_val_m"], mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True))
                fold_cal.append((sc_f, W_inv, W_eb, V_blk, mu0))
            ts_pre = [fit_global_temp_nll(ll, all_chars, device=device) for ll in pre_lls]

            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                t_oof = float(np.mean([ts_pre[cs] for cs in cal_ss]))
                fp = flds[val_s]; sc_f, W_inv, W_eb, V_blk, mu0 = fold_cal[val_s]
                mf, _ = load_v8_ckpt(fp["ck_p"], device=device)
                feats_em = extract_v8_em_features(mf, m, raw_1ch, fe_dog, fp["vsh"][0], fp["vsh"][1], tta=True, device=device)

                def _run_em(shuffle_perm=None):
                    Y_tr_u = fp["Y_val_tr"][shuffle_perm] if shuffle_perm is not None else fp["Y_val_tr"]
                    Y_m_u = Y_tr_u.mean(1); V_b_u = sc_f.estimate_trial_var_from_block(Y_tr_u)
                    ll_c = sc_f.score_ll(Y_m_u, mu0, V_query=V_b_u, n_trials=4.0, kappa=0.30, use_calibration=True)
                    em_st, mu_al = None, None
                    for mult in (2.2, 1.7, 1.35, 1.10, 0.90):
                        P_s = sinkhorn_log(ll_c, temp=t_oof * mult, n_iters=35, device=device)
                        pred_em, em_st = fit_v8_slot_c1b_em(mf, m, feats_em, Y_m_u, P_s, fp["W_tr"], l2_pull=5.0, steps=70, lr=2e-2, init_state=em_st, device=device)
                        Y_emp_em, _ = _fit_per_unit_session_weights(fp["Y_emp_s"], Y_m_u, P_s, fp["U"], fp["B"], ridge_w=500.0, prior_w=fp["w0_prox"])
                        mu_eb = apply_eb_weights(sc_f.W, W_eb, [pred_em, Y_emp_em], W_inv=W_inv)
                        mw = mu_eb.astype(np.float64) @ sc_f.W
                        mu_cal0 = ((sc_f.a[None] + sc_f.b[None] * mw) @ W_inv).astype(np.float32)
                        mu_al, _ = fit_bilinear_with_A_U(mu_cal0, Y_m_u, P_s, fp["U"], fp["B"], lam_u=lam_u)
                        ll_c = _score_calibrated_mu_direct(sc_f, Y_m_u, mu_al, V_b_u, n_trials=4.0, kappa=0.30)
                    return score_calibrated_mu_ptgain(sc_f, Y_tr_u, mu_al, V_b_u, kappa=0.30, gain_sigma=0.20)

                post_lls.append(_run_em(None))
                perm_sg = np.random.default_rng(9500 + val_s + (0 if m == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                r_sg = eval_ll_exact_analytical(_run_em(perm_sg), all_chars, O_dir, sink_temp=t_oof * 0.65, device=device)
                post_sg_nulls.append({"s": val_s + 1, "null_ocf": round(r_sg["OCF"], 2), "null_t1": round(r_sg["Top1"], 2)})
                del feats_em, mf; torch.cuda.empty_cache()

            ts_post = [fit_global_temp_nll(ll, all_chars, device=device) for ll in post_lls]
            r_pre = [eval_ll_exact_analytical(pre_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_pre[cs] for cs in range(4) if cs != vs])) * 0.65, device=device) for vs in range(4)]
            r_post = [eval_ll_exact_analytical(post_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_post[cs] for cs in range(4) if cs != vs])) * 0.65, device=device) for vs in range(4)]
            fev_cd = compute_unbiased_fev_bands_4rep([fp["Y_val_4d"] for fp in flds], [fp["pred_c0"] for fp in flds], W_ref_by_m[m])
            t2_m[m] = {
                "pre_OCF": float(np.mean([r["OCF"] for r in r_pre])), "pre_folds": [round(r["OCF"], 2) for r in r_pre],
                "post_OCF": float(np.mean([r["OCF"] for r in r_post])), "post_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_post])),
                "post_MI": float(np.mean([r["MI"] for r in r_post])), "post_Top1": float(np.mean([r["Top1"] for r in r_post])),
                "post_folds": [round(r["OCF"], 2) for r in r_post], "em_sg_nulls": post_sg_nulls, "fev_xday_c0": fev_cd,
            }
        t2_m["shift_sg_nulls"] = shift_sg_logs
        summary["t2_poc"] = t2_m
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        o_pre = 0.5 * (t2_m["mice1"]["pre_OCF"] + t2_m["mice2"]["pre_OCF"])
        o_post = 0.5 * (t2_m["mice1"]["post_OCF"] + t2_m["mice2"]["post_OCF"])
        d_post = 0.5 * (t2_m["mice1"]["post_ex_dSG"] + t2_m["mice2"]["post_ex_dSG"])
        mi_post = 0.5 * (t2_m["mice1"]["post_MI"] + t2_m["mice2"]["post_MI"])
        sg_max = max(x["null_ocf"] for m in ("mice1", "mice2") for x in t2_m[m]["em_sg_nulls"])
        sg_t1 = max(x["null_t1"] for m in ("mice1", "mice2") for x in t2_m[m]["em_sg_nulls"])
        print(
            f"  [V8 T2-FIXED] Pre={o_pre:6.3f} (vs V7 39.135) | PostEM5+G={o_post:6.3f} (vs V7 40.936, v6_base 40.609; ex_dSG={d_post:+6.3f}, MI={mi_post:.3f}b) "
            f"| m1={t2_m['mice1']['post_OCF']:5.2f} {t2_m['mice1']['post_folds']} | m2={t2_m['mice2']['post_OCF']:5.2f} {t2_m['mice2']['post_folds']} "
            f"| FEV m1={t2_m['mice1']['fev_xday_c0']['FEV_0..20']:.1f}/{t2_m['mice1']['fev_xday_c0']['FEV_20..100']:.1f}% m2={t2_m['mice2']['fev_xday_c0']['FEV_0..20']:.1f}/{t2_m['mice2']['fev_xday_c0']['FEV_20..100']:.1f}% "
            f"| 8-Fold EM-SG_max={sg_max:.2f} ({sg_t1:.2f}%)",
            flush=True,
        )
    print(f"\n>>> TRACK 8.2 V8 POC COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {summary_p} <<<", flush=True)


class SharedVisualCoreV8A5(nn.Module):
    """Pure A5-Style Crisp 3x3 SE-ResNet Multi-Scale Core (NO 7x7 ConvNeXt blur!) shared across BOTH mice."""

    def __init__(self, in_ch: int = 13, high_ch: int = 32, fine_ch: int = 64, core_ch: int = 128, use_complex_energy: bool = False):
        super().__init__()
        self.in_ch = in_ch; self.high_ch = high_ch; self.fine_ch = fine_ch; self.core_ch = core_ch
        h_l = [nn.Conv2d(in_ch, high_ch, 3, padding=1, bias=False), nn.BatchNorm2d(high_ch), nn.ELU(inplace=True), SEResBlock2D(high_ch, dilation=1)]
        s1_l = [nn.Conv2d(in_ch, 48, 7, padding=3, bias=False), nn.BatchNorm2d(48), nn.ELU(inplace=True), nn.Conv2d(48, fine_ch, 5, padding=2, bias=False), nn.BatchNorm2d(fine_ch), nn.ELU(inplace=True), nn.AvgPool2d(2), SEResBlock2D(fine_ch, dilation=1), SEResBlock2D(fine_ch, dilation=1)]
        s2_l = [nn.Conv2d(fine_ch, core_ch, 5, padding=2, bias=False), nn.BatchNorm2d(core_ch), nn.ELU(inplace=True), nn.AvgPool2d(2), SEResBlock2D(core_ch, dilation=1), SEResBlock2D(core_ch, dilation=2)]
        if use_complex_energy:
            h_l.append(ComplexCellEnergyBlock2D(high_ch, dw_k=3))
            s1_l.append(ComplexCellEnergyBlock2D(fine_ch, dw_k=3))
            s2_l.append(ComplexCellEnergyBlock2D(core_ch, dw_k=3))
        self.high_branch = nn.Sequential(*h_l)
        self.stage1 = nn.Sequential(*s1_l)
        self.stage2 = nn.Sequential(*s2_l)

    def forward(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f64 = self.high_branch(imgs)
        f32 = self.stage1(imgs)
        f16 = self.stage2(f32).flatten(2)
        return f64, f32, f16


def run_v8_clean_iso(device: str = "cuda:0"):
    """Fast 18-min surgical isolation on T3 + Canonical Whitened FEV (exact V7_CrossMouse_HiRes4 readout!):
      1) v8b_energy_only : Exact V7_CrossMouse_HiRes4 + ONLY ComplexCellEnergyBlock2D (zero readout bloat!)
      2) v8c_a5core_hires4: Pure A5 3x3 SE-ResNet shared core (no 7x7 ConvNeXt blur) + exact V7_CrossMouse_HiRes4 readout!
      3) v8d_a5core_energy: Pure A5 3x3 SE-ResNet + ComplexCellEnergyBlock2D(dw_k=3) + exact V7_CrossMouse_HiRes4 readout!
    """
    from exp_r7_fk3_encoder_poc import V7CrossMouseModel
    V8_POC_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    all_chars = np.arange(N_CHARS_TRAIN)

    # Exact canonical W_ref from saved V6_CrossMouse (100% matched to exp_r7_fk3_encoder_poc.py!)
    from prod_common import load_scorer
    packs_t3, t3_data, W_ref_by_m = {}, {}, {}
    for m in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(m, rep_name="rc12", transform="pow75")
        B = ev_r.shape[-1]; D = U * B
        Y_tr_l, Y_val_l = [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_l.append(yt); Y_val_l.append(yv[:, 0].reshape(N_CHARS_TRAIN, D))
        res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_l], axis=0) * np.sqrt(3.0 / 2.0)
        W_tr = compute_whitener(res_tr, alpha=0.60)
        su_m = detect_train_sess_unit_mask([ev_r[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / "init_t3.npy")
        packs_t3[m] = {"Y_list": Y_tr_l, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
        t3_data[m] = {"Y_tr": Y_tr_l, "Y_val": Y_val_l, "res_tr": res_tr, "U": U, "B": B, "D": D}
        sc_ref, _ = load_scorer(PROD_V6_DIR / "V6_CrossMouse" / m / "calib_t3.npz")
        W_ref_by_m[m] = sc_ref.W.astype(np.float32)

    print("=" * 124)
    print("TRACK 8.2 SURGICAL ISOLATION (CLEAN V7_HiRes4 READOUT, NO SPATIAL BLOAT): v8b_energy_only vs v8c_a5core_hires4 vs v8d_a5core_energy")
    print("=" * 124, flush=True)
    iso_specs = [
        ("v8b_energy_only",  "convnext_energy"),
        ("v8c_a5core_hires4", "a5_only"),
        ("v8d_a5core_energy", "a5_energy"),
    ]
    idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
    c0_idx = GRID_25_2PX.index((0.0, 0.0))
    iso_out = {}

    for tag, core_kind in iso_specs:
        t_v = time.time()
        mouse_specs = {m: (packs_t3[m]["U"], packs_t3[m]["B"], 4) for m in ("mice1", "mice2")}
        model = V7CrossMouseModel(
            mouse_specs=mouse_specs, in_ch=fe_dog.out_ch,
            high_ch=32, fine_ch=64, core_ch=128, temp_rank=6,
            use_surround=True, use_sp_resid=True, zero_mean_dmu=True, use_multisubunit=True, n_subunits=4,
        ).to(device)
        if core_kind == "convnext_energy":
            model.core = SharedVisualCoreV8(in_ch=fe_dog.out_ch, high_ch=32, fine_ch=64, core_ch=128, use_complex_energy=True).to(device)
        elif core_kind == "a5_only":
            model.core = SharedVisualCoreV8A5(in_ch=fe_dog.out_ch, high_ch=32, fine_ch=64, core_ch=128, use_complex_energy=False).to(device)
        else:
            model.core = SharedVisualCoreV8A5(in_ch=fe_dog.out_ch, high_ch=32, fine_ch=64, core_ch=128, use_complex_energy=True).to(device)

        # Train with EXACT V7 fix3_hires4 loop (seed=42, 90 ep, bs=64, lr=2.5e-3, lam_aux=50, jitter, reg_loss w_mouse=0.50, exact BN reset)!
        ck_p = V8_POC_DIR / f"{tag}_fixed_t3_seed42.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"]); model.eval()
            sh_t3 = ck["shifts_by_mouse"]
        else:
            torch.backends.cudnn.benchmark = True
            torch.manual_seed(42); np.random.seed(42)
            raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
            O_tr_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
            gpu_m, stn_params = {}, []
            for m in ("mice1", "mice2"):
                pk = packs_t3[m]; U, B, S = pk["U"], pk["B"], 4; D = U * B
                ic = pk["init_shifts"][:, :2].astype(np.float32) - pk["init_shifts"][:, :2].mean(0, keepdims=True)
                s_dy = nn.Parameter(torch.as_tensor(ic[:, 0], dtype=torch.float32, device=device))
                s_dx = nn.Parameter(torch.as_tensor(ic[:, 1], dtype=torch.float32, device=device))
                stn_params.extend([s_dy, s_dx])
                Ys_t = torch.stack([torch.as_tensor(Y.reshape(N_CHARS_TRAIN, 3, D), dtype=torch.float32, device=device) for Y in pk["Y_list"]], dim=0)
                W_t = torch.as_tensor(pk["W"], dtype=torch.float32, device=device)
                mask_t = torch.as_tensor(np.repeat(pk["su_mask"].astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
                gpu_m[m] = {"S": S, "D": D, "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t}

            rf_p, oth_p = [], []
            for nm, p in model.named_parameters():
                (rf_p if any(k in nm for k in ("raw_mu", "raw_sig", "raw_rho", "raw_dmu2", "raw_sig2", "surr_w", "raw_sub_dmu")) else oth_p).append(p)
            opt_m = torch.optim.AdamW([{"params": oth_p, "lr": 2.5e-3, "weight_decay": 1e-4}, {"params": rf_p, "lr": 7.5e-3, "weight_decay": 0.0}])
            steps_ep = (N_CHARS_TRAIN + 63) // 64
            sched_m = torch.optim.lr_scheduler.OneCycleLR(opt_m, max_lr=[2.5e-3, 7.5e-3], epochs=90, steps_per_epoch=steps_ep, pct_start=0.15, anneal_strategy="cos")
            opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
            sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=78, eta_min=5e-4)
            ema_p, ema_stn = None, None
            model.train()
            for ep in range(90):
                stn_a = (ep >= 12)
                for p in stn_params:
                    p.requires_grad_(stn_a)
                perm = torch.randperm(N_CHARS_TRAIN, device=device)
                for st in range(0, N_CHARS_TRAIN, 64):
                    idx = perm[st:st + 64]; bs = len(idx); rb = raw_t[idx]
                    opt_m.zero_grad(set_to_none=True)
                    if stn_a:
                        opt_stn.zero_grad(set_to_none=True)
                    for m in ("mice1", "mice2"):
                        gm = gpu_m[m]; D = gm["D"]
                        jy = torch.randint(-1, 2, (bs,), device=device).float()
                        jx = torch.randint(-1, 2, (bs,), device=device).float()
                        for s in range(4):
                            dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                            dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                            xb = fe_dog(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                f64, f32, f16 = model.core(xb)
                            reps = torch.randint(0, 3, (bs,), device=device)
                            yb_w = torch.matmul(gm["Ys_t"][s, idx, reps] * gm["mask_t"][s], gm["W_t"])
                            ps = model.readouts[m].forward_single(f64.float(), f32.float(), f16.float(), sess_idx=s).reshape(bs, D)
                            pw = torch.matmul(ps * gm["mask_t"][s], gm["W_t"])
                            l_ms = (pw - yb_w).square().mean()
                            if ep >= 8 and bs >= 8:
                                l_ms = l_ms + _eocf_aux_loss_v6(pw[None], yb_w[None], O_tr_t, idx, 6.0, 50.0, D)
                            (l_ms * 0.125).backward()
                        (0.50 * model.readouts[m].reg_loss(l2_delta=800.0)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt_m.step(); sched_m.step()
                    if stn_a:
                        torch.nn.utils.clip_grad_norm_(stn_params, 2.0); opt_stn.step()
                    if ep >= 49:
                        with torch.no_grad():
                            if ema_p is None:
                                ema_p = [p.detach().clone() for p in model.parameters()]
                                ema_stn = [p.detach().clone() for p in stn_params]
                            else:
                                for e_p, p in zip(ema_p, model.parameters()):
                                    e_p.mul_(0.992).add_(p.detach(), alpha=0.008)
                                for e_p, p in zip(ema_stn, stn_params):
                                    e_p.mul_(0.992).add_(p.detach(), alpha=0.008)
                if stn_a:
                    sched_stn.step()
            with torch.no_grad():
                for p, e_p in zip(model.parameters(), ema_p):
                    p.copy_(e_p)
                for p, e_p in zip(stn_params, ema_stn):
                    p.copy_(e_p)
                model.train()
                for mod in model.modules():
                    if isinstance(mod, nn.BatchNorm2d):
                        mod.reset_running_stats()
                        mod.momentum = None
                for m in ("mice1", "mice2"):
                    gm = gpu_m[m]
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    for s in range(4):
                        for st in range(0, N_CHARS_TRAIN, 128):
                            xb = fe_dog(warp_raw_bicubic(raw_t[st:st + 128], dy_c[s], dx_c[s]))
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                _ = model.core(xb)
            model.eval()
            sh_t3 = {m: np.stack([(gpu_m[m]["s_dy"] - gpu_m[m]["s_dy"].mean()).clamp(-7, 7).detach().cpu().numpy(), (gpu_m[m]["s_dx"] - gpu_m[m]["s_dx"].mean()).clamp(-7, 7).detach().cpu().numpy()], axis=1).astype(np.float32) for m in ("mice1", "mice2")}
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "shifts_by_mouse": sh_t3, "core_kind": core_kind}, ck_p)

        # Evaluate with 100% identical exp_r7_fk3_encoder_poc.py T3 + FEV harness!
        from exp_r7_fk3_encoder_poc import eval_v7_t3_full
        data_t3_fmt = {m: {"Y_tr_3": t3_data[m]["Y_tr"], "Y_val_3": t3_data[m]["Y_val"], "res_3": t3_data[m]["res_tr"], "D": t3_data[m]["D"]} for m in ("mice1", "mice2")}
        res_m, _ = eval_v7_t3_full(model, sh_t3, data_t3_fmt, W_ref_by_m, raw_1ch, O_dir, fe_dog, device=device)
        all8_tta = 0.5 * (res_m["mice1"]["tta_OCF"] + res_m["mice2"]["tta_OCF"])
        all8_mg = 0.5 * (res_m["mice1"]["mg25_OCF"] + res_m["mice2"]["mg25_OCF"])
        all8_dsg = 0.5 * (res_m["mice1"]["mg25_ex_dSG"] + res_m["mice2"]["mg25_ex_dSG"])
        all8_mi = 0.5 * (res_m["mice1"]["mg25_MI"] + res_m["mice2"]["mg25_MI"])
        iso_out[tag] = {"ALL8_TTA": all8_tta, "ALL8_MG25": all8_mg, "ALL8_ex_dSG": all8_dsg, "ALL8_MI": all8_mi, "mice1": res_m["mice1"], "mice2": res_m["mice2"]}
        print(
            f"  [{tag:18s}] ({(time.time()-t_v)/60.0:.1f}m) TTA={all8_tta:6.3f} (V7 22.943) | MG25={all8_mg:6.3f} (V7 22.959) "
            f"ex_dSG={all8_dsg:+6.3f} (V7 +9.618) MI={all8_mi:.3f}b (V7 2.751b) "
            f"| m1={res_m['mice1']['mg25_OCF']:5.2f} FEV={res_m['mice1']['fev_ref_tta']['FEV_0..20']:.1f}/{res_m['mice1']['fev_ref_tta']['FEV_20..100']:.1f}% (V7 84.0/39.3) "
            f"| m2={res_m['mice2']['mg25_OCF']:5.2f} FEV={res_m['mice2']['fev_ref_tta']['FEV_0..20']:.1f}/{res_m['mice2']['fev_ref_tta']['FEV_20..100']:.1f}% (V7 86.5/21.2)",
            flush=True,
        )
        del model; torch.cuda.empty_cache()

    (V8_POC_DIR / "v8_clean_iso_fixed_summary.json").write_text(json.dumps(iso_out, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="t3,t1,t2")
    args = ap.parse_args()
    parts = set(p.strip() for p in args.parts.split(",") if p.strip())
    if "iso" in parts:
        run_v8_clean_iso(device="cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        run_v8_poc(parts, device="cuda:0" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
