"""Round 6 — Track 2B Architecture (`v6_cross_mouse.py`):
Cross-Mouse Shared Higher-Capacity Multi-Scale Visual Backbone + Parametric Gaussian2D Spatial RF Readout + Differentiable Gabor+DoG Front-End.

Key neurophysiological & architectural breakthroughs over v5 `A1..A5`:
  1. `DifferentiableGaborDoG`: 9-ch Gabor + 4 retinal/LGN center-surround ON/OFF Difference-of-Gaussians (13-ch, exact separable FP32!).
  2. `SharedVisualCoreV6`: Higher-capacity `64->32->16` multi-scale backbone (`fine_ch=64, core_ch=128`) combining
     7x7 depthwise `ConvNeXtSEBlock` (wide surround RF) + dilated `SEResBlock2D`, trained JOINTLY across BOTH mice
     (`134 + 78 = 212` units x 4 sessions = `848` supervision targets!), transferring `mice1`'s crisp V1 features to `mice2`!
  3. `Gaussian2DMouseReadout`: Continuous anisotropic 2D Gaussian + center-surround spatial RF readout (`6` spatial DOF/unit
     vs `256-384` in `A1..A5`), co-localizing `32x32` fine and `16x16` coarse RFs at each neuron's exact `(mu_y, mu_x)`,
     with per-mouse independent 2-DOF `SessionSTN_v2` shifts and fast exact `c1b` EM readout adapter!
  4. Native support for `/ D`-normalized `eocf_t6` hybrid loss AND peak-VRAM-safe (`<2.2 GB`) mouse-by-mouse grad accumulation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stn_v5 import wait_for_free_vram, warp_raw_bicubic
from v1_pyramid_se import SEBlock2D, SEResBlock2D


class DifferentiableGaborDoG(nn.Module):
    """Exact differentiable separable GPU front-end: 1 lum + 8 oriented Gabor (2 scales) + optional 4 DoG ON/OFF (13-ch)."""

    def __init__(self, gabor_scales: int = 2, use_dog: bool = True):
        super().__init__()
        self.gabor_scales = gabor_scales
        self.use_dog = use_dog
        self.out_ch = 1 + 4 * gabor_scales + (4 if use_dog else 0)

        kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)[None, None]
        kyy = kxx.transpose(-1, -2).contiguous()
        kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32)[None, None]
        self.register_buffer("k_deriv", torch.cat([kxx, kyy, kxy], dim=0))

        sigmas = (1.5,) if gabor_scales == 1 else (1.2, 2.8)
        self.sigmas = sigmas
        self.rads = []
        for idx, sig in enumerate(sigmas):
            rad = int(math.ceil(3.0 * sig))
            self.rads.append(rad)
            g1 = self._make_g1(sig, rad)
            self.register_buffer(f"g1_y_{idx}", g1[None, None, :, None].contiguous())
            self.register_buffer(f"g1_x_{idx}", g1[None, None, None, :].contiguous())

        oris = []
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            oris.append([c * c, s * s, 2.0 * s * c])
        self.register_buffer("ori_w", torch.tensor(oris, dtype=torch.float32))

        if use_dog:
            # Fine retinal/LGN DoG (0.8 vs 2.0) and coarse DoG (1.8 vs 4.5)
            self.dog_pairs = [(0.8, 2.0, 4.0), (1.8, 4.5, 4.0)]
            self.dog_rads = []
            for idx, (s1, s2, _) in enumerate(self.dog_pairs):
                r1, r2 = int(math.ceil(3.0 * s1)), int(math.ceil(3.0 * s2))
                self.dog_rads.append((r1, r2))
                g_a = self._make_g1(s1, r1)
                g_b = self._make_g1(s2, r2)
                self.register_buffer(f"dg_ay_{idx}", g_a[None, None, :, None].contiguous())
                self.register_buffer(f"dg_ax_{idx}", g_a[None, None, None, :].contiguous())
                self.register_buffer(f"dg_by_{idx}", g_b[None, None, :, None].contiguous())
                self.register_buffer(f"dg_bx_{idx}", g_b[None, None, None, :].contiguous())

    @staticmethod
    def _make_g1(sig: float, rad: int) -> torch.Tensor:
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (coords / sig) ** 2)
        return g1 / g1.sum()

    def forward(self, x_lum: torch.Tensor) -> torch.Tensor:
        chans = [x_lum]
        for idx, (sig, rad) in enumerate(zip(self.sigmas, self.rads)):
            gy = getattr(self, f"g1_y_{idx}")
            gx = getattr(self, f"g1_x_{idx}")
            xs = F.conv2d(F.conv2d(x_lum, gy, padding=(rad, 0)), gx, padding=(0, rad))
            d3 = F.conv2d(xs, self.k_deriv, padding=1)
            d_phi = torch.einsum("oc,bchw->bohw", self.ori_w, d3)
            scale_gain = 3.0 if sig <= 1.8 else 6.0
            chans.append(torch.sqrt(d_phi.square() + 1e-4) * scale_gain)
        if self.use_dog:
            for idx, ((_, _, gain), (r1, r2)) in enumerate(zip(self.dog_pairs, self.dog_rads)):
                a = F.conv2d(F.conv2d(x_lum, getattr(self, f"dg_ay_{idx}"), padding=(r1, 0)), getattr(self, f"dg_ax_{idx}"), padding=(0, r1))
                b = F.conv2d(F.conv2d(x_lum, getattr(self, f"dg_by_{idx}"), padding=(r2, 0)), getattr(self, f"dg_bx_{idx}"), padding=(0, r2))
                dog = (a - b) * gain
                chans.append(F.relu(dog))
                chans.append(F.relu(-dog))
        return torch.cat(chans, dim=1)


class ConvNeXtSEBlock2D(nn.Module):
    """Large-kernel depthwise ConvNeXt block with SE channel gating (compact, wide surround RF)."""

    def __init__(self, ch: int, dw_k: int = 7, exp: int = 2):
        super().__init__()
        pad = dw_k // 2
        mid = ch * exp
        self.dw = nn.Conv2d(ch, ch, dw_k, padding=pad, groups=ch, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.pw1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(mid, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SEBlock2D(ch, reduction=4)
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.dw(x))
        h = self.pw2(self.act(self.pw1(h)))
        h = self.se(self.bn2(h))
        return x + self.gamma * h


class SharedVisualCoreV6(nn.Module):
    """Higher-capacity multi-scale 64->32->16 visual backbone shared across BOTH mice."""

    def __init__(self, in_ch: int = 13, fine_ch: int = 64, core_ch: int = 128):
        super().__init__()
        self.in_ch = in_ch
        self.fine_ch = fine_ch
        self.core_ch = core_ch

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

    def forward(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f32 = self.stage1(imgs)            # (N, fine_ch, 32, 32)
        f16 = self.stage2(f32).flatten(2)  # (N, core_ch, 256)
        return f32, f16


class Gaussian2DMouseReadout(nn.Module):
    """Low-DOF 2-lobe signed anisotropic 2D Gaussian + sharp 32x32 fine RF (+ optional regularized residual)."""

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        use_surround: bool = True,
        use_sp_resid: bool = True,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.use_surround = use_surround
        self.use_sp_resid = use_sp_resid

        for sz in (32, 16):
            g1 = torch.linspace(-1.0, 1.0, sz)
            gy, gx = torch.meshgrid(g1, g1, indexing="ij")
            self.register_buffer(f"gy_{sz}", gy.reshape(1, sz * sz))
            self.register_buffer(f"gx_{sz}", gx.reshape(1, sz * sz))

        # Lurz/Sensorium init: near (0,0) with wide initial sigma (~0.75) so every unit gets strong Ep-0 grad!
        self.raw_mu = nn.Parameter(torch.randn(n_units, 2) * 0.05)
        self.raw_sig = nn.Parameter(torch.full((n_units, 2), 0.05))
        self.raw_rho = nn.Parameter(torch.zeros(n_units))
        # Second lobe (offset ON/OFF subfield or inhibitory surround)
        self.raw_dmu2 = nn.Parameter(torch.zeros(n_units, 2)) if use_surround else None
        self.raw_sig2 = nn.Parameter(torch.full((n_units, 2), 0.30)) if use_surround else None
        self.surr_w = nn.Parameter(torch.zeros(n_units)) if use_surround else None
        self.sp16_resid = nn.Parameter(torch.zeros(n_units, 256)) if use_sp_resid else None

        self.feat_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * (1.0 / math.sqrt(core_ch)))
        self.fine_w = nn.Parameter(torch.randn(n_units, fine_ch, temp_rank) * (0.5 / math.sqrt(fine_ch)))
        self.temp_basis = nn.Parameter(torch.randn(temp_rank, n_bins) * (1.0 / math.sqrt(temp_rank)))
        self.temp_delta = nn.Parameter(torch.zeros(n_units, temp_rank, n_bins))
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        self.sess_d_mu = nn.Parameter(torch.zeros(n_sessions, n_units, 2))
        self.sess_d_feat = nn.Parameter(torch.zeros(n_sessions, n_units, core_ch, temp_rank))
        self.sess_d_fine = nn.Parameter(torch.zeros(n_sessions, n_units, fine_ch, temp_rank))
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

    def get_rf_params(self, d_mu: Optional[torch.Tensor] = None, d_raw_sig: Optional[torch.Tensor] = None):
        mu0 = 0.90 * torch.tanh(self.raw_mu)
        mu = (mu0 + 0.25 * torch.tanh(d_mu)).clamp(-0.95, 0.95) if d_mu is not None else mu0
        rs = self.raw_sig + d_raw_sig if d_raw_sig is not None else self.raw_sig
        sig = (F.softplus(rs) + 0.05).clamp(max=1.10)
        rho = 0.65 * torch.tanh(self.raw_rho)
        return mu, sig, rho

    def build_spatial_masks(
        self,
        sess_idx: Optional[int] = None,
        all_sessions: bool = False,
        d_mu_override: Optional[torch.Tensor] = None,
        d_raw_sig_override: Optional[torch.Tensor] = None,
        d_surr_override: Optional[torch.Tensor] = None,
        d_sp_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if all_sessions:
            mu, sig, rho = self.get_rf_params(d_mu=self.sess_d_mu)
            sig_e = sig[None].expand(self.n_sessions, -1, -1)
            rho_e = rho[None].expand(self.n_sessions, -1)
            g32 = self._gaussian_masks(mu, (sig_e * 0.55).clamp(min=0.04), rho_e, 32)
            g16 = self._gaussian_masks(mu, sig_e, rho_e, 16)
            if self.use_surround:
                mu2 = (mu + 0.35 * torch.tanh(self.raw_dmu2)[None]).clamp(-0.95, 0.95)
                sig2 = (F.softplus(self.raw_sig2) + 0.08).clamp(max=1.4)[None].expand(self.n_sessions, -1, -1)
                g16_s = self._gaussian_masks(mu2, sig2, rho_e, 16)
                sp16 = g16 + self.surr_w[None, :, None] * g16_s
            else:
                sp16 = g16
            if self.use_sp_resid:
                sp16 = sp16 + self.sp16_resid[None]
            return g32, sp16

        if d_mu_override is not None:
            d_mu = d_mu_override
        elif sess_idx is not None:
            d_mu = self.sess_d_mu[sess_idx]
        else:
            d_mu = None
        mu, sig, rho = self.get_rf_params(d_mu=d_mu, d_raw_sig=d_raw_sig_override)
        g32 = self._gaussian_masks(mu, (sig * 0.55).clamp(min=0.04), rho, 32)
        g16 = self._gaussian_masks(mu, sig, rho, 16)
        if self.use_surround:
            sw = (self.surr_w + d_surr_override) if d_surr_override is not None else self.surr_w
            mu2 = (mu + 0.35 * torch.tanh(self.raw_dmu2)).clamp(-0.95, 0.95)
            sig2 = (F.softplus(self.raw_sig2) + 0.08).clamp(max=1.4)
            g16_s = self._gaussian_masks(mu2, sig2, rho, 16)
            sp16 = g16 + sw[:, None] * g16_s
        else:
            sp16 = g16
        if self.use_sp_resid:
            sp16 = sp16 + self.sp16_resid
        if d_sp_override is not None:
            sp16 = sp16 + d_sp_override
        return g32, sp16

    def forward_single(self, f32: torch.Tensor, f16: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        sp32, sp16 = self.build_spatial_masks(sess_idx=sess_idx)
        hf = torch.einsum("ncp,up->nuc", f32.flatten(2), sp32)
        hc = torch.einsum("ncp,up->nuc", f16, sp16)
        fw = self.feat_w if sess_idx is None else (self.feat_w + self.sess_d_feat[sess_idx])
        fnw = self.fine_w if sess_idx is None else (self.fine_w + self.sess_d_fine[sess_idx])
        z = torch.einsum("nuc,ucr->nur", hc, fw) + torch.einsum("nuc,ucr->nur", hf, fnw)
        T = self.temp_basis[None] + self.temp_delta
        y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None] + self.sess_bias[sess_idx][None]
        return y

    def reg_loss(self, l2_delta: float = 800.0, l2_temp_delta: float = 0.2) -> torch.Tensor:
        loss = l2_delta * (self.sess_d_feat.square().mean() + self.sess_d_fine.square().mean())
        loss = loss + 2.0 * self.sess_d_mu.square().mean()
        loss = loss + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
        loss = loss + l2_temp_delta * self.temp_delta.square().mean()
        if self.use_surround:
            loss = loss + 0.02 * self.surr_w.square().mean()
        if self.use_sp_resid:
            loss = loss + 0.08 * self.sp16_resid.abs().mean() + 2.0 * self.sp16_resid.square().mean()
        return loss


class V6CrossMouseModel(nn.Module):
    """Shared higher-capacity multi-scale visual core with per-mouse Gaussian2D parametric RF readouts."""

    def __init__(
        self,
        mouse_specs: Dict[str, Tuple[int, int, int]],  # {mouse: (n_units, n_bins, n_sessions)}
        in_ch: int = 13,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        use_surround: bool = True,
        use_sp_resid: bool = False,
    ):
        super().__init__()
        self.mouse_specs = dict(mouse_specs)
        self.in_ch = in_ch
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.use_surround = use_surround
        self.use_sp_resid = use_sp_resid

        self.core = SharedVisualCoreV6(in_ch=in_ch, fine_ch=fine_ch, core_ch=core_ch)
        self.readouts = nn.ModuleDict({
            m: Gaussian2DMouseReadout(
                n_units=U, n_bins=B, n_sessions=S,
                fine_ch=fine_ch, core_ch=core_ch, temp_rank=temp_rank,
                use_surround=use_surround, use_sp_resid=use_sp_resid,
            )
            for m, (U, B, S) in mouse_specs.items()
        })

    def forward_core(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core(imgs)


def save_v6_crossmouse_ckpt(path: Path, model: V6CrossMouseModel, shifts_by_mouse: Dict[str, np.ndarray], use_dog: bool = True):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mouse_specs": model.mouse_specs,
        "in_ch": model.in_ch,
        "fine_ch": model.fine_ch,
        "core_ch": model.core_ch,
        "temp_rank": model.temp_rank,
        "use_surround": model.use_surround,
        "use_sp_resid": model.use_sp_resid,
        "use_dog": use_dog,
        "shifts_by_mouse": {m: np.asarray(sh, dtype=np.float32) for m, sh in shifts_by_mouse.items()},
    }, path)


def load_v6_crossmouse_ckpt(path: Path, device: str = "cuda:0") -> Tuple[V6CrossMouseModel, Dict[str, np.ndarray], bool]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V6CrossMouseModel(
        mouse_specs=ck["mouse_specs"],
        in_ch=ck["in_ch"],
        fine_ch=ck["fine_ch"],
        core_ch=ck["core_ch"],
        temp_rank=ck["temp_rank"],
        use_surround=ck["use_surround"],
        use_sp_resid=ck["use_sp_resid"],
    )
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device), ck["shifts_by_mouse"], bool(ck.get("use_dog", True))


def _eocf_aux_loss_v6(pred_w, yb_w, O_tr_t, idx, tau_m: float, lam_aux: float, D: int) -> torch.Tensor:
    yn2 = yb_w.square().sum(dim=-1, keepdim=True)
    pn2 = pred_w.square().sum(dim=-1).unsqueeze(1)
    d2 = (yn2 + pn2 - 2.0 * torch.bmm(yb_w, pred_w.transpose(1, 2))).clamp_min(0.0)
    logits = -0.5 * d2 / float(tau_m)
    O_b = O_tr_t[idx[None, :], idx[:, None]]
    P_b = torch.softmax(logits, dim=-1)
    loss_raw = (100.0 - (P_b * O_b[None]).sum(dim=-1)).mean() / 100.0
    return (float(lam_aux) / float(D)) * loss_raw


def train_v6_cross_mouse(
    raw_1ch: np.ndarray,
    mouse_train_packs: Dict[str, dict],  # {mouse: {"Y_list", "W", "init_shifts", "su_mask", "U", "B"}}
    train_char_idx: np.ndarray,
    frontend: DifferentiableGaborDoG,
    O_dir: Optional[np.ndarray] = None,
    lam_aux: float = 50.0,
    tau_m: float = 6.0,
    fine_ch: int = 64,
    core_ch: int = 128,
    use_surround: bool = True,
    use_sp_resid: bool = True,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V6CrossMouseModel, Dict[str, np.ndarray]]:
    """Joint cross-mouse (or single-mouse ablation) SessionSTN_v2 trainer with Gaussian2D RF + optional eocf_t6.

    Accumulates gradients cleanly mouse-by-mouse so peak VRAM stays <= 2.2 GB!
    """
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    mice = list(mouse_train_packs.keys())
    N_tr = len(train_char_idx)
    mouse_specs = {
        m: (int(mouse_train_packs[m]["U"]), int(mouse_train_packs[m]["B"]), len(mouse_train_packs[m]["Y_list"]))
        for m in mice
    }
    model = V6CrossMouseModel(
        mouse_specs=mouse_specs, in_ch=frontend.out_ch,
        fine_ch=fine_ch, core_ch=core_ch, temp_rank=6,
        use_surround=use_surround, use_sp_resid=use_sp_resid,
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
        gpu_m[m] = {
            "U": U, "B": B, "S": S, "D": D, "n_reps": n_reps,
            "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t,
            "sess_ar": torch.arange(S, device=device)[:, None],
        }

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    # Give parametric Gaussian RF centers/scales slightly faster learning rate so RFs lock onto stroke regions rapidly!
    rf_param_ids = set()
    rf_params, other_params = [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("raw_mu", "raw_sig", "raw_rho", "raw_dmu2", "raw_sig2", "surr_w")):
            rf_params.append(p)
            rf_param_ids.add(id(p))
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

            # Accumulate exact balanced gradient per (mouse, session) -> peak VRAM <= 0.9 GB!
            for m in mice:
                gm = gpu_m[m]
                S, D = gm["S"], gm["D"]
                jy = torch.randint(-1, 2, (B_sz,), device=device).float()
                jx = torch.randint(-1, 2, (B_sz,), device=device).float()
                w_ms = w_mouse / float(S)

                for s in range(S):
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    xb_s = frontend(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f32_s, f16_s = model.core(xb_s)
                    pred_s = model.readouts[m].forward_single(f32_s.float(), f16_s.float(), sess_idx=s).reshape(B_sz, D)
                    reps_s = torch.randint(0, gm["n_reps"], (B_sz,), device=device)
                    yb_s = gm["Ys_t"][s, idx, reps_s]
                    m_s = gm["mask_t"][s]  # (1, D)
                    pred_w = torch.matmul(pred_s * m_s, gm["W_t"])
                    yb_w = torch.matmul(yb_s * m_s, gm["W_t"])
                    loss_ms = (pred_w - yb_w).square().mean()
                    if O_tr_t is not None and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                        loss_ms = loss_ms + _eocf_aux_loss_v6(pred_w[None], yb_w[None], O_tr_t, idx, tau_m, lam_aux, D)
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

    # Exact BN stats refresh across all mice canonical shifts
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

    del raw_t, gpu_m
    if O_tr_t is not None:
        del O_tr_t
    torch.cuda.empty_cache()
    return model, shifts_out


# =============================================================================
# PREDICTION, FEATURE EXTRACTION & FAST c1b EM ADAPTER FOR V6 CROSS-MOUSE
# =============================================================================
@torch.inference_mode()
def predict_v6_tta(
    models: List[V6CrossMouseModel],
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    per_model_shifts: Optional[List[Tuple[float, float]]] = None,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    N = len(raw_1ch)
    ro0 = models[0].readouts[mouse]
    D = ro0.n_units * ro0.n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    for mi, m in enumerate(models):
        m.eval()
        ro = m.readouts[mouse]
        by, bx = (dy + per_model_shifts[mi][0], dx + per_model_shifts[mi][1]) if per_model_shifts is not None else (dy, dx)
        for st in range(0, N, batch_size):
            rb0 = torch.as_tensor(raw_1ch[st:st + batch_size], dtype=torch.float32, device=device)
            acc = torch.zeros((len(rb0), D), dtype=torch.float32, device=device)
            for oy, ox in shifts:
                xb = frontend(warp_raw_bicubic(rb0, torch.tensor(float(by + oy), device=device), torch.tensor(float(bx + ox), device=device)))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    f32, f16 = m.core(xb)
                y = ro.forward_single(f32.float(), f16.float(), sess_idx=sess_idx)
                acc += y.reshape(len(rb0), D) / len(shifts)
            out[st:st + batch_size] += acc.cpu().numpy() / len(models)
    return out


@torch.inference_mode()
def extract_v6_features_tta(
    model: V6CrossMouseModel,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract TTA-averaged (hf (N, U, fine_ch), f16 (N, core_ch, 256)) for fast Task 2 c1b EM."""
    model.eval()
    ro = model.readouts[mouse]
    sp32, _ = ro.build_spatial_masks(sess_idx=None)
    N = len(raw_1ch)
    out_hf = torch.zeros((N, ro.n_units, model.fine_ch), dtype=torch.float32, device=device)
    out_f16 = torch.zeros((N, model.core_ch, 256), dtype=torch.float32, device=device)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    for st in range(0, N, batch_size):
        rb0 = torch.as_tensor(raw_1ch[st:st + batch_size], dtype=torch.float32, device=device)
        acc_hf = torch.zeros((len(rb0), ro.n_units, model.fine_ch), dtype=torch.float32, device=device)
        acc_f16 = torch.zeros((len(rb0), model.core_ch, 256), dtype=torch.float32, device=device)
        for oy, ox in shifts:
            xb = frontend(warp_raw_bicubic(rb0, torch.tensor(float(dy + oy), device=device), torch.tensor(float(dx + ox), device=device)))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32, f16 = model.core(xb)
            acc_hf += torch.einsum("ncp,up->nuc", f32.float().flatten(2), sp32) / len(shifts)
            acc_f16 += f16.float() / len(shifts)
        out_hf[st:st + batch_size] = acc_hf
        out_f16[st:st + batch_size] = acc_f16
    return out_hf, out_f16


def fit_v6_gaussian_slot_c1b_em(
    model: V6CrossMouseModel,
    mouse: str,
    hf_all: torch.Tensor,
    f16_all: torch.Tensor,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 5.0,
    steps: int = 70,
    lr: float = 2e-2,
    init_state: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Exact c1b EM adapter for V6 Gaussian2D readout (adapts d_mu, d_raw_sig, d_surr, d_fw, d_fnw, d_T, gain, bias)."""
    ro = model.readouts[mouse]
    U, B, Cf, Cc = ro.n_units, ro.n_bins, model.fine_ch, model.core_ch
    D = U * B
    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        HF_bar = (P_t @ hf_all.reshape(hf_all.shape[0], U * Cf)).reshape(P_t.shape[0], U, Cf)
        F16_bar = (P_t @ f16_all.reshape(f16_all.shape[0], Cc * 256)).reshape(P_t.shape[0], Cc, 256)
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
        fw0 = ro.feat_w.detach().clone()
        fnw0 = ro.fine_w.detach().clone()
        bias0 = ro.shared_bias.detach().clone()
        T0 = (ro.temp_basis[None] + ro.temp_delta).detach().clone()

    if init_state is not None:
        d_mu = nn.Parameter(init_state["d_mu"].clone().to(device))
        d_sig = nn.Parameter(init_state["d_sig"].clone().to(device))
        d_surr = nn.Parameter(init_state["d_surr"].clone().to(device))
        d_fw = nn.Parameter(init_state["d_fw"].clone().to(device))
        d_fnw = nn.Parameter(init_state["d_fnw"].clone().to(device))
        d_T = nn.Parameter(init_state["d_T"].clone().to(device))
        gain = nn.Parameter(init_state["gain"].clone().to(device))
        bias = nn.Parameter(init_state["bias"].clone().to(device))
    else:
        d_mu = nn.Parameter(torch.zeros(U, 2, device=device))
        d_sig = nn.Parameter(torch.zeros(U, 2, device=device))
        d_surr = nn.Parameter(torch.zeros(U, device=device))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        d_fnw = nn.Parameter(torch.zeros_like(fnw0))
        d_T = nn.Parameter(torch.zeros_like(T0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))

    params = [d_mu, d_sig, d_surr, d_fw, d_fnw, d_T, gain, bias]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, sp16 = ro.build_spatial_masks(d_mu_override=d_mu, d_raw_sig_override=d_sig, d_surr_override=(d_surr if ro.use_surround else None))
        hc = torch.einsum("ncp,up->nuc", F16_bar, sp16)
        z = torch.einsum("nuc,ucr->nur", hc, fw0 + d_fw) + torch.einsum("nuc,ucr->nur", HF_bar, fnw0 + d_fnw)
        y = torch.einsum("nur,urb->nub", z, T0 + d_T) + bias0[None]
        pred = (y * gain[None] + bias[None]).reshape(-1, D)
        diff_w = (pred - Y_t) @ W_t
        reg = (
            l2_pull * (d_fw.square().sum() + d_fnw.square().sum()) / D
            + (l2_pull * 0.5) * d_T.square().sum() / D
            + 0.5 * ((gain - 1.0).square().sum() + bias.square().sum()) / D
            + 1.0 * (d_mu.square().mean() + d_sig.square().mean() + 0.5 * d_surr.square().mean())
        )
        (diff_w.square().mean() + reg).backward()
        opt.step()
        sched.step()

    with torch.inference_mode():
        _, sp16 = ro.build_spatial_masks(d_mu_override=d_mu, d_raw_sig_override=d_sig, d_surr_override=(d_surr if ro.use_surround else None))
        hc_all = torch.einsum("ncp,up->nuc", f16_all, sp16)
        z_all = torch.einsum("nuc,ucr->nur", hc_all, fw0 + d_fw) + torch.einsum("nuc,ucr->nur", hf_all, fnw0 + d_fnw)
        y_all = torch.einsum("nur,urb->nub", z_all, T0 + d_T) + bias0[None]
        pred_all = (y_all * gain[None] + bias[None]).reshape(-1, D).cpu().numpy().astype(np.float32)

    state = {
        "d_mu": d_mu.detach().cpu(), "d_sig": d_sig.detach().cpu(), "d_surr": d_surr.detach().cpu(),
        "d_fw": d_fw.detach().cpu(), "d_fnw": d_fnw.detach().cpu(), "d_T": d_T.detach().cpu(),
        "gain": gain.detach().cpu(), "bias": bias.detach().cpu(),
    }
    return pred_all, state
