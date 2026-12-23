"""Round 8 — Track 8.3 Higher-Ceiling Residual Multi-Scale UNet Spatial OCF Synthesizer (`exp_r8_t3_unet_spatial_synth.py`).

Upgrades Round 7's `FK2` (`<36k` 3-layer FCN, `v7.1` ALL-8 `25.643+` / `s4` `25.904`) cleanly along 3 structural axes:
  1. Pure-Spatial Multi-Scale Translation-Equivariant UNet (`269k` params, FULL `64x64` receptive field, ZERO char-ID inputs!):
     - 4-level encoder-decoder (`64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64`) with GroupNorm + GELU + SE bottleneck.
  2. Bank Top-1 & Top-2 Pure-Spatial Residual Channels (`25 ch` total, strictly translation-equivariant, 0 char-IDs!):
     - Existing 19 pure-spatial posterior channels (`E_P[G], Var_P(G), 12 E_P[D_sigma], 3 E_P[E_sigma], H(P), maxP`)
     - PLUS 6 pure-spatial candidate residual channels: `B_mbr`, `G_top1`, `G_top2`, `G_top1 - E_P[G]`, `p1`, `p2`!
  3. Exact Rotation-Inclusive (`angles in (0, -6, +6, -10, +10) deg`) + `+-2px` Shift-Aligned Differentiable OCF Loss (`pad_total=24`):
     - Uses exact `src.ocf.ocf_cuda.rotation_index` + `unit_mass` L1 rigid alignment (`ocf_cuda.py` parity!),
       with fast zero-bloat on-the-fly rotated contour fields only for non-zero-angle pairs!
  4. Strictly OOF ALL-8 `21,984`-row evaluation on `MG49` (`25.434` bank, `v7.1` `25.643+` ref) via:
     - Exact unmodified official `src.ocf.score` + 4-perm paired SwapGuard
     - Strict Char-Disjoint `unseen_340` (`s4`, 100% masked out of training!)
     - Crisp Best-of-K (`crisp_select`, NEVER pixel-averaging!) across 2 seeds + `v7.1` FCN crisp ensemble check!

All outputs saved strictly under `/data/siclink/work/prod_v8/t3_unet/`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.ocf_cuda import kernel_spectrum, rotation_index, unit_mass
from src.ocf.score import score as official_ocf_score

from exp_r7_fk2_spatial_ocf_synth import (
    FK2_DIR,
    SpatialGlyphBasis,
    SpatialOCFSynthesizer,
    eval_official_ocf_and_swapguard,
)
from ocf_optimizer import fast_directional_fields, fast_sep_conv2d
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v7_mg49_fk2 import load_mg49_t3_oof_posteriors_and_temps
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_train_pictures,
    mbr_select,
)
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram

UNET_DIR = Path("/data/siclink/work/prod_v8/t3_unet")


# =============================================================================
# 1. ROTATION-INCLUSIVE (+-6/+-10 DEG) + +-2PX SHIFT-ALIGNED OCF BASIS (`pad=24`)
# =============================================================================
class RotationAwareSpatialBasis(SpatialGlyphBasis):
    """Extends `SpatialGlyphBasis` with:
      1) `25-ch` Pure-Spatial + Bank/Top1/Top2 Residual Input builder (ZERO char-IDs, 100% translation-equivariant!)
      2) Exact Rotation-Inclusive (`angles=(0, -6, 6, -10, 10)`) + `+-2px` Shift-Aligned Differentiable OCF (`pad_total=24`)!
    """

    def __init__(
        self,
        bin_pics: np.ndarray,
        pad_total: int = 24,
        max_shift: int = 2,
        angles: Tuple[int, ...] = (0, -6, 6, -10, 10),
        device: str = "cuda:0",
    ):
        super().__init__(bin_pics, pad_total=pad_total, max_shift=max_shift, device=device)
        self.angles = tuple(int(a) for a in angles)
        G = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)  # (M, 64, 64)
        self.G_bin = G  # (M, 64, 64) float32 (~45 MB)

        # Precompute exact `ocf_cuda` rigid pose rotated `unit_mass` padded by max_shift (5 x 2748 x 68 x 68 fp16 = 127 MB!)
        # Match ocf_cuda.rigid_candidates: pad by 8 -> 80x80 -> rotate -> unit_mass -> pad by max_shift!
        ms = self.max_shift
        um_rot_list = []
        with torch.no_grad():
            G_p8 = F.pad(G, (8,) * 4)  # (M, 80, 80)
            for ang in self.angles:
                if ang == 0:
                    rot_g = G_p8
                else:
                    idx_r, val_r = rotation_index(80, ang, device)
                    rot_g = (G_p8.flatten(1)[:, idx_r] * val_r).reshape_as(G_p8)
                um_l = []
                for s in range(0, self.M, 256):
                    um_l.append(unit_mass(rot_g[s:s + 256]).half())
                um_rot_list.append(F.pad(torch.cat(um_l, dim=0), (ms,) * 4))  # (M, 80+2ms, 80+2ms) fp16
            self.um_rot_pad = torch.stack(um_rot_list, dim=0)  # (A, M, 84, 84) fp16 (~193 MB!)
        kernel_spectrum.cache_clear()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def build_spatial_inputs_25ch(self, P_b: torch.Tensor, bank_u8_b: torch.Tensor) -> torch.Tensor:
        """Build 25-ch strictly pure-spatial translation-equivariant input maps (B, 25, 64, 64)."""
        x19 = self.build_spatial_inputs(P_b, use_edge_amp=True)  # (B, 19, 64, 64)
        B = P_b.shape[0]
        P_c = P_b.clamp_min(1e-12)
        P_c = P_c / P_c.sum(dim=1, keepdim=True)
        top2_p, top2_idx = torch.topk(P_c, k=2, dim=1)
        g_top1 = self.G_bin[top2_idx[:, 0]][:, None]  # (B, 1, 64, 64)
        g_top2 = self.G_bin[top2_idx[:, 1]][:, None]  # (B, 1, 64, 64)
        b_mbr = (bank_u8_b.float() / 255.0)[:, None]  # (B, 1, 64, 64)
        d_top1 = g_top1 - x19[:, 0:1]                 # (B, 1, 64, 64)
        p1_ch = top2_p[:, 0][:, None, None, None].expand(B, 1, 64, 64)
        p2_ch = top2_p[:, 1][:, None, None, None].expand(B, 1, 64, 64)
        return torch.cat([x19, b_mbr, g_top1, g_top2, d_top1, p1_ch, p2_ch], dim=1)  # (B, 25, 64, 64)

    @torch.no_grad()
    def find_best_rigid_pose(self, preds_64: torch.Tensor, cand_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast vectorized `ocf_cuda.rigid_candidates` L1 unit_mass search over `angles x {-2..+2}^2` (5x faster, exact parity!)."""
        B_r, K = cand_idx.shape
        NK = B_r * K
        ms = self.max_shift
        n_sh = (2 * ms + 1) ** 2
        um_p = unit_mass(F.pad(preds_64.detach().clamp(0.0, 1.0), (8,) * 4)).half()  # (B_r, 80, 80)
        um_p_exp = um_p[:, None, None].expand(B_r, K, 1, 80, 80).reshape(NK, 1, 80, 80)
        flat_idx = cand_idx.reshape(-1)

        best_err = torch.full((NK,), float("inf"), dtype=torch.float32, device=preds_64.device)
        best_ang = torch.zeros(NK, dtype=torch.long, device=preds_64.device)
        best_sh = torch.zeros(NK, dtype=torch.long, device=preds_64.device)

        # Process in chunks of 5 shifts to keep VRAM < 150 MB while cutting Python/CUDA overhead by 5x!
        for ai in range(len(self.angles)):
            # (NK, 84, 84) -> unfold -> (NK, 5, 5, 80, 80) -> (NK, 25, 80, 80)
            um_u = self.um_rot_pad[ai, flat_idx].unfold(1, 80, 1).unfold(2, 80, 1).reshape(NK, n_sh, 80, 80)
            for s0 in range(0, n_sh, 5):
                s1 = min(n_sh, s0 + 5)
                err_c = (um_p_exp - um_u[:, s0:s1]).abs().sum(dim=(-2, -1), dtype=torch.float32)  # (NK, 5)
                min_v, min_i = err_c.min(dim=1)
                imp = min_v < best_err
                best_err = torch.where(imp, min_v, best_err)
                best_ang = torch.where(imp, torch.full_like(best_ang, ai), best_ang)
                best_sh = torch.where(imp, min_i + s0, best_sh)
        # Note: unfold index y0 = ms - dy, x0 = ms - dx -> dy = ms - y0, dx = ms - x0!
        y0 = best_sh // (2 * ms + 1)
        x0 = best_sh % (2 * ms + 1)
        return best_ang, (ms - y0), (ms - x0)

    def _diff_aligned_single_sigma_rot(
        self,
        P_pad: torch.Tensor,
        flat_idx: torch.Tensor,
        ang_i: torch.Tensor,
        y0: torch.Tensor,
        x0: torch.Tensor,
        B_r: int,
        K: int,
        sigma: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        H = P_pad.shape[-1]  # 64 + 2*pad_total (=112)
        NK = B_r * K
        p_small = fast_directional_fields(P_pad, sigma)
        a_small = fast_sep_conv2d(p_small.square().sum(dim=1), 2.0).clamp_min(1e-12)
        p = p_small[:, None].expand(B_r, K, 4, H, H).reshape(NK, 4, H, H)
        a = a_small[:, None].expand(B_r, K, H, H).reshape(NK, H, H)

        with torch.no_grad():
            # Fast cached angle=0 contours for all NK pairs, then overwrite ONLY nonzero-angle pairs!
            t_b, b_b = self.bank_contours[sigma]
            t_raw = t_b[flat_idx].float()
            b_raw = b_b[flat_idx].float()
            ar = torch.arange(NK, device=P_pad.device)
            t_u = t_raw.unfold(2, H, 1).unfold(3, H, 1).permute(0, 2, 3, 1, 4, 5)
            b_u = b_raw.unfold(1, H, 1).unfold(2, H, 1)
            t = t_u[ar, y0, x0].contiguous()
            b = b_u[ar, y0, x0].contiguous()
            del t_raw, b_raw, t_u, b_u

            nz_mask = ang_i > 0
            if nz_mask.any():
                nz_pos = torch.where(nz_mask)[0]
                ms = self.max_shift
                # Build rotated & shifted target images for nonzero-angle pairs in 80x80 -> pad to H!
                t_imgs_pad = torch.zeros((len(nz_pos), H, H), dtype=torch.float32, device=P_pad.device)
                extra_pad = self.pad_total - 8  # 16 when pad_total=24!
                for ai in range(1, len(self.angles)):
                    sub_m = (ang_i[nz_pos] == ai)
                    if not sub_m.any():
                        continue
                    sub_loc = torch.where(sub_m)[0]
                    sub_glob = nz_pos[sub_loc]
                    g80 = F.pad(self.G_bin[flat_idx[sub_glob]], (8,) * 4)
                    idx_r, val_r = rotation_index(80, self.angles[ai], P_pad.device)
                    rot80 = (g80.flatten(1)[:, idx_r] * val_r).reshape_as(g80)
                    rot_p = F.pad(rot80, (ms,) * 4)  # (ns, 84, 84)
                    sy = y0[sub_glob]
                    sx = x0[sub_glob]
                    ru = rot_p.unfold(1, 80, 1).unfold(2, 80, 1)
                    sh80 = ru[torch.arange(len(sub_loc), device=P_pad.device), sy, sx]
                    t_imgs_pad[sub_loc] = F.pad(sh80, (extra_pad,) * 4)
                t_nz = fast_directional_fields(t_imgs_pad, sigma)
                b_nz = fast_sep_conv2d(t_nz.square().sum(dim=1), 2.0).clamp_min_(0.0)
                t[nz_pos] = t_nz
                b[nz_pos] = b_nz
                del t_imgs_pad, t_nz, b_nz

            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
            del t

        dots, s_bs = [], []
        for sdy, sdx in product((-1, 0, 1), repeat=2):
            yy, xx = 1 - sdy, 1 - sdx
            dots.append((p * wide_t[..., yy:yy + H, xx:xx + H]).sum(dim=1))
            s_bs.append(wide_b[..., yy:yy + H, xx:xx + H])
        dots_9 = torch.stack(dots, dim=1)
        sb_9 = torch.stack(s_bs, dim=1)
        del dots, s_bs
        cross_9 = fast_sep_conv2d(dots_9, 2.0).clamp_min(0.0)
        del dots_9
        den_9 = a[:, None] * sb_9
        del sb_9
        cos2_9 = torch.where(den_9 > 1e-12, (cross_9 * cross_9) / den_9.clamp_min(1e-12), torch.zeros_like(cross_9))
        del cross_9, den_9
        agreement = cos2_9.amax(dim=1).clamp_max(1.0)
        del cos2_9
        shared = torch.minimum(a, b) * agreement
        union = a + b - shared
        return shared.sum(dim=(-2, -1)), union.sum(dim=(-2, -1))

    def diff_aligned_ocf_rot(self, preds_64: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        """Rotation-inclusive (`angles`) + `+-2px` shift-aligned exact differentiable OCF (B_r, K)."""
        B_r, K = cand_idx.shape
        ms = self.max_shift
        flat_idx = cand_idx.reshape(-1)
        with torch.no_grad():
            ang_i, dy, dx = self.find_best_rigid_pose(preds_64, cand_idx)
            y0 = ms - dy
            x0 = ms - dx
        P_pad = F.pad(preds_64, (self.pad_total,) * 4)
        total_shared, total_union = 0.0, 0.0
        use_ckpt = preds_64.requires_grad
        for sigma in (1, 2, 4):
            if use_ckpt:
                sh_s, un_s = torch.utils.checkpoint.checkpoint(
                    lambda pp, s=sigma: self._diff_aligned_single_sigma_rot(pp, flat_idx, ang_i, y0, x0, B_r, K, s),
                    P_pad,
                    use_reentrant=False,
                )
            else:
                sh_s, un_s = self._diff_aligned_single_sigma_rot(P_pad, flat_idx, ang_i, y0, x0, B_r, K, sigma)
            total_shared = total_shared + sh_s
            total_union = total_union + un_s
        return (100.0 * total_shared / total_union.clamp_min(1e-12)).reshape(B_r, K)


# =============================================================================
# 2. PURE-SPATIAL TRANSLATION-EQUIVARIANT MULTI-SCALE RESIDUAL UNET (~158K PARAMS)
# =============================================================================
class ResBlockGN(nn.Module):
    def __init__(self, ch: int, dilation: int = 1, groups: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, ch),
        )
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.25))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.gamma * self.net(x))


class SEGateGN(nn.Module):
    def __init__(self, ch: int, red: int = 4):
        super().__init__()
        mid = max(ch // red, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, mid), nn.GELU(), nn.Linear(mid, ch), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)[:, :, None, None]


class SpatialOCFUNet(nn.Module):
    """269k-param Pure-Spatial Translation-Equivariant Multi-Scale UNet (full 64x64 RF, ZERO char-IDs!)."""

    def __init__(self, in_ch: int = 25, c0: int = 20, c1: int = 32, c2: int = 44, c3: int = 56):
        super().__init__()
        self.in_ch = in_ch
        self.cfg = dict(in_ch=in_ch, c0=c0, c1=c1, c2=c2, c3=c3)
        # Encoder
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c0, 3, padding=1, bias=False), nn.GroupNorm(4, c0), nn.GELU())
        self.e0 = ResBlockGN(c0, dilation=1)
        self.d1 = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(c0, c1, 3, padding=1, bias=False), nn.GroupNorm(4, c1), nn.GELU(), ResBlockGN(c1, dilation=1))
        self.d2 = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(c1, c2, 3, padding=1, bias=False), nn.GroupNorm(4, c2), nn.GELU(), ResBlockGN(c2, dilation=1), ResBlockGN(c2, dilation=2))
        self.bot = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(c2, c3, 3, padding=1, bias=False), nn.GroupNorm(4, c3), nn.GELU(), ResBlockGN(c3, dilation=1), SEGateGN(c3))

        # Decoder with skip fusions
        self.u2_fuse = nn.Sequential(nn.Conv2d(c3 + c2, c2, 1, bias=False), nn.GroupNorm(4, c2), nn.GELU(), ResBlockGN(c2, dilation=1))
        self.u1_fuse = nn.Sequential(nn.Conv2d(c2 + c1, c1, 1, bias=False), nn.GroupNorm(4, c1), nn.GELU(), ResBlockGN(c1, dilation=1))
        self.u0_fuse = nn.Sequential(nn.Conv2d(c1 + c0, c0, 1, bias=False), nn.GroupNorm(4, c0), nn.GELU(), ResBlockGN(c0, dilation=1))

        self.head = nn.Conv2d(c0, 1, 3, padding=1, bias=True)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.skip_e = nn.Parameter(torch.tensor(4.5))
        self.skip_b = nn.Parameter(torch.tensor(0.8))
        self.skip_bias = nn.Parameter(torch.tensor(-2.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x[:, 0:1] = E_P[G], x[:, 19:20] = B_mbr (when in_ch==25)
        h0 = self.e0(self.stem(x))       # 64x64
        h1 = self.d1(h0)                 # 32x32
        h2 = self.d2(h1)                 # 16x16
        hb = self.bot(h2)                # 8x8
        u2 = self.u2_fuse(torch.cat([F.interpolate(hb, scale_factor=2, mode="bilinear", align_corners=False), h2], dim=1))
        u1 = self.u1_fuse(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), h1], dim=1))
        u0 = self.u0_fuse(torch.cat([F.interpolate(u1, scale_factor=2, mode="bilinear", align_corners=False), h0], dim=1))
        skip_base = self.skip_e * x[:, 0:1] + (self.skip_b * x[:, 19:20] if self.in_ch >= 20 else 0.0) + self.skip_bias
        logits = self.head(u0) + skip_base
        return torch.sigmoid(logits)[:, 0]


# =============================================================================
# 3. TRAINER & CRISP BEST-OF-K INFERENCE GATE
# =============================================================================
def train_spatial_unet(
    basis: RotationAwareSpatialBasis,
    P_train_list: List[np.ndarray],
    B_train_list: List[np.ndarray],
    allowed_char_mask: Optional[np.ndarray] = None,
    use_rot_loss: bool = True,
    in_ch: int = 25,
    epochs: int = 20,
    batch_size: int = 4,
    grad_accum: int = 4,
    top_k: int = 64,
    lr: float = 2.0e-3,
    seed: int = 0,
    device: str = "cuda:0",
) -> SpatialOCFUNet:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SpatialOCFUNet(in_ch=in_ch).to(device)
    P_all = np.concatenate(P_train_list, axis=0).astype(np.float32)  # (N_tot, 2748)
    B_all = np.concatenate(B_train_list, axis=0).astype(np.uint8)    # (N_tot, 64, 64)
    if allowed_char_mask is not None:
        # Strict Char-Disjoint training: zero out unseen_340 columns & renormalize!
        P_all = P_all * allowed_char_mask[None, :].astype(np.float32)
        P_all = P_all / np.maximum(P_all.sum(axis=1, keepdims=True), 1e-8)

    N_tot = len(P_all)
    # Precompute Top-K candidate indices & weights once (saves huge CPU time!)
    top_idx_all = np.argpartition(-P_all, top_k, axis=1)[:, :top_k]
    rows_ar = np.arange(N_tot)[:, None]
    top_w_all = P_all[rows_ar, top_idx_all].astype(np.float32)
    top_w_all = top_w_all / np.maximum(top_w_all.sum(axis=1, keepdims=True), 1e-8)

    # Sample up to 8,000 rows per epoch (prioritizing uncertain maxP < 0.65 rows where synth matters, plus 15% high-conf!)
    maxp_all = P_all.max(axis=1)
    sample_w = np.where(maxp_all < 0.45, 1.0, np.where(maxp_all < 0.80, 0.4, 0.15)).astype(np.float64)
    sample_w /= sample_w.sum()
    rows_per_ep = min(N_tot, 3072)
    steps_per_ep = max(1, (rows_per_ep // (batch_size * grad_accum)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    ema_p = None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.99
    rng = np.random.default_rng(seed + 4242)

    model.train()
    for ep in range(epochs):
        chosen = rng.choice(N_tot, size=rows_per_ep, replace=False, p=sample_w)
        opt.zero_grad(set_to_none=True)
        step_cnt = 0
        for st in range(0, rows_per_ep - batch_size + 1, batch_size):
            idx = chosen[st:st + batch_size]
            P_b = torch.as_tensor(P_all[idx], dtype=torch.float32, device=device)
            B_b = torch.as_tensor(B_all[idx], dtype=torch.uint8, device=device)
            c_idx = torch.as_tensor(top_idx_all[idx], dtype=torch.long, device=device)
            c_w = torch.as_tensor(top_w_all[idx], dtype=torch.float32, device=device)
            x_in = basis.build_spatial_inputs_25ch(P_b, B_b) if in_ch == 25 else basis.build_spatial_inputs(P_b, use_edge_amp=True)
            pred = model(x_in)  # (b, 64, 64)
            ocf_k = basis.diff_aligned_ocf_rot(pred, c_idx) if use_rot_loss else basis.diff_aligned_ocf(pred, c_idx)
            loss = -(ocf_k * c_w).sum(dim=1).mean() / float(grad_accum)
            loss.backward()
            step_cnt += 1
            if step_cnt % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if ep >= ema_start:
                    with torch.no_grad():
                        if ema_p is None:
                            ema_p = [p.detach().clone() for p in model.parameters()]
                        else:
                            for e_p, p in zip(ema_p, model.parameters()):
                                e_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
    if ema_p is not None:
        with torch.no_grad():
            for p, e_p in zip(model.parameters(), ema_p):
                p.copy_(e_p)
    model.eval()
    return model


@torch.inference_mode()
def synthesize_crisp_best_of_k(
    unet_models: List[SpatialOCFUNet],
    fcn_models: List[SpatialOCFSynthesizer],
    basis: RotationAwareSpatialBasis,
    P_eval: np.ndarray,
    bank_u8: np.ndarray,
    use_rot_gate: bool = True,
    gate_k: int = 64,
    batch_size: int = 4,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crisp Best-of-K selection across UNet seeds (and optional FCN seeds) — ZERO pixel averaging!"""
    N = len(P_eval)
    synth_u8 = np.empty((N, 64, 64), dtype=np.uint8)
    e_synth = np.empty(N, dtype=np.float32)
    e_bank = np.empty(N, dtype=np.float32)

    top_idx_np = np.argpartition(-P_eval, gate_k, axis=1)[:, :gate_k]
    rows_ar = np.arange(N)[:, None]
    top_w_np = P_eval[rows_ar, top_idx_np].astype(np.float32)
    top_w_np = top_w_np / np.maximum(top_w_np.sum(axis=1, keepdims=True), 1e-8)
    scorer = basis.diff_aligned_ocf_rot if use_rot_gate else basis.diff_aligned_ocf

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        P_b = torch.as_tensor(P_eval[st:en], dtype=torch.float32, device=device)
        B_b = torch.as_tensor(bank_u8[st:en], dtype=torch.uint8, device=device)
        x25 = basis.build_spatial_inputs_25ch(P_b, B_b)
        x19 = x25[:, :19]
        b_q = B_b.float() / 255.0
        c_idx = torch.as_tensor(top_idx_np[st:en], dtype=torch.long, device=device)
        c_w = torch.as_tensor(top_w_np[st:en], dtype=torch.float32, device=device)

        eb = (scorer(b_q, c_idx) * c_w).sum(dim=1)
        e_bank[st:en] = eb.cpu().numpy()

        best_es, best_u8 = None, None
        for m in unet_models:
            xin = x25 if m.in_ch == 25 else x19
            p_u8 = torch.round(m(xin).clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0).to(torch.uint8)
            es_m = (scorer(p_u8.float() / 255.0, c_idx) * c_w).sum(dim=1)
            if best_es is None:
                best_es, best_u8 = es_m, p_u8
            else:
                imp = es_m > best_es
                best_es = torch.where(imp, es_m, best_es)
                best_u8 = torch.where(imp[:, None, None], p_u8, best_u8)
        for m in fcn_models:
            p_u8 = torch.round(m(x19).clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0).to(torch.uint8)
            es_m = (scorer(p_u8.float() / 255.0, c_idx) * c_w).sum(dim=1)
            if best_es is None:
                best_es, best_u8 = es_m, p_u8
            else:
                imp = es_m > best_es
                best_es = torch.where(imp, es_m, best_es)
                best_u8 = torch.where(imp[:, None, None], p_u8, best_u8)
        synth_u8[st:en] = best_u8.cpu().numpy()
        e_synth[st:en] = best_es.cpu().numpy()
    return synth_u8, e_synth, e_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--skip-unseen", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    UNET_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    n_params = sum(p.numel() for p in SpatialOCFUNet(in_ch=25).parameters())
    print("=" * 124)
    print(f"TRACK 8.3: MULTI-SCALE RESIDUAL UNET SPATIAL OCF SYNTHESIZER ({n_params:,} params, 25ch, Rot+-6/10+Shift+-2, Crisp Best-of-K)")
    print("=" * 124, flush=True)

    basis = RotationAwareSpatialBasis(bin_pics, pad_total=24, max_shift=2, angles=(0, -6, 6, -10, 10), device=device)
    post_map, _ = load_mg49_t3_oof_posteriors_and_temps(raw_1ch, ref_stats, cfg_key="mg49_t065_p15", device=device)

    bank_u8_map, bank_eval_map = {}, {}
    for m in ("mice1", "mice2"):
        for s in range(4):
            P_ms = post_map[(m, s)]
            act = mbr_select(P_ms, O_exp, device=device)
            bank_u8_map[(m, s)] = action_u8[act]
            row_o = O_exp[act, np.arange(N_CHARS_TRAIN)].astype(np.float32)
            ex_n = float(O_exp[act].mean())
            bank_eval_map[(m, s)] = {"OCF": float(row_o.mean()), "ex_null": ex_n, "ex_dSG": float(row_o.mean()) - ex_n, "per_row_ocf": row_o}
    bank_all8 = float(np.mean([bank_eval_map[(m, s)]["OCF"] for m in ("mice1", "mice2") for s in range(4)]))
    print(f"  [MG49 + Spec435 Bank Ref] ALL-8={bank_all8:6.3f} (v7.0 FCN ref=25.643)", flush=True)

    # 1) 4-Fold LOSO UNet training (`n_seeds` seeds per fold -> Crisp Best-of-K!) + paired Crisp UNet+FCN ensemble!
    unet_only_u8, unet_only_es, unet_only_eb, unet_only_off = {}, {}, {}, {}
    unet_fcn_u8, unet_fcn_es, unet_fcn_eb, unet_fcn_off = {}, {}, {}, {}

    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        P_tr = [post_map[(m, s)] for m in ("mice1", "mice2") for s in tr_ss]
        B_tr = [bank_u8_map[(m, s)] for m in ("mice1", "mice2") for s in tr_ss]

        u_models = []
        for sd in range(args.n_seeds):
            ck_p = UNET_DIR / f"unet25_rot_loso_s{val_s+1}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                um = SpatialOCFUNet(**ck["cfg"]).to(device)
                um.load_state_dict(ck["state_dict"]); um.eval()
            else:
                t_f = time.time()
                um = train_spatial_unet(basis, P_tr, B_tr, use_rot_loss=True, in_ch=25, epochs=args.epochs, batch_size=8, grad_accum=2, top_k=64, lr=2.0e-3, seed=8300 + val_s * 10 + sd, device=device)
                torch.save({"state_dict": {k: v.cpu() for k, v in um.state_dict().items()}, "cfg": um.cfg}, ck_p)
                print(f"  [Trained UNet LOSO s{val_s+1} sd{sd}] in {(time.time()-t_f)/60.0:.2f}m", flush=True)
            u_models.append(um)

        # Load paired Round-7 FCN LOSO checkpoint for crisp UNet+FCN complementarity check!
        ck_f = torch.load(FK2_DIR / f"fcn19_b00_loso_s{val_s+1}.pt", map_location="cpu", weights_only=False)
        fm = SpatialOCFSynthesizer(in_ch=ck_f["in_ch"], hid=ck_f["hid"]).to(device)
        fm.load_state_dict(ck_f["state_dict"]); fm.eval()

        for m in ("mice1", "mice2"):
            P_ms = post_map[(m, val_s)]; b_u8 = bank_u8_map[(m, val_s)]
            s_u, es_u, eb_u = synthesize_crisp_best_of_k(u_models, [], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=4, device=device)
            ev_u = eval_official_ocf_and_swapguard(s_u, bin_pics, n_sg_perms=4, seed=8350 + val_s + (0 if m == "mice1" else 50), device=device, batch_size=128)
            unet_only_u8[(m, val_s)] = s_u; unet_only_es[(m, val_s)] = es_u; unet_only_eb[(m, val_s)] = eb_u; unet_only_off[(m, val_s)] = ev_u

            s_uf, es_uf, eb_uf = synthesize_crisp_best_of_k(u_models, [fm], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=4, device=device)
            ev_uf = eval_official_ocf_and_swapguard(s_uf, bin_pics, n_sg_perms=4, seed=8360 + val_s + (0 if m == "mice1" else 50), device=device, batch_size=128)
            unet_fcn_u8[(m, val_s)] = s_uf; unet_fcn_es[(m, val_s)] = es_uf; unet_fcn_eb[(m, val_s)] = eb_uf; unet_fcn_off[(m, val_s)] = ev_uf
            print(f"    [LOSO s{val_s+1} {m}] Pure UNet({args.n_seeds}sd)={ev_u['OCF']:5.2f} (dSG={ev_u['dSG']:+5.2f}) | Bank={bank_eval_map[(m,val_s)]['OCF']:5.2f}", flush=True)

        for um in u_models:
            del um
        del fm
        torch.cuda.empty_cache()

    # Strictly Nested-LOFO Gate Evaluation (EXACT Official `src.ocf.score` + 4-Perm Paired SG!)
    margins = (0.00, 0.25, 0.50, 0.75, 1.00)
    summary = {"n_params": n_params, "mg49_bank_all8": bank_all8, "v7_fcn_ref_all8": 25.643, "modes": {}}
    for mode_nm, su_map, es_map, eb_map, off_map in (
        (f"unet25_rot_crisp{args.n_seeds}", unet_only_u8, unet_only_es, unet_only_eb, unet_only_off),
        (f"unet25_plus_fcn_crisp{args.n_seeds+1}", unet_fcn_u8, unet_fcn_es, unet_fcn_eb, unet_fcn_off),
    ):
        n_ocfs, n_nulls, n_m1, n_m2, n_sf, chosen = [], [], [], [], [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            best_m, best_sc = 0.50, -1e9
            for mg in margins:
                sc_l = []
                for m in ("mice1", "mice2"):
                    for cs in cal_ss:
                        s_u8 = su_map[(m, cs)]
                        use_s = ((es_map[(m, cs)] - eb_map[(m, cs)]) > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                        sc_l.append(float(np.where(use_s, off_map[(m, cs)]["per_row_ocf"], bank_eval_map[(m, cs)]["per_row_ocf"]).mean()))
                if float(np.mean(sc_l)) > best_sc:
                    best_sc, best_m = float(np.mean(sc_l)), mg
            chosen.append(best_m)
            for m in ("mice1", "mice2"):
                s_u8 = su_map[(m, val_s)]; b_u8 = bank_u8_map[(m, val_s)]
                use_s = ((es_map[(m, val_s)] - eb_map[(m, val_s)]) > best_m) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                comb = np.where(use_s[:, None, None], s_u8, b_u8)
                ev = eval_official_ocf_and_swapguard(comb, bin_pics, n_sg_perms=4, seed=8400 + val_s + (0 if m == "mice1" else 50), device=device, batch_size=128)
                n_ocfs.append(ev["OCF"]); n_nulls.append(ev["OCF_null"]); n_sf.append(float(use_s.mean() * 100.0))
                (n_m1 if m == "mice1" else n_m2).append(ev["OCF"])
        all8 = float(np.mean(n_ocfs)); null8 = float(np.mean(n_nulls)); dsg8 = all8 - null8
        summary["modes"][mode_nm] = {
            "ALL8": all8, "d_vs_bank": all8 - bank_all8, "d_vs_v7_fcn": all8 - 25.643,
            "null": null8, "dSG": dsg8, "dSG_d_vs_v7": dsg8 - 12.136,
            "m1": float(np.mean(n_m1)), "m2": float(np.mean(n_m2)), "synth_pct": float(np.mean(n_sf)),
            "folds_m1": [round(x, 3) for x in n_m1], "folds_m2": [round(x, 3) for x in n_m2], "lofo_margins": chosen,
        }
        print(
            f"  [NESTED-LOFO {mode_nm:24s}] ALL-8={all8:6.3f} (vs bank {all8-bank_all8:+5.3f}, vs v7 FCN {all8-25.643:+5.3f}) "
            f"| null={null8:5.2f} dSG={dsg8:+6.3f} ({dsg8-12.136:+5.3f} vs v7) "
            f"| m1={np.mean(n_m1):5.2f} {[round(x,2) for x in n_m1]} | m2={np.mean(n_m2):5.2f} {[round(x,2) for x in n_m2]} "
            f"| synth%={np.mean(n_sf):4.1f}% m={chosen}",
            flush=True,
        )

    # 2) Strict Char-Disjoint `unseen_340` verification (`seen_2408` of s1..s3 -> `unseen_340` of s4!)
    if not args.skip_unseen:
        print("\n--- STRICT CHAR-DISJOINT `unseen_340` (`s4`, 100% masked out of training!) ---", flush=True)
        seen_2408, unseen_340 = get_unseen_340_split()
        seen_mask = np.zeros(N_CHARS_TRAIN, dtype=bool); seen_mask[seen_2408] = True
        P_tr_u = [post_map[(m, s)][seen_2408] for m in ("mice1", "mice2") for s in (0, 1, 2)]
        B_tr_u = [bank_u8_map[(m, s)][seen_2408] for m in ("mice1", "mice2") for s in (0, 1, 2)]
        um_cd = train_spatial_unet(basis, P_tr_u, B_tr_u, allowed_char_mask=seen_mask, use_rot_loss=True, in_ch=25, epochs=args.epochs, batch_size=8, grad_accum=2, top_k=64, lr=2.0e-3, seed=8555, device=device)
        cd_res = {}
        for m in ("mice1", "mice2"):
            P_u = post_map[(m, 3)][unseen_340]; b_u = bank_u8_map[(m, 3)][unseen_340]; gt_u = bin_pics[unseen_340]
            ev_b = eval_official_ocf_and_swapguard(b_u, gt_u, n_sg_perms=4, seed=8600 + (0 if m == "mice1" else 50), device=device, batch_size=128)
            s_u, es_u, eb_u = synthesize_crisp_best_of_k([um_cd], [], basis, P_u, b_u, use_rot_gate=True, gate_k=64, batch_size=4, device=device)
            use_s = ((es_u - eb_u) > 0.50) & (s_u.max(axis=(1, 2)) > 0) & (s_u.min(axis=(1, 2)) < 255)
            comb = np.where(use_s[:, None, None], s_u, b_u)
            ev_c = eval_official_ocf_and_swapguard(comb, gt_u, n_sg_perms=4, seed=8600 + (0 if m == "mice1" else 50), device=device, batch_size=128)
            cd_res[m] = {
                "bank_OCF": ev_b["OCF"], "bank_dSG": ev_b["dSG"],
                "unet_OCF": ev_c["OCF"], "unet_dSG": ev_c["dSG"],
                "delta_OCF": ev_c["OCF"] - ev_b["OCF"], "delta_dSG": ev_c["dSG"] - ev_b["dSG"],
                "synth_pct": float(use_s.mean() * 100.0),
            }
            print(
                f"  [CHAR-DISJOINT unseen_340 s4 {m}] Bank={ev_b['OCF']:5.2f} (dSG={ev_b['dSG']:+5.2f}) -> "
                f"UNet={ev_c['OCF']:5.2f} ({ev_c['OCF']-ev_b['OCF']:+5.3f}, dSG={ev_c['dSG']:+5.2f} [{ev_c['dSG']-ev_b['dSG']:+5.3f}]) synth%={use_s.mean()*100:.1f}%",
                flush=True,
            )
        summary["char_disjoint_unseen340_s4"] = cd_res
        del um_cd; torch.cuda.empty_cache()

    out_p = UNET_DIR / "r8_t3_unet_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 8.3 UNET SPATIAL SYNTH COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
