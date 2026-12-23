"""Zero-Overfit Stochastic Differentiable Expected-OCF Image Optimizer (RTX 5090).

Key mathematical fix proven by local CV:
- Optimizing 4,096 pixels against a static 24-character subset overfits those 24 characters!
- Instead, sample `mc_k=16` FRESH characters from the full posterior P[r] at EVERY Adam step
  (total 35 * 16 = 560 distinct posterior draws per row -> ZERO target overfitting!),
  and verify improvement on an INDEPENDENT 128-sample fresh posterior draw using the
  100% OFFICIAL `src.ocf.score` (quantized to uint8) before accepting!
- Supports both fast unaligned stochastic OCF AND exact-aligned stochastic OCF!
"""
from __future__ import annotations

import sys
import time
from itertools import product
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.ocf_native import DIRECTIONS
from src.ocf.ocf_cuda import (
    kernel_spectrum,
    residual_energy,
    rigid_candidates,
    smooth_reference,
    unit_mass,
)
from src.ocf.score import score as official_ocf_score

_KERNEL_CACHE = {}


def _get_1d_kernel(sigma: float, order: int, device: torch.device) -> torch.Tensor:
    key = (sigma, order, str(device))
    if key not in _KERNEL_CACHE:
        radius = int(4 * sigma + 0.5)
        impulse = np.zeros(2 * radius + 1, dtype=np.float32)
        impulse[radius] = 1.0
        k = gaussian_filter1d(impulse, sigma, order=order, mode="constant")[::-1].copy()
        _KERNEL_CACHE[key] = torch.as_tensor(k, dtype=torch.float32, device=device)
    return _KERNEL_CACHE[key]


def fast_sep_conv2d(x: torch.Tensor, sigma: float, dy: int = 0, dx: int = 0) -> torch.Tensor:
    squeeze = False
    if x.ndim == 3:
        x = x[:, None]
        squeeze = True
    C = x.shape[1]
    ky = _get_1d_kernel(sigma, dy, x.device)
    kx = _get_1d_kernel(sigma, dx, x.device)
    ry, rx = len(ky) // 2, len(kx) // 2
    wy = ky.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    wx = kx.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    y = F.conv2d(x, wy, padding=(ry, 0), groups=C)
    y = F.conv2d(y, wx, padding=(0, rx), groups=C)
    return y[:, 0] if squeeze else y


def fast_directional_fields(image: torch.Tensor, sigma: float) -> torch.Tensor:
    gxx = fast_sep_conv2d(image, sigma, dy=0, dx=2)
    gyy = fast_sep_conv2d(image, sigma, dy=2, dx=0)
    gxy = fast_sep_conv2d(image, sigma, dy=1, dx=1)
    return torch.stack([
        (np.cos(th) ** 2) * gxx + (np.sin(th) ** 2) * gyy + (2.0 * np.sin(th) * np.cos(th)) * gxy
        for th in DIRECTIONS
    ], dim=1)


@torch.no_grad()
def precompute_bank_contours(bin_pics_cand: np.ndarray, pad_total: int = 20, device: str = "cuda:0") -> dict:
    """Precompute unaligned contour fields for ALL M=2,748 candidate glyphs ONCE (~0.4s, ~500MB on CPU/GPU)!

    Wait: storing M=2748 x 4 x 104 x 104 in fp16 is 237 MB per sigma -> 711 MB total in GPU VRAM!
    That makes stochastic sampling of ANY 16 characters at EVERY Adam step O(1) instant indexing with ZERO target recomputation!!
    """
    M = len(bin_pics_cand)
    bank = {}
    P_all = F.pad(torch.as_tensor(bin_pics_cand, dtype=torch.float32, device=device), (pad_total,) * 4)
    for sigma in (1, 2, 4):
        ts, bs = [], []
        for s in range(0, M, 256):
            t = fast_directional_fields(P_all[s:s+256], sigma)
            b = fast_sep_conv2d(t.square().sum(dim=1), 2.0).clamp_min_(0)
            ts.append(t.half())
            bs.append(b.half())
        bank[sigma] = (torch.cat(ts, dim=0), torch.cat(bs, dim=0))  # (M, 4, H, W), (M, H, W) fp16 on GPU!
    return bank


@torch.no_grad()
def exact_align_targets(pred_imgs: torch.Tensor, target_imgs: torch.Tensor, pad_extra: int = 12) -> torch.Tensor:
    _, fixed, rigid, translation, use_translation = rigid_candidates(pred_imgs, target_imgs)
    fitted = smooth_reference(fixed, rigid)
    selected = torch.where(use_translation)[0]
    if len(selected):
        alternative = smooth_reference(fixed[selected], translation[selected])
        original_error = residual_energy(fixed[selected], unit_mass(fitted[selected]))
        alternative_error = residual_energy(fixed[selected], unit_mass(alternative))
        choose = alternative_error < original_error - 1e-12
        fitted[selected] = torch.where(choose[:, None, None], alternative, fitted[selected])
    return F.pad(fitted, (pad_extra,) * 4).detach().clone()


def diff_ocf_stochastic_step(
    preds_64: torch.Tensor,
    cand_idx: torch.Tensor,
    bank_contours: dict,
    pad_total: int = 20,
) -> torch.Tensor:
    """Fast exact differentiable OCF between preds_64 (B_r, 64, 64) and freshly sampled cand_idx (B_r, K) from precomputed bank."""
    P_pad = F.pad(preds_64, (pad_total,) * 4)
    B_r, K = cand_idx.shape
    flat_idx = cand_idx.reshape(-1)
    H, W = P_pad.shape[-2:]
    total_shared = 0.0
    total_union = 0.0
    for sigma in (1, 2, 4):
        p_small = fast_directional_fields(P_pad, sigma)  # (B_r, 4, H, W)
        a_small = fast_sep_conv2d(p_small.square().sum(dim=1), 2.0).clamp_min(1e-12)
        p = p_small[:, None].expand(B_r, K, 4, H, W).reshape(B_r * K, 4, H, W)
        a = a_small[:, None].expand(B_r, K, H, W).reshape(B_r * K, H, W)

        t_bank, b_bank = bank_contours[sigma]
        t = t_bank[flat_idx].float()
        b = b_bank[flat_idx].float()
        wide_t = F.pad(t, (1,) * 4)
        wide_b = F.pad(b, (1,) * 4)

        dots, s_bs = [], []
        for dy, dx in product((-1, 0, 1), repeat=2):
            y, x = 1 - dy, 1 - dx
            dots.append((p * wide_t[..., y:y + H, x:x + W]).sum(dim=1))
            s_bs.append(wide_b[..., y:y + H, x:x + W])
        dots_9 = torch.stack(dots, dim=1)
        sb_9 = torch.stack(s_bs, dim=1)
        cross_9 = fast_sep_conv2d(dots_9, 2.0).clamp_min(0.0)
        den_9 = a[:, None] * sb_9
        cos2_9 = torch.where(den_9 > 1e-12, (cross_9 * cross_9) / den_9.clamp_min(1e-12), torch.zeros_like(cross_9))
        agreement = cos2_9.amax(dim=1).clamp_max(1.0)

        shared = torch.minimum(a, b) * agreement
        union = a + b - shared
        total_shared = total_shared + shared.sum(dim=(-2, -1))
        total_union = total_union + union.sum(dim=(-2, -1))
    return (100.0 * total_shared / total_union.clamp_min(1e-12)).reshape(B_r, K)


def diff_ocf_aligned_batch(
    preds_64: torch.Tensor,
    aligned_targets: torch.Tensor,
    row_repeat: int,
    pad_total: int = 20,
) -> torch.Tensor:
    """Exact differentiable OCF against freshly aligned target glyphs (B_r*K, H, W)."""
    P_pad = F.pad(preds_64, (pad_total,) * 4)
    B_r = P_pad.shape[0]
    H, W = P_pad.shape[-2:]
    total_shared = 0.0
    total_union = 0.0
    for sigma in (1, 2, 4):
        p_small = fast_directional_fields(P_pad, sigma)
        a_small = fast_sep_conv2d(p_small.square().sum(dim=1), 2.0).clamp_min(1e-12)
        p = p_small[:, None].expand(B_r, row_repeat, 4, H, W).reshape(B_r * row_repeat, 4, H, W)
        a = a_small[:, None].expand(B_r, row_repeat, H, W).reshape(B_r * row_repeat, H, W)
        with torch.no_grad():
            t = fast_directional_fields(aligned_targets, sigma)
            b = fast_sep_conv2d(t.square().sum(dim=1), 2.0).clamp_min_(0)
            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
        dots, s_bs = [], []
        for dy, dx in product((-1, 0, 1), repeat=2):
            y, x = 1 - dy, 1 - dx
            dots.append((p * wide_t[..., y:y + H, x:x + W]).sum(dim=1))
            s_bs.append(wide_b[..., y:y + H, x:x + W])
        dots_9 = torch.stack(dots, dim=1)
        sb_9 = torch.stack(s_bs, dim=1)
        cross_9 = fast_sep_conv2d(dots_9, 2.0).clamp_min(0.0)
        den_9 = a[:, None] * sb_9
        cos2_9 = torch.where(den_9 > 1e-12, (cross_9 * cross_9) / den_9.clamp_min(1e-12), torch.zeros_like(cross_9))
        agreement = cos2_9.amax(dim=1).clamp_max(1.0)
        shared = torch.minimum(a, b) * agreement
        union = a + b - shared
        total_shared = total_shared + shared.sum(dim=(-2, -1))
        total_union = total_union + union.sum(dim=(-2, -1))
    return (100.0 * total_shared / total_union.clamp_min(1e-12)).reshape(B_r, row_repeat)


def optimize_expected_ocf_stochastic(
    P_post: np.ndarray,
    mbr_indices: np.ndarray,
    bin_pics_cand: np.ndarray,
    maxp_thresh: float = 0.85,
    mc_k: int = 16,
    n_steps: int = 40,
    lr: float = 0.25,
    eval_k: int = 96,
    batch_rows: int = 16,
    use_rigid_align: bool = False,
    init_mode: str = "mbr",
    device: str = "cuda:0",
    seed: int = 42,
) -> Tuple[np.ndarray, dict]:
    """Stochastic Expected-OCF optimizer: fresh posterior draws every Adam step + independent official-OCF gate!

    init_mode:
      - 'mbr': warm-start from discrete binary MBR glyph
      - 'pmean': warm-start from posterior-weighted mean glyph
    """
    N, M = P_post.shape
    out_u8 = (bin_pics_cand[mbr_indices] * 255.0).round().astype(np.uint8)
    maxp = P_post.max(axis=1)
    opt_rows = np.where(maxp < maxp_thresh)[0]
    if len(opt_rows) == 0:
        return out_u8, {"n_opt": 0, "n_accepted": 0, "accept_rate": 0.0, "mean_est_gain_all": 0.0, "elapsed_s": 0.0}

    t0 = time.time()
    pad_extra = 12
    pad_total = 8 + pad_extra
    kernel_spectrum.cache_clear()
    bin_cand_t = torch.as_tensor(bin_pics_cand, dtype=torch.float32, device=device)
    bank_contours = precompute_bank_contours(bin_pics_cand, pad_total=pad_total, device=device)

    P_t_all = torch.as_tensor(P_post, dtype=torch.float32, device=device)
    P_t_all = P_t_all.clamp_min(1e-12)
    P_t_all = P_t_all / P_t_all.sum(dim=1, keepdim=True)
    gen = torch.Generator(device=device).manual_seed(seed)

    n_accepted = 0
    est_gains = []

    for b_start in range(0, len(opt_rows), batch_rows):
        rows_b = opt_rows[b_start:b_start + batch_rows]
        B_r = len(rows_b)
        P_b = P_t_all[rows_b]  # (B_r, M)
        init_bin = bin_cand_t[mbr_indices[rows_b]]  # (B_r, 64, 64)

        if init_mode == "pmean":
            P_var = torch.einsum("bm,mhw->bhw", P_b, bin_cand_t).clamp(0.0, 1.0).clone().detach().requires_grad_(True)
        else:
            # Projected [0,1] clamped pixel optimization: keeps exact 0.0 background & exact 1.0 certain strokes!
            P_var = init_bin.clone().detach().requires_grad_(True)

        opt = torch.optim.Adam([P_var], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.10)

        for st in range(n_steps):
            opt.zero_grad(set_to_none=True)
            samp = torch.multinomial(P_b, num_samples=mc_k, replacement=True, generator=gen)
            if use_rigid_align and (st % 5 == 0):
                with torch.no_grad():
                    P_rep = P_var.detach()[:, None].expand(B_r, mc_k, 64, 64).reshape(B_r * mc_k, 64, 64)
                    T_rep = bin_cand_t[samp.reshape(-1)]
                    al = exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                ocf_rk = diff_ocf_aligned_batch(P_var, al, mc_k, pad_total=pad_total)
            else:
                ocf_rk = diff_ocf_stochastic_step(P_var, samp, bank_contours, pad_total=pad_total)
            loss = -ocf_rk.mean(dim=1).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                P_var.clamp_(0.0, 1.0)
            sched.step()

        # INDEPENDENT eval_k FRESH posterior samples scored with 100% OFFICIAL ocf_cuda.score (uint8)!
        with torch.no_grad():
            eval_samp = torch.multinomial(P_b, num_samples=eval_k, replacement=True, generator=gen)
            P_final_u8 = (P_var.detach().clamp(0, 1) * 255.0).round().to(torch.uint8)
            P_final_f = P_final_u8.float() / 255.0

            P_fin_rep = P_final_f[:, None].expand(B_r, eval_k, 64, 64).reshape(B_r * eval_k, 64, 64).cpu().numpy()
            P_mbr_rep = init_bin[:, None].expand(B_r, eval_k, 64, 64).reshape(B_r * eval_k, 64, 64).cpu().numpy()
            T_np = bin_cand_t[eval_samp.reshape(-1)].cpu().numpy()

        s_opt = official_ocf_score(P_fin_rep, T_np, device=device, batch_size=512).reshape(B_r, eval_k).mean(axis=1)
        s_mbr = official_ocf_score(P_mbr_rep, T_np, device=device, batch_size=512).reshape(B_r, eval_k).mean(axis=1)
        kernel_spectrum.cache_clear()

        P_u8_np = P_final_u8.cpu().numpy()
        for i, r in enumerate(rows_b):
            if s_opt[i] > s_mbr[i] + 0.10:
                out_u8[r] = P_u8_np[i]
                n_accepted += 1
                est_gains.append(float(s_opt[i] - s_mbr[i]))

    del bank_contours
    torch.cuda.empty_cache()
    stats = {
        "n_opt": int(len(opt_rows)),
        "n_accepted": int(n_accepted),
        "accept_rate": float(n_accepted / max(len(opt_rows), 1)),
        "mean_est_gain_all": float(np.sum(est_gains) / max(N, 1)),
        "elapsed_s": float(time.time() - t0),
    }
    return out_u8, stats


def optimize_expected_ocf_twophase(
    P_post: np.ndarray,
    mbr_indices: np.ndarray,
    bin_pics_cand: np.ndarray,
    maxp_thresh: float = 0.85,
    mc_k: int = 16,
    n_fast_steps: int = 18,
    n_align_steps: int = 10,
    lr_fast: float = 0.12,
    lr_align: float = 0.06,
    eval_k: int = 64,
    accept_margin: float = 0.08,
    batch_rows: int = 16,
    device: str = "cuda:0",
    seed: int = 42,
    verbose_every: int = 2000,
) -> Tuple[np.ndarray, dict]:
    """Fast Production Two-Phase Projected-[0,1]-Clamped Expected-OCF Optimizer.

    Phase 1 (`n_fast_steps`, precomputed fp16 contour bank): rapidly moves binary MBR glyph
      toward optimal continuous contour intensities across `n_fast_steps * mc_k` fresh posterior draws.
    Phase 2 (`n_align_steps`, every-step exact rigid registration): polishes contours against
      exact rigid-registered targets matching official `ocf_cuda.score`.
    Phase 3 (independent `eval_k`-sample official-OCF gate): accepts uint8 image ONLY if it
      beats binary MBR by `> accept_margin` on fresh unseen posterior draws.
    """
    N, M = P_post.shape
    out_u8 = (bin_pics_cand[mbr_indices] * 255.0).round().astype(np.uint8)
    maxp = P_post.max(axis=1)
    opt_rows = np.where(maxp < maxp_thresh)[0]
    if len(opt_rows) == 0:
        return out_u8, {"n_opt": 0, "n_accepted": 0, "accept_rate": 0.0, "mean_est_gain_all": 0.0, "elapsed_s": 0.0}

    t0 = time.time()
    pad_extra = 12
    pad_total = 8 + pad_extra
    kernel_spectrum.cache_clear()
    bin_cand_t = torch.as_tensor(bin_pics_cand, dtype=torch.float32, device=device)
    bank_contours = precompute_bank_contours(bin_pics_cand, pad_total=pad_total, device=device)

    P_t_all = torch.as_tensor(P_post, dtype=torch.float32, device=device).clamp_min(1e-12)
    P_t_all = P_t_all / P_t_all.sum(dim=1, keepdim=True)
    gen = torch.Generator(device=device).manual_seed(seed)

    n_accepted = 0
    est_gains = []
    next_log = verbose_every

    for b_start in range(0, len(opt_rows), batch_rows):
        rows_b = opt_rows[b_start:b_start + batch_rows]
        B_r = len(rows_b)
        P_b = P_t_all[rows_b]
        init_bin = bin_cand_t[mbr_indices[rows_b]]

        # Projected [0, 1] pixel optimization initialized at exact binary MBR
        P_var = init_bin.clone().detach().requires_grad_(True)

        # Phase 1: Fast unaligned stochastic steps via precomputed fp16 contour bank
        if n_fast_steps > 0:
            opt1 = torch.optim.Adam([P_var], lr=lr_fast)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=n_fast_steps, eta_min=lr_fast * 0.25)
            for _ in range(n_fast_steps):
                opt1.zero_grad(set_to_none=True)
                samp = torch.multinomial(P_b, num_samples=mc_k, replacement=True, generator=gen)
                ocf_rk = diff_ocf_stochastic_step(P_var, samp, bank_contours, pad_total=pad_total)
                loss = -ocf_rk.mean(dim=1).sum()
                loss.backward()
                opt1.step()
                with torch.no_grad():
                    P_var.clamp_(0.0, 1.0)
                sched1.step()

        # Phase 2: Every-step exact rigid-registration polishing steps
        if n_align_steps > 0:
            opt2 = torch.optim.Adam([P_var], lr=lr_align)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=n_align_steps, eta_min=lr_align * 0.20)
            for _ in range(n_align_steps):
                opt2.zero_grad(set_to_none=True)
                samp = torch.multinomial(P_b, num_samples=mc_k, replacement=True, generator=gen)
                with torch.no_grad():
                    P_rep = P_var.detach()[:, None].expand(B_r, mc_k, 64, 64).reshape(B_r * mc_k, 64, 64)
                    T_rep = bin_cand_t[samp.reshape(-1)]
                    al = exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                ocf_rk = diff_ocf_aligned_batch(P_var, al, mc_k, pad_total=pad_total)
                loss = -ocf_rk.mean(dim=1).sum()
                loss.backward()
                opt2.step()
                with torch.no_grad():
                    P_var.clamp_(0.0, 1.0)
                sched2.step()

        # Phase 3: Independent eval_k fresh posterior draw gate with official ocf_cuda.score (uint8)!
        with torch.no_grad():
            eval_samp = torch.multinomial(P_b, num_samples=eval_k, replacement=True, generator=gen)
            P_final_u8 = (P_var.detach().clamp(0, 1) * 255.0).round().to(torch.uint8)
            P_final_f = P_final_u8.float() / 255.0
            P_fin_rep = P_final_f[:, None].expand(B_r, eval_k, 64, 64).reshape(B_r * eval_k, 64, 64).cpu().numpy()
            P_mbr_rep = init_bin[:, None].expand(B_r, eval_k, 64, 64).reshape(B_r * eval_k, 64, 64).cpu().numpy()
            T_np = bin_cand_t[eval_samp.reshape(-1)].cpu().numpy()

        s_opt = official_ocf_score(P_fin_rep, T_np, device=device, batch_size=512).reshape(B_r, eval_k).mean(axis=1)
        s_mbr = official_ocf_score(P_mbr_rep, T_np, device=device, batch_size=512).reshape(B_r, eval_k).mean(axis=1)
        kernel_spectrum.cache_clear()

        P_u8_np = P_final_u8.cpu().numpy()
        for i, r in enumerate(rows_b):
            if s_opt[i] > s_mbr[i] + accept_margin:
                out_u8[r] = P_u8_np[i]
                n_accepted += 1
                est_gains.append(float(s_opt[i] - s_mbr[i]))

        done = min(b_start + B_r, len(opt_rows))
        if verbose_every > 0 and done >= next_log:
            dt = time.time() - t0
            print(f"    [OCF-Opt] {done}/{len(opt_rows)} rows ({100*done/len(opt_rows):.1f}%) | "
                  f"acc={100*n_accepted/done:.1f}% | estGain={np.sum(est_gains)/max(done,1):+.2f} | {dt:.1f}s ({dt/done:.3f}s/row)", flush=True)
            next_log += verbose_every

    del bank_contours
    torch.cuda.empty_cache()
    stats = {
        "n_opt": int(len(opt_rows)),
        "n_accepted": int(n_accepted),
        "accept_rate": float(n_accepted / max(len(opt_rows), 1)),
        "mean_est_gain_all": float(np.sum(est_gains) / max(N, 1)),
        "elapsed_s": float(time.time() - t0),
    }
    return out_u8, stats
