"""Round 7 — Fast-Knife 2 (`exp_r7_fk2_spatial_ocf_synth.py`):
Pure-Spatial Posterior-to-Aligned-OCF Synthesizer (<40k-param Translation-Equivariant FCN) for Task 3.

Strict Anti-Shortcut & Zero-Leakage Design:
  1. Pure-Spatial Translation-Equivariant Input (ZERO 2,748-dim char ID vectors, ZERO positional coords!):
     - Expected pixel mean E_P[G] (1 ch)
     - Expected pixel variance Var_P(G) = E_P[G]*(1 - E_P[G]) (1 ch)
     - Expected 12-ch multi-scale (sigma in {1,2,4}) 4-orientation directional 2nd derivatives matching `src.ocf`
     - Optional 3-ch expected local edge amplitude E_P[sqrt(b_sigma)] matching `src.ocf` (ablated 16ch vs 19ch)
     - Broadcast scalar normalized entropy H(P)/log(2748) (1 ch) and maxP (1 ch)
  2. Architecture:
     - <40k-param translation-equivariant Dilated ResNet FCN (`35.8k` params, GroupNorm, RF=33x33)
     - Residual logit skip from E_P[G] -> sigmoid -> uint8 [0..255]
  3. Loss:
     - Differentiable `+-2px` `unit_mass`-aligned Expected-OCF over Top-K (`K=64`) posterior characters
       (exact `src.ocf` multi-scale sigma in {1,2,4} 4-orientation matched energy + local +-1px cosine^2 max,
       matching `src.ocf.score(pred, target)` directionality!)
     - Clean ablation of `beta_null in {0.0, 0.20}` anti-sponge contrastive penalty on random uniform targets.
  4. Zero-Leakage Verification:
     - Full 4-fold Leave-One-Session-Out across `s1..s4` -> ALL-8 `21,984` strictly OOF Task 3 predictions
       reconstructed from cached `v6.1` 10-view Task 3 posteriors (`25.327` baseline, `ex_dSG = +11.835`).
     - Additional strict Character-Disjoint check (`seen_2408` of `s1..s3` -> `unseen_340` of `s4`!) proving
       pure spatial stroke composition with zero glyph memorization.
  5. Exact Bank-vs-Synth Selection Gate + MANDATORY Official `src.ocf.score` & Paired SwapGuard:
     - Compares `{best 2,748 + Spec435 bank image}` vs `{synthesized uint8 image}` via paired aligned
       expected-OCF over Top-64 posterior chars (LOFO-selected margin).
     - Evaluates ALL-8 `21,984` OOF rows via 100% unmodified official `src.ocf.score` against GT AND
       4 independent random GT permutations (`87,936` official pairs -> exact SwapGuard SE < 0.015).
  6. Production Inference Mode (`--mode infer`):
     - Only invoked if CV + SwapGuard passes cleanly! Trains full 4-session synthesizer (multi-seed ensemble)
       and runs inference on `prod_v6/v6_1_fixed/t3_v6_ll_ens_*.npy` -> `prod_v7/fk2/preds_task3.npz`!

All outputs saved strictly under `/data/siclink/work/prod_v7/fk2/`.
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
from src.ocf.ocf_cuda import kernel_spectrum, unit_mass
from src.ocf.score import score as official_ocf_score

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from ocf_optimizer import fast_directional_fields, fast_sep_conv2d
from prod_common import fit_global_temp_nll, fit_sinkhorn_temp_nll, fuse_calibrated_lls
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v6 import CNN_T3_V6_SPECS, W_V6_T3
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import PROD_V5_DIR, wait_for_free_vram

FK2_DIR = Path("/data/siclink/work/prod_v7/fk2")


# =============================================================================
# 1. PURE-SPATIAL GLYPH BASIS & FAST ALIGNED DIFFERENTIABLE OCF BANK
# =============================================================================
class SpatialGlyphBasis:
    """Precomputes pure-spatial 64x64 glyph expectation bases & +-2px aligned differentiable OCF contour bank."""

    def __init__(self, bin_pics: np.ndarray, pad_total: int = 16, max_shift: int = 2, device: str = "cuda:0"):
        self.device = device
        self.M = len(bin_pics)
        self.pad_total = pad_total
        self.max_shift = max_shift
        self.pad_bank = pad_total + max_shift  # extra border for exact zero-alloc +-2px integer shift slicing!

        G = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)  # (M, 64, 64)
        self.G_flat = G.reshape(self.M, 4096)  # (M, 4096)

        # 1) Pure-spatial 64x64 OCF directional derivative & edge amplitude maps (normalized by global RMS)
        d_list, e_list = [], []
        with torch.no_grad():
            for sigma in (1, 2, 4):
                ts, es = [], []
                for s in range(0, self.M, 256):
                    t = fast_directional_fields(G[s:s + 256], sigma)  # (b, 4, 64, 64)
                    b = fast_sep_conv2d(t.square().sum(dim=1), 2.0).clamp_min_(0.0)
                    ts.append(t)
                    es.append(torch.sqrt(b + 1e-8))
                t_all = torch.cat(ts, dim=0)  # (M, 4, 64, 64)
                e_all = torch.cat(es, dim=0)  # (M, 64, 64)
                t_rms = float(torch.sqrt(t_all.square().mean()).item()) + 1e-6
                e_rms = float(torch.sqrt(e_all.square().mean()).item()) + 1e-6
                d_list.append(t_all / t_rms)
                e_list.append((e_all / e_rms)[:, None])
            self.D_flat = torch.cat(d_list, dim=1).reshape(self.M, 12 * 4096).half()  # FP16: 270 MB
            self.E_flat = torch.cat(e_list, dim=1).reshape(self.M, 3 * 4096).half()   # FP16: 67 MB

            # 2) Unit-mass smoothed glyphs for exact src.ocf +-2px alignment!
            um_list = []
            for s in range(0, self.M, 256):
                um_list.append(unit_mass(G[s:s + 256]).float())
            self.um_bank = torch.cat(um_list, dim=0)  # (M, 64, 64) float32 (~45 MB)
            self.um_bank_pad = F.pad(self.um_bank, (max_shift,) * 4)  # (M, 68, 68)

            # 3) Precomputed OCF contour fields at pad_bank = pad_total + max_shift (H_b = W_b = 64 + 2*pad_bank)
            G_pad = F.pad(G, (self.pad_bank,) * 4)
            self.bank_contours = {}
            for sigma in (1, 2, 4):
                ts, bs = [], []
                for s in range(0, self.M, 256):
                    t = fast_directional_fields(G_pad[s:s + 256], sigma)
                    b = fast_sep_conv2d(t.square().sum(dim=1), 2.0).clamp_min_(0.0)
                    ts.append(t.half())
                    bs.append(b.half())
                self.bank_contours[sigma] = (torch.cat(ts, dim=0), torch.cat(bs, dim=0))
        kernel_spectrum.cache_clear()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def build_spatial_inputs(self, P_b: torch.Tensor, use_edge_amp: bool = True) -> torch.Tensor:
        """Build pure-spatial translation-equivariant input maps (B, 16 or 19, 64, 64) strictly from P_b (B, 2748)."""
        B = P_b.shape[0]
        P_c = P_b.clamp_min(1e-12)
        P_c = P_c / P_c.sum(dim=1, keepdim=True)
        e_pix = (P_c @ self.G_flat).reshape(B, 1, 64, 64)
        v_pix = (e_pix * (1.0 - e_pix)).clamp_min(0.0)
        P_h = P_c.half()
        e_der = (P_h @ self.D_flat).float().reshape(B, 12, 64, 64)
        h_ent = (-(P_c * torch.log(P_c)).sum(dim=1) / math.log(float(self.M)))[:, None, None, None].expand(B, 1, 64, 64)
        maxp = P_c.max(dim=1).values[:, None, None, None].expand(B, 1, 64, 64)
        if use_edge_amp:
            e_amp = (P_h @ self.E_flat).float().reshape(B, 3, 64, 64)
            return torch.cat([e_pix, v_pix, e_der, e_amp, h_ent, maxp], dim=1)
        return torch.cat([e_pix, v_pix, e_der, h_ent, maxp], dim=1)

    @torch.no_grad()
    def find_best_shift_2px(self, preds_64: torch.Tensor, cand_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find exact best (dy, dx) in {-2..+2}^2 minimizing unit_mass L2 error between pred and each target."""
        B_r, K = cand_idx.shape
        ms = self.max_shift
        um_p = unit_mass(preds_64.detach().clamp(0.0, 1.0))  # (B_r, 64, 64)
        um_t_pad = self.um_bank_pad[cand_idx.reshape(-1)].reshape(B_r, K, 64 + 2 * ms, 64 + 2 * ms)
        best_err = None
        best_dy = torch.zeros((B_r, K), dtype=torch.long, device=preds_64.device)
        best_dx = torch.zeros((B_r, K), dtype=torch.long, device=preds_64.device)
        for dy in range(-ms, ms + 1):
            y0 = ms - dy
            for dx in range(-ms, ms + 1):
                x0 = ms - dx
                t_sh = um_t_pad[:, :, y0:y0 + 64, x0:x0 + 64]
                err = (um_p[:, None] - t_sh).square().sum(dim=(-2, -1))
                if best_err is None:
                    best_err = err
                    best_dy.fill_(dy)
                    best_dx.fill_(dx)
                else:
                    imp = err < best_err
                    best_err = torch.where(imp, err, best_err)
                    best_dy = torch.where(imp, torch.full_like(best_dy, dy), best_dy)
                    best_dx = torch.where(imp, torch.full_like(best_dx, dx), best_dx)
        return best_dy.reshape(-1), best_dx.reshape(-1)

    def _diff_aligned_single_sigma(
        self,
        P_pad: torch.Tensor,
        flat_idx: torch.Tensor,
        y0: torch.Tensor,
        x0: torch.Tensor,
        B_r: int,
        K: int,
        sigma: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        H = P_pad.shape[-1]
        NK = B_r * K
        p_small = fast_directional_fields(P_pad, sigma)  # (B_r, 4, H, H)
        a_small = fast_sep_conv2d(p_small.square().sum(dim=1), 2.0).clamp_min(1e-12)
        p = p_small[:, None].expand(B_r, K, 4, H, H).reshape(NK, 4, H, H)
        a = a_small[:, None].expand(B_r, K, H, H).reshape(NK, H, H)

        with torch.no_grad():
            t_b, b_b = self.bank_contours[sigma]
            t_raw = t_b[flat_idx].float()
            b_raw = b_b[flat_idx].float()
            ar = torch.arange(NK, device=P_pad.device)
            t_u = t_raw.unfold(2, H, 1).unfold(3, H, 1).permute(0, 2, 3, 1, 4, 5)
            b_u = b_raw.unfold(1, H, 1).unfold(2, H, 1)
            t = t_u[ar, y0, x0].contiguous()
            b = b_u[ar, y0, x0].contiguous()
            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
            del t_raw, b_raw, t_u, b_u, t

        # Fast batched 9-shift local +-1px matched energy (3x faster than sequential loop; <0.4 GB for NK<=256!)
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

    def diff_aligned_ocf(self, preds_64: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        """Differentiable +-2px-aligned exact src.ocf matched-energy score (B_r, K) with checkpointed low-VRAM (<2.2 GB)."""
        B_r, K = cand_idx.shape
        ms = self.max_shift
        flat_idx = cand_idx.reshape(-1)

        with torch.no_grad():
            dy, dx = self.find_best_shift_2px(preds_64, cand_idx)
            y0 = ms - dy  # in [0..2*ms]
            x0 = ms - dx

        P_pad = F.pad(preds_64, (self.pad_total,) * 4)  # (B_r, H, H)
        total_shared = 0.0
        total_union = 0.0
        use_ckpt = preds_64.requires_grad
        for sigma in (1, 2, 4):
            if use_ckpt:
                sh_s, un_s = torch.utils.checkpoint.checkpoint(
                    lambda pp, s=sigma: self._diff_aligned_single_sigma(pp, flat_idx, y0, x0, B_r, K, s),
                    P_pad,
                    use_reentrant=False,
                )
            else:
                sh_s, un_s = self._diff_aligned_single_sigma(P_pad, flat_idx, y0, x0, B_r, K, sigma)
            total_shared = total_shared + sh_s
            total_union = total_union + un_s
        return (100.0 * total_shared / total_union.clamp_min(1e-12)).reshape(B_r, K)


# =============================================================================
# 2. <40K-PARAM TRANSLATION-EQUIVARIANT PURE-SPATIAL FCN SYNTHESIZER
# =============================================================================
class DilatedResBlockGN(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(4, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(4, ch),
        )
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.25))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.gamma * self.net(x))


class SpatialOCFSynthesizer(nn.Module):
    """Strict <40k-param translation-equivariant pure-spatial FCN (`C x 64 x 64 -> 1 x 64 x 64`)."""

    def __init__(self, in_ch: int = 19, hid: int = 24):
        super().__init__()
        self.in_ch = in_ch
        self.hid = hid
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, padding=1, bias=False),
            nn.GroupNorm(4, hid),
            nn.GELU(),
        )
        self.b1 = DilatedResBlockGN(hid, dilation=1)
        self.b2 = DilatedResBlockGN(hid, dilation=2)
        self.b3 = DilatedResBlockGN(hid, dilation=4)
        self.head = nn.Conv2d(hid, 1, 3, padding=1, bias=True)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.skip_scale = nn.Parameter(torch.tensor(5.0))
        self.skip_bias = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x[:, 0:1] is strictly E_P[G] in [0, 1]
        h = self.b3(self.b2(self.b1(self.stem(x))))
        logits = self.head(h) + self.skip_scale * x[:, 0:1] + self.skip_bias
        return torch.sigmoid(logits)[:, 0]  # (B, 64, 64) in (0, 1)


# =============================================================================
# 3. RECONSTRUCT EXACT V6.1 10-VIEW TASK 3 OOF POSTERIORS (25.327 BASELINE!)
# =============================================================================
def load_v61_t3_oof_posteriors(device: str = "cuda:0") -> Dict[Tuple[str, int], np.ndarray]:
    """Reconstruct exact strictly-nested-LOFO `v6.1` 10-view Task 3 posteriors P_mbr (2748 x 2748) for ALL 8 blocks."""
    all_chars = np.arange(N_CHARS_TRAIN)
    keys = [k for k, w in W_V6_T3.items() if w > 0]
    ws = [W_V6_T3[k] for k in keys]
    post_map = {}

    for mouse in ("mice1", "mice2"):
        mult = 0.85 if mouse == "mice1" else 0.95
        cdir = PROD_V6_DIR / "t3_v6_mg25_oof_cache" / mouse
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir / f"{vk}_mg25.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        with np.load(cdir / "KRR_v5_ptgain.npz", allow_pickle=False) as z:
            oof_lls["KRR_v5"] = [z[f"s{s+1}"].astype(np.float32) for s in range(4)]
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        oof_lls["C_v5"] = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        oof_lls["D_white_gated_v6"] = [np.load(dw_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]

        fused_s, ts_s = [], []
        for s in range(4):
            cal_ss = [cs for cs in range(4) if cs != s]
            t_cal_v = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys]
            ll_f = fuse_calibrated_lls([oof_lls[k][s] for k in keys], ws, t_cal_v)
            fused_s.append(ll_f)
            ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))

        for val_s in range(4):
            cal_ss = [cs for cs in range(4) if cs != val_s]
            t_sink_cv = float(np.mean([ts_s[cs] for cs in cal_ss]))
            P_mbr = sinkhorn_log(fused_s[val_s], temp=t_sink_cv * mult, n_iters=50, device=device)
            post_map[(mouse, val_s)] = P_mbr.astype(np.float32)
    return post_map


# =============================================================================
# 4. TRAINER, SYNTHESIZER INFERENCE & PAIRED BANK-VS-SYNTH GATE
# =============================================================================
def train_spatial_synthesizer(
    basis: SpatialGlyphBasis,
    P_train: np.ndarray,
    use_edge_amp: bool = True,
    top_k: int = 64,
    beta_null: float = 0.0,
    n_null_k: int = 8,
    epochs: int = 24,
    rows_per_epoch: int = 2048,
    batch_size: int = 8,
    micro_batch: int = 4,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
    allowed_char_mask: Optional[np.ndarray] = None,
) -> SpatialOCFSynthesizer:
    """Train <40k-param pure-spatial FCN strictly on training-fold posteriors via aligned Expected-OCF loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_ch = 19 if use_edge_amp else 16
    model = SpatialOCFSynthesizer(in_ch=in_ch, hid=24).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 40000, f"Model exceeded 40k param budget: {n_params}"

    N_tr, M = P_train.shape
    # Pre-extract top-K posterior indices & normalized weights on CPU (tiny memory!)
    top_idx_np = np.argpartition(-P_train, top_k, axis=1)[:, :top_k]
    rows_ar = np.arange(N_tr)[:, None]
    top_w_np = P_train[rows_ar, top_idx_np].astype(np.float32)
    # Sort descending within top-K
    ord_k = np.argsort(-top_w_np, axis=1)
    top_idx_np = top_idx_np[rows_ar, ord_k].astype(np.int64)
    top_w_np = top_w_np[rows_ar, ord_k]
    top_w_np = top_w_np / np.maximum(top_w_np.sum(axis=1, keepdims=True), 1e-8)

    null_pool = np.where(allowed_char_mask)[0] if allowed_char_mask is not None else np.arange(M)

    steps_per_ep = max(1, rows_per_epoch // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos",
    )
    rng = np.random.default_rng(seed)

    model.train()
    for ep in range(epochs):
        sel = rng.choice(N_tr, size=steps_per_ep * batch_size, replace=(steps_per_ep * batch_size > N_tr))
        ep_ocf, ep_null = 0.0, 0.0
        for st in range(0, len(sel), batch_size):
            b_idx_all = sel[st:st + batch_size]
            opt.zero_grad(set_to_none=True)
            n_chunks = max(1, (len(b_idx_all) + micro_batch - 1) // micro_batch)
            b_ocf, b_null = 0.0, 0.0
            for ch_s in range(0, len(b_idx_all), micro_batch):
                b_idx = b_idx_all[ch_s:ch_s + micro_batch]
                w_ch = float(len(b_idx)) / float(len(b_idx_all))
                P_b = torch.as_tensor(P_train[b_idx], dtype=torch.float32, device=device)
                x_in = basis.build_spatial_inputs(P_b, use_edge_amp=use_edge_amp)
                c_idx = torch.as_tensor(top_idx_np[b_idx], dtype=torch.long, device=device)
                c_w = torch.as_tensor(top_w_np[b_idx], dtype=torch.float32, device=device)

                pred = model(x_in)  # (B_r, 64, 64)
                ocf_pos = basis.diff_aligned_ocf(pred, c_idx)  # (B_r, K)
                e_pos = (ocf_pos * c_w).sum(dim=1).mean()
                loss = -e_pos
                if beta_null > 0.0:
                    n_idx = torch.as_tensor(rng.choice(null_pool, size=(len(b_idx), n_null_k)), dtype=torch.long, device=device)
                    ocf_neg = basis.diff_aligned_ocf(pred, n_idx)
                    e_neg = ocf_neg.mean()
                    loss = loss + float(beta_null) * e_neg
                    b_null += w_ch * float(e_neg.item())
                (w_ch * loss).backward()
                b_ocf += w_ch * float(e_pos.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_ocf += b_ocf
            ep_null += b_null
        if (ep + 1) in (1, epochs // 2, epochs):
            print(
                f"      [Synth ep {ep+1:2d}/{epochs}] train_EOCF={ep_ocf/steps_per_ep:6.3f}"
                + (f" null={ep_null/steps_per_ep:5.2f}" if beta_null > 0 else ""),
                flush=True,
            )
    model.eval()
    return model


@torch.no_grad()
def synthesize_and_score_gate(
    models: List[SpatialOCFSynthesizer],
    basis: SpatialGlyphBasis,
    P_eval: np.ndarray,
    bank_u8: np.ndarray,
    use_edge_amp: bool = True,
    gate_k: int = 64,
    batch_size: int = 4,
    ensemble_mode: str = "crisp_select",
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize uint8 [0..255] images + paired aligned diff-OCF expected scores for Bank vs Synth gate!

    `ensemble_mode`:
      - `"crisp_select"` (default, CV-proven +0.069 OCF / +0.051 dSG over pixel_avg): scores each model's crisp
        uint8 image independently against Top-`gate_k` posterior chars and picks `argmax_k E[OCF(s_k)]` (zero
        inter-seed phase-blurring!). Reduces identically to 1-model when `len(models) == 1`.
      - `"pixel_avg"`: legacy pixel-space average across models before uint8 quantization.

    Returns:
      - synth_u8: (N, 64, 64) uint8
      - e_synth:  (N,) float32 paired expected diff-OCF of synth_u8 on Top-`gate_k` posterior chars
      - e_bank:   (N,) float32 paired expected diff-OCF of bank_u8 on the EXACT SAME Top-`gate_k` chars
    """
    N = len(P_eval)
    synth_u8 = np.empty((N, 64, 64), dtype=np.uint8)
    e_synth = np.empty(N, dtype=np.float32)
    e_bank = np.empty(N, dtype=np.float32)

    top_idx_np = np.argpartition(-P_eval, gate_k, axis=1)[:, :gate_k]
    rows_ar = np.arange(N)[:, None]
    top_w_np = P_eval[rows_ar, top_idx_np].astype(np.float32)
    top_w_np = top_w_np / np.maximum(top_w_np.sum(axis=1, keepdims=True), 1e-8)

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        P_b = torch.as_tensor(P_eval[st:en], dtype=torch.float32, device=device)
        x_in = basis.build_spatial_inputs(P_b, use_edge_amp=use_edge_amp)
        b_q = torch.as_tensor(bank_u8[st:en], dtype=torch.float32, device=device) / 255.0
        c_idx = torch.as_tensor(top_idx_np[st:en], dtype=torch.long, device=device)
        c_w = torch.as_tensor(top_w_np[st:en], dtype=torch.float32, device=device)
        eb = (basis.diff_aligned_ocf(b_q, c_idx) * c_w).sum(dim=1)
        e_bank[st:en] = eb.cpu().numpy()

        if len(models) == 1 or ensemble_mode == "pixel_avg":
            pred_acc = None
            for m in models:
                p = m(x_in)
                pred_acc = p if pred_acc is None else (pred_acc + p)
            pred_f = (pred_acc / float(len(models))).clamp(0.0, 1.0)
            p_u8 = torch.round(pred_f * 255.0).clamp(0.0, 255.0).to(torch.uint8)
            p_q = p_u8.float() / 255.0
            es = (basis.diff_aligned_ocf(p_q, c_idx) * c_w).sum(dim=1)
            synth_u8[st:en] = p_u8.cpu().numpy()
            e_synth[st:en] = es.cpu().numpy()
        else:
            best_es = None
            best_u8 = None
            for m in models:
                p_u8 = torch.round(m(x_in).clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0).to(torch.uint8)
                es_m = (basis.diff_aligned_ocf(p_u8.float() / 255.0, c_idx) * c_w).sum(dim=1)
                if best_es is None:
                    best_es = es_m
                    best_u8 = p_u8
                else:
                    imp = es_m > best_es
                    best_es = torch.where(imp, es_m, best_es)
                    best_u8 = torch.where(imp[:, None, None], p_u8, best_u8)
            synth_u8[st:en] = best_u8.cpu().numpy()
            e_synth[st:en] = best_es.cpu().numpy()
    return synth_u8, e_synth, e_bank


def eval_official_ocf_and_swapguard(
    pred_u8: np.ndarray,
    gt_bin: np.ndarray,
    n_sg_perms: int = 4,
    seed: int = 7777,
    device: str = "cuda:0",
    batch_size: int = 256,
) -> dict:
    """100% EXACT unmodified official `src.ocf.score` evaluation + multi-perm paired SwapGuard!"""
    pred_f = pred_u8.astype(np.float32) / 255.0
    ocf_real = official_ocf_score(pred_f, gt_bin, device=device, batch_size=batch_size)
    rng = np.random.default_rng(seed)
    N = len(gt_bin)
    null_means = []
    for k in range(n_sg_perms):
        perm = rng.permutation(N)
        null_means.append(float(official_ocf_score(pred_f, gt_bin[perm], device=device, batch_size=batch_size).mean()))
    kernel_spectrum.cache_clear()
    real_m = float(ocf_real.mean())
    null_m = float(np.mean(null_means))
    null_se = float(np.std(null_means, ddof=1) / math.sqrt(max(n_sg_perms, 1))) if n_sg_perms > 1 else 0.0
    ink128 = float((pred_u8 >= 128).mean())
    n_blank = int((pred_u8.max(axis=(1, 2)) == 0).sum())
    n_full = int((pred_u8.min(axis=(1, 2)) == 255).sum())
    return {
        "OCF": real_m,
        "OCF_null": null_m,
        "null_se": null_se,
        "dSG": real_m - null_m,
        "ink128": ink128,
        "n_blank": n_blank,
        "n_full": n_full,
        "per_row_ocf": ocf_real.astype(np.float32),
    }


# =============================================================================
# 5. MAIN BENCHMARK: ALL-8 LOSO + CHAR-DISJOINT CHECK + OPTIONAL PROD INFER
# =============================================================================
def run_cv_benchmark(
    bin_pics: np.ndarray,
    O_dir: np.ndarray,
    variants: List[Tuple[str, bool, float]],
    epochs: int = 24,
    device: str = "cuda:0",
) -> dict:
    t0 = time.time()
    FK2_DIR.mkdir(parents=True, exist_ok=True)
    action_u8, O_exp, bank_meta = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    print("=" * 124)
    print("FAST-KNIFE 2: PURE-SPATIAL POSTERIOR-TO-ALIGNED-OCF SYNTHESIZER (<40K PARAMS) — ALL-8 OOF + CHAR-DISJOINT + OFFICIAL OCF")
    print("=" * 124, flush=True)

    wait_for_free_vram(2.0)
    basis = SpatialGlyphBasis(bin_pics, pad_total=16, max_shift=2, device=device)
    post_map = load_v61_t3_oof_posteriors(device=device)

    # Precompute exact v6.1 Spec435 bank baseline images & official OCF / SwapGuard on ALL 8 blocks!
    bank_u8_map = {}
    bank_eval_map = {}
    for mouse in ("mice1", "mice2"):
        for s in range(4):
            P_ms = post_map[(mouse, s)]
            act_exp = mbr_select(P_ms, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            bank_u8_map[(mouse, s)] = b_u8
            # Exact official OCF + exact analytical E[OCF_null] for bank!
            ocf_exact_row = O_exp[act_exp, np.arange(N_CHARS_TRAIN)]
            ex_null_bank = float(O_exp[act_exp].mean())
            bank_eval_map[(mouse, s)] = {
                "OCF": float(ocf_exact_row.mean()),
                "ex_null": ex_null_bank,
                "ex_dSG": float(ocf_exact_row.mean()) - ex_null_bank,
                "per_row_ocf": ocf_exact_row.astype(np.float32),
            }

    # Verify exact official `src.ocf.score` parity on bank (`mice1 s4`)
    chk_off = official_ocf_score(bank_u8_map[("mice1", 3)].astype(np.float32) / 255.0, bin_pics, device=device, batch_size=256)
    max_par = float(np.abs(chk_off - bank_eval_map[("mice1", 3)]["per_row_ocf"]).max())
    print(f"  [BANK PARITY] Official `src.ocf.score` vs `O_exp` max_err = {max_par:.2e}", flush=True)

    base_all8 = float(np.mean([bank_eval_map[(m, s)]["OCF"] for m in ("mice1", "mice2") for s in range(4)]))
    base_dsg = float(np.mean([bank_eval_map[(m, s)]["ex_dSG"] for m in ("mice1", "mice2") for s in range(4)]))
    base_m1 = float(np.mean([bank_eval_map[("mice1", s)]["OCF"] for s in range(4)]))
    base_m2 = float(np.mean([bank_eval_map[("mice2", s)]["OCF"] for s in range(4)]))
    print(
        f"  [v6.1 BANK Spec435 BASELINE] ALL-8={base_all8:6.3f} | ex_dSG={base_dsg:+6.3f} | m1={base_m1:5.2f} m2={base_m2:5.2f}",
        flush=True,
    )

    all_summaries = {"bank_baseline": {"ALL8": base_all8, "ex_dSG": base_dsg, "m1": base_m1, "m2": base_m2}}
    margins_grid = (-10.0, -0.50, 0.00, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00)

    for vname, use_amp, beta_null in variants:
        t_v = time.time()
        print(f"\n--- Variant `{vname}` (in_ch={19 if use_amp else 16}, beta_null={beta_null:.2f}, epochs={epochs}) ---", flush=True)
        synth_u8_oof = {}
        e_synth_oof = {}
        e_bank_oof = {}
        synth_off_oof = {}

        # 4-Fold Leave-One-Session-Out across s1..s4 (train on 3 sessions x 2 mice = 16,488 rows!)
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            ckpt_p = FK2_DIR / f"{vname}_loso_s{val_s+1}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                model = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
                model.load_state_dict(ck["state_dict"]); model.eval()
                print(f"  [LOSO val_s=s{val_s+1}] Loaded cached {ckpt_p.name}", flush=True)
            else:
                P_tr = np.concatenate([post_map[(m, s)] for m in ("mice1", "mice2") for s in tr_ss], axis=0)
                print(f"  [LOSO val_s=s{val_s+1}] Training on {len(P_tr)} rows (s{[s+1 for s in tr_ss]} x 2m)...", flush=True)
                wait_for_free_vram(2.0)
                model = train_spatial_synthesizer(
                    basis, P_tr, use_edge_amp=use_amp, top_k=64, beta_null=beta_null, n_null_k=8,
                    epochs=epochs, rows_per_epoch=2048, batch_size=8, lr=2.5e-3,
                    seed=7200 + val_s * 17, device=device,
                )
                torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "in_ch": model.in_ch, "hid": model.hid}, ckpt_p)

            for mouse in ("mice1", "mice2"):
                s_u8, es, eb = synthesize_and_score_gate(
                    [model], basis, post_map[(mouse, val_s)], bank_u8_map[(mouse, val_s)],
                    use_edge_amp=use_amp, gate_k=64, batch_size=4, device=device,
                )
                synth_u8_oof[(mouse, val_s)] = s_u8
                e_synth_oof[(mouse, val_s)] = es
                e_bank_oof[(mouse, val_s)] = eb
                ev_s = eval_official_ocf_and_swapguard(s_u8, bin_pics, n_sg_perms=4, seed=7700 + val_s + (0 if mouse == "mice1" else 50), device=device)
                synth_off_oof[(mouse, val_s)] = ev_s
                use0 = ((es - eb) > 0.0) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                g0_ocf = float(np.where(use0, ev_s["per_row_ocf"], bank_eval_map[(mouse, val_s)]["per_row_ocf"]).mean())
                b_ocf = bank_eval_map[(mouse, val_s)]["OCF"]
                print(
                    f"    [OOF {mouse} s{val_s+1}] PureSynth={ev_s['OCF']:6.3f} (vs Bank {b_ocf:6.3f}, "
                    f"{ev_s['OCF']-b_ocf:+6.3f}) | Gate0={g0_ocf:6.3f} ({g0_ocf-b_ocf:+6.3f}, synth%={100*use0.mean():4.1f}%) "
                    f"| null={ev_s['OCF_null']:5.2f} dSG={ev_s['dSG']:+6.3f} | ink={ev_s['ink128']:.3f}",
                    flush=True,
                )
            del model
            torch.cuda.empty_cache()

        # Pure Synth ALL-8 summary
        ps_all8 = float(np.mean([synth_off_oof[(m, s)]["OCF"] for m in ("mice1", "mice2") for s in range(4)]))
        ps_null = float(np.mean([synth_off_oof[(m, s)]["OCF_null"] for m in ("mice1", "mice2") for s in range(4)]))
        ps_dsg = ps_all8 - ps_null
        ps_m1 = float(np.mean([synth_off_oof[("mice1", s)]["OCF"] for s in range(4)]))
        ps_m2 = float(np.mean([synth_off_oof[("mice2", s)]["OCF"] for s in range(4)]))
        print(
            f"  ==> [{vname} PURE SYNTH] ALL-8={ps_all8:6.3f} ({ps_all8-base_all8:+6.3f}) | null={ps_null:5.2f} dSG={ps_dsg:+6.3f} ({ps_dsg-base_dsg:+6.3f}) "
            f"| m1={ps_m1:5.2f} m2={ps_m2:5.2f}",
            flush=True,
        )

        # Exact Bank-vs-Synth Selection Gate sweep + STRICT NESTED-LOFO MARGIN SELECTION!
        gate_results = {}
        for mg in margins_grid:
            ocfs_m, dsgs_m, sfracs = [], [], []
            for mouse in ("mice1", "mice2"):
                for s in range(4):
                    use_s = (e_synth_oof[(mouse, s)] - e_bank_oof[(mouse, s)]) > mg
                    # Guard against degenerate blank/full images
                    s_u8 = synth_u8_oof[(mouse, s)]
                    valid_s = (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                    use_s = use_s & valid_s
                    b_ocf = bank_eval_map[(mouse, s)]["per_row_ocf"]
                    s_ocf = synth_off_oof[(mouse, s)]["per_row_ocf"]
                    comb_ocf = np.where(use_s, s_ocf, b_ocf)
                    ocfs_m.append(float(comb_ocf.mean()))
                    sfracs.append(float(use_s.mean() * 100.0))
            gate_results[f"{mg:+.2f}"] = {
                "ALL8": float(np.mean(ocfs_m)),
                "delta": float(np.mean(ocfs_m)) - base_all8,
                "m1": float(np.mean(ocfs_m[:4])),
                "m2": float(np.mean(ocfs_m[4:])),
                "synth_pct": float(np.mean(sfracs)),
            }

        # Strictly nested LOFO margin selection + FULL EXACT OFFICIAL `src.ocf.score` + 4-perm paired SwapGuard!
        nested_ocfs, nested_nulls, nested_sfracs, chosen_mgs = [], [], [], []
        nested_m1_ocf, nested_m2_ocf = [], []
        bucket_stats = {"<0.05": [], "0.05-0.15": [], "0.15-0.40": [], ">0.40": []}
        bucket_bank = {"<0.05": [], "0.05-0.15": [], "0.15-0.40": [], ">0.40": []}

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            best_mg, best_cal = 0.0, -1e9
            for mg in margins_grid:
                sc_c = []
                for m in ("mice1", "mice2"):
                    for cs in cal_ss:
                        use_s = ((e_synth_oof[(m, cs)] - e_bank_oof[(m, cs)]) > mg)
                        s_u8 = synth_u8_oof[(m, cs)]
                        use_s = use_s & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                        sc_c.append(float(np.where(use_s, synth_off_oof[(m, cs)]["per_row_ocf"], bank_eval_map[(m, cs)]["per_row_ocf"]).mean()))
                mc = float(np.mean(sc_c))
                if mc > best_cal:
                    best_cal, best_mg = mc, mg
            chosen_mgs.append(best_mg)

            for mouse in ("mice1", "mice2"):
                s_u8 = synth_u8_oof[(mouse, val_s)]
                b_u8 = bank_u8_map[(mouse, val_s)]
                use_s = ((e_synth_oof[(mouse, val_s)] - e_bank_oof[(mouse, val_s)]) > best_mg)
                use_s = use_s & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                comb_u8 = np.where(use_s[:, None, None], s_u8, b_u8)
                ev_c = eval_official_ocf_and_swapguard(comb_u8, bin_pics, n_sg_perms=4, seed=8800 + val_s + (0 if mouse == "mice1" else 50), device=device)
                nested_ocfs.append(ev_c["OCF"])
                nested_nulls.append(ev_c["OCF_null"])
                nested_sfracs.append(float(use_s.mean() * 100.0))
                if mouse == "mice1":
                    nested_m1_ocf.append(ev_c["OCF"])
                else:
                    nested_m2_ocf.append(ev_c["OCF"])

                # Track maxP buckets!
                mp = post_map[(mouse, val_s)].max(axis=1)
                for bnm, lo, hi in (("<0.05", 0.0, 0.05), ("0.05-0.15", 0.05, 0.15), ("0.15-0.40", 0.15, 0.40), (">0.40", 0.40, 1.01)):
                    msk = (mp >= lo) & (mp < hi)
                    if msk.any():
                        bucket_stats[bnm].append(float(ev_c["per_row_ocf"][msk].mean()))
                        bucket_bank[bnm].append(float(bank_eval_map[(mouse, val_s)]["per_row_ocf"][msk].mean()))

        n_all8 = float(np.mean(nested_ocfs))
        n_null = float(np.mean(nested_nulls))
        n_dsg = n_all8 - n_null
        print(
            f"  ==> [{vname} NESTED GATED] ALL-8={n_all8:6.3f} ({n_all8-base_all8:+6.3f}) | null={n_null:5.2f} "
            f"dSG={n_dsg:+6.3f} ({n_dsg-base_dsg:+6.3f}) | m1={np.mean(nested_m1_ocf):5.2f} m2={np.mean(nested_m2_ocf):5.2f} "
            f"| synth%={np.mean(nested_sfracs):4.1f}% | LOFO_margins={chosen_mgs}",
            flush=True,
        )
        b_str = " | ".join(
            f"{k}: {np.mean(bucket_bank[k]):.2f}->{np.mean(bucket_stats[k]):.2f} ({np.mean(bucket_stats[k])-np.mean(bucket_bank[k]):+.2f})"
            for k in bucket_stats if bucket_stats[k]
        )
        print(f"      [maxP Buckets] {b_str}", flush=True)

        # STRICT CHARACTER-DISJOINT GENERALIZATION CHECK (train on seen_2408 of s1..s3 -> eval on unseen_340 of s4!)
        seen_idx, unseen_idx = get_unseen_340_split()
        seen_mask = np.zeros(N_CHARS_TRAIN, dtype=bool); seen_mask[seen_idx] = True
        P_cd_tr = np.concatenate([post_map[(m, s)][seen_idx] for m in ("mice1", "mice2") for s in (0, 1, 2)], axis=0)
        # Zero out unseen_340 column mass ONLY in training loss targets? NO: in real Task 3, unseen_340 chars are in the 2,748 dictionary,
        # OR for strict char-disjoint test, mask P_cd_tr columns to seen_idx so NO unseen_340 glyph EVER enters training input OR loss!
        P_cd_tr_masked = P_cd_tr.copy()
        P_cd_tr_masked[:, unseen_idx] = 0.0
        P_cd_tr_masked /= np.maximum(P_cd_tr_masked.sum(axis=1, keepdims=True), 1e-8)
        print(f"  [CHAR-DISJOINT CHECK] Training strictly on seen_2408 (s1..s3, unseen_340 100% masked out) -> eval on unseen_340 of s4...", flush=True)
        m_cd = train_spatial_synthesizer(
            basis, P_cd_tr_masked, use_edge_amp=use_amp, top_k=64, beta_null=beta_null, n_null_k=8,
            epochs=epochs, rows_per_epoch=2048, batch_size=8, lr=2.5e-3,
            seed=9900, device=device, allowed_char_mask=seen_mask,
        )
        cd_res = {}
        mg_use = float(np.median(chosen_mgs))
        for mouse in ("mice1", "mice2"):
            P_un = post_map[(mouse, 3)][unseen_idx]
            b_un = bank_u8_map[(mouse, 3)][unseen_idx]
            gt_un = bin_pics[unseen_idx]
            s_un, es_un, eb_un = synthesize_and_score_gate([m_cd], basis, P_un, b_un, use_edge_amp=use_amp, gate_k=64, batch_size=4, device=device)
            use_s = ((es_un - eb_un) > mg_use) & (s_un.max(axis=(1, 2)) > 0) & (s_un.min(axis=(1, 2)) < 255)
            comb_un = np.where(use_s[:, None, None], s_un, b_un)
            ev_bk = eval_official_ocf_and_swapguard(b_un, gt_un, n_sg_perms=4, seed=9100, device=device)
            ev_sy = eval_official_ocf_and_swapguard(s_un, gt_un, n_sg_perms=4, seed=9100, device=device)
            ev_cb = eval_official_ocf_and_swapguard(comb_un, gt_un, n_sg_perms=4, seed=9100, device=device)
            cd_res[mouse] = {
                "bank_ocf": ev_bk["OCF"], "bank_dSG": ev_bk["dSG"],
                "synth_ocf": ev_sy["OCF"], "synth_dSG": ev_sy["dSG"],
                "gated_ocf": ev_cb["OCF"], "gated_dSG": ev_cb["dSG"],
                "delta_gated": ev_cb["OCF"] - ev_bk["OCF"], "delta_dSG": ev_cb["dSG"] - ev_bk["dSG"],
                "synth_pct": float(use_s.mean() * 100.0),
            }
            print(
                f"    [Char-Disjoint unseen_340 {mouse} s4] Bank={ev_bk['OCF']:6.3f} (dSG={ev_bk['dSG']:+6.3f}) "
                f"| Synth={ev_sy['OCF']:6.3f} (dSG={ev_sy['dSG']:+6.3f}) "
                f"| Gated={ev_cb['OCF']:6.3f} ({ev_cb['OCF']-ev_bk['OCF']:+6.3f}, dSG={ev_cb['dSG']:+6.3f}, {ev_cb['dSG']-ev_bk['dSG']:+6.3f})",
                flush=True,
            )
        del m_cd
        torch.cuda.empty_cache()

        all_summaries[vname] = {
            "in_ch": 19 if use_amp else 16,
            "beta_null": beta_null,
            "pure_synth": {"ALL8": ps_all8, "delta": ps_all8 - base_all8, "null": ps_null, "dSG": ps_dsg, "dSG_delta": ps_dsg - base_dsg, "m1": ps_m1, "m2": ps_m2},
            "nested_gated": {
                "ALL8": n_all8, "delta": n_all8 - base_all8, "null": n_null, "dSG": n_dsg, "dSG_delta": n_dsg - base_dsg,
                "m1": float(np.mean(nested_m1_ocf)), "m2": float(np.mean(nested_m2_ocf)),
                "synth_pct": float(np.mean(nested_sfracs)), "lofo_margins": chosen_mgs,
                "folds": [round(x, 3) for x in nested_ocfs],
                "buckets": {k: {"bank": round(float(np.mean(bucket_bank[k])), 3), "gated": round(float(np.mean(bucket_stats[k])), 3)} for k in bucket_stats if bucket_stats[k]},
            },
            "gate_sweep": gate_results,
            "char_disjoint_unseen340_s4": cd_res,
            "elapsed_m": round((time.time() - t_v) / 60.0, 2),
        }

    out_p = FK2_DIR / "fk2_spatial_ocf_synth_summary.json"
    out_p.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\n>>> FAST-KNIFE 2 CV COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)
    return all_summaries


def run_prod_infer(
    bin_pics: np.ndarray,
    O_dir: np.ndarray,
    use_edge_amp: bool,
    beta_null: float,
    margin: float,
    epochs: int = 28,
    n_seeds: int = 3,
    device: str = "cuda:0",
):
    """Train full 4-session multi-seed Pure-Spatial Synthesizer on ALL 8 OOF blocks & infer on blind `test/task3`!

    Strictly uses cached `prod_v6/v6_1_fixed/t3_v6_ll_ens_*.npy` and `prod_v6/t3_v6_oof_temps.json`
    (leaving `prod_v6/v6_1_fixed/` 100% untouched; writes strictly to `prod_v7/fk2/preds_task3.npz`).
    """
    t0 = time.time()
    FK2_DIR.mkdir(parents=True, exist_ok=True)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    wait_for_free_vram(2.0)
    basis = SpatialGlyphBasis(bin_pics, pad_total=16, max_shift=2, device=device)

    # Train n_seeds full-4-session models on ALL 8 OOF blocks (21,984 rows)!
    post_map = load_v61_t3_oof_posteriors(device=device)
    P_all = np.concatenate([post_map[(m, s)] for m in ("mice1", "mice2") for s in range(4)], axis=0)
    models = []
    for sd in range(n_seeds):
        print(f"  [Full Synth seed {sd+1}/{n_seeds}] Training on ALL {len(P_all)} OOF rows...", flush=True)
        m = train_spatial_synthesizer(
            basis, P_all, use_edge_amp=use_edge_amp, top_k=64, beta_null=beta_null, n_null_k=8,
            epochs=epochs, rows_per_epoch=2560, batch_size=8, lr=2.5e-3,
            seed=8800 + sd * 31, device=device,
        )
        torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "in_ch": m.in_ch, "hid": m.hid}, FK2_DIR / f"full_synth_seed_{sd}.pt")
        models.append(m)

    # Load blind test/task3 sample IDs & v6.1 10-view LLs!
    oof_temps = json.loads((PROD_V6_DIR / "t3_v6_oof_temps.json").read_text(encoding="utf-8"))
    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}
    from siclink_core import load_mouse_test_blocks
    task3_preds = {}
    diag = {"use_edge_amp": use_edge_amp, "beta_null": beta_null, "margin": margin, "n_seeds": n_seeds, "blocks": {}}

    for mouse in ("mice1", "mice2"):
        t_sink = float(oof_temps[mouse]["t_sink_oof"])
        mult = mult_by_mouse[mouse]
        te_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        for s in range(4):
            sids = te_blks[s]["sample_ids"]
            ll_f = np.load(PROD_V6_DIR / "v6_1_fixed" / f"t3_v6_ll_ens_{mouse}_s{s+1}.npy")
            P_mbr = sinkhorn_log(ll_f, temp=t_sink * mult, n_iters=50, device=device)
            act_exp = mbr_select(P_mbr, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            s_u8, es, eb = synthesize_and_score_gate(models, basis, P_mbr, b_u8, use_edge_amp=use_edge_amp, gate_k=64, batch_size=4, device=device)
            use_s = ((es - eb) > float(margin)) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
            comb_u8 = np.where(use_s[:, None, None], s_u8, b_u8)
            for ri, sid in enumerate(sids):
                task3_preds[sid] = comb_u8[ri]
            ink = float((comb_u8 >= 128).mean())
            diag["blocks"][f"{mouse}_s{s+1}"] = {"synth_pct": round(float(use_s.mean() * 100.0), 2), "mean_ink128": round(ink, 4)}
            print(f"  [Test {mouse} s{s+1}] synth%={100*use_s.mean():5.1f}% | ink={ink:.4f} | mean(es-eb)={float((es-eb).mean()):+.3f}", flush=True)

    assert len(task3_preds) == 21984
    ordered = np.stack([task3_preds[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    assert ordered.dtype == np.uint8 and ordered.shape == (21984, 64, 64)
    assert int((ordered.max(axis=(1, 2)) == 0).sum()) == 0
    assert int((ordered.min(axis=(1, 2)) == 255).sum()) == 0
    mean_ink = float((ordered >= 128).mean())
    assert 0.08 < mean_ink < 0.40, f"Unexpected mean ink {mean_ink}"
    out_npz = FK2_DIR / "preds_task3.npz"
    np.savez_compressed(out_npz, images=ordered)
    (FK2_DIR / "task3_fk2_infer_diag.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(f"\n>>> FAST-KNIFE 2 PROD INFER COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_npz} (ink={mean_ink:.4f}) <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "infer"], default="cv")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--use-edge-amp", type=int, default=1)
    ap.add_argument("--beta-null", type=float, default=0.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--variants", type=str, default="fcn19_b00,fcn19_b20")
    args = ap.parse_args()

    device = "cuda:0"
    _, bin_pics = load_train_pictures()
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    if args.mode == "cv":
        v_all = {
            "fcn19_b00": ("fcn19_b00", True, 0.00),
            "fcn19_b20": ("fcn19_b20", True, 0.20),
            "fcn16_b00": ("fcn16_b00", False, 0.00),
        }
        variants = [v_all[v.strip()] for v in args.variants.split(",") if v.strip()]
        run_cv_benchmark(bin_pics, O_dir, variants=variants, epochs=args.epochs, device=device)
    else:
        run_prod_infer(
            bin_pics, O_dir,
            use_edge_amp=bool(args.use_edge_amp), beta_null=float(args.beta_null),
            margin=float(args.margin), epochs=args.epochs, n_seeds=args.n_seeds, device=device,
        )


if __name__ == "__main__":
    main()
