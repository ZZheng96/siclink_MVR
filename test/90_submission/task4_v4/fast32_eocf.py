"""Fast Expected-OCF engine operating on native 32x32 downsampled image grid with official OCF operators.

Mathematical basis: OCF computes Gaussian-smoothed second derivatives of image I at sigmas (1,2,4)
and local energy smoothed at sigma=2. Downsampling both P and T to 32x32 by linear box averaging
(avg_pool2d, NO cancellation of signed fields since we pool intensity BEFORE derivatives) and running
the SAME official directional_fields/blur operators with sigmas (0.5,1.0,2.0) and energy blur sigma=1.0
reproduces the exact OCF construction at half spatial sampling. Evaluated for acceptance ONLY with
100% official 64x64 src.ocf.score.
"""
from __future__ import annotations

from itertools import product
import numpy as np
import torch
import torch.nn.functional as F

from src.ocf.ocf_cuda import directional_fields, blur

OFFS = [(1 - dy, 1 - dx) for dy, dx in product((-1, 0, 1), repeat=2)]
SIGS = (0.5, 1.0, 2.0)


def _sum_sq(t: torch.Tensor) -> torch.Tensor:
    return t[:, 0] ** 2 + t[:, 1] ** 2 + t[:, 2] ** 2 + t[:, 3] ** 2


class Fast32EOCF:
    def __init__(self, bank_bin: np.ndarray, pad: int = 8, device: str = "cuda:0"):
        self.pad = pad  # in 32-grid pixels (8 -> corresponds to 16 full-res pixels)
        self.H = 32 + 2 * pad  # 48
        self.device = device
        self.bank_bin = bank_bin.astype(np.float32)
        self.bank_bin_t = torch.as_tensor(self.bank_bin, dtype=torch.float32, device=device)
        self.M = len(self.bank_bin)
        self.tf = {}
        ts_all = {s: [] for s in SIGS}
        bs_all = {s: [] for s in SIGS}
        with torch.no_grad():
            for i in range(0, self.M, 512):
                b32 = F.avg_pool2d(self.bank_bin_t[i:i+512], 2)
                chunk = F.pad(b32, (pad,) * 4)
                for s, s_gl in zip((1, 2, 4), SIGS):
                    t = directional_fields(chunk, s_gl)
                    b = blur(_sum_sq(t), 1.0).clamp_min_(0)
                    ts_all[s_gl].append(t.half())
                    bs_all[s_gl].append(b.half())
        for s_gl in SIGS:
            self.tf[s_gl] = (torch.cat(ts_all[s_gl], 0), torch.cat(bs_all[s_gl], 0))
        self.flat_bank = self.bank_bin_t.reshape(self.M, -1)

    def diff_ocf(self, p: torch.Tensor, samp_pool: torch.Tensor) -> torch.Tensor:
        B = p.shape[0]
        K = samp_pool.shape[1]
        H = self.H
        BK = B * K
        p32 = F.avg_pool2d(p, 2)
        P_pad = F.pad(p32, (self.pad,) * 4)
        flat_idx = samp_pool.reshape(-1)
        sh = torch.zeros(BK, device=p.device)
        un = torch.zeros(BK, device=p.device)
        for s_gl in SIGS:
            pf = directional_fields(P_pad, s_gl)
            a = blur(_sum_sq(pf), 1.0).clamp_min(1e-12)
            pf_rep = pf.repeat_interleave(K, dim=0)
            a_rep = a.repeat_interleave(K, dim=0)
            tb, bb = self.tf[s_gl]
            t = tb[flat_idx].float()
            b = bb[flat_idx].float()
            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
            agreement = torch.zeros(BK, H, H, device=p.device)
            for y, x in OFFS:
                cross = blur((pf_rep * wide_t[..., y:y+H, x:x+H]).sum(dim=1), 1.0).clamp_min(0.0)
                den = a_rep * wide_b[..., y:y+H, x:x+H]
                cos2 = torch.where(den > 1e-12, cross.square() / den.clamp_min(1e-12), torch.zeros_like(cross))
                agreement = torch.maximum(agreement, cos2.clamp_max(1.0))
            shared = torch.minimum(a_rep, b) * agreement
            union = a_rep + b - shared
            sh = sh + shared.sum(dim=(-2, -1))
            un = un + union.sum(dim=(-2, -1))
        return (100.0 * sh / un.clamp_min(1e-12)).reshape(B, K)

    def optimize(
        self,
        sim_full: np.ndarray,
        T: float = 0.3,
        top_mask_k: int = 64,
        init_mode: str = "pmean",
        n_steps: int = 40,
        mc_k: int = 8,
        lr: float = 0.12,
        tv_w: float = 0.0,
        l1_w: float = 0.0,
        batch_rows: int = 64,
        seed: int = 42,
        init_from: np.ndarray | None = None,
    ) -> np.ndarray:
        N = sim_full.shape[0]
        out = np.zeros((N, 64, 64), dtype=np.float32)
        s_t = torch.as_tensor(sim_full, dtype=torch.float32, device=self.device)
        if top_mask_k is not None and top_mask_k < self.M:
            tv, _ = torch.topk(s_t, k=top_mask_k, dim=1)
            s_t = torch.where(s_t >= tv[:, -1:], s_t, torch.full_like(s_t, -1e9))
        P_all = torch.softmax(s_t / max(T, 1e-6), dim=1)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        for b0 in range(0, N, batch_rows):
            b1 = min(b0 + batch_rows, N)
            Pb = P_all[b0:b1]
            if init_from is not None:
                init = torch.as_tensor(np.clip(init_from[b0:b1], 0.02, 0.98), dtype=torch.float32, device=self.device)
            elif init_mode == "pmean":
                init = (Pb @ self.flat_bank).reshape(-1, 64, 64).clamp(0.05, 0.95)
            else:
                init = self.bank_bin_t[Pb.argmax(dim=1)].clone()
            P_var = init.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([P_var], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)
            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                samp = torch.multinomial(Pb, num_samples=mc_k, replacement=True, generator=gen)
                sc = self.diff_ocf(P_var, samp)
                loss = -sc.mean()
                if tv_w > 0:
                    dy = (P_var[:, 1:, :] - P_var[:, :-1, :]).square().mean()
                    dx = (P_var[:, :, 1:] - P_var[:, :, :-1]).square().mean()
                    loss = loss + tv_w * (dy + dx)
                if l1_w != 0:
                    loss = loss + l1_w * P_var.mean()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    P_var.clamp_(0.0, 1.0)
                sched.step()
            out[b0:b1] = P_var.detach().cpu().numpy()
        return out
