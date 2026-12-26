"""Full-resolution 64x64 Expected-OCF optimizer (verified separable-Gaussian OCF objective).

All candidate selection / reported scores are computed afterwards with 100% official src.ocf.score.
"""
from __future__ import annotations

import math
from itertools import product
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

_KERNEL_1D = {}


def _k1d(sigma: float, order: int, device) -> torch.Tensor:
    key = (sigma, order, str(device))
    if key not in _KERNEL_1D:
        # Force non-inference tensor creation even when called under torch.inference_mode() so
        # globally cached kernels can always be used in autograd backward passes later.
        with torch.inference_mode(False):
            rad = int(4 * sigma + 0.5)
            imp = np.zeros(2 * rad + 1, dtype=np.float64)
            imp[rad] = 1.0
            k = gaussian_filter1d(imp, sigma, order=order, mode="constant")[::-1].copy().astype(np.float32)
            _KERNEL_1D[key] = torch.as_tensor(k, dtype=torch.float32, device=device)
    return _KERNEL_1D[key]


def fast_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    squeeze = False
    if x.ndim == 3:
        x = x[:, None]
        squeeze = True
    C = x.shape[1]
    k = _k1d(sigma, 0, x.device)
    r = len(k) // 2
    y = F.conv2d(x, k.view(1, 1, -1, 1).expand(C, 1, -1, -1), padding=(r, 0), groups=C)
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(C, 1, -1, -1), padding=(0, r), groups=C)
    return y[:, 0] if squeeze else y


def _sep_deriv(image: torch.Tensor, sigma: float, dy: int, dx: int) -> torch.Tensor:
    x = image[:, None]
    ky = _k1d(sigma, dy, image.device)
    kx = _k1d(sigma, dx, image.device)
    ry, rx = len(ky) // 2, len(kx) // 2
    y = F.conv2d(x, ky.view(1, 1, -1, 1), padding=(ry, 0))
    y = F.conv2d(y, kx.view(1, 1, 1, -1), padding=(0, rx))
    return y[:, 0]


def fast_directional_fields(image: torch.Tensor, sigma: float) -> torch.Tensor:
    # image: (B, H, W) -> (B, 4, H, W)
    gxx = _sep_deriv(image, sigma, 0, 2)
    gyy = _sep_deriv(image, sigma, 2, 0)
    gxy = _sep_deriv(image, sigma, 1, 1)
    thetas = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4)
    return torch.stack([
        math.cos(th) ** 2 * gxx + math.sin(th) ** 2 * gyy + 2 * math.sin(th) * math.cos(th) * gxy
        for th in thetas
    ], dim=1)


def _sum_sq(t: torch.Tensor) -> torch.Tensor:
    return t[:, 0] ** 2 + t[:, 1] ** 2 + t[:, 2] ** 2 + t[:, 3] ** 2


class FullResEOCF:
    def __init__(self, pool_bin: np.ndarray, pad: int = 20, device: str = "cuda:0"):
        self.pad = pad
        self.H = 64 + 2 * pad
        self.device = device
        self.pool_bin = pool_bin.astype(np.float32)
        self.pool_bin_t = torch.as_tensor(self.pool_bin, dtype=torch.float32, device=device)
        self.M = len(self.pool_bin)
        self.flat_bank = self.pool_bin_t.reshape(self.M, -1)
        self.tfields = {}
        with torch.no_grad():
            P_pad = F.pad(self.pool_bin_t, (pad,) * 4)
            for sig in (1, 2, 4):
                ts, bs = [], []
                for s in range(0, self.M, 256):
                    t = fast_directional_fields(P_pad[s:s+256], sig)
                    b = fast_blur(_sum_sq(t), 2).clamp_min_(0)
                    ts.append(t.half())
                    bs.append(b.half())
                self.tfields[sig] = (torch.cat(ts, 0), torch.cat(bs, 0))
        self.offsets = [(1 - dy, 1 - dx) for dy, dx in product((-1, 0, 1), repeat=2)]

    def diff_ocf(self, p: torch.Tensor, samp: torch.Tensor) -> torch.Tensor:
        B, K = p.shape[0], samp.shape[1]
        H = self.H
        P_pad = F.pad(p, (self.pad,) * 4)
        flat = samp.reshape(-1)
        sh = torch.zeros(B * K, device=p.device)
        un = torch.zeros(B * K, device=p.device)
        for sig in (1, 2, 4):
            pf = fast_directional_fields(P_pad, sig)
            a = fast_blur(_sum_sq(pf), 2).clamp_min(1e-12)
            pf_rep = pf.repeat_interleave(K, dim=0)
            a_rep = a.repeat_interleave(K, dim=0)
            tb, bb = self.tfields[sig]
            t = tb[flat].float()
            b = bb[flat].float()
            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
            dots = torch.stack([(pf_rep * wide_t[..., y:y+H, x:x+H]).sum(dim=1) for y, x in self.offsets], dim=1)
            sbs = torch.stack([wide_b[..., y:y+H, x:x+H] for y, x in self.offsets], dim=1)
            cross = fast_blur(dots, 2).clamp_min(0.0)
            den = a_rep[:, None] * sbs
            cos2 = torch.where(den > 1e-12, cross.square() / den.clamp_min(1e-12), torch.zeros_like(cross))
            agreement = cos2.amax(dim=1).clamp_max(1.0)
            shared = torch.minimum(a_rep, b) * agreement
            union = a_rep + b - shared
            sh = sh + shared.sum(dim=(-2, -1))
            un = un + union.sum(dim=(-2, -1))
        return (100.0 * sh / un.clamp_min(1e-12)).reshape(B, K)

    def optimize(
        self,
        sim_pool: np.ndarray,
        T: float = 0.4,
        top_mask_k: int = 64,
        init_mode: str = "pmean",
        n_steps: int = 50,
        mc_k: int = 10,
        lr: float = 0.12,
        tv_w: float = 0.0,
        l1_w: float = 0.0,
        batch_rows: int = 32,
        seed: int = 42,
    ) -> np.ndarray:
        N = sim_pool.shape[0]
        out = np.zeros((N, 64, 64), dtype=np.float32)
        s_t = torch.as_tensor(sim_pool, dtype=torch.float32, device=self.device)
        if top_mask_k is not None and top_mask_k < self.M:
            tv, _ = torch.topk(s_t, k=top_mask_k, dim=1)
            s_t = torch.where(s_t >= tv[:, -1:], s_t, torch.full_like(s_t, -1e9))
        P_all = torch.softmax(s_t / max(T, 1e-6), dim=1)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        for b0 in range(0, N, batch_rows):
            b1 = min(b0 + batch_rows, N)
            Pb = P_all[b0:b1]
            if init_mode == "pmean":
                init = (Pb @ self.flat_bank).reshape(-1, 64, 64).clamp(0.05, 0.95)
            else:
                init = self.pool_bin_t[Pb.argmax(dim=1)].clone()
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
