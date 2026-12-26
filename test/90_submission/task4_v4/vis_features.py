"""Clean multi-scale V1 / OCF visual feature extractors (pure PyTorch, GPU) for Task 4."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from full_eocf import fast_blur, fast_directional_fields


def sum_sq(t: torch.Tensor) -> torch.Tensor:
    return t[:, 0] ** 2 + t[:, 1] ** 2 + t[:, 2] ** 2 + t[:, 3] ** 2


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    rad = int(math.ceil(3.0 * sigma))
    c = torch.arange(-rad, rad + 1, dtype=torch.float32, device=x.device)
    g = torch.exp(-0.5 * (c / sigma) ** 2)
    g = g / g.sum()
    x = F.conv2d(x, g[None, None, :, None], padding=(rad, 0))
    x = F.conv2d(x, g[None, None, None, :], padding=(0, rad))
    return x


def v1_features_raw(imgs_f32: torch.Tensor, device: str = "cuda:0") -> torch.Tensor:
    x = imgs_f32[:, None, :, :].to(device)
    kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32, device=x.device)[None, None]
    kyy = kxx.transpose(-1, -2).contiguous()
    kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32, device=x.device)[None, None]
    blocks = []
    for sig, pool in [(1.5, 4), (3.0, 4), (6.0, 8)]:
        b = _gauss(x, sig)
        blocks.append(F.avg_pool2d(b, pool).flatten(1))
    for sig, pool in [(1.2, 4), (2.2, 4), (4.0, 8)]:
        xs = _gauss(x, sig)
        dxx = F.conv2d(xs, kxx, padding=1)
        dyy = F.conv2d(xs, kyy, padding=1)
        dxy = F.conv2d(xs, kxy, padding=1)
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            d = c * c * dxx + s * s * dyy + 2.0 * c * s * dxy
            e = torch.sqrt(_gauss(d * d, 1.5).clamp_min(1e-6))
            blocks.append(F.avg_pool2d(e, pool).flatten(1))
            if sig <= 2.5:
                blocks.append(F.avg_pool2d(d, pool).flatten(1) * 0.5)
    return torch.cat(blocks, dim=1)


def _standardize_normalize(Fr: torch.Tensor, Fq: torch.Tensor):
    mu = Fr.mean(0, keepdim=True)
    sd = Fr.std(0, keepdim=True) + 1e-4
    Rn = F.normalize((Fr - mu) / sd, dim=1)
    Qn = F.normalize((Fq - mu) / sd, dim=1)
    return Rn, Qn


def build_v1_features(ref_bin: np.ndarray, qry_bin: np.ndarray, device: str = "cuda:0"):
    with torch.inference_mode():
        Fr = torch.cat([v1_features_raw(torch.as_tensor(ref_bin[s:s+512], dtype=torch.float32, device=device), device) for s in range(0, len(ref_bin), 512)], dim=0)
        Fq = torch.cat([v1_features_raw(torch.as_tensor(qry_bin[s:s+512], dtype=torch.float32, device=device), device) for s in range(0, len(qry_bin), 512)], dim=0)
        Rn, Qn = _standardize_normalize(Fr, Fq)
        return Rn.cpu().numpy().astype(np.float32), Qn.cpu().numpy().astype(np.float32)


def build_ocf_phi(ref_bin: np.ndarray, qry_bin: np.ndarray, device: str = "cuda:0"):
    def compute(arr):
        out = []
        with torch.no_grad():
            for s in range(0, len(arr), 512):
                x = torch.as_tensor(arr[s:s+512], dtype=torch.float32, device=device)
                chs = []
                for sig in (1, 2, 4):
                    d = fast_directional_fields(x, sig)
                    e = fast_blur(sum_sq(d), 2)
                    chs.append(F.avg_pool2d(d, 4).flatten(1))
                    chs.append(F.avg_pool2d(e[:, None], 4).flatten(1))
                out.append(torch.cat(chs, dim=1))
        return torch.cat(out, dim=0)

    with torch.inference_mode():
        Fr = compute(ref_bin)
        Fq = compute(qry_bin)
        Rn, Qn = _standardize_normalize(Fr, Fq)
        return Rn.cpu().numpy().astype(np.float32), Qn.cpu().numpy().astype(np.float32)
