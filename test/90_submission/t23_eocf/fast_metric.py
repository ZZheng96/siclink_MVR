"""Fast surrogate OCF scorer matching official matched_energy (directional fields soft-IoU) without 60-iter flow.

Target fields/b_energy are precomputed ONCE for the 2748 train binary glyphs from official src.ocf.ocf_cuda.
All CUDA work must be inside caller's gpu_session(). Score of 2748 gray images takes ~0.2-0.5s GPU.
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(r"D:\WORK\siclink")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import src
assert str(src.__file__).startswith(str(REPO / "src")), src.__file__

from src.ocf.ocf_cuda import directional_fields, blur, sum_directions

PICS_PATH = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset" / "train" / "pictures.npz"
SIGMAS = (1, 2, 4)
OFFSETS = [(1 - dy, 1 - dx) for dy, dx in product((-1, 0, 1), repeat=2)]


class SurrogateScorer:
    def __init__(self, bank_bin: np.ndarray | None = None, pad: int = 24, device: str = "cuda:0"):
        if bank_bin is None:
            with np.load(PICS_PATH, allow_pickle=False) as z:
                bank_bin = (z["images"] >= 128).astype(np.float32)
        self.bank_bin = bank_bin.astype(np.float32)
        self.pad = pad
        self.H = 64 + 2 * pad
        self.device = device
        M = len(self.bank_bin)
        self.t_fields = {s: torch.empty((M, 4, self.H, self.H), dtype=torch.float16, device=device) for s in SIGMAS}
        self.b_energy = {s: torch.empty((M, self.H, self.H), dtype=torch.float16, device=device) for s in SIGMAS}
        with torch.no_grad():
            for s0 in range(0, M, 256):
                s1 = min(s0 + 256, M)
                chunk = torch.as_tensor(self.bank_bin[s0:s1], dtype=torch.float32, device=device)
                P_pad = F.pad(chunk, (pad,) * 4)
                for sig in SIGMAS:
                    tf = directional_fields(P_pad, sig)
                    bf = blur(sum_directions(tf * tf), 2).clamp_min(0.0)
                    self.t_fields[sig][s0:s1] = tf.half()
                    self.b_energy[sig][s0:s1] = bf.half()

    @torch.no_grad()
    def score_gray(self, p01: np.ndarray | torch.Tensor, t_idx: np.ndarray) -> np.ndarray:
        """p01: (N,64,64) in [0,1]; t_idx: (N,) target glyph indices. Returns surrogate OCF (0..100)."""
        N = len(p01)
        out = np.empty(N, dtype=np.float64)
        for b0 in range(0, N, 256):
            b1 = min(b0 + 256, N)
            p = torch.as_tensor(np.asarray(p01[b0:b1], dtype=np.float32), device=self.device) if isinstance(p01, np.ndarray) else p01[b0:b1]
            idx = torch.as_tensor(np.asarray(t_idx[b0:b1], dtype=np.int64), device=self.device)
            P_pad = F.pad(p, (self.pad,) * 4)
            sh = torch.zeros(b1 - b0, dtype=torch.float64, device=self.device)
            un = torch.zeros(b1 - b0, dtype=torch.float64, device=self.device)
            H = self.H
            for sig in SIGMAS:
                pf = directional_fields(P_pad, sig)
                a = blur(sum_directions(pf.square()), 2).clamp_min(0.0)
                t = self.t_fields[sig].index_select(0, idx).float()
                b = self.b_energy[sig].index_select(0, idx).float()
                wide_t = F.pad(t, (1,) * 4)
                wide_b = F.pad(b, (1,) * 4)
                agreement = torch.zeros_like(a)
                for y, x in OFFSETS:
                    shifted_t = wide_t[..., y:y + H, x:x + H]
                    shifted_b = wide_b[..., y:y + H, x:x + H]
                    cross = blur(sum_directions(pf * shifted_t), 2)
                    den = a * shifted_b
                    cos2 = torch.where(den > 0, cross.clamp_min(0).square() / den.clamp_min(1e-20), torch.zeros_like(den))
                    agreement = torch.maximum(agreement, cos2.clamp_max(1.0))
                shared = torch.minimum(a, b) * agreement
                total = a + b - shared
                sh += shared.sum((-2, -1), dtype=torch.float64)
                un += total.sum((-2, -1), dtype=torch.float64)
            sc = torch.where(un > 0, 100.0 * sh / un.clamp_min(1e-20), torch.full_like(un, 100.0))
            out[b0:b1] = sc.cpu().numpy()
        return out
