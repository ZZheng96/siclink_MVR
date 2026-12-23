"""Clean-room forward V1 encoder implementing the public architecture disclosed by Bowen1314.

Architecture spec (from public post 767161):
- Input 64x64 gray /255 (with +/-1px random shift augmentation).
- Backbone conv9 -> conv7 -> avgpool2 -> conv5 -> conv5 -> avgpool2 => (64, 16, 16), BatchNorm + ELU.
- Per-unit spatial receptive-field mask (16x16) with per-session L2-pulled deltas (L2=3),
  rank-3 channel weights x shared 3 time-basis functions over 5 time bins (40..250 ms, 42ms each).
- Per-session gain/bias; noise covariance Sigma_a = 0.4*S + 0.6*diag(S).
- Features: counts in 5 x 42ms bins over 40..250 ms, Anscombe sqrt(c + 3/8), z-scored per session & unit-bin.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"D:\WORK\siclink")
DATA = ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset"


def extract_5bin_counts(npz_path: Path, nu: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Return per-trial Anscombe counts (n_trials, nu, 5), target, group_ptr."""
    z = np.load(npz_path, allow_pickle=False)
    sp = z["spike_samples"]
    ui = z["unit_index"]
    tp = z["trial_ptr"]
    gp = z["group_ptr"]
    nt = len(tp) - 1
    # only spikes in [40ms, 250ms) -> ticks [1200, 7500)
    mask = (sp >= 1200) & (sp < 7500)
    tid = np.repeat(np.arange(nt), np.diff(tp))[mask]
    tb = ((sp[mask] - 1200) // 252).clip(0, 4)  # 42 ms = 1260 ticks? 42ms*30=1260; (210ms/5=42ms -> 1260 ticks!)
    tb = ((sp[mask] - 1200) // 1260).clip(0, 4)
    out = np.zeros((nt, nu, 5), dtype=np.float32)
    np.add.at(out, (tid, ui[mask], tb), 1.0)
    ac = np.sqrt(out + 0.375).astype(np.float32)  # (nt, nu, 5)
    target = z["target"].astype(np.int64) if "target" in z.files else None
    return ac, target, gp.astype(np.int64), z["sample_ids"].astype(str)


def load_mouse_features(mouse: str, cache_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    nu = 134 if mouse == "mice1" else 78
    cache_file = cache_dir / f"{mouse}_5bin_anscombe.npz"
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        return {k: z[k] for k in z.files}
    tr_by_s = []
    for s in range(1, 5):
        ac, t, gp, _ = extract_5bin_counts(DATA / f"train/{mouse}/session{s}.npz", nu)
        # z-score per unit-bin over session trials
        mu = ac.reshape(-1, nu * 5).mean(0).reshape(1, nu, 5)
        sd = ac.reshape(-1, nu * 5).std(0).reshape(1, nu, 5) + 1e-6
        ac = (ac - mu) / sd
        order = np.argsort(t, kind="stable").reshape(2748, 4)
        tr_by_s.append(ac[order])  # (2748, 4, nu, 5)
    t2_ac, _, gp2, sids_t2 = extract_5bin_counts(DATA / f"test/task2/{mouse}/session5.npz", nu)
    mu2, sd2 = t2_ac.reshape(-1, nu * 5).mean(0).reshape(1, nu, 5), t2_ac.reshape(-1, nu * 5).std(0).reshape(1, nu, 5) + 1e-6
    ns2 = len(gp2) - 1
    t2_samp = (t2_ac[ np.concatenate([np.arange(gp2[i], gp2[i+1]) for i in range(ns2)]) ]).reshape(ns2, 4, nu, 5)
    # simpler exact slice grouping (gp2 stride is 4)
    t2_samp = t2_ac.reshape(ns2, 4, nu, 5)
    t2_samp = (t2_samp - mu2) / sd2

    t1_samp = []
    t1_sids = []
    t1_blocks = []
    for s in range(1, 5):
        ac1, _, gp1, sids1 = extract_5bin_counts(DATA / f"test/task1/{mouse}/session{s}.npz", nu)
        mu1, sd1 = ac1.reshape(-1, nu * 5).mean(0).reshape(1, nu, 5), ac1.reshape(-1, nu * 5).std(0).reshape(1, nu, 5) + 1e-6
        ac1 = (ac1 - mu1) / sd1
        ns1 = len(gp1) - 1
        arr = ac1.reshape(ns1, 20, nu, 5)  # stride 20
        t1_samp.append(arr)
        t1_sids.append(sids1)
        t1_blocks.append(s)

    t3_by_s = []
    t3_sids = []
    for s in range(1, 5):
        ac3, _, gp3, sids3 = extract_5bin_counts(DATA / f"test/task3/{mouse}/session{s}.npz", nu)
        mu3, sd3 = ac3.reshape(-1, nu * 5).mean(0).reshape(1, nu, 5), ac3.reshape(-1, nu * 5).std(0).reshape(1, nu, 5) + 1e-6
        ac3 = (ac3 - mu3) / sd3
        arr3 = ac3.reshape(len(gp3) - 1, 1, nu, 5)  # stride 1
        t3_by_s.append(arr3)
        t3_sids.append(sids3)

    res = {
        "train": np.stack(tr_by_s),  # (4, 2748, 4, nu, 5)
        "t2": t2_samp.astype(np.float32),  # (2748, 4, nu, 5)
        "t2_sids": sids_t2,
        "t1": np.stack(t1_samp),  # (4, 340, 20, nu, 5)
        "t1_sids": np.stack(t1_sids),
        "t3": np.stack(t3_by_s),  # (4, 2748, 1, nu, 5)
        "t3_sids": np.stack(t3_sids),
    }
    np.savez(cache_file, **res)
    return res


class BowenEncoder(nn.Module):
    def __init__(self, nu: int, n_sess: int, depth: int = 0, rank: int = 3, ntb: int = 3):
        super().__init__()
        self.nu, self.n_sess, self.ntb = nu, n_sess, ntb
        ch = 64
        self.conv1 = nn.Conv2d(1, ch, 9, padding=4, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.pool = nn.AvgPool2d(2, 2)
        self.conv3 = nn.Conv2d(ch, ch, 5, padding=2, bias=False)
        self.bn3 = nn.BatchNorm2d(ch)
        self.conv4 = nn.Conv2d(ch, ch, 5, padding=2, bias=False)
        self.bn4 = nn.BatchNorm2d(ch)
        self.res_blocks = nn.ModuleList([_ResBlock(ch) for _ in range(depth)])

        # shared spatial mask (U,16,16) + session deltas
        self.mask = nn.Parameter(torch.randn(nu, 16, 16) * 0.05)
        self.mask_delta = nn.Parameter(torch.zeros(n_sess, nu, 16, 16))
        # rank-3 channel weights per unit (U, rank, ch)
        self.w_ch = nn.Parameter(torch.randn(nu, rank, ch) * (1.0 / np.sqrt(ch)))
        # time basis (ntb, 5)
        self.tbasis = nn.Parameter(torch.randn(ntb, 5) * 0.5 + torch.eye(ntb, 5))
        self.tb_delta = nn.Parameter(torch.zeros(n_sess, ntb, 5))
        self.gain = nn.Parameter(torch.ones(n_sess, nu))
        self.bias = nn.Parameter(torch.zeros(n_sess, nu, 5))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.bn1(self.conv1(x)))
        h = F.elu(self.bn2(self.conv2(h)))
        h = self.pool(h)
        h = F.elu(self.bn3(self.conv3(h)))
        h = F.elu(self.bn4(self.conv4(h)))
        for rb in self.res_blocks:
            h = rb(h)
        h = self.pool(h)  # (B, 64, 16, 16)
        return h

    def readout_from_feat(self, f: torch.Tensor, sess_idx: int) -> torch.Tensor:
        # f: (B, ch, 256)
        m = (self.mask + self.mask_delta[sess_idx]).flatten(1)  # (U, 256)
        fm = torch.matmul(m.unsqueeze(0), f.transpose(1, 2))  # (B, U, ch)
        hr = torch.einsum("buc,urc->bur", fm, self.w_ch)  # (B, U, rank)
        tb = self.tbasis + self.tb_delta[sess_idx]  # (ntb, 5)
        out = torch.einsum("bur,rt->but", hr, tb)  # (B, U, 5)
        return self.gain[sess_idx][None, :, None] * out + self.bias[sess_idx][None, :, :]

    def forward(self, x: torch.Tensor, sess_idx: int = 0) -> torch.Tensor:
        f = self.features(x).flatten(2)
        return self.readout_from_feat(f, sess_idx)

    def forward_all_sessions(self, x: torch.Tensor) -> list[torch.Tensor]:
        f = self.features(x).flatten(2)
        return [self.readout_from_feat(f, s) for s in range(self.n_sess)]


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        return x + F.elu(self.b2(self.c2(F.elu(self.b1(self.c1(x))))))
