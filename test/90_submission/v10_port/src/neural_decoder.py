"""Family C (Orthogonal Nonlinear Discriminative Paradigm): Spatiotemporal Neural-to-Visual Contrastive Decoder.

Captures nonlinear neural coding that NO homoscedastic Gaussian encoding model can access:
- Fine 10ms temporal dynamics across 10-250ms (natively seeing 10-35ms pre-evoked brain state + 35-250ms evoked response!)
- Exact per-unit first-spike inverse-latency exp(-(t_first - 35)/40)
- Exact per-unit ISI burst count (ISI <= 10ms)
- Multi-neuron nonlinear spatiotemporal coincidences via 1D Dilated ResNet + Multi-Query Temporal Attention
- Unit-dropout (15%) for native cross-day robustness (Task 2!)
- Full-bank Symmetric InfoNCE against compact Visual Tower (zero-shot unseen-character generalization for Task 1!)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_catalog,
    load_npz,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)
from v1_encoder import ResBlock2D, build_image_inputs, shift_image_batch
from session_adapt import detect_train_sess_unit_mask

OOF_DIR = Path("/data/siclink/work/oof_ll")


def extract_fine_spike_tensors(d: dict, n_units: int, sr: int = 30000) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-trial (1) 24 x 10ms counts across [10..250ms] and (2) [inv_latency, burst_count] per unit."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)

    # 1) 24 bins of 10ms from 10ms to 250ms
    edges = np.linspace(10.0, 250.0, 25)
    b_idx = np.searchsorted(edges, t_ms, side="right") - 1
    valid = (b_idx >= 0) & (b_idx < 24)
    flat = (trial_idx[valid] * n_units + u_idx[valid]) * 24 + b_idx[valid]
    bins24 = np.bincount(flat, minlength=n_trials * n_units * 24).reshape(n_trials, n_units, 24).astype(np.float32)
    bins24 = np.sqrt(bins24 + 0.375)

    # 2) First-spike inverse-latency in [35, 250]ms & ISI <= 10ms burst count
    m = (t_ms >= 35.0) & (t_ms < 250.0)
    tr, ui, tm = trial_idx[m], u_idx[m], t_ms[m]
    key = tr * n_units + ui
    order = np.lexsort((tm, key))
    key_s, tm_s = key[order], tm[order]

    inv_lat = np.zeros(n_trials * n_units, dtype=np.float32)
    burst_cnt = np.zeros(n_trials * n_units, dtype=np.float32)
    if len(key_s) > 0:
        first_m = np.empty(len(key_s), dtype=bool)
        first_m[0] = True
        first_m[1:] = key_s[1:] != key_s[:-1]
        inv_lat[key_s[first_m]] = np.exp(-(tm_s[first_m] - 35.0) / 40.0)

        same = key_s[1:] == key_s[:-1]
        is_b = same & ((tm_s[1:] - tm_s[:-1]) <= 10.0)
        if is_b.any():
            burst_cnt = np.bincount(key_s[1:][is_b], minlength=n_trials * n_units).astype(np.float32)

    aux = np.stack([inv_lat.reshape(n_trials, n_units), np.sqrt(burst_cnt.reshape(n_trials, n_units) + 0.375)], axis=-1)
    return bins24, aux.astype(np.float32)


def load_mouse_fine_train(mouse: str) -> Tuple[np.ndarray, np.ndarray, int]:
    """Cached (4_sess, 2748, 4_rep, U, 24) and (4_sess, 2748, 4_rep, U, 2)."""
    cf = CACHE_DIR / f"train_fine24_{mouse}.npz"
    if cf.exists():
        with np.load(cf, allow_pickle=False) as z:
            return z["bins24"], z["aux"], int(z["n_units"])
    cat = load_catalog()
    blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse], key=lambda x: x["session"])
    U = blocks[0]["n_units"]
    b_s, a_s = [], []
    for b in blocks:
        d = load_npz(b["path"])
        b24, aux = extract_fine_spike_tensors(d, U)
        arr_b = np.zeros((N_CHARS_TRAIN, 4, U, 24), dtype=np.float32)
        arr_a = np.zeros((N_CHARS_TRAIN, 4, U, 2), dtype=np.float32)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            r = cnt[c]
            arr_b[c, r] = b24[i]
            arr_a[c, r] = aux[i]
            cnt[c] += 1
        b_s.append(arr_b)
        a_s.append(arr_a)
    bins24 = np.stack(b_s, axis=0)
    aux_all = np.stack(a_s, axis=0)
    np.savez(cf, bins24=bins24, aux=aux_all, n_units=U)
    return bins24, aux_all, U


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class NeuralVisualContrastiveNet(nn.Module):
    """Compact Dual-Tower Spatiotemporal Neural-to-Visual Contrastive Model."""

    def __init__(self, n_units: int, n_sessions: int, emb_dim: int = 256, unit_drop: float = 0.15, in_ch: int = 1):
        super().__init__()
        self.n_units = n_units
        self.n_sessions = n_sessions
        self.emb_dim = emb_dim
        self.in_ch = in_ch
        self.unit_drop = unit_drop

        # Lightweight per-session FiLM calibration on input units (strongly regularized toward 1, 0)
        self.sess_scale = nn.Parameter(torch.ones(n_sessions, n_units, 1))
        self.sess_shift = nn.Parameter(torch.zeros(n_sessions, n_units, 1))

        # Temporal neural tower: (N, U, 24) -> 256-dim visual embedding
        self.t_stem = nn.Sequential(
            nn.Conv1d(n_units, 256, 5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        self.t_blocks = nn.Sequential(
            ResBlock1D(256, dilation=1, dropout=0.15),
            ResBlock1D(256, dilation=2, dropout=0.15),
        )
        # 4 learned temporal attention queries (onset, peak, sustained, pre-contrast!)
        self.t_attn = nn.Conv1d(256, 4, 1)
        # Latency + burst branch: (N, 2*U) -> 128
        self.aux_proj = nn.Sequential(
            nn.Linear(2 * n_units, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.n_head = nn.Sequential(
            nn.Linear(4 * 256 + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, emb_dim),
        )

        # Compact visual tower: (N, in_ch, 64, 64) -> 256-dim visual embedding
        self.v_core = nn.Sequential(
            nn.Conv2d(in_ch, 32, 7, stride=2, padding=3, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2, bias=False),  # 16x16
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            ResBlock2D(64),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            ResBlock2D(96),
            nn.AdaptiveAvgPool2d((4, 4)),  # 96 * 16 = 1536
        )
        self.v_head = nn.Sequential(
            nn.Linear(96 * 16, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_neural(self, b24: torch.Tensor, aux: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        # b24: (N, U, 24), aux: (N, U, 2)
        if sess_idx is not None:
            b24 = b24 * self.sess_scale[sess_idx][None] + self.sess_shift[sess_idx][None]
            aux = aux * self.sess_scale[sess_idx][None] + self.sess_shift[sess_idx][None]
        if self.training and self.unit_drop > 0:
            # Structured unit-level dropout (teaches cross-day unit loss robustness!)
            keep = (torch.rand(b24.shape[0], self.n_units, 1, device=b24.device) >= self.unit_drop).float() / (1.0 - self.unit_drop)
            b24 = b24 * keep
            aux = aux * keep
            b24 = b24 + 0.10 * torch.randn_like(b24)
        h = self.t_blocks(self.t_stem(b24))  # (N, 256, 24)
        w = torch.softmax(self.t_attn(h), dim=-1)  # (N, 4, 24)
        pooled = torch.einsum("nct,nqt->nqc", h, w).flatten(1)  # (N, 1024)
        ha = self.aux_proj(aux.flatten(1))  # (N, 128)
        z = self.n_head(torch.cat([pooled, ha], dim=1))
        return F.normalize(z, dim=-1)

    def encode_visual(self, imgs: torch.Tensor) -> torch.Tensor:
        h = self.v_core(imgs).flatten(1)
        return F.normalize(self.v_head(h), dim=-1)

    def reg_loss(self) -> torch.Tensor:
        return 2.0 * ((self.sess_scale - 1.0).square().mean() + self.sess_shift.square().mean())


def train_contrastive_decoder(
    img_inputs: np.ndarray,
    B24_list: List[np.ndarray],
    Aux_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    n_units: int,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    sess_unit_mask: Optional[np.ndarray] = None,
    use_ema: bool = False,
    seed: int = 0,
    device: str = "cuda:0",
) -> NeuralVisualContrastiveNet:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_sess = len(B24_list)
    N_tr = len(train_char_idx)
    in_ch = img_inputs.shape[1]

    model = NeuralVisualContrastiveNet(n_units=n_units, n_sessions=n_sess, emb_dim=256, unit_drop=0.15, in_ch=in_ch).to(device)
    imgs0 = torch.as_tensor(img_inputs[train_char_idx], dtype=torch.float32, device=device)
    imgs_pad = F.pad(imgs0, (1, 1, 1, 1))
    del imgs0

    B_t = torch.stack([torch.as_tensor(x[train_char_idx], dtype=torch.float32, device=device) for x in B24_list], dim=0)  # (S, N_tr, R, U, 24)
    A_t = torch.stack([torch.as_tensor(x[train_char_idx], dtype=torch.float32, device=device) for x in Aux_list], dim=0)  # (S, N_tr, R, U, 2)
    mask_t = (
        torch.as_tensor(sess_unit_mask, dtype=torch.float32, device=device)[:, None, :, None]
        if sess_unit_mask is not None else None
    )
    n_reps = B_t.shape[2]

    steps_per_epoch = max(1, (N_tr + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.15)

    ema_params = None
    ema_start_ep = int(epochs * 0.55)
    ema_decay = 0.992
    ar_all = torch.arange(N_tr, device=device)
    H, W = img_inputs.shape[2], img_inputs.shape[3]

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            opt.zero_grad(set_to_none=True)

            # Encode full bank of visual characters with random +/-1px shift (low-VRAM strided view!)
            oy = torch.randint(0, 3, (N_tr,), device=device)
            ox = torch.randint(0, 3, (N_tr,), device=device)
            views = imgs_pad.unfold(2, H, 1).unfold(3, W, 1).permute(0, 2, 3, 1, 4, 5)
            all_imgs_sh = views[ar_all, oy, ox].contiguous()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # Encode visual bank in chunks of 1024 to stay strictly <= 1.5 GB VRAM even with 9-ch Gabor!
                z_chunks = [model.encode_visual(all_imgs_sh[s0:s0 + 1024]) for s0 in range(0, N_tr, 1024)]
                Z_bank = torch.cat(z_chunks, dim=0)  # (N_tr, 256)
                scale = model.logit_scale.exp().clamp(max=50.0)
                loss_ce = 0.0
                for s in range(n_sess):
                    # Mix single-trial (60%) and 2-trial-mean (40%) so tower works on BOTH T3 (1tr) and T1/T2 (multi-tr)!
                    if torch.rand(1).item() < 0.60:
                        r1 = torch.randint(0, n_reps, (B_sz,), device=device)
                        xb = B_t[s, idx, r1]
                        xa = A_t[s, idx, r1]
                    else:
                        r1 = torch.randint(0, n_reps, (B_sz,), device=device)
                        r2 = torch.randint(0, n_reps, (B_sz,), device=device)
                        xb = 0.5 * (B_t[s, idx, r1] + B_t[s, idx, r2])
                        xa = 0.5 * (A_t[s, idx, r1] + A_t[s, idx, r2])
                    if mask_t is not None:
                        xb = xb * mask_t[s]
                        xa = xa * mask_t[s]
                    # Randomly drop sess_idx 30% of the time so day-invariant readout stays rock-solid for Task 2!
                    si = None if torch.rand(1).item() < 0.30 else s
                    zn = model.encode_neural(xb, xa, sess_idx=si)  # (B_sz, 256)
                    logits = scale * (zn @ Z_bank.T)  # (B_sz, N_tr)
                    loss_ce = loss_ce + F.cross_entropy(logits, idx)
                loss = loss_ce / n_sess + model.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if use_ema and ep >= ema_start_ep:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

    if use_ema and ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
        model.train()
        with torch.no_grad():
            for s0 in range(0, N_tr, 512):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.encode_visual(imgs_pad[s0:s0 + 512, :, 1:-1, 1:-1])
                    for s in range(n_sess):
                        xb = B_t[s, s0:s0 + 512, 0]
                        xa = A_t[s, s0:s0 + 512, 0]
                        if mask_t is not None:
                            xb = xb * mask_t[s]
                            xa = xa * mask_t[s]
                        _ = model.encode_neural(xb, xa, sess_idx=None)
    model.eval()
    del imgs_pad, B_t, A_t
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def score_contrastive_block(
    models: List[NeuralVisualContrastiveNet],
    img_inputs_cand: np.ndarray,
    b24_query: np.ndarray,
    aux_query: np.ndarray,
    sess_idx: Optional[int] = None,
    global_shift: Tuple[int, int] = (0, 0),
    device: str = "cuda:0",
) -> np.ndarray:
    """Compute ensemble log-odds score matrix (N_query, M_cand).

    b24_query: (N_query, K_trials, U, 24) or (N_query, U, 24)
    Per-trial neural embeddings are averaged & normalized across K_trials (outlier-robust!).
    """
    if b24_query.ndim == 3:
        b24_query = b24_query[:, None]
        aux_query = aux_query[:, None]
    N, K, U, T = b24_query.shape
    M = len(img_inputs_cand)
    gy, gx = global_shift
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    imgs0 = torch.as_tensor(img_inputs_cand, dtype=torch.float32, device=device)

    ll_acc = np.zeros((N, M), dtype=np.float64)
    for m in models:
        m.eval()
        # 9-shift visual TTA
        z_v = torch.zeros((M, 256), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(imgs0, gy + dy, gx + dx)
            for s in range(0, M, 512):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_v[s:s+512] += m.encode_visual(xb[s:s+512]).float()
        z_v = F.normalize(z_v, dim=-1)

        # Per-trial neural encoding + BOTH individual-trial embedding pooling AND mean-trial encoding!
        z_n_trials = torch.zeros((N, 256), dtype=torch.float32, device=device)
        for k in range(K):
            for s in range(0, N, 512):
                bt = torch.as_tensor(b24_query[s:s+512, k], dtype=torch.float32, device=device)
                at = torch.as_tensor(aux_query[s:s+512, k], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_n_trials[s:s+512] += m.encode_neural(bt, at, sess_idx=sess_idx).float()
        z_n_trials = F.normalize(z_n_trials, dim=-1)
        if K > 1:
            # Also encode trial-averaged input (boosts SNR for K=4 / K=20!)
            z_n_mean = torch.zeros((N, 256), dtype=torch.float32, device=device)
            b_m = b24_query.mean(axis=1)
            a_m = aux_query.mean(axis=1)
            for s in range(0, N, 512):
                bt = torch.as_tensor(b_m[s:s+512], dtype=torch.float32, device=device)
                at = torch.as_tensor(a_m[s:s+512], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_n_mean[s:s+512] = m.encode_neural(bt, at, sess_idx=sess_idx).float()
            z_n = F.normalize(0.5 * z_n_trials + 0.5 * F.normalize(z_n_mean, dim=-1), dim=-1)
        else:
            z_n = z_n_trials

        scale = float(m.logit_scale.exp().clamp(max=50.0).item())
        logits = (scale * (z_n @ z_v.T)).cpu().numpy()
        ll_acc += logits / len(models)
    return ll_acc.astype(np.float32)


@torch.inference_mode()
def extract_contrastive_embeddings(
    models: List[NeuralVisualContrastiveNet],
    img_inputs_cand: np.ndarray,
    b24_query: np.ndarray,
    aux_query: np.ndarray,
    sess_idx: Optional[int] = None,
    global_shift: Tuple[int, int] = (0, 0),
    device: str = "cuda:0",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """Extract per-model normalized (Z_v (M, D), Z_n (N, D), logit_scale) for fast EM embedding adaptation."""
    if b24_query.ndim == 3:
        b24_query = b24_query[:, None]
        aux_query = aux_query[:, None]
    N, K, U, T = b24_query.shape
    M = len(img_inputs_cand)
    gy, gx = global_shift
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    imgs0 = torch.as_tensor(img_inputs_cand, dtype=torch.float32, device=device)

    zv_list, zn_list, sc_list = [], [], []
    for m in models:
        m.eval()
        emb_dim = getattr(m, "emb_dim", 256)
        z_v = torch.zeros((M, emb_dim), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(imgs0, gy + dy, gx + dx)
            for s in range(0, M, 512):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_v[s:s + 512] += m.encode_visual(xb[s:s + 512]).float()
        z_v = F.normalize(z_v, dim=-1)

        z_n_trials = torch.zeros((N, emb_dim), dtype=torch.float32, device=device)
        for k in range(K):
            for s in range(0, N, 512):
                bt = torch.as_tensor(b24_query[s:s + 512, k], dtype=torch.float32, device=device)
                at = torch.as_tensor(aux_query[s:s + 512, k], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_n_trials[s:s + 512] += m.encode_neural(bt, at, sess_idx=sess_idx).float()
        z_n_trials = F.normalize(z_n_trials, dim=-1)
        if K > 1:
            z_n_mean = torch.zeros((N, emb_dim), dtype=torch.float32, device=device)
            b_m = b24_query.mean(axis=1)
            a_m = aux_query.mean(axis=1)
            for s in range(0, N, 512):
                bt = torch.as_tensor(b_m[s:s + 512], dtype=torch.float32, device=device)
                at = torch.as_tensor(a_m[s:s + 512], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_n_mean[s:s + 512] = m.encode_neural(bt, at, sess_idx=sess_idx).float()
            z_n = F.normalize(0.5 * z_n_trials + 0.5 * F.normalize(z_n_mean, dim=-1), dim=-1)
        else:
            z_n = z_n_trials

        zv_list.append(z_v.cpu().numpy().astype(np.float32))
        zn_list.append(z_n.cpu().numpy().astype(np.float32))
        sc_list.append(float(m.logit_scale.exp().clamp(max=50.0).item()))
    return zv_list, zn_list, sc_list


def adapt_contrastive_embeddings_from_posterior(
    zv_list: List[np.ndarray],
    zn_list: List[np.ndarray],
    sc_list: List[float],
    P_soft: np.ndarray,
    mode: str = "procrustes",
    lam: float = 150.0,
) -> np.ndarray:
    """Lightweight closed-form regularized embedding adaptation for Family C during Task 2 EM!

    - mode='procrustes': exact regularized orthogonal Procrustes R = U @ Vt of (Z_n^T (P Z_v) + lam * I).
      Norm-preserving, shrinks smoothly to Identity I under noise/SwapGuard!
    - mode='ridge': ridge-shrunk linear map W = (Z_n^T Z_n + lam * I)^{-1} (Z_n^T (P Z_v) + lam * I), then L2-normalized.
    """
    N, M = P_soft.shape
    P64 = P_soft.astype(np.float64)
    ll_acc = np.zeros((N, M), dtype=np.float64)
    for zv, zn, sc in zip(zv_list, zn_list, sc_list):
        Zv64 = zv.astype(np.float64)
        Zn64 = zn.astype(np.float64)
        D_e = Zv64.shape[1]
        Z_tgt = P64 @ Zv64  # (N, D_e)
        cross = Zn64.T @ Z_tgt + float(lam) * np.eye(D_e, dtype=np.float64)
        if mode == "procrustes":
            U_s, _, Vt_s = np.linalg.svd(cross, full_matrices=False)
            R = U_s @ Vt_s
            Zn_ad = Zn64 @ R
        elif mode == "ridge":
            W = np.linalg.solve(Zn64.T @ Zn64 + float(lam) * np.eye(D_e, dtype=np.float64), cross)
            Zn_ad = Zn64 @ W
        else:
            Zn_ad = Zn64
        Zn_ad = Zn_ad / np.maximum(np.linalg.norm(Zn_ad, axis=1, keepdims=True), 1e-8)
        ll_acc += (sc * (Zn_ad @ Zv64.T)) / len(zv_list)
    return ll_acc.astype(np.float32)


def run_contrastive_bench(
    tag: str = "F3_contrastive_fine24",
    n_seeds: int = 2,
    epochs: int = 80,
    use_gabor: bool = False,
    mask_anom: bool = False,
    use_ema: bool = False,
    all4: bool = False,
    device: str = "cuda:0",
):
    t0 = time.time()
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    img_inputs = build_image_inputs(pics_u8, use_gabor=use_gabor, gabor_scales=(2 if use_gabor else 1))
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    all_chars = np.arange(N_CHARS_TRAIN)
    gt_340 = np.arange(len(unseen_idx))
    eval_sessions = [0, 1, 2, 3] if all4 else [2, 3]

    save_dir = OOF_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    summary = {"tag": tag, "use_gabor": use_gabor, "mask_anom": mask_anom, "use_ema": use_ema, "all4": all4, "cells": {}}

    for mouse in ["mice1", "mice2"]:
        b24_raw, aux_raw, U = load_mouse_fine_train(mouse)
        # Recover raw spike counts from Anscombe for unsupervised anomalous (session, unit) detection!
        b24_cnt = np.maximum(b24_raw.astype(np.float64) ** 2 - 0.375, 0.0).astype(np.float32)
        b24_z = np.stack([zscore_session(b24_raw[s])[0] for s in range(4)], axis=0)
        aux_z = np.stack([zscore_session(aux_raw[s])[0] for s in range(4)], axis=0)
        su_full = detect_train_sess_unit_mask([b24_cnt[s] for s in range(4)], ratio_thresh=4.0) if mask_anom else None

        # ---- TASK 1: Unseen 340 ----
        ms1 = [
            train_contrastive_decoder(
                img_inputs, [b24_z[s] for s in range(4)], [aux_z[s] for s in range(4)],
                seen_idx, U, epochs=epochs, sess_unit_mask=su_full, use_ema=use_ema, seed=400 + sd, device=device,
            )
            for sd in range(n_seeds)
        ]
        ll_t1 = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
        for s in range(4):
            ll_s = score_contrastive_block(ms1, img_inputs[unseen_idx], b24_z[s, unseen_idx], aux_z[s, unseen_idx], sess_idx=s, device=device)
            np.save(save_dir / f"ll_T1_{mouse}_s{s+1}.npy", ll_s.astype(np.float32))
            ll_t1 += ll_s
        for m in ms1:
            del m
        torch.cuda.empty_cache()
        r1 = eval_ll_with_swapguard(ll_t1, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device, eval_ocf=True)
        np.save(save_dir / f"ll_T1_{mouse}.npy", ll_t1.astype(np.float32))
        print(f"  [{mouse} CONTR T1-Unseen340] MI={r1['MI_bits']:.3f}b Top1={r1['Top1_raw']:.1f}%->{r1['Top1_sink']:.1f}% OCF={r1['OCF_mbr']:.2f} (dSG={r1['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T1_{mouse}"] = r1

        # ---- TASK 2: LOSO (s1..s4 if all4 else s3..s4) ----
        t2_res = []
        for val_s in eval_sessions:
            tr_ss = [s for s in range(4) if s != val_s]
            su_2 = detect_train_sess_unit_mask([b24_cnt[s] for s in tr_ss], ratio_thresh=4.0) if mask_anom else None
            ms2 = [
                train_contrastive_decoder(
                    img_inputs, [b24_z[s] for s in tr_ss], [aux_z[s] for s in tr_ss],
                    all_chars, U, epochs=epochs, sess_unit_mask=su_2, use_ema=use_ema, seed=500 + val_s * 10 + sd, device=device,
                )
                for sd in range(n_seeds)
            ]
            ll_t2 = score_contrastive_block(ms2, img_inputs, b24_z[val_s], aux_z[val_s], sess_idx=None, device=device)
            # Also save LOSO models when all4=True so 8-fold 7-view Joint EM verification can test C embedding adaptation!
            if all4:
                for sd, m in enumerate(ms2):
                    torch.save({
                        "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                        "n_units": U, "n_sessions": len(tr_ss), "emb_dim": 256, "in_ch": img_inputs.shape[1],
                    }, save_dir / f"loso_T2_{mouse}_s{val_s+1}_seed_{sd}.pt")
            for m in ms2:
                del m
            torch.cuda.empty_cache()
            np.save(save_dir / f"ll_T2_{mouse}_s{val_s+1}.npy", ll_t2.astype(np.float32))
            rf = eval_ll_with_swapguard(ll_t2, all_chars, bin_pics, O_mat, sink_temp=1.5, device=device, eval_ocf=True)
            t2_res.append(rf)
            print(f"  [{mouse} CONTR T2 s{val_s+1}]     MI={rf['MI_bits']:.3f}b Top1={rf['Top1_raw']:.1f}%->{rf['Top1_sink']:.1f}% OCF={rf['OCF_mbr']:.2f} (dSG={rf['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T2_{mouse}"] = {k: float(np.mean([r[k] for r in t2_res])) for k in t2_res[0]}

        # ---- TASK 3: 1-trial rep=3 on (s1..s4 if all4 else s3..s4) ----
        b_tr3, b_te3, a_tr3, a_te3 = [], [], [], []
        for s in range(4):
            bz, bmu, bsd = zscore_session(b24_raw[s, :, :3])
            az, amu, asd = zscore_session(aux_raw[s, :, :3])
            b_tr3.append(bz)
            b_te3.append(((b24_raw[s, :, 3:4] - bmu) / bsd).astype(np.float32))
            a_tr3.append(az)
            a_te3.append(((aux_raw[s, :, 3:4] - amu) / asd).astype(np.float32))
        su_3 = detect_train_sess_unit_mask([b24_cnt[s, :, :3] for s in range(4)], ratio_thresh=4.0) if mask_anom else None
        ms3 = [
            train_contrastive_decoder(
                img_inputs, b_tr3, a_tr3, all_chars, U, epochs=epochs,
                sess_unit_mask=su_3, use_ema=use_ema, seed=600 + sd, device=device,
            )
            for sd in range(n_seeds)
        ]
        t3_res = []
        for s in eval_sessions:
            ll_t3 = score_contrastive_block(ms3, img_inputs, b_te3[s], a_te3[s], sess_idx=s, device=device)
            np.save(save_dir / f"ll_T3_{mouse}_s{s+1}.npy", ll_t3.astype(np.float32))
            rf = eval_ll_with_swapguard(ll_t3, all_chars, bin_pics, O_mat, sink_temp=1.5, device=device, eval_ocf=True)
            t3_res.append(rf)
            print(f"  [{mouse} CONTR T3 s{s+1}]     MI={rf['MI_bits']:.3f}b Top1={rf['Top1_raw']:.1f}%->{rf['Top1_sink']:.1f}% OCF={rf['OCF_mbr']:.2f} (dSG={rf['Delta_SwapGuard']:+.2f})", flush=True)
        for m in ms3:
            del m
        torch.cuda.empty_cache()
        summary["cells"][f"T3_{mouse}"] = {k: float(np.mean([r[k] for r in t3_res])) for k in t3_res[0]}

    c = summary["cells"]
    s1 = 0.5 * (c["T1_mice1"]["OCF_mbr"] + c["T1_mice2"]["OCF_mbr"])
    s2 = 0.5 * (c["T2_mice1"]["OCF_mbr"] + c["T2_mice2"]["OCF_mbr"])
    s3 = 0.5 * (c["T3_mice1"]["OCF_mbr"] + c["T3_mice2"]["OCF_mbr"])
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> CONTRASTIVE SUMMARY [{tag}] ({time.time()-t0:.1f}s): S1={s1:.2f} | S2={s2:.2f} | S3={s3:.2f} | 6-CELL OCF={(s1+s2+s3)/3:.3f} <<<", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="F3_contrastive_fine24")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--gabor", action="store_true")
    ap.add_argument("--mask-anom", action="store_true")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--all4", action="store_true")
    args = ap.parse_args()
    run_contrastive_bench(
        tag=args.tag, n_seeds=args.seeds, epochs=args.epochs,
        use_gabor=args.gabor, mask_anom=args.mask_anom, use_ema=args.ema, all4=args.all4,
    )
