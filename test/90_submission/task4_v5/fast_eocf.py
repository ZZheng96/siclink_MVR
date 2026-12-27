"""Fast Expected-OCF synthesis on GPU using precomputed per-batch candidate stroke fields.

Self-contained separable-convolution Gaussian fields (identical kernels to official score).
All functions run on CUDA tensors and must be called inside gpu_session() by caller.
Each row's posterior and optimization depend ONLY on that row's sim vector and fixed public bank.
"""
from __future__ import annotations

import math
import time
from itertools import product
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

_KERNELS: dict = {}
ANG_TH = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4)
OFFSETS = [(1 - dy, 1 - dx) for dy, dx in product((-1, 0, 1), repeat=2)]


def _k1d(sigma: float, order: int, device) -> torch.Tensor:
    key = (float(sigma), int(order), str(device))
    if key not in _KERNELS:
        rad = int(4 * sigma + 0.5)
        imp = np.zeros(2 * rad + 1, dtype=np.float64)
        imp[rad] = 1.0
        k = gaussian_filter1d(imp, sigma, order=order, mode="constant")[::-1].copy().astype(np.float32)
        _KERNELS[key] = torch.as_tensor(k, dtype=torch.float32, device=device)
    return _KERNELS[key]


def fast_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    # x: (M, H, W) or (M, C, H, W)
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
    return torch.stack([
        math.cos(th) ** 2 * gxx + math.sin(th) ** 2 * gyy + 2 * math.sin(th) * math.cos(th) * gxy
        for th in ANG_TH
    ], dim=1)


class BatchBankFields:
    """Precomputed directional fields and energy for a fixed set of target images (N_targets,64,64)."""

    def __init__(self, imgs_t: torch.Tensor, pad: int = 12, sigmas=(1.0, 2.0, 4.0), precompute_um: bool = False):
        self.pad = pad
        self.H = 64 + 2 * pad
        self.sigmas = tuple(sigmas)
        self.tf = {}
        self.bf = {}
        self.t_um = None
        if precompute_um:
            self.t_um = []
        with torch.no_grad():
            for s0 in range(0, imgs_t.shape[0], 512):
                chunk = imgs_t[s0:s0 + 512]
                P_pad = F.pad(chunk, (pad,) * 4)
                if precompute_um:
                    um = fast_blur(chunk, 2.0)
                    um = um / um.sum((-1, -2), keepdim=True).clamp_min(1e-12)
                    self.t_um.append(F.pad(um, (pad,) * 4).half())
                for sig in self.sigmas:
                    tf32 = fast_directional_fields(P_pad, sig)
                    b32 = fast_blur((tf32 * tf32).sum(dim=1), 2.0).clamp_min_(0)
                    if sig not in self.tf:
                        self.tf[sig] = []
                        self.bf[sig] = []
                    self.tf[sig].append(tf32.half())
                    self.bf[sig].append(b32.half())
        for sig in self.sigmas:
            self.tf[sig] = torch.cat(self.tf[sig], dim=0)
            self.bf[sig] = torch.cat(self.bf[sig], dim=0)
        if precompute_um:
            self.t_um = torch.cat(self.t_um, dim=0)

    @torch.no_grad()
    def _best_shift(self, p_um: torch.Tensor, flat_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # p_um: (B,64,64) -> pad to H; returns best integer shifts dy,dx in [-2,2] for each BK target
        B = p_um.shape[0]
        H = self.H
        BK = flat_idx.shape[0]
        p_pad = F.pad(p_um / p_um.sum((-1, -2), keepdim=True).clamp_min(1e-12), (self.pad,) * 4)
        # repeat p_pad for mc_k via reshape outside? caller passes p_um repeated
        t_um = self.t_um.index_select(0, flat_idx).float()  # (BK,H,H)
        t_um = F.pad(t_um, (2,) * 4)
        best_err = torch.full((BK,), float("inf"), device=p_um.device)
        bdy = torch.zeros((BK,), dtype=torch.long, device=p_um.device)
        bdx = torch.zeros((BK,), dtype=torch.long, device=p_um.device)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                y0 = 2 - dy
                x0 = 2 - dx
                sl = t_um[:, y0:y0 + H, x0:x0 + H]
                err = (sl - p_pad).abs().sum(dim=(-1, -2))
                imp = err < best_err
                best_err = torch.where(imp, err, best_err)
                bdy = torch.where(imp, torch.full_like(bdy, dy), bdy)
                bdx = torch.where(imp, torch.full_like(bdx, dx), bdx)
        return bdy, bdx

    def diff_ocf_mc(self, p: torch.Tensor, samp_local: torch.Tensor, m_cache: int, mc_k: int, align_shift: bool = False) -> torch.Tensor:
        """p: (B,64,64) differentiable; samp_local: (B, mc_k) local indices in [0, m_cache). Returns (B, mc_k)."""
        B = p.shape[0]
        BK = B * mc_k
        H = self.H
        row_off = (torch.arange(B, device=p.device, dtype=samp_local.dtype) * m_cache)[:, None]
        flat_idx = (row_off + samp_local).reshape(-1)  # (B*mc_k,)
        P_pad = F.pad(p, (self.pad,) * 4)
        sh = torch.zeros((BK,), device=p.device, dtype=p.dtype)
        un = torch.zeros((BK,), device=p.device, dtype=p.dtype)
        if align_shift and self.t_um is not None:
            p_um_rep = fast_blur(p.detach(), 2.0).repeat_interleave(mc_k, dim=0)
            dy_b, dx_b = self._best_shift(p_um_rep.reshape(BK, 64, 64), flat_idx)
            ar = torch.arange(H, device=p.device)
            yy = (ar[None, :, None] - dy_b[:, None, None]).expand(BK, H, H)
            xx = (ar[None, None, :] - dx_b[:, None, None]).expand(BK, H, H)
            valid = ((yy >= 0) & (yy < H) & (xx >= 0) & (xx < H)).to(p.dtype)
            yy_c = yy.clamp(0, H - 1).long().reshape(BK, H * H)
            xx_c = xx.clamp(0, H - 1).long().reshape(BK, H * H)
            hw_idx = (yy_c * H + xx_c)
            del p_um_rep, yy, xx, yy_c, xx_c

        for sig in self.sigmas:
            pf = fast_directional_fields(P_pad, sig)  # (B,4,H,H) float32
            a = fast_blur((pf * pf).sum(dim=1), 2.0).clamp_min(0.0)  # (B,H,H)
            pf_rep = pf.repeat_interleave(mc_k, dim=0)
            a_rep = a.repeat_interleave(mc_k, dim=0)
            t = self.tf[sig].index_select(0, flat_idx).float()  # (BK,4,H,H)
            b = self.bf[sig].index_select(0, flat_idx).float()  # (BK,H,H)
            if align_shift and self.t_um is not None:
                t = torch.gather(t.reshape(BK, 4, H * H), 2, hw_idx[:, None, :].expand(BK, 4, H * H)).reshape(BK, 4, H, H) * valid[:, None]
                b = torch.gather(b.reshape(BK, 1, H * H), 2, hw_idx[:, None, :].reshape(BK, 1, H * H)).reshape(BK, H, H) * valid
            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
            # v4 FullResEOCF exact batched-offset implementation (grouped conv on (BK,9,H,H))
            dots = torch.stack([(pf_rep * wide_t[..., y:y + H, x:x + H]).sum(dim=1) for y, x in OFFSETS], dim=1)
            sbs = torch.stack([wide_b[..., y:y + H, x:x + H] for y, x in OFFSETS], dim=1)
            cross = fast_blur(dots, 2.0).clamp_min(0.0)
            den = a_rep[:, None] * sbs
            cos2 = torch.where(den > 1e-12, cross.square() / den.clamp_min(1e-12), torch.zeros_like(cross))
            agreement = cos2.amax(dim=1).clamp_max(1.0)
            shared = torch.minimum(a_rep, b) * agreement
            total = a_rep + b - shared
            sh = sh + shared.sum(dim=(-2, -1))
            un = un + total.sum(dim=(-2, -1))
            del pf, a, pf_rep, a_rep, t, b, wide_t, wide_b, dots, sbs, cross, den, cos2, agreement, shared, total
        return (100.0 * sh / un.clamp_min(1e-12)).reshape(B, mc_k)


def build_posterior_gpu(sim_np: np.ndarray, T: float, top_mask_k: Optional[int], device="cuda:0"):
    s = torch.as_tensor(sim_np, dtype=torch.float32, device=device)
    if top_mask_k is not None and top_mask_k < s.shape[1]:
        tv, ti = torch.topk(s, k=top_mask_k, dim=1)
        s_m = torch.full_like(s, -1e9)
        s_m.scatter_(1, ti, tv)
        s = s_m
    return torch.softmax(s / max(T, 1e-6), dim=1)


def run_eocf_v5(
    sim: np.ndarray,
    bank_bin: np.ndarray,
    T: float = 0.35,
    top_mask_k: int = 96,
    m_cache: Optional[int] = None,
    param_mode: str = "logit",  # 'logit' or 'gray'
    init_mode: str = "pmean_q",  # 'pmean_q', 'pmean', 'top1', 'blend_top1'
    init_q: float = 0.80,
    init_gain: float = 3.0,
    sharp_end: float = 2.0,
    n_steps: int = 40,
    mc_k: int = 10,
    lr: float = 0.08,
    tv_w: float = 0.0,
    l1_w: float = 0.0,
    pad: int = 12,
    batch_rows: int = 24,
    seed: int = 101,
    save_steps: tuple = (),
    align_shift: bool = False,
    device: str = "cuda:0",
    verbose: bool = False,
) -> dict:
    """Optimize Expected-OCF on fixed bank; returns dict step_tag -> (N,64,64) float32 predictions (un-postprocessed p)."""
    t0 = time.time()
    N, M = sim.shape
    dev = torch.device(device)
    m_cache = m_cache or top_mask_k
    m_cache = max(m_cache, top_mask_k if top_mask_k else 256)

    # Precompute top-m_cache candidate indices per row (for field caching) and posterior over bank
    s_t = torch.as_tensor(sim, dtype=torch.float32, device=dev)
    topv, topi = torch.topk(s_t, k=min(m_cache, M), dim=1)
    m_cache = topi.shape[1]
    # posterior masked to top_mask_k (or m_cache if top_mask_k None)
    tm = min(top_mask_k or m_cache, m_cache)
    s_local = topv.clone()
    if tm < m_cache:
        s_local[:, tm:] = -1e9
    P_local = torch.softmax(s_local / max(T, 1e-6), dim=1)  # (N, m_cache)
    top1_local = topi[:, 0]
    del s_t, topv, s_local

    bank_t = torch.as_tensor(bank_bin, dtype=torch.float32, device=dev)
    flat_bank = bank_t.reshape(M, -1)
    gen = torch.Generator(device=dev).manual_seed(seed)

    save_all = {f"step{s}": np.zeros((N, 64, 64), dtype=np.float32) for s in save_steps}
    out_final = np.zeros((N, 64, 64), dtype=np.float32)
    ink_acc = []

    for b0 in range(0, N, batch_rows):
        b1 = min(b0 + batch_rows, N)
        bsz = b1 - b0
        ci = topi[b0:b1]  # (bsz, m_cache)
        cand_imgs = bank_t[ci.reshape(-1)].reshape(bsz * m_cache, 64, 64)
        fields = BatchBankFields(cand_imgs, pad=pad, precompute_um=align_shift)

        Pb = P_local[b0:b1]  # (bsz, m_cache)
        pm_img = torch.bmm(Pb.unsqueeze(1), bank_t[ci.reshape(-1)].reshape(bsz, m_cache, 64 * 64)).squeeze(1).reshape(bsz, 64, 64)

        if init_mode == "top1":
            init = bank_t[top1_local[b0:b1]].clone()
        elif init_mode == "blend_top1":
            init = 0.5 * bank_t[top1_local[b0:b1]] + 0.5 * pm_img
        else:
            init = pm_img.clamp(0.0, 1.0)

        if param_mode == "logit":
            if init_mode in ("pmean_q", "top1", "blend_top1"):
                src = init.cpu().numpy()
                thr = np.quantile(src.reshape(bsz, -1), init_q, axis=1).reshape(bsz, 1, 1)
                sd = src.reshape(bsz, -1).std(axis=1).reshape(bsz, 1, 1) + 1e-5
                z0 = init_gain * (src - thr) / sd
            else:  # 'pmean' raw probabilities -> logits scaled by init_gain
                x0 = np.clip(pm_img.cpu().numpy(), 0.02, 0.98)
                z0 = np.log(x0 / (1.0 - x0)) * (init_gain / 3.0)
            param = torch.as_tensor(z0, dtype=torch.float32, device=dev).requires_grad_(True)
        else:
            param = init.detach().clone().clamp(0.01, 0.99).requires_grad_(True)

        opt = torch.optim.Adam([param], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            samp = torch.multinomial(Pb, num_samples=mc_k, replacement=True, generator=gen)
            if param_mode == "logit":
                sc_f = 1.0 + (sharp_end - 1.0) * (step / max(n_steps - 1, 1))
                p = torch.sigmoid(param * sc_f)
            else:
                p = param
            sc = fields.diff_ocf_mc(p, samp, m_cache, mc_k, align_shift=align_shift)
            loss = -sc.mean()
            if tv_w > 0:
                dy = (p[:, 1:, :] - p[:, :-1, :]).abs().mean()
                dx = (p[:, :, 1:] - p[:, :, :-1]).abs().mean()
                loss = loss + tv_w * (dy + dx)
            if l1_w != 0:
                loss = loss + l1_w * p.mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                if param_mode != "logit":
                    param.clamp_(0.0, 1.0)
            sched.step()
            if (step + 1) in save_steps:
                with torch.no_grad():
                    if param_mode == "logit":
                        sc_f = 1.0 + (sharp_end - 1.0) * (step / max(n_steps - 1, 1))
                        pv = torch.sigmoid(param * sc_f)
                    else:
                        pv = param
                    save_all[f"step{step+1}"][b0:b1] = pv.cpu().numpy()
        with torch.no_grad():
            if param_mode == "logit":
                pf = torch.sigmoid(param * sharp_end)
            else:
                pf = param
            out_final[b0:b1] = pf.cpu().numpy()
            ink_acc.append(float((pf > 0.5).float().mean().item()))
        del fields, cand_imgs, pm_img
        if verbose:
            print(f"  [eocf batch {b1}/{N}] elapsed {time.time()-t0:.1f}s", flush=True)

    res = {"final": out_final}
    res.update(save_all)
    res["_meta"] = {"sec": round(time.time() - t0, 1), "ink_gt05": round(float(np.mean(ink_acc)), 4)}
    return res


def apply_post(P: np.ndarray, mode: str = "pow", exp: float = 1.6, gain: float = 1.12, q: float = 0.80, beta: float = 12.0) -> np.ndarray:
    P = np.clip(P, 0.0, 1.0).astype(np.float32)
    if mode == "pow":
        return np.clip((P ** exp) * gain, 0.0, 1.0).astype(np.float32)
    if mode == "qbin":
        flat = P.reshape(len(P), -1)
        thr = np.quantile(flat, q, axis=1).reshape(-1, 1, 1)
        return (P > thr).astype(np.float32)
    if mode == "sigq":
        flat = P.reshape(len(P), -1)
        thr = np.quantile(flat, q, axis=1).reshape(-1, 1, 1)
        sd = flat.std(axis=1).reshape(-1, 1, 1) + 1e-5
        return (1.0 / (1.0 + np.exp(-np.clip(beta * (P - thr) / sd, -30, 30)))).astype(np.float32)
    if mode == "gray":
        return np.clip(P * gain, 0.0, 1.0).astype(np.float32)
    raise ValueError(mode)


@torch.no_grad()
def expected_ocf_matrix(
    cands: np.ndarray,
    sim: np.ndarray,
    bank_bin: np.ndarray,
    T_sel: float = 0.35,
    m_top: int = 48,
    align_shift: bool = True,
    batch_rows: int = 32,
    pad: int = 12,
    device: str = "cuda:0",
) -> np.ndarray:
    """Deterministic expected OCF of each candidate image under each row's own posterior over top-m_top bank glyphs.

    cands: (N, C, 64, 64) float32 in [0,1]; sim: (N, M) row-std fused similarity.
    Returns (N, C) float32 expected surrogate OCF scores (strictly per-sample).
    """
    N, C = cands.shape[:2]
    dev = torch.device(device)
    m_top = min(m_top, sim.shape[1])
    bank_t = torch.as_tensor(bank_bin, dtype=torch.float32, device=dev)
    out = np.zeros((N, C), dtype=np.float32)

    for b0 in range(0, N, batch_rows):
        b1 = min(b0 + batch_rows, N)
        bsz = b1 - b0
        s_chunk = torch.as_tensor(sim[b0:b1], dtype=torch.float32, device=dev)
        tv, ti = torch.topk(s_chunk, k=m_top, dim=1)
        w = torch.softmax(tv / max(T_sel, 1e-6), dim=1)  # (bsz, m_top)
        cand_imgs = bank_t[ti.reshape(-1)]
        fields = BatchBankFields(cand_imgs, pad=pad, precompute_um=align_shift)
        samp_all = torch.arange(m_top, device=dev)[None, :].expand(bsz, m_top)
        for c in range(C):
            pc = torch.as_tensor(cands[b0:b1, c], dtype=torch.float32, device=dev)
            # accumulate over target chunks to bound VRAM (step over m_top in slices of 32)
            acc = torch.zeros(bsz, device=dev)
            step_k = min(32, m_top)
            for m0 in range(0, m_top, step_k):
                m1 = min(m0 + step_k, m_top)
                # slice target fields per chunk to avoid giant tensors
                sc = _diff_ocf_sub(fields, pc, m0, m1, align_shift)
                acc = acc + (sc * w[:, m0:m1]).sum(dim=1)
            out[b0:b1, c] = acc.cpu().numpy()
        del fields
    return out


@torch.no_grad()
def _diff_ocf_sub(fields: BatchBankFields, p: torch.Tensor, m0: int, m1: int, align_shift: bool) -> torch.Tensor:
    B = p.shape[0]
    mc_k = m1 - m0
    BK = B * mc_k
    H = fields.H
    m_cache = fields.tf[fields.sigmas[0]].shape[0] // B
    samp_local = torch.arange(m0, m1, device=p.device)[None, :].expand(B, mc_k)
    flat_idx = (torch.arange(B, device=p.device)[:, None] * m_cache + samp_local).reshape(-1)
    P_pad = F.pad(p, (fields.pad,) * 4)
    sh = torch.zeros(BK, device=p.device)
    un = torch.zeros(BK, device=p.device)
    if align_shift and fields.t_um is not None:
        p_um_rep = fast_blur(p, 2.0).repeat_interleave(mc_k, dim=0)
        dy_b, dx_b = fields._best_shift(p_um_rep, flat_idx)
        ar = torch.arange(H, device=p.device)
        yy = (ar[None, :, None] - dy_b[:, None, None]).expand(BK, H, H)
        xx = (ar[None, None, :] - dx_b[:, None, None]).expand(BK, H, H)
        valid = ((yy >= 0) & (yy < H) & (xx >= 0) & (xx < H)).float()
        hw_idx = (yy.clamp(0, H - 1).long().reshape(BK, H * H) * H + xx.clamp(0, H - 1).long().reshape(BK, H * H))
        del p_um_rep, yy, xx
    for sig in fields.sigmas:
        pf = fast_directional_fields(P_pad, sig)
        a = fast_blur((pf * pf).sum(dim=1), 2.0).clamp_min(0.0)
        pf_rep = pf.repeat_interleave(mc_k, dim=0)
        a_rep = a.repeat_interleave(mc_k, dim=0)
        t = fields.tf[sig].index_select(0, flat_idx).float()
        b = fields.bf[sig].index_select(0, flat_idx).float()
        if align_shift and fields.t_um is not None:
            t = torch.gather(t.reshape(BK, 4, H * H), 2, hw_idx[:, None, :].expand(BK, 4, H * H)).reshape(BK, 4, H, H) * valid[:, None]
            b = torch.gather(b.reshape(BK, 1, H * H), 2, hw_idx[:, None, :].reshape(BK, 1, H * H)).reshape(BK, H, H) * valid
        wide_t = F.pad(t, (1,) * 4)
        wide_b = F.pad(b, (1,) * 4)
        dots = torch.stack([(pf_rep * wide_t[..., y:y + H, x:x + H]).sum(dim=1) for y, x in OFFSETS], dim=1)
        sbs = torch.stack([wide_b[..., y:y + H, x:x + H] for y, x in OFFSETS], dim=1)
        cross = fast_blur(dots, 2.0).clamp_min(0.0)
        den = a_rep[:, None] * sbs
        cos2 = torch.where(den > 1e-12, cross.square() / den.clamp_min(1e-12), torch.zeros_like(cross))
        agreement = cos2.amax(dim=1).clamp_max(1.0)
        shared = torch.minimum(a_rep, b) * agreement
        total = a_rep + b - shared
        sh = sh + shared.sum(dim=(-2, -1))
        un = un + total.sum(dim=(-2, -1))
    return (100.0 * sh / un.clamp_min(1e-12)).reshape(B, mc_k)


def official_gpu_score_many(preds: list[np.ndarray], gt: np.ndarray, batch_size: int = 512) -> list[float]:
    from src.ocf.score import score
    out = []
    for p in preds:
        u8 = (np.clip(p, 0, 1) * 255.0).round().astype(np.uint8)
        p01 = u8.astype(np.float32) / 255.0
        sc = []
        for s in range(0, len(p01), batch_size):
            sc.append(score(p01[s:s + batch_size], gt[s:s + batch_size], device="cuda:0", batch_size=batch_size))
        out.append(float(np.concatenate(sc).mean()))
    return out

class EocfEngine:
    """Reusable full-bank precomputed stroke-field engine for fast repeated EOCF sweeps."""

    def __init__(self, bank_bin: np.ndarray, pad: int = 12, device: str = "cuda:0", store_um: bool = True):
        self.pad = int(pad)
        self.H = 64 + 2 * self.pad
        self.device = device
        self.bank_bin = bank_bin.astype(np.float32)
        self.bank_t = torch.as_tensor(self.bank_bin, dtype=torch.float32, device=device)
        self.M = len(bank_bin)
        self.tf = {}
        self.bf = {}
        self.t_um = []
        with torch.no_grad():
            for s0 in range(0, self.M, 512):
                x = self.bank_t[s0:s0 + 512]
                xp = F.pad(x, (self.pad,) * 4)
                if store_um:
                    um = fast_blur(x, 2.0)
                    um = um / um.sum((-1, -2), keepdim=True).clamp_min(1e-12)
                    self.t_um.append(F.pad(um, (self.pad,) * 4).half())
                for sig in (1.0, 2.0, 4.0):
                    t = fast_directional_fields(xp, sig)
                    b = fast_blur((t * t).sum(dim=1), 2.0).clamp_min(0)
                    if sig not in self.tf:
                        self.tf[sig] = []
                        self.bf[sig] = []
                    self.tf[sig].append(t.half())
                    self.bf[sig].append(b.half())
        for sig in (1.0, 2.0, 4.0):
            self.tf[sig] = torch.cat(self.tf[sig], dim=0)
            self.bf[sig] = torch.cat(self.bf[sig], dim=0)
        if store_um:
            self.t_um = torch.cat(self.t_um, dim=0)
        else:
            self.t_um = None

    def diff_ocf(self, p: torch.Tensor, samp_global: torch.Tensor, align_shift: bool = False) -> torch.Tensor:
        """p: (B,64,64); samp_global: (B, K) global bank indices. Returns (B,K)."""
        B, K = p.shape[0], samp_global.shape[1]
        BK = B * K
        H = self.H
        P_pad = F.pad(p, (self.pad,) * 4)
        flat = samp_global.reshape(-1)
        sh = torch.zeros(BK, device=p.device, dtype=p.dtype)
        un = torch.zeros(BK, device=p.device, dtype=p.dtype)
        if align_shift and self.t_um is not None:
            with torch.no_grad():
                p_um = fast_blur(p.detach(), 2.0)
                p_um = p_um / p_um.sum((-1, -2), keepdim=True).clamp_min(1e-12)
                p_pad_um = F.pad(p_um, (self.pad,) * 4).repeat_interleave(K, dim=0)  # (BK,H,H)
                t_um = self.t_um.index_select(0, flat).float()
                t_um = F.pad(t_um, (2,) * 4)
                best_err = torch.full((BK,), float("inf"), device=p.device)
                bdy = torch.zeros(BK, dtype=torch.long, device=p.device)
                bdx = torch.zeros(BK, dtype=torch.long, device=p.device)
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        y0, x0 = 2 - dy, 2 - dx
                        sl = t_um[:, y0:y0 + H, x0:x0 + H]
                        err = (sl - p_pad_um).abs().sum(dim=(-1, -2))
                        imp = err < best_err
                        best_err = torch.where(imp, err, best_err)
                        bdy = torch.where(imp, torch.full_like(bdy, dy), bdy)
                        bdx = torch.where(imp, torch.full_like(bdx, dx), bdx)
                ar = torch.arange(H, device=p.device)
                yy = (ar[None, :, None] - bdy[:, None, None]).expand(BK, H, H)
                xx = (ar[None, None, :] - bdx[:, None, None]).expand(BK, H, H)
                valid = ((yy >= 0) & (yy < H) & (xx >= 0) & (xx < H)).to(p.dtype)
                hw_idx = (yy.clamp(0, H - 1).long().reshape(BK, H * H) * H + xx.clamp(0, H - 1).long().reshape(BK, H * H))
                del p_um, p_pad_um, t_um, yy, xx

        for sig in (1.0, 2.0, 4.0):
            pf = fast_directional_fields(P_pad, sig)
            a = fast_blur((pf * pf).sum(dim=1), 2.0).clamp_min(0.0)
            pf_rep = pf.repeat_interleave(K, dim=0)
            a_rep = a.repeat_interleave(K, dim=0)
            t = self.tf[sig].index_select(0, flat).float()
            b = self.bf[sig].index_select(0, flat).float()
            if align_shift and self.t_um is not None:
                t = torch.gather(t.reshape(BK, 4, H * H), 2, hw_idx[:, None, :].expand(BK, 4, H * H)).reshape(BK, 4, H, H) * valid[:, None]
                b = torch.gather(b.reshape(BK, 1, H * H), 2, hw_idx[:, None, :].reshape(BK, 1, H * H)).reshape(BK, H, H) * valid
            wide_t = F.pad(t, (1,) * 4)
            wide_b = F.pad(b, (1,) * 4)
            dots = torch.stack([(pf_rep * wide_t[..., y:y + H, x:x + H]).sum(dim=1) for y, x in OFFSETS], dim=1)
            sbs = torch.stack([wide_b[..., y:y + H, x:x + H] for y, x in OFFSETS], dim=1)
            cross = fast_blur(dots, 2.0).clamp_min(0.0)
            den = a_rep[:, None] * sbs
            cos2 = torch.where(den > 1e-12, cross.square() / den.clamp_min(1e-12), torch.zeros_like(cross))
            agreement = cos2.amax(dim=1).clamp_max(1.0)
            shared = torch.minimum(a_rep, b) * agreement
            total = a_rep + b - shared
            sh = sh + shared.sum(dim=(-2, -1))
            un = un + total.sum(dim=(-2, -1))
        return (100.0 * sh / un.clamp_min(1e-12)).reshape(B, K)

    def optimize(
        self,
        sim: np.ndarray,
        T: float = 0.35,
        top_mask_k: Optional[int] = 64,
        param_mode: str = "gray",
        init_mode: str = "pmean",
        init_q: float = 0.80,
        init_gain: float = 3.0,
        sharp_end: float = 1.5,
        n_steps: int = 40,
        mc_k: int = 8,
        lr: float = 0.12,
        tv_w: float = 0.0,
        l1_w: float = 0.0,
        align_shift: bool = False,
        batch_rows: int = 32,
        seed: int = 101,
        save_steps: tuple = (),
        verbose: bool = False,
        mc_k_end: Optional[int] = None,
        deterministic_tail: int = 0,
        deterministic_topk: bool = False,
    ) -> dict:
        t0 = time.time()
        N = sim.shape[0]
        dev = torch.device(self.device)
        s_t = torch.as_tensor(sim, dtype=torch.float32, device=dev)
        if deterministic_topk:
            k_fix = min(int(mc_k), self.M)
            top_v, top_i = torch.topk(s_t, k=k_fix, dim=1)
            P_all = torch.softmax(top_v / max(T, 1e-6), dim=1)  # (N, k_fix) posterior weights over exact top-k_fix
        else:
            if top_mask_k is not None and top_mask_k < self.M:
                tv, _ = torch.topk(s_t, k=top_mask_k, dim=1)
                s_masked = torch.where(s_t >= tv[:, -1:], s_t, torch.full_like(s_t, -1e9))
            else:
                s_masked = s_t
            P_all = torch.softmax(s_masked / max(T, 1e-6), dim=1)
            top_i = None
        gen = torch.Generator(device=dev).manual_seed(seed)

        out_final = np.zeros((N, 64, 64), dtype=np.float32)
        saved = {f"step{s}": np.zeros((N, 64, 64), dtype=np.float32) for s in save_steps}
        ink_list = []

        for b0 in range(0, N, batch_rows):
            b1 = min(b0 + batch_rows, N)
            bsz = b1 - b0
            Pb = P_all[b0:b1]
            if deterministic_topk:
                pm = torch.bmm(Pb.unsqueeze(1), self.bank_t[top_i[b0:b1]].reshape(bsz, -1, 64 * 64)).squeeze(1).reshape(bsz, 64, 64).clamp(0.02, 0.98)
            else:
                pm = (Pb @ self.bank_t.reshape(self.M, -1)).reshape(bsz, 64, 64).clamp(0.02, 0.98)
            if init_mode == "top1":
                t1_idx = Pb.argmax(dim=1) if not deterministic_topk else top_i[b0:b1, 0]
                init = self.bank_t[t1_idx].clone()
            elif init_mode == "pmean_q":
                init = pm
            else:
                init = pm

            if param_mode == "logit":
                if init_mode in ("pmean_q", "top1"):
                    src = init.cpu().numpy()
                    thr = np.quantile(src.reshape(bsz, -1), init_q, axis=1).reshape(bsz, 1, 1)
                    sd = src.reshape(bsz, -1).std(axis=1).reshape(bsz, 1, 1) + 1e-5
                    z0 = init_gain * (src - thr) / sd
                else:
                    x0 = np.clip(init.cpu().numpy(), 0.02, 0.98)
                    z0 = np.log(x0 / (1.0 - x0)) * (init_gain / 3.0)
                param = torch.as_tensor(z0, dtype=torch.float32, device=dev).requires_grad_(True)
            else:
                param = init.detach().clone().clamp(0.01, 0.99).requires_grad_(True)

            opt = torch.optim.Adam([param], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)
            if not deterministic_topk:
                top_idx_fixed = torch.topk(Pb, k=min(max(mc_k, mc_k_end or 0), Pb.shape[1]), dim=1)[1]
            for step in range(n_steps):
                opt.zero_grad(set_to_none=True)
                if deterministic_topk:
                    samp = top_i[b0:b1]
                    k_cur = samp.shape[1]
                else:
                    mcur = mc_k if mc_k_end is None else int(round(mc_k + (mc_k_end - mc_k) * (step / max(n_steps - 1, 1))))
                    if deterministic_tail and step >= n_steps - deterministic_tail:
                        mcur = max(1, min(mcur, top_idx_fixed.shape[1]))
                        samp = top_idx_fixed[:, :mcur].contiguous()
                    else:
                        mcur = max(1, mcur)
                        samp = torch.multinomial(Pb, num_samples=mcur, replacement=True, generator=gen)
                if param_mode == "logit":
                    sc_f = 1.0 + (sharp_end - 1.0) * (step / max(n_steps - 1, 1))
                    p = torch.sigmoid(param * sc_f)
                else:
                    p = param
                sc = self.diff_ocf(p, samp, align_shift=align_shift)
                if deterministic_topk:
                    loss = -(sc * Pb).sum(dim=1).mean()
                else:
                    loss = -sc.mean()
                if tv_w > 0:
                    dy = (p[:, 1:, :] - p[:, :-1, :]).abs().mean()
                    dx = (p[:, :, 1:] - p[:, :, :-1]).abs().mean()
                    loss = loss + tv_w * (dy + dx)
                if l1_w != 0:
                    loss = loss + l1_w * p.mean()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    if param_mode != "logit":
                        param.clamp_(0.0, 1.0)
                sched.step()
                if (step + 1) in save_steps:
                    with torch.no_grad():
                        if param_mode == "logit":
                            sc_f = 1.0 + (sharp_end - 1.0) * (step / max(n_steps - 1, 1))
                            pv = torch.sigmoid(param * sc_f)
                        else:
                            pv = param
                        saved[f"step{step+1}"][b0:b1] = pv.cpu().numpy()
            with torch.no_grad():
                pf = torch.sigmoid(param * sharp_end) if param_mode == "logit" else param
                out_final[b0:b1] = pf.cpu().numpy()
                ink_list.append(float((pf > 0.5).float().mean().item()))
            if verbose and (b1 % (batch_rows * 5) == 0 or b1 == N):
                print(f"    [opt {b1}/{N}] {time.time()-t0:.1f}s", flush=True)

        res = {"final": out_final}
        res.update(saved)
        res["_meta"] = {"sec": round(time.time() - t0, 1), "ink_gt05": round(float(np.mean(ink_list)), 4)}
        return res
