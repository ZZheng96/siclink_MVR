"""VRAM-lean Expected-OCF optimizer (per-row-batch candidate fields, not full-bank fields).

Fixed field memory per batch is ~0.3-0.6 GB (only top m_cache candidates of batch_rows queries),
activations bounded by BK = batch_rows * k_eval <= 192. Safe to run alongside mainline GPU jobs.
All functions run on CUDA tensors and MUST be called inside gpu_session() by caller.
"""
from __future__ import annotations

import time
import numpy as np
import torch

from fast_eocf import BatchBankFields


def compact_eocf(
    sim: np.ndarray,
    bank_bin: np.ndarray,
    T: float = 0.5,
    T_init: float | None = None,
    init_top_k: int | None = None,
    top_mask_k: int = 128,
    m_cache: int | None = None,
    param_mode: str = "gray",
    init_mode: str = "pmean",  # 'pmean', 'top1', 'blend_top1', 'sharp_pmean'
    init_q: float = 0.80,
    init_gain: float = 3.0,
    sharp_end: float = 1.5,
    n_steps: int = 40,
    mc_k: int = 8,
    lr: float = 0.12,
    tv_w: float = 0.0,
    l1_w: float = 0.0,
    pad: int = 12,
    batch_rows: int = 16,
    seed: int = 101,
    align_shift: bool = True,
    deterministic_k: int | None = None,  # if set: exact top-deterministic_k with softmax weights, no MC
    device: str = "cuda:0",
    verbose: bool = False,
) -> dict:
    t0 = time.time()
    N, M = sim.shape
    dev = torch.device(device)
    # Keep BK bounded
    k_ref = deterministic_k if deterministic_k is not None else mc_k
    max_b = max(2, 192 // max(1, k_ref))
    batch_rows = min(int(batch_rows), max_b)

    m_cache = int(m_cache or max(top_mask_k or 256, 256))
    m_cache = min(m_cache, M)
    tm = min(top_mask_k or m_cache, m_cache)

    s_t = torch.as_tensor(np.asarray(sim, dtype=np.float32), device=dev)
    topv, topi = torch.topk(s_t, k=m_cache, dim=1)
    del s_t
    s_local = topv.clone()
    if tm < m_cache:
        s_local[:, tm:] = -1e9
    P_all = torch.softmax(s_local / max(T, 1e-6), dim=1)  # (N, m_cache)
    ik = min(int(init_top_k or tm), m_cache)
    if T_init is None and ik == tm:
        P_init_all = P_all
    else:
        t_i = float(T_init if T_init is not None else T)
        P_init_all = torch.zeros_like(P_all)
        P_init_all[:, :ik] = torch.softmax(topv[:, :ik] / max(t_i, 1e-6), dim=1)
    del topv, s_local

    bank_t = torch.as_tensor(bank_bin, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    out_final = np.zeros((N, 64, 64), dtype=np.float32)

    for b0 in range(0, N, batch_rows):
        b1 = min(b0 + batch_rows, N)
        bsz = b1 - b0
        ci = topi[b0:b1]  # (bsz, m_cache)
        cand_imgs = bank_t[ci.reshape(-1)].reshape(bsz * m_cache, 64, 64)
        fields = BatchBankFields(cand_imgs, pad=pad, precompute_um=bool(align_shift))

        Pb = P_all[b0:b1]  # (bsz, m_cache)
        Pi = P_init_all[b0:b1]
        pm_img = torch.bmm(Pi.unsqueeze(1), cand_imgs.reshape(bsz, m_cache, 64 * 64)).squeeze(1).reshape(bsz, 64, 64)

        if init_mode == "top1":
            init = bank_t[topi[b0:b1, 0]].clone()
        elif init_mode == "blend_top1":
            init = 0.5 * bank_t[topi[b0:b1, 0]] + 0.5 * pm_img
        elif init_mode == "sharp_pmean":
            init = (pm_img ** 2)
            init = init / init.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        else:
            init = pm_img

        if param_mode == "logit":
            if init_mode in ("sharp_pmean",):
                x0 = np.clip(init.cpu().numpy(), 0.02, 0.98)
                z0 = np.log(x0 / (1.0 - x0)) * (init_gain / 3.0)
            else:
                src = init.cpu().numpy()
                thr = np.quantile(src.reshape(bsz, -1), init_q, axis=1).reshape(bsz, 1, 1)
                sd = src.reshape(bsz, -1).std(axis=1).reshape(bsz, 1, 1) + 1e-5
                z0 = init_gain * (src - thr) / sd
            param = torch.as_tensor(z0, dtype=torch.float32, device=dev).requires_grad_(True)
        else:
            param = init.detach().clone().clamp(0.01, 0.99).requires_grad_(True)

        opt = torch.optim.Adam([param], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)
        if deterministic_k is not None:
            dk = min(int(deterministic_k), m_cache)
            w_det = Pb[:, :dk]
            w_det = w_det / w_det.sum(dim=1, keepdim=True).clamp_min(1e-12)
            samp_det = torch.arange(dk, device=dev, dtype=torch.long)[None, :].expand(bsz, dk).contiguous()

        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            if deterministic_k is not None:
                samp_local = samp_det
            else:
                samp_local = torch.multinomial(Pb, num_samples=mc_k, replacement=True, generator=gen)
            if param_mode == "logit":
                sc_f = 1.0 + (sharp_end - 1.0) * (step / max(n_steps - 1, 1))
                p = torch.sigmoid(param * sc_f)
            else:
                p = param
            sc = fields.diff_ocf_mc(p, samp_local, m_cache, int(samp_local.shape[1]), align_shift=align_shift)
            if deterministic_k is not None:
                loss = -(sc * w_det).sum(dim=1).mean()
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

        with torch.no_grad():
            pf = torch.sigmoid(param * sharp_end) if param_mode == "logit" else param
            out_final[b0:b1] = pf.cpu().numpy()
        del fields, cand_imgs, pm_img, param, opt, sched, init
        if verbose and (b1 % (batch_rows * 8) == 0 or b1 == N):
            print(f"    [compact {b1}/{N}] {time.time()-t0:.1f}s", flush=True)

    del topi, P_all, bank_t
    return {"final": out_final, "_meta": {"sec": round(time.time() - t0, 1)}}


def official_score_u8_np(p_arr: np.ndarray, gt: np.ndarray, batch_size: int = 128, device: str = "cuda:0") -> np.ndarray:
    """Exact official OCF on uint8-rounded predictions; runs in small GPU batches to bound VRAM."""
    from src.ocf.score import score

    p01 = (np.clip(p_arr, 0, 1) * 255.0).round().astype(np.uint8).astype(np.float32) / 255.0
    out = np.empty(len(p01), dtype=np.float64)
    for s in range(0, len(p01), batch_size):
        e = min(s + batch_size, len(p01))
        out[s:e] = score(p01[s:e], gt[s:e], device=device, batch_size=batch_size)
    torch.cuda.empty_cache()
    return out
