"""Leak-free neural decoders and Bayesian posterior scoring (pure torch/numpy, caller manages gpu_session).

All functions operate only on arrays passed by caller; training indices / preprocessing were fitted
strictly on training characters. No test cross-sample statistics are computed.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def row_std_np(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return ((a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def kernel_ridge_ll_gpu(
    tr_z: np.ndarray,
    te_z: np.ndarray,
    Ztr: torch.Tensor,
    Zbank: torch.Tensor,
    kernel: str = "rbf",
    gamma: float = 1.0,
    reg: float = 0.3,
    d_pca: int = 512,
    ll_shrink: float = 0.3,
    device: str = "cuda:0",
) -> dict:
    """Kernel ridge in PCA space + full space with exact LOO residual covariance Gaussian LL.

    kernel='rbf': K = exp(-gamma * ||x-x'||^2 / median_dist2); kernel='poly2': K = (x.x'/D + 1)^2 * gamma.
    reg is lambda in K + reg * I.
    """
    dev = torch.device(device)
    N = Ztr.shape[0]
    D = tr_z.shape[-2] * tr_z.shape[-1]
    ym = Ztr.mean(0, keepdim=True)
    Zc = Ztr - ym

    _, S_z, Vt_z = torch.linalg.svd(Zc.float(), full_matrices=False)
    d = min(d_pca, Vt_z.shape[0])
    Vp = Vt_z[:d]
    Ptr_raw = Zc @ Vp.T
    Pbank_raw = (Zbank - ym) @ Vp.T
    psd = Ptr_raw.std(0, keepdim=True) + 1e-6
    Ptr = Ptr_raw / psd
    Pbank = Pbank_raw / psd
    pm = Ptr.mean(0, keepdim=True)
    Ptr_c = Ptr - pm

    Xcm = torch.as_tensor(_to_char_means(tr_z), dtype=torch.float32, device=dev)
    Xte = torch.as_tensor(_to_char_means(te_z), dtype=torch.float32, device=dev)
    xm = Xcm.mean(0, keepdim=True)
    Xc = Xcm - xm
    Xtec = Xte - xm

    if kernel == "rbf":
        sq = (Xc * Xc).sum(1)
        D2 = (sq[:, None] + sq[None, :] - 2.0 * (Xc @ Xc.T)).clamp_min(0)
        med = float(D2.median().item())
        Ktr = torch.exp(-gamma * D2 / max(med, 1e-8))
        D2te = ((Xtec * Xtec).sum(1)[:, None] + sq[None, :] - 2.0 * (Xtec @ Xc.T)).clamp_min(0)
        Kte = torch.exp(-gamma * D2te / max(med, 1e-8))
    elif kernel == "poly2":
        Ktr = (Xc @ Xc.T / D + 1.0).square() * gamma
        Kte = (Xtec @ Xc.T / D + 1.0).square() * gamma
    else:
        Ktr = Xc @ Xc.T / D * gamma
        Kte = Xtec @ Xc.T / D * gamma

    A = Ktr + reg * torch.eye(N, device=dev)
    L = torch.linalg.cholesky(A)
    # exact LOO residual: e_loo = (A^-1 Y) / diag(A^-1)
    Linv = torch.linalg.solve_triangular(L, torch.eye(N, device=dev), upper=False)
    diag_Ainv = Linv.square().sum(0).clamp_min(1e-12)  # A^-1 = L^-T L^-1 -> diag(A^-1)_i = sum_j Linv[j, i]^2
    Ainv_Y = torch.cholesky_solve(Ptr_c, L)
    E = (Ainv_Y / diag_Ainv[:, None])  # residual in standardized PCA space
    loo_cos = float((F.normalize(Ptr - E, dim=1) * F.normalize(Ptr_c, dim=1)).sum(1).mean().item())

    Ph_te_pca = Kte @ torch.cholesky_solve(Ptr_c, L) + pm
    Ph_te_full = Kte @ torch.cholesky_solve(Zc, L) + ym
    cos_full = F.normalize(Ph_te_full, dim=1) @ F.normalize(Zbank, dim=1).T
    cos_pca = F.normalize(Ph_te_pca, dim=1) @ F.normalize(Pbank, dim=1).T

    Sigma_e = (E.T @ E) / max(N, 1)
    Sig_reg = (1.0 - ll_shrink) * Sigma_e + ll_shrink * torch.diag(torch.diagonal(Sigma_e))
    Sig_reg = Sig_reg + 1e-3 * float(torch.diagonal(Sig_reg).mean().item()) * torch.eye(d, device=dev)
    Ls = torch.linalg.cholesky(Sig_reg)
    Pmat = torch.cholesky_inverse(Ls)
    PB_proj = Pbank @ Pmat
    lp = Ph_te_pca @ PB_proj.T - 0.5 * (Pbank * PB_proj).sum(dim=1)[None, :]

    return {
        "cos": row_std_np(cos_full.cpu().numpy()),
        "cos_pca": row_std_np(cos_pca.cpu().numpy()),
        "ll": row_std_np(lp.cpu().numpy()),
        "loo_cos": round(loo_cos, 4),
    }


def _to_char_means(z: np.ndarray) -> np.ndarray:
    return z.mean(axis=1).reshape(z.shape[0], -1)


def wiener_predict_gpu(
    tr_z: np.ndarray,
    te_z: np.ndarray,
    Ytr: torch.Tensor,
    alpha: float = 3.0,
    k_eff: float = 5.0,
    noise_shrink: float = 1.0,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Linear ridge / GLS Wiener predictor mapping trial-averaged neural features to Ytr.

    noise_shrink=1.0 and k_eff=R uses ordinary char-mean ridge (identical to v4 ridge formula).
    Otherwise uses PSD-projected S_signal + (1/k_eff) S_noise_sh as effective input covariance.
    Returns (N_te, F_y) torch tensor on device.
    """
    N, R, U, B = tr_z.shape
    D = U * B
    dev = torch.device(device)
    Xcm = torch.as_tensor(_to_char_means(tr_z), dtype=torch.float32, device=dev)
    Xte = torch.as_tensor(_to_char_means(te_z), dtype=torch.float32, device=dev)
    xm = Xcm.mean(0, keepdim=True)
    Xc = Xcm - xm
    Xtec = Xte - xm
    ym = Ytr.mean(0, keepdim=True)
    Yc = Ytr - ym
    Sxy = (Xc.T @ Yc) / N

    if noise_shrink < 1.0 or abs(k_eff - R) > 1e-6:
        tr_t = torch.as_tensor(tr_z, dtype=torch.float32, device=dev)
        res = (tr_t - tr_t.mean(1, keepdim=True)).reshape(N * R, D)
        Sn = (res.T @ res) / max(N * (R - 1), 1)
        Sn_sh = (1.0 - noise_shrink) * Sn + noise_shrink * torch.diag(torch.diagonal(Sn))
        Stot = (Xc.T @ Xc) / N
        Ssig = Stot - Sn / R
        evals, evecs = torch.linalg.eigh(Ssig.double())
        floor = float(torch.diagonal(Stot).mean().item()) * 1e-3
        evals = torch.clamp(evals, min=floor)
        Ssig_psd = ((evecs * evals[None, :]) @ evecs.T).float()
        Ceff = Ssig_psd + (1.0 / k_eff) * Sn_sh
        sc = float(torch.diagonal(Ceff).mean().item())
        Cn = Ceff / max(sc, 1e-8)
        W = torch.cholesky_solve(Sxy / max(sc, 1e-8), torch.linalg.cholesky(Cn + alpha * torch.eye(D, device=dev)))
        return Xtec @ W + ym
    else:
        C = (Xc.T @ Xc) / N
        sc = float(torch.diagonal(C).mean().item())
        Cn = C / sc
        W = torch.cholesky_solve(Sxy / sc, torch.linalg.cholesky(Cn + alpha * torch.eye(D, device=dev)))
        return Xtec @ W + ym


def ridge_with_loo_gpu(
    tr_z: np.ndarray,
    te_z: np.ndarray,
    Ztr: torch.Tensor,
    Zbank: torch.Tensor,
    alpha: float = 3.0,
    d_pca: int = 512,
    ll_shrink: float = 0.3,
    device: str = "cuda:0",
) -> dict:
    """Ridge decoder -> PCA space of Ztr, plus exact LOO residual covariance Gaussian log-likelihood.

    Ztr: (N, F) visual features on training chars; Zbank: (M, F) bank features on same scale (caller standardizes
    both using Ztr mean/std). Returns row-standardized numpy arrays 'cos', 'cos_pca', 'll', plus diagnostics.
    """
    dev = torch.device(device)
    N = Ztr.shape[0]
    D = tr_z.shape[-2] * tr_z.shape[-1]
    ym = Ztr.mean(0, keepdim=True)
    Zc = Ztr - ym

    # PCA of Zc
    _, S_z, Vt_z = torch.linalg.svd(Zc.float(), full_matrices=False)
    d = min(d_pca, Vt_z.shape[0])
    Vp = Vt_z[:d]
    Ptr_raw = Zc @ Vp.T
    Pbank_raw = (Zbank - ym) @ Vp.T
    psd = Ptr_raw.std(0, keepdim=True) + 1e-6
    Ptr = Ptr_raw / psd
    Pbank = Pbank_raw / psd
    pm = Ptr.mean(0, keepdim=True)
    Ptr_c = Ptr - pm

    # Neural ridge (standard char-mean ridge)
    Xcm = torch.as_tensor(_to_char_means(tr_z), dtype=torch.float32, device=dev)
    Xte = torch.as_tensor(_to_char_means(te_z), dtype=torch.float32, device=dev)
    xm = Xcm.mean(0, keepdim=True)
    Xc = Xcm - xm
    Xtec = Xte - xm
    C = (Xc.T @ Xc) / N
    sc = float(torch.diagonal(C).mean().item())
    Cn = C / sc

    # Exact LOO via SVD of Xc: W = (Xc^T Xc + lam I)^-1 Xc^T Y, lam = alpha * N * sc
    Us, Ss, _ = torch.linalg.svd(Xc, full_matrices=False)
    lam = alpha * N * sc
    filt = (Ss * Ss) / (Ss * Ss + lam)
    Yhat_tr = (Us * filt[None, :]) @ (Us.T @ Ptr_c) + pm
    h_ii = (Us.square() * filt[None, :]).sum(dim=1).clamp_max(0.995)
    E = (Ptr - Yhat_tr) / (1.0 - h_ii)[:, None]
    loo_cos = float((F.normalize(Ptr - E, dim=1) * F.normalize(Ptr_c, dim=1)).sum(1).mean().item())

    # Test prediction in PCA space
    Wp = torch.cholesky_solve((Xc.T @ Ptr_c) / (N * sc), torch.linalg.cholesky(Cn + alpha * torch.eye(D, device=dev)))
    Ph_te = Xtec @ Wp + pm

    # Full-space cosine similarity
    W_full = torch.cholesky_solve((Xc.T @ Zc) / (N * sc), torch.linalg.cholesky(Cn + alpha * torch.eye(D, device=dev)))
    Ph_full = Xtec @ W_full + ym
    cos_full = F.normalize(Ph_full, dim=1) @ F.normalize(Zbank, dim=1).T
    cos_pca = F.normalize(Ph_te, dim=1) @ F.normalize(Pbank, dim=1).T

    # Gaussian LL with LOO residual covariance
    Sigma_e = (E.T @ E) / max(N, 1)
    Sig_reg = (1.0 - ll_shrink) * Sigma_e + ll_shrink * torch.diag(torch.diagonal(Sigma_e))
    Sig_reg = Sig_reg + 1e-3 * float(torch.diagonal(Sig_reg).mean().item()) * torch.eye(d, device=dev)
    L = torch.linalg.cholesky(Sig_reg)
    Pmat = torch.cholesky_inverse(L)
    PB_proj = Pbank @ Pmat
    lp = Ph_te @ PB_proj.T - 0.5 * (Pbank * PB_proj).sum(dim=1)[None, :]

    return {
        "cos": row_std_np(cos_full.cpu().numpy()),
        "cos_pca": row_std_np(cos_pca.cpu().numpy()),
        "ll": row_std_np(lp.cpu().numpy()),
        "loo_cos": round(loo_cos, 4),
        "ll_row_std_raw": round(float(lp.std(dim=1).mean().item()), 4),
    }


class MLPDecoder(nn.Module):
    def __init__(self, in_dim: int, hid: int = 1024, out_dim: int = 512, drop: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp_ktrial(
    tr_z: np.ndarray,
    te_z: np.ndarray,
    Ztr: torch.Tensor,
    Zbank: torch.Tensor,
    d_pca: int = 512,
    seeds=(11, 22, 33),
    epochs: int = 40,
    bs: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    drop: float = 0.35,
    w_nce: float = 1.0,
    w_cos: float = 1.0,
    k_dist: tuple = (1, 2, 3, 4, 5),
    k_probs: tuple = (0.15, 0.15, 0.2, 0.2, 0.3),
    hid: int = 1024,
    device: str = "cuda:0",
) -> dict:
    """MLP decoder trained on random k-trial averages of distinct chars per batch.

    Loss = w_nce * InfoNCE + w_cos * (1 - cos(pred, target)).
    Test: mean over seeds of cosine sim to bank embeddings in target space; also returns avg embedding.
    """
    dev = torch.device(device)
    N, R, U, B = tr_z.shape
    D_in = U * B
    Xtr_all = torch.as_tensor(tr_z.reshape(N, R, D_in), dtype=torch.float32, device=dev)
    Xte_mean = torch.as_tensor(_to_char_means(te_z), dtype=torch.float32, device=dev)
    N_te = Xte_mean.shape[0]

    ym = Ztr.mean(0, keepdim=True)
    Ztr_c = Ztr - ym
    _, S_z, Vt_z = torch.linalg.svd(Ztr_c, full_matrices=False)
    d = min(d_pca, Vt_z.shape[0])
    Vp = Vt_z[:d]
    Ptr_raw = Ztr_c @ Vp.T
    Pbank_raw = (Zbank - ym) @ Vp.T
    scale_p = (S_z[:d] / math.sqrt(N)).clamp_min(1e-4) ** (-0.25)
    Ytr = F.normalize(Ptr_raw * scale_p[None, :], dim=1)
    Ybank = F.normalize(Pbank_raw * scale_p[None, :], dim=1)

    sim_acc = torch.zeros((N_te, Ybank.shape[0]), dtype=torch.float32, device=dev)
    reg_out_acc = torch.zeros((N_te, d), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev)
    for seed in seeds:
        torch.manual_seed(seed)
        gen.manual_seed(seed + 100)
        model = MLPDecoder(D_in, hid=hid, out_dim=d, drop=drop).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        steps_per_ep = max(1, (N * R) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15)
        logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=dev))
        opt_l = torch.optim.AdamW([logit_scale], lr=1e-3, weight_decay=0.0)

        perm_buf = torch.randperm(N, device=dev, generator=gen)
        ptr = 0
        for ep in range(epochs):
            model.train()
            for _ in range(steps_per_ep):
                if ptr + bs > N:
                    perm_buf = torch.randperm(N, device=dev, generator=gen)
                    ptr = 0
                idx = perm_buf[ptr:ptr + bs]  # guaranteed distinct chars in batch
                ptr += bs
                u_k = torch.rand(bs, device=dev, generator=gen)
                k_probs_t = torch.as_tensor(k_probs, dtype=torch.float32, device=dev)
                cdf = torch.cumsum(k_probs_t, dim=0)
                k_idx = torch.sum(u_k[:, None] > cdf[None, :], dim=1)
                k_vals = torch.as_tensor(k_dist, dtype=torch.long, device=dev)[k_idx].float()  # (bs,)

                u = torch.rand((bs, R), device=dev, generator=gen)
                order = torch.argsort(u, dim=1)
                ranks = torch.empty_like(order)
                ranks.scatter_(1, order, torch.arange(R, device=dev)[None, :].expand(bs, -1))
                weights = (ranks < k_vals[:, None].long()).float() / k_vals[:, None]
                xb = torch.einsum("br,brd->bd", weights, Xtr_all[idx])
                yb = Ytr[idx]

                opt.zero_grad(set_to_none=True)
                opt_l.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ze = F.normalize(model(xb).float(), dim=1)
                    temp = logit_scale.exp().clamp(2.0, 50.0)
                    logits = (ze @ yb.T) * temp
                    lab = torch.arange(bs, device=dev)
                    loss_nce = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
                    loss_cos = (1.0 - (ze * yb).sum(1)).mean()
                    loss = w_nce * loss_nce + w_cos * loss_cos
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                opt_l.step()
                sched.step()

        model.eval()
        with torch.no_grad():
            embs = []
            for s in range(0, N_te, 1024):
                embs.append(F.normalize(model(Xte_mean[s:s + 1024]).float(), dim=1))
            E = torch.cat(embs, 0)
            sim_acc += E @ Ybank.T
            reg_out_acc += E
        del model, opt, opt_l, sched, embs, E
        torch.cuda.empty_cache()

    sim_ens = (sim_acc / len(seeds)).cpu().numpy()
    E_avg = F.normalize(reg_out_acc / len(seeds), dim=1)
    return {
        "cos_pca": row_std_np(sim_ens),
        "E_avg": E_avg.cpu().numpy(),
    }
