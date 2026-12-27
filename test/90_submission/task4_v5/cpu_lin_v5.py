"""Pure-CPU neural feature prep, dual-space ridge / Wiener / Gaussian-LL decoders, and crisp synthesis.

All fits use ONLY training characters (tr_idx) and their labels; query/test arrays are transformed
with training-fitted parameters. Linear algebra uses torch CPU (no scipy BLAS segfault risk).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

torch.set_num_threads(8)

REPO = Path(r"D:\WORK\siclink")
WORK = Path(r"E:\siclink_work\task4_v5")
V4_WORK = Path(r"D:\data\siclink\work\t4_v4")


def row_std_np(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return ((a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def rc_from_bins(cnt: np.ndarray, centers_ms: Sequence[float], width_ms: float) -> np.ndarray:
    nb = cnt.shape[-1]
    t_bin = (np.arange(nb) + 0.5) * 5.0
    w = np.zeros((len(centers_ms), nb), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_bin - float(c))
        m = dist < width_ms
        w[k, m] = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
    w = w / (w.sum(axis=1, keepdims=True) + 1e-8)
    return np.sqrt(np.einsum("...b,kb->...k", cnt.astype(np.float32), w) + 0.375).astype(np.float32)


def bin_sqrt(cnt: np.ndarray, edges_ms: Sequence[int]) -> np.ndarray:
    # cnt bins are 5ms each starting at 0ms
    outs = []
    for a, b in zip(edges_ms[:-1], edges_ms[1:]):
        i0, i1 = a // 5, b // 5
        outs.append(np.sqrt(cnt[..., i0:i1].sum(axis=-1, keepdims=True) + 0.375).astype(np.float32))
    return np.concatenate(outs, axis=-1)


def build_neural_dict(mouse: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Return dict name -> (2748,5,U,B), pre (2748,5,U,2), cnt (2748,5,U,50)."""
    with np.load(WORK / f"s6_{mouse}_cnt5.npz", allow_pickle=False) as zc:
        cnt = zc["tr"]
    with np.load(V4_WORK / f"s6_{mouse}_features_v1.npz", allow_pickle=False) as zv:
        rc12 = zv["tr_rc12"]
        rc12ns = zv["tr_rc12ns"]
        b10 = zv["tr_b10"]
        aux = zv["tr_aux"]
        pre = zv["tr_pre"]
    rcw10 = rc_from_bins(cnt, np.linspace(40, 240, 10), 34.0)
    rcw12w = rc_from_bins(cnt, np.linspace(36, 244, 12), 28.0)
    rc_early = rc_from_bins(cnt, [35, 48, 62, 76, 92], 24.0)
    rc_late = rc_from_bins(cnt, [105, 125, 148, 175, 205, 235], 32.0)
    # per-trial per-unit baseline subtraction (in sqrt space)
    base_u = np.sqrt(cnt[..., 0:6].mean(axis=-1, keepdims=True) + 0.375).astype(np.float32)
    rcw10_bs = (rcw10 - base_u).astype(np.float32)
    # per-trial global gain normalization (unit norm per trial)
    nrm = np.sqrt((rcw10.astype(np.float64) ** 2).mean(axis=(2, 3), keepdims=True)).astype(np.float32) + 1e-6
    rcw10_tn = (rcw10 / nrm).astype(np.float32)
    feats = {
        "rcw10": rcw10,
        "rc12": rc12,
        "rc12ns": rc12ns,
        "rcw10_aux": np.concatenate([rcw10, aux], axis=-1),
        "rcw10_bs_aux": np.concatenate([rcw10_bs, aux], axis=-1),
        "rcw10_tn_aux": np.concatenate([rcw10_tn, aux], axis=-1),
        "rcw12w_aux": np.concatenate([rcw12w, aux], axis=-1),
        "rc12_aux": np.concatenate([rc12, aux], axis=-1),
        "rc12_rcns_aux": np.concatenate([rc12, rc12ns, aux], axis=-1),
        "rcw_el_aux": np.concatenate([rc_early, rc_late, aux], axis=-1),
        "rcw10_b10_aux": np.concatenate([rcw10, b10, aux], axis=-1),
        "rcw_el_b10_aux": np.concatenate([rc_early, rc_late, b10, aux], axis=-1),
        "b5_aux": np.concatenate([np.sqrt(cnt[..., 6:48:2] + 0.375).astype(np.float32), aux], axis=-1),
    }
    return feats, pre, cnt


def precond_cpu(
    ev_tr: np.ndarray,
    pre_tr: np.ndarray,
    ev_te: np.ndarray,
    pre_te: np.ndarray,
    mode: str = "v4",
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> tuple[np.ndarray, np.ndarray]:
    mu = ev_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(ev_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    tr_z = ((ev_tr - mu) / sd).astype(np.float32)
    te_z = ((ev_te - mu) / sd).astype(np.float32)
    if mode != "none":
        pmu = pre_tr.mean(axis=(0, 1), keepdims=True)
        psd = np.maximum(pre_tr.std(axis=(0, 1), keepdims=True), 1e-6)
        p_tr_z = ((pre_tr - pmu) / psd).astype(np.float32)
        p_te_z = ((pre_te - pmu) / psd).astype(np.float32)
        N_c, R, U, B = tr_z.shape
        Bp = p_tr_z.shape[-1]
        if mode == "v4":
            res = (tr_z - tr_z.mean(axis=1, keepdims=True)).reshape(-1, U, B).astype(np.float64)
            N_tr = N_c * R
            P_tr = p_tr_z.reshape(N_tr, U * Bp).astype(np.float64)
            p_mu = P_tr.mean(axis=0, keepdims=True)
            P_c = P_tr - p_mu
            _, evecs = np.linalg.eigh((P_c.T @ P_c) / N_tr)
            V_pop = evecs[:, -n_pop_pcs:]
            Z_pop = P_c @ V_pop
            eye = np.eye(Bp + n_pop_pcs, dtype=np.float64) * ridge
            W_all = np.empty((U, Bp + n_pop_pcs, B), dtype=np.float64)
            for u in range(U):
                Xu = np.concatenate([p_tr_z[..., u, :].reshape(N_tr, Bp).astype(np.float64), Z_pop], axis=1)
                W_all[u] = np.linalg.solve(Xu.T @ Xu + eye, Xu.T @ res[:, u, :])
            for arr_z, arr_p in ((tr_z, p_tr_z), (te_z, p_te_z)):
                sh = arr_z.shape
                Ntot = sh[0] * sh[1]
                P = arr_p.reshape(Ntot, U * Bp).astype(np.float64) - p_mu
                Zp = P @ V_pop
                out = arr_z.reshape(Ntot, U, B).astype(np.float64).copy()
                for u in range(U):
                    Xu = np.concatenate([arr_p[..., u, :].reshape(Ntot, Bp).astype(np.float64), Zp], axis=1)
                    out[:, u, :] -= Xu @ W_all[u]
                arr_z[:] = out.reshape(sh).astype(np.float32)
        elif mode == "trial_demean":
            # remove each trial's population mean across units/bins at each time bin
            tr_z = tr_z - tr_z.mean(axis=2, keepdims=True)
            te_z = te_z - te_z.mean(axis=2, keepdims=True)
    mu2 = tr_z.mean(axis=(0, 1), keepdims=True)
    sd2 = np.maximum(tr_z.std(axis=(0, 1), keepdims=True), 1e-6)
    return ((tr_z - mu2) / sd2).astype(np.float32), ((te_z - mu2) / sd2).astype(np.float32)


def std_visual(Ztr_raw: np.ndarray, Zbank_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = Ztr_raw.mean(axis=0, keepdims=True)
    sd = Ztr_raw.std(axis=0, keepdims=True) + 1e-4
    return ((Ztr_raw - mu) / sd).astype(np.float32), ((Zbank_raw - mu) / sd).astype(np.float32)


def t_row_std(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-8)


class DualRidgeEngine:
    """Char-mean dual ridge using Gram eigendecomposition; supports many targets/alphas cheaply."""

    def __init__(self, tr_z: np.ndarray, te_z: np.ndarray, kernel: str = "linear", gamma: float = 1.0):
        # tr_z: (N, R, U, B), te_z: (Nte, Rt, U, B)
        N = tr_z.shape[0]
        D = tr_z.shape[-2] * tr_z.shape[-1]
        Xcm = torch.from_numpy(tr_z.mean(axis=1).reshape(N, D))
        Xqm = torch.from_numpy(te_z.mean(axis=1).reshape(te_z.shape[0], D))
        self.xm = Xcm.mean(0, keepdim=True)
        self.Xc = Xcm - self.xm
        self.Xqc = Xqm - self.xm
        if kernel == "linear":
            K = (self.Xc @ self.Xc.T) / N
            Kq = (self.Xqc @ self.Xc.T) / N
        elif kernel == "rbf":
            sq = (self.Xc * self.Xc).sum(1)
            D2 = (sq[:, None] + sq[None, :] - 2.0 * (self.Xc @ self.Xc.T)).clamp_min(0)
            med = float(D2.median().item())
            K = torch.exp(-gamma * D2 / max(med, 1e-8))
            D2q = ((self.Xqc * self.Xqc).sum(1)[:, None] + sq[None, :] - 2.0 * (self.Xqc @ self.Xc.T)).clamp_min(0)
            Kq = torch.exp(-gamma * D2q / max(med, 1e-8))
        elif kernel == "poly2":
            K = (self.Xc @ self.Xc.T / D + 1.0).square()
            Kq = (self.Xqc @ self.Xc.T / D + 1.0).square()
        else:
            raise ValueError(kernel)
        # center kernel matrices using training column/row means
        cm = K.mean(0, keepdim=True)  # (1, N)
        Kq = Kq - cm - Kq.mean(1, keepdim=True) + K.mean()
        K = K - cm - cm.T + K.mean()
        self.sc = max(float(torch.diagonal(K).mean().item()), 1e-8)
        K = K / self.sc
        Kq = Kq / self.sc
        ev, U = torch.linalg.eigh(K)
        self.ev = ev.clamp_min(0.0)
        self.U = U
        self.U2 = U.square()
        self.Kq = Kq
        self.N = N

    def filter_mats(self, alpha: float):
        filt = self.ev / (self.ev + alpha)
        inv = 1.0 / (self.ev + alpha)
        A_te = (self.Kq @ self.U) * inv[None, :]  # (Nte, N)
        h_ii = (self.U2 @ filt).clamp_max(0.995)  # (N,)
        return A_te, filt, h_ii

    def eval_family(
        self,
        Ztr_std: np.ndarray,
        Zbank_std: np.ndarray,
        tag: str,
        alphas: Sequence[float],
        d_pca: int = 512,
        ll_shrinks: Sequence[float] = (0.8,),
        kinds: Sequence[str] = ("cos", "ll", "cos_pca"),
        pca_exps: Sequence[float] = (0.0, 0.25),
        ll_iso: bool = True,
    ) -> tuple[Dict[str, np.ndarray], List[dict]]:
        Ytr = torch.from_numpy(Ztr_std)
        Ybank = torch.from_numpy(Zbank_std)
        ym = Ytr.mean(0, keepdim=True)
        Yc = Ytr - ym
        UtY = self.U.T @ Yc
        Ybank_n = torch.nn.functional.normalize(Ybank, dim=1)

        d = min(d_pca, self.N - 1, Yc.shape[1])
        Vp = None
        if "ll" in kinds or "cos_pca" in kinds:
            torch.manual_seed(0)
            _, _, V = torch.pca_lowrank(Yc, q=d, center=False)
            Vp = V[:, :d].T  # (d, F) orthonormal
        out = {}
        diags = []
        for alpha in alphas:
            A_te, filt, h_ii = self.filter_mats(alpha)
            base = f"{tag}_a{alpha:g}"
            if "cos" in kinds:
                Ph = A_te @ UtY
                s = t_row_std(torch.nn.functional.normalize(Ph, dim=1) @ Ybank_n.T)
                out[f"{base}__cos"] = s.numpy()
                del Ph, s
            if "ll" in kinds or "cos_pca" in kinds:
                Ptr_raw = Yc @ Vp.T
                Pbank_raw = (Ybank - ym) @ Vp.T
                for pe in pca_exps:
                    # gentle PCA variance reweighting: exponent pe in [0, 0.5]
                    scale = (Ptr_raw.std(0) + 1e-6) ** (-2.0 * pe)
                    Ptr_s = Ptr_raw * scale[None, :]
                    Pbank_s = Pbank_raw * scale[None, :]
                    pm = Ptr_s.mean(0, keepdim=True)
                    Pc = Ptr_s - pm
                    Pb = Pbank_s - pm
                    UtP = self.U.T @ Pc
                    Ph_c = A_te @ UtP
                    tag_p = f"{base}_pe{pe:g}" if len(pca_exps) > 1 else base
                    if "cos_pca" in kinds:
                        s_pca = t_row_std(torch.nn.functional.normalize(Ph_c, dim=1) @ torch.nn.functional.normalize(Pb, dim=1).T)
                        out[f"{tag_p}__cos_pca_d{d}"] = s_pca.numpy()
                        del s_pca
                    if "ll" in kinds:
                        Yhat = self.U @ (filt[:, None] * UtP)
                        E_loo = (Pc - Yhat) / (1.0 - h_ii)[:, None]
                        loo_cos = float(torch.nn.functional.cosine_similarity(Yhat, Pc, dim=1).mean().item())
                        Sigma_e = (E_loo.T @ E_loo) / self.N
                        mean_d = float(torch.diagonal(Sigma_e).mean().item())
                        for sh in ll_shrinks:
                            target_cov = (mean_d * torch.eye(d)) if ll_iso else torch.diag(torch.diagonal(Sigma_e))
                            Sig_r = (1.0 - sh) * Sigma_e + sh * target_cov
                            Sig_r = Sig_r + 1e-3 * mean_d * torch.eye(d)
                            L = torch.linalg.cholesky(Sig_r)
                            Pmat = torch.cholesky_inverse(L)
                            PB = Pb @ Pmat
                            lp = Ph_c @ PB.T - 0.5 * (Pb * PB).sum(dim=1)[None, :]
                            raw_std = float(lp.std(dim=1).mean().item())
                            key = f"{tag_p}__ll_d{d}_s{sh:g}" + ("iso" if ll_iso else "diag")
                            out[key] = t_row_std(lp).numpy()
                            diags.append({"key": key, "loo_cos": round(loo_cos, 4), "lp_raw_row_std": round(raw_std, 3)})
                            del lp, Pmat, PB, L
                    del Ptr_s, Pbank_s, Pc, Pb, Ph_c, UtP
                del Ptr_raw, Pbank_raw
        return out, diags

    def wiener_cos(
        self,
        tr_z_4d: np.ndarray,
        te_z_4d: np.ndarray,
        Ztr_std: np.ndarray,
        Zbank_std: np.ndarray,
        alpha: float = 3.0,
        k_eff: float = 5.0,
        noise_shrink: float = 0.5,
    ) -> np.ndarray:
        """GLS Wiener using S_signal + (1/k_eff) S_noise_sh as input covariance (full D space)."""
        N, R, U, B = tr_z_4d.shape
        D = U * B
        Xcm = torch.from_numpy(tr_z_4d.mean(axis=1).reshape(N, D))
        Xqm = torch.from_numpy(te_z_4d.mean(axis=1).reshape(te_z_4d.shape[0], D))
        xm = Xcm.mean(0, keepdim=True)
        Xc = Xcm - xm
        Xqc = Xqm - xm
        tr_t = torch.from_numpy(tr_z_4d.reshape(N, R, D))
        res = (tr_t - tr_t.mean(1, keepdim=True)).reshape(N * R, D)
        Sn = (res.T @ res) / (N * (R - 1))
        Sn_sh = (1.0 - noise_shrink) * Sn + noise_shrink * torch.diag(torch.diagonal(Sn))
        Stot = (Xc.T @ Xc) / N
        Ssig = Stot - Sn / R
        evals, evecs = torch.linalg.eigh(Ssig.double())
        floor = float(torch.diagonal(Stot).mean().item()) * 1e-3
        evals = torch.clamp(evals, min=floor)
        Ssig_psd = ((evecs * evals[None, :]) @ evecs.T).float()
        Ceff = Ssig_psd + (1.0 / k_eff) * Sn_sh
        sc = float(torch.diagonal(Ceff).mean().item())
        Cn = Ceff / sc
        L = torch.linalg.cholesky(Cn + alpha * torch.eye(D))
        Ytr = torch.from_numpy(Ztr_std)
        ym = Ytr.mean(0, keepdim=True)
        Yc = Ytr - ym
        Sxy = (Xc.T @ Yc) / (N * sc)
        W = torch.cholesky_solve(Sxy, L)
        Ph = Xqc @ W + ym
        Ybank_n = torch.nn.functional.normalize(torch.from_numpy(Zbank_std), dim=1)
        s = t_row_std(torch.nn.functional.normalize(Ph, dim=1) @ Ybank_n.T)
        return s.numpy()


# ---------------- Synthesis helpers (CPU) ----------------

def softmax_post(sim: np.ndarray, T: float, top_k: Optional[int] = None) -> np.ndarray:
    s = sim.astype(np.float32)
    if top_k is not None and top_k < s.shape[1]:
        idx = np.argpartition(-s, kth=top_k - 1, axis=1)[:, :top_k]
        mask = np.full_like(s, -1e9)
        np.put_along_axis(mask, idx, np.take_along_axis(s, idx, axis=1), axis=1)
        s = mask
    z = (s - s.max(axis=1, keepdims=True)) / max(T, 1e-6)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p.astype(np.float32)


def pmean_img(post: np.ndarray, bank_bin: np.ndarray) -> np.ndarray:
    return (post @ bank_bin.reshape(len(bank_bin), -1)).reshape(-1, 64, 64).astype(np.float32)


def quantile_binary(img: np.ndarray, q: float) -> np.ndarray:
    flat = img.reshape(len(img), -1)
    thr = np.quantile(flat, q, axis=1).reshape(-1, 1, 1)
    return (img > thr).astype(np.float32)


def sigmoid_sharp(img: np.ndarray, q: float, beta: float) -> np.ndarray:
    flat = img.reshape(len(img), -1)
    thr = np.quantile(flat, q, axis=1).reshape(-1, 1, 1)
    sd = flat.std(axis=1).reshape(-1, 1, 1) + 1e-6
    z = beta * (img - thr) / sd
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))).astype(np.float32)


def topm_vote(post: np.ndarray, bank_bin: np.ndarray, m: int = 5, power: float = 1.0, min_thr: float = 0.5) -> np.ndarray:
    N = post.shape[0]
    idx = np.argpartition(-post, kth=m - 1, axis=1)[:, :m]  # (N, m)
    w = np.take_along_axis(post, idx, axis=1) ** power
    w = w / w.sum(axis=1, keepdims=True)
    imgs = bank_bin[idx]  # (N, m, 64, 64)
    acc = (imgs * w[:, :, None, None]).sum(axis=1)
    return (acc >= min_thr).astype(np.float32)


def unsharp(img: np.ndarray, sigma: float = 2.0, amount: float = 1.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    bl = np.stack([gaussian_filter(im, sigma=sigma) for im in img], axis=0)
    return np.clip(img + amount * (img - bl), 0.0, 1.0).astype(np.float32)
