"""Unified, leak-free Task 4 open-set pipeline shared by local CV and final production inference.

Strictly independent:
- Uses ONLY session6 labeled training trials of `tr_idx` characters (normalization, pre-cond, ridge,
  InfoNCE weights, PCA all fitted strictly on those training characters) and public visual prior
  (18,860 SourceHanSans renders of public CJK characters outside the 2,748 training glyphs).
- Never uses file row order, sample_id seeds, or external prediction caches.
- Production and CV confirmation both call `predict_from_raw()` identically.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_t4 import (
    WORK_DIR,
    fit_causal_pre_conditioner,
    apply_causal_pre_conditioner,
    load_pictures,
    ocf_per_image,
)
from full_eocf import FullResEOCF
from vis_features import v1_features_raw
from full_eocf import fast_directional_fields, fast_blur

BANK_NPZ = Path(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz")
RAW_VIS_CACHE = WORK_DIR / "raw_vis_features_v1.npz"


def load_bank() -> np.ndarray:
    with np.load(BANK_NPZ, allow_pickle=False) as z:
        imgs = z["images"]
    return (imgs >= 128).astype(np.float32)


def get_raw_vis_features(bin_pics: np.ndarray, bank_bin: np.ndarray, device: str = "cuda:0"):
    """Return cached raw unstandardized V1 (N,F_v) and OCF (N,F_o) feature arrays for train+bank."""
    if RAW_VIS_CACHE.exists():
        with np.load(RAW_VIS_CACHE, allow_pickle=False) as z:
            return z["tr_v1_raw"], z["bank_v1_raw"], z["tr_ocf_raw"], z["bank_ocf_raw"]

    def compute_v1(arr):
        with torch.inference_mode():
            return torch.cat([
                v1_features_raw(torch.as_tensor(arr[s:s+512], dtype=torch.float32, device=device), device)
                for s in range(0, len(arr), 512)
            ], dim=0).cpu().numpy().astype(np.float32)

    def compute_ocf(arr):
        out = []
        with torch.inference_mode():
            for s in range(0, len(arr), 512):
                x = torch.as_tensor(arr[s:s+512], dtype=torch.float32, device=device)
                chs = []
                for sig in (1, 2, 4):
                    d = fast_directional_fields(x, sig)
                    e = fast_blur(x if False else (d[:, 0]**2 + d[:, 1]**2 + d[:, 2]**2 + d[:, 3]**2), 2)
                    chs.append(F.avg_pool2d(d, 4).flatten(1))
                    chs.append(F.avg_pool2d(e[:, None], 4).flatten(1))
                out.append(torch.cat(chs, dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)

    t0 = time.time()
    tr_v1 = compute_v1(bin_pics)
    bank_v1 = compute_v1(bank_bin)
    tr_ocf = compute_ocf(bin_pics)
    bank_ocf = compute_ocf(bank_bin)
    np.savez(RAW_VIS_CACHE, tr_v1_raw=tr_v1, bank_v1_raw=bank_v1, tr_ocf_raw=tr_ocf, bank_ocf_raw=bank_ocf)
    print(f"[vis cache] computed & cached raw visual features in {time.time()-t0:.1f}s", flush=True)
    return tr_v1, bank_v1, tr_ocf, bank_ocf


def prep_evoked_fold(arr: dict, keys: List[str], tr_idx: np.ndarray, ev_te: np.ndarray, pre_te: np.ndarray, use_pc: bool = True):
    """Fit spike normalization/pre-cond on training characters' trials arr[k][tr_idx] only; apply to ev_te."""
    ev_tr = np.concatenate([arr[k][tr_idx] for k in keys], axis=-1)
    pre_tr = arr["tr_pre"][tr_idx]
    mu = ev_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(ev_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    tr_z = ((ev_tr - mu) / sd).astype(np.float32)
    te_z = ((ev_te - mu) / sd).astype(np.float32)
    if use_pc:
        pmu = pre_tr.mean(axis=(0, 1), keepdims=True)
        psd = np.maximum(pre_tr.std(axis=(0, 1), keepdims=True), 1e-6)
        ptz = ((pre_tr - pmu) / psd).astype(np.float32)
        pez = ((pre_te - pmu) / psd).astype(np.float32)
        cond = fit_causal_pre_conditioner(tr_z, ptz, n_pop_pcs=8, ridge=300.0)
        tr_z = apply_causal_pre_conditioner(cond, tr_z, ptz)
        te_z = apply_causal_pre_conditioner(cond, te_z, pez)
    mu2 = tr_z.mean(axis=(0, 1), keepdims=True)
    sd2 = np.maximum(tr_z.std(axis=(0, 1), keepdims=True), 1e-6)
    return ((tr_z - mu2) / sd2).astype(np.float32), ((te_z - mu2) / sd2).astype(np.float32)


def ridge_sim(tr_z: np.ndarray, te_z: np.ndarray, target_tr_t: torch.Tensor, bank_target_t: torch.Tensor, alpha: float) -> torch.Tensor:
    U, B = tr_z.shape[-2:]
    D = U * B
    N_tr = tr_z.shape[0]
    Xtr = torch.as_tensor(tr_z.mean(axis=1).reshape(N_tr, D), dtype=torch.float32, device="cuda")
    Xte = torch.as_tensor(te_z.mean(axis=1).reshape(te_z.shape[0], D), dtype=torch.float32, device="cuda")
    xm = Xtr.mean(0, keepdim=True)
    Xtr_c, Xte_c = Xtr - xm, Xte - xm
    C = (Xtr_c.T @ Xtr_c) / N_tr
    sc = float(torch.diagonal(C).mean().item())
    Cn = C / sc
    ym = target_tr_t.mean(0, keepdim=True)
    B_cross = (Xtr_c.T @ (target_tr_t - ym)) / (N_tr * sc)
    W = torch.cholesky_solve(B_cross, torch.linalg.cholesky(Cn + alpha * torch.eye(D, device="cuda")))
    Ph = F.normalize(Xte_c @ W + ym, dim=1)
    return Ph @ bank_target_t.T


class SpikeEmbedder(nn.Module):
    def __init__(self, in_dim: int, hid: int = 1024, emb_dim: int = 512, drop: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def train_infonce_sims(
    tr_z_infonce: np.ndarray,
    te_z_infonce: np.ndarray,
    Phi_v1_tr_t: torch.Tensor,
    bank_Phi_v1_t: torch.Tensor,
    seeds=(42, 1042),
    epochs: int = 40,
    device: str = "cuda:0",
) -> torch.Tensor:
    U, B = tr_z_infonce.shape[-2:]
    Xtr_trial = torch.as_tensor(tr_z_infonce.reshape(-1, U * B), dtype=torch.float32, device=device)
    Xte_trial = torch.as_tensor(te_z_infonce.reshape(-1, U * B), dtype=torch.float32, device=device)
    N_te, K_te = te_z_infonce.shape[:2]
    D_in = Xtr_trial.shape[1]

    mu_p = Phi_v1_tr_t.mean(0, keepdim=True)
    _, S_svd, Vt = torch.linalg.svd(Phi_v1_tr_t - mu_p, full_matrices=False)
    d_emb = 512
    Vp = Vt[:d_emb]
    scale_p = (S_svd[:d_emb] / math.sqrt(len(Phi_v1_tr_t))).clamp_min(1e-3) ** (-0.25)
    Ytr_char_t = F.normalize(((Phi_v1_tr_t - mu_p) @ Vp.T) * scale_p[None, :], dim=1)
    Y_bank = F.normalize(((bank_Phi_v1_t - mu_p) @ Vp.T) * scale_p[None, :], dim=1)

    sim_acc = torch.zeros((N_te, Y_bank.shape[0]), dtype=torch.float32, device=device)
    for seed in seeds:
        torch.manual_seed(seed)
        model = SpikeEmbedder(D_in, hid=1024, emb_dim=d_emb, drop=0.35).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
        bs = 256
        steps_per_ep = (len(Xtr_trial) + bs - 1) // bs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.2e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15)
        logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=device))
        opt_l = torch.optim.AdamW([logit_scale], lr=1e-3, weight_decay=0.0)
        n_trials = len(Xtr_trial)
        for ep in range(epochs):
            model.train()
            perm_t = torch.randperm(n_trials, device=device)
            for s in range(0, n_trials, bs):
                idx = perm_t[s:s + bs]
                xb = Xtr_trial[idx]
                yb = Ytr_char_t[idx // 5]
                opt.zero_grad(set_to_none=True)
                opt_l.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ze = model(xb)
                    temp = logit_scale.exp().clamp(2.0, 50.0)
                    logits = (ze @ yb.T) * temp
                    lab = torch.arange(len(xb), device=device)
                    loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                opt_l.step()
                sched.step()
        model.eval()
        with torch.no_grad():
            embs = [model(Xte_trial[s:s+1024]).float() for s in range(0, len(Xte_trial), 1024)]
            E = F.normalize(torch.cat(embs, 0).reshape(N_te, K_te, -1).mean(dim=1), dim=1)
            sim_acc += E @ Y_bank.T
        del model, opt, opt_l, sched
        torch.cuda.empty_cache()
    return sim_acc / len(seeds)


def row_std_np(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)


def compute_component_sims(
    arr: dict,
    raw_vis: tuple,
    tr_idx: np.ndarray,
    ev_te_raw: Dict[str, np.ndarray],
    pre_te: np.ndarray,
    bank_bin: np.ndarray,
    needed: Optional[set] = None,
    device: str = "cuda:0",
) -> Dict[str, np.ndarray]:
    """Compute row-standardized similarity components needed for fusion."""
    tr_v1_raw, bank_v1_raw, tr_ocf_raw, bank_ocf_raw = raw_vis
    needed = needed or {"ridge_ra_v1_a3", "ridge_ra_ocf_a3", "infonce_ens"}
    N_te = pre_te.shape[0]

    # Standardized V1 & OCF Phi fitted on tr_idx training images only
    mu_v = tr_v1_raw[tr_idx].mean(axis=0, keepdims=True)
    sd_v = tr_v1_raw[tr_idx].std(axis=0, keepdims=True) + 1e-4
    Phi_v1_tr_t = F.normalize(torch.as_tensor((tr_v1_raw[tr_idx] - mu_v) / sd_v, dtype=torch.float32, device=device), dim=1)
    bank_v1_t = F.normalize(torch.as_tensor((bank_v1_raw - mu_v) / sd_v, dtype=torch.float32, device=device), dim=1)

    out = {}
    need_v1_ridge = any(k.startswith("ridge_ra_v1") for k in needed)
    need_ocf_ridge = any(k.startswith("ridge_ra_ocf") for k in needed)
    need_nc = "infonce_ens" in needed

    if need_v1_ridge or need_ocf_ridge or need_nc:
        tr_ra, te_ra = prep_evoked_fold(
            arr, ["tr_rc12", "tr_aux"], tr_idx,
            np.concatenate([ev_te_raw["tr_rc12"], ev_te_raw["tr_aux"]], axis=-1),
            pre_te, use_pc=True,
        )
    if need_v1_ridge:
        for alpha, nm in [(1.5, "ridge_ra_v1_a1.5"), (3.0, "ridge_ra_v1_a3"), (6.0, "ridge_ra_v1_a6")]:
            if nm in needed:
                s = ridge_sim(tr_ra, te_ra, Phi_v1_tr_t, bank_v1_t, alpha)
                out[nm] = row_std_np(s.cpu().numpy())
                del s
        torch.cuda.empty_cache()
    if need_ocf_ridge:
        mu_o = tr_ocf_raw[tr_idx].mean(axis=0, keepdims=True)
        sd_o = tr_ocf_raw[tr_idx].std(axis=0, keepdims=True) + 1e-4
        Phi_ocf_tr_t = F.normalize(torch.as_tensor((tr_ocf_raw[tr_idx] - mu_o) / sd_o, dtype=torch.float32, device=device), dim=1)
        bank_ocf_t = F.normalize(torch.as_tensor((bank_ocf_raw - mu_o) / sd_o, dtype=torch.float32, device=device), dim=1)
        for alpha, nm in [(1.5, "ridge_ra_ocf_a1.5"), (3.0, "ridge_ra_ocf_a3")]:
            if nm in needed:
                s = ridge_sim(tr_ra, te_ra, Phi_ocf_tr_t, bank_ocf_t, alpha)
                out[nm] = row_std_np(s.cpu().numpy())
                del s
        del Phi_ocf_tr_t, bank_ocf_t
        torch.cuda.empty_cache()
    if need_nc:
        tr_ni, te_ni = prep_evoked_fold(
            arr, ["tr_rc12", "tr_b10", "tr_aux"], tr_idx,
            np.concatenate([ev_te_raw["tr_rc12"], ev_te_raw["tr_b10"], ev_te_raw["tr_aux"]], axis=-1),
            pre_te, use_pc=True,
        )
        s_nc = train_infonce_sims(tr_ni, te_ni, Phi_v1_tr_t, bank_v1_t, seeds=(42, 1042), epochs=40, device=device)
        out["infonce_ens"] = row_std_np(s_nc.cpu().numpy())
        del tr_ni, te_ni, s_nc
        torch.cuda.empty_cache()
    del Phi_v1_tr_t, bank_v1_t
    torch.cuda.empty_cache()
    return out


def default_predict_cfg() -> dict:
    """Default production config (overridable after fold0 results)."""
    return {
        "fusion_weights": {"ridge_ra_v1_a3": 0.6, "infonce_ens": 0.4},
        "pool_size": 6144,
        "eocf": {
            "T": 0.4,
            "top_mask_k": 64,
            "n_steps": 50,
            "mc_k": 10,
            "lr": 0.12,
            "tv_w": 0.0,
            "l1_w": 0.0,
        },
        "post": "gray",
        "eocf_seeds": [101],
    }


def predict_from_raw(
    arr: dict,
    raw_vis: tuple,
    tr_idx: np.ndarray,
    ev_te_raw: Dict[str, np.ndarray],
    pre_te: np.ndarray,
    bin_pics: np.ndarray,
    bank_bin: np.ndarray,
    cfg: dict,
    device: str = "cuda:0",
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """End-to-end Task 4 open-set predictor returning uint8-ready float [0,1] images + diagnostics."""
    t0 = time.time()
    fw = cfg["fusion_weights"]
    needed = set(fw.keys())
    comps = compute_component_sims(arr, raw_vis, tr_idx, ev_te_raw, pre_te, bank_bin, needed=needed, device=device)
    sim_full = np.zeros_like(next(iter(comps.values())))
    w_sum = sum(fw.values())
    for k, w in fw.items():
        sim_full += (w / w_sum) * comps[k]

    # Pool by marginal posterior mass of fused sim (input-only selection rule)
    M_pool = min(int(cfg.get("pool_size", 6144)), sim_full.shape[1])
    st = torch.as_tensor(sim_full, dtype=torch.float32, device=device)
    marg = torch.softmax(st, dim=1).sum(dim=0).cpu().numpy()
    pool_idx = np.argsort(-marg)[:M_pool]
    del st
    torch.cuda.empty_cache()

    pool_sim = sim_full[:, pool_idx]
    # row-std within pool
    pool_sim = (pool_sim - pool_sim.mean(axis=1, keepdims=True)) / (pool_sim.std(axis=1, keepdims=True) + 1e-8)

    ekw = dict(cfg["eocf"])
    # pool index order is permutation of bank rows -> pool_bin aligned with sim columns pool_idx
    pool_bin = bank_bin[pool_idx]
    pool = FullResEOCF(pool_bin, pad=int(cfg.get("pad", 20)), device=device)

    seeds = cfg.get("eocf_seeds", [101])
    acc = None
    for sd in seeds:
        p_s = pool.optimize(pool_sim, **ekw, init_mode="pmean", batch_rows=int(cfg.get("batch_rows", 32)), seed=int(sd))
        acc = p_s if acc is None else (acc + p_s)
    P_opt = acc / len(seeds)
    del pool
    torch.cuda.empty_cache()

    post = cfg.get("post", "gray")
    if post == "pow" or post.startswith("pow"):
        exp = float(cfg.get("pow_exp", post[3:] if len(post) > 3 else 1.15))
        P_out = np.clip(P_opt, 0, 1) ** exp
    elif post.startswith("mix_top1_"):
        frac_e = float(post.split("_")[-1]) / 100.0
        top1_img = bank_bin[sim_full.argmax(axis=1)]
        P_out = frac_e * P_opt + (1.0 - frac_e) * top1_img
    else:
        P_out = np.clip(P_opt, 0, 1)

    # Convert to submission uint8 exact values in [0,1] (PNG round-trip exact)
    u8 = (np.clip(P_out, 0, 1) * 255.0).round().astype(np.uint8)
    diag = {
        "elapsed_sec": round(time.time() - t0, 1),
        "sim_row_max_mean": round(float(sim_full.max(axis=1).mean()), 4),
        "pool_size": M_pool,
        "eocf_seeds": seeds,
    }
    if verbose:
        print(f"[predict_from_raw] N={len(u8)} done in {diag['elapsed_sec']}s (sim_max={diag['sim_row_max_mean']})", flush=True)
    return u8, diag
