"""Shared Production Utilities for SiClink V1_Pro 3-Paradigm Pipeline.

Ensures 100% identical preprocessing, causal [0-35ms] pre-evoked conditioning,
Empirical-Bayes shrinkage weight fitting/application, global NLL temperature calibration,
and checkpoint serialization across training and Tasks 1, 2, and 3 inference.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    fit_apply_causal_pre_cond,
    load_catalog,
    load_mouse_train_tensors,
    load_npz,
    sinkhorn_log,
    zscore_session,
)
from v1_encoder import V1SpatiotemporalEncoder, build_image_inputs

PROD_DIR = Path("/data/siclink/work/prod_v1")

# 4 diverse compact bio-plausible V1 CNN views (all SwapGuard-proven!)
CNN_VIEWS = [
    dict(
        name="A1_v1pro_rc12_ansc",
        rep="rc12",
        tf="anscombe",
        use_gabor=True,
        gabor_scales=2,
        dilated_res=True,
        use_ema=True,
        temp_rank=6,
        per_unit_temp=True,
        n_full_seeds=6,
        epochs=95,
    ),
    dict(
        name="A2_v1pro_rc12_raw",
        rep="rc12",
        tf="raw",
        use_gabor=True,
        gabor_scales=2,
        dilated_res=True,
        use_ema=True,
        temp_rank=6,
        per_unit_temp=True,
        n_full_seeds=6,
        epochs=95,
    ),
    dict(
        name="A3_v1pro_rc12ns_ansc",
        rep="rc12_ns",
        tf="anscombe",
        use_gabor=True,
        gabor_scales=1,
        dilated_res=True,
        use_ema=True,
        temp_rank=6,
        per_unit_temp=True,
        n_full_seeds=4,
        epochs=95,
    ),
    dict(
        name="A4_v1pro_bin5_ansc",
        rep="bin5",
        tf="anscombe",
        use_gabor=True,
        gabor_scales=1,
        dilated_res=False,
        use_ema=True,
        temp_rank=3,
        per_unit_temp=True,
        n_full_seeds=4,
        epochs=95,
    ),
]


def fit_global_temp_nll(
    ll: np.ndarray,
    gt_idx: np.ndarray,
    device: str = "cuda:0",
    refine: bool = True,
) -> float:
    """Single global scalar NLL temperature T > 0 (preserves heteroscedastic per-row SNR!).

    Uses a 2-stage log-space coarse grid + golden-section refinement (<0.05% relative precision)
    to eliminate grid-discretization jitter.
    """
    use_gpu = (device is not None and str(device).startswith("cuda") and torch.cuda.is_available())
    dev = device if use_gpu else "cpu"
    with torch.inference_mode():
        Lt = torch.as_tensor(ll, dtype=torch.float32, device=dev)
        Lt = Lt - Lt.mean(dim=1, keepdim=True)
        gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=dev)
        rows = torch.arange(len(gt_idx), device=dev)
        gt_v = Lt[rows, gt_t]

        def eval_nll(t_val: float) -> float:
            inv_t = 1.0 / max(float(t_val), 1e-6)
            return float((torch.logsumexp(Lt * inv_t, dim=1) - gt_v * inv_t).mean().item())

        grid = np.geomspace(0.15, 32.0, 72)
        nlls = [eval_nll(float(t)) for t in grid]
        best_i = int(np.argmin(nlls))
        best_t = float(grid[best_i])
        best_nll = nlls[best_i]
        if not refine:
            return best_t

        a = float(np.log(grid[max(0, best_i - 1)]))
        b = float(np.log(grid[min(len(grid) - 1, best_i + 1)]))
        invphi = (np.sqrt(5.0) - 1.0) / 2.0
        invphi2 = (3.0 - np.sqrt(5.0)) / 2.0
        c = a + invphi2 * (b - a)
        d = a + invphi * (b - a)
        fc = eval_nll(float(np.exp(c)))
        fd = eval_nll(float(np.exp(d)))
        for _ in range(12):
            if fc < fd:
                b, d, fd = d, c, fc
                c = a + invphi2 * (b - a)
                fc = eval_nll(float(np.exp(c)))
            else:
                a, c, fc = c, d, fd
                d = a + invphi * (b - a)
                fd = eval_nll(float(np.exp(d)))
        for cand_log, cand_f in ((c, fc), (d, fd), (0.5 * (a + b), eval_nll(float(np.exp(0.5 * (a + b)))))):
            if cand_f < best_nll:
                best_nll, best_t = cand_f, float(np.exp(cand_log))
        return best_t


def fit_sinkhorn_temp_nll(
    ll: np.ndarray,
    gt_idx: np.ndarray,
    n_iters: int = 40,
    device: str = "cuda:0",
    refine: bool = True,
) -> float:
    """Fit global temperature T > 0 minimizing exact Sinkhorn doubly-stochastic posterior NLL.

    Uses GPU-resident log-domain Sinkhorn with 2-stage coarse grid + log-space golden-section
    refinement (<0.05% relative precision, eliminating the +-0.03 jitter of a 28-point grid).
    """
    use_gpu = (device is not None and str(device).startswith("cuda") and torch.cuda.is_available())
    if use_gpu:
        with torch.inference_mode():
            L_base = torch.as_tensor(ll, dtype=torch.float32, device=device)
            N, M = L_base.shape
            gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=device)
            rows_t = torch.arange(N, device=device)
            if M > N:
                log_r = torch.zeros(N + 1, dtype=torch.float32, device=device)
                log_r[-1] = float(np.log(float(M - N)))
                zero_row = torch.zeros((1, M), dtype=torch.float32, device=device)

            def eval_nll(t_val: float) -> float:
                L = L_base / max(float(t_val), 1e-6)
                if M == N:
                    L = L - L.max(dim=1, keepdim=True).values
                    log_u = torch.zeros(N, dtype=torch.float32, device=device)
                    log_v = torch.zeros(M, dtype=torch.float32, device=device)
                    for _ in range(n_iters):
                        log_u = -torch.logsumexp(L + log_v[None, :], dim=1)
                        log_v = -torch.logsumexp(L + log_u[:, None], dim=0)
                    P = torch.exp(L + log_u[:, None] + log_v[None, :])
                else:
                    assert M > N, "Rectangular Sinkhorn requires M >= N"
                    L_pad = torch.cat([L - L.max(dim=1, keepdim=True).values, zero_row], dim=0)
                    log_u = torch.zeros(N + 1, dtype=torch.float32, device=device)
                    log_v = torch.zeros(M, dtype=torch.float32, device=device)
                    for _ in range(n_iters):
                        log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
                        log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
                    P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
                P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
                return float(-torch.log(P[rows_t, gt_t].clamp_min(1e-12)).mean().item())
    else:
        rows = np.arange(len(gt_idx))

        def eval_nll(t_val: float) -> float:
            P = sinkhorn_log(ll, temp=float(t_val), n_iters=n_iters, device=device)
            return float(-np.log(np.maximum(P[rows, gt_idx], 1e-12)).mean())

    grid = np.geomspace(0.04, 16.0, 36) if refine else np.geomspace(0.20, 4.0, 28)
    nlls = [eval_nll(float(t)) for t in grid]
    best_i = int(np.argmin(nlls))
    best_t = float(grid[best_i])
    best_nll = nlls[best_i]
    if not refine:
        return best_t

    a = float(np.log(grid[max(0, best_i - 1)]))
    b = float(np.log(grid[min(len(grid) - 1, best_i + 1)]))
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - np.sqrt(5.0)) / 2.0
    c = a + invphi2 * (b - a)
    d = a + invphi * (b - a)
    fc = eval_nll(float(np.exp(c)))
    fd = eval_nll(float(np.exp(d)))
    for _ in range(12):
        if fc < fd:
            b, d, fd = d, c, fc
            c = a + invphi2 * (b - a)
            fc = eval_nll(float(np.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = eval_nll(float(np.exp(d)))
    mid = 0.5 * (a + b)
    for cand_log, cand_f in ((c, fc), (d, fd), (mid, eval_nll(float(np.exp(mid))))):
        if cand_f < best_nll:
            best_nll, best_t = cand_f, float(np.exp(cand_log))
    return best_t


def fit_eb_weights(
    W: np.ndarray,
    Y_cal: np.ndarray,
    src_cal_list: List[np.ndarray],
    ridge_w: float = 50.0,
) -> np.ndarray:
    """Fit non-negative per-eigen-direction James-Stein EB weights (D, K_src) strictly on held-out calibration proxy."""
    K_src = len(src_cal_list)
    D = W.shape[1]
    Yw = Y_cal.astype(np.float64) @ W
    S_cal = np.stack([s.astype(np.float64) @ W for s in src_cal_list], axis=0)  # (K, N, D)
    prior_w = np.zeros(K_src, dtype=np.float64)
    prior_w[0] = 1.0
    reg = ridge_w * np.eye(K_src, dtype=np.float64)
    W_eb = np.zeros((D, K_src), dtype=np.float64)
    for d in range(D):
        X = S_cal[:, :, d].T
        y = Yw[:, d]
        w = np.linalg.solve(X.T @ X + reg, X.T @ y + ridge_w * prior_w)
        W_eb[d] = np.maximum(w, 0.0)
    return W_eb.astype(np.float32)


def apply_eb_weights(W: np.ndarray, W_eb: np.ndarray, src_list: List[np.ndarray], W_inv: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply saved per-eigen-direction EB weights (D, K_src) to source templates [enc, emp1, ...]."""
    S_w = np.stack([s.astype(np.float64) @ W for s in src_list], axis=-1)  # (M, D, K)
    out_w = np.einsum("mdk,dk->md", S_w, W_eb.astype(np.float64))
    if W_inv is None:
        W_inv = np.linalg.inv(W)
    return (out_w @ W_inv).astype(np.float32)


def save_scorer(path: Path, sc: CalibratedWhitenedScorer, extra: Optional[dict] = None):
    d = {
        "alpha": np.array(sc.alpha, dtype=np.float64),
        "W": sc.W,
        "V_base": sc.V_base,
    }
    if sc.a is not None:
        d["a"] = sc.a
        d["b"] = sc.b
        d["H"] = sc.H
    if extra:
        d.update(extra)
    np.savez(path, **d)


def load_scorer(path: Path) -> Tuple[CalibratedWhitenedScorer, dict]:
    with np.load(path, allow_pickle=False) as z:
        sc = CalibratedWhitenedScorer(alpha=float(z["alpha"]))
        sc.W = z["W"].astype(np.float64)
        sc.V_base = z["V_base"].astype(np.float64)
        if "a" in z:
            sc.a = z["a"].astype(np.float64)
            sc.b = z["b"].astype(np.float64)
            sc.H = z["H"].astype(np.float64)
        extra = {k: z[k] for k in z.files if k not in ("alpha", "W", "V_base", "a", "b", "H")}
    return sc, extra


def save_v1_checkpoint(path: Path, model: V1SpatiotemporalEncoder, view_cfg: dict):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_units": model.n_units,
        "n_bins": model.n_bins,
        "n_sessions": model.n_sessions,
        "in_ch": model.core[0].in_channels,
        "core_ch": model.core_ch,
        "temp_rank": model.temp_rank,
        "per_unit_temp": model.per_unit_temp,
        "dilated_res": view_cfg["dilated_res"],
    }, path)


def load_v1_checkpoint(path: Path, device: str = "cuda:0") -> V1SpatiotemporalEncoder:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = V1SpatiotemporalEncoder(
        n_units=ckpt["n_units"],
        n_bins=ckpt["n_bins"],
        n_sessions=ckpt["n_sessions"],
        in_ch=ckpt["in_ch"],
        core_ch=ckpt["core_ch"],
        temp_rank=ckpt["temp_rank"],
        per_unit_temp=ckpt["per_unit_temp"],
        dilated_res=ckpt["dilated_res"],
    )
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m.to(device)


def preprocess_train_and_test_same_session(
    ev_tr_raw_4d: np.ndarray,
    pre_tr_raw_4d: np.ndarray,
    ev_te_raw_4d: np.ndarray,
    pre_te_raw_4d: np.ndarray,
    zscore_test_by_train: bool = True,
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leak-free same-session z-score + causal [0-35ms] pre-evoked conditioning.

    ev_tr_raw_4d: (N_c, R_tr, U, B)
    ev_te_raw_4d: (N_te, K_te, U, B)
    """
    U, B = ev_tr_raw_4d.shape[-2], ev_tr_raw_4d.shape[-1]
    tr_z, mu, sd = zscore_session(ev_tr_raw_4d)
    p_tr_z, p_mu, p_sd = zscore_session(pre_tr_raw_4d)
    if zscore_test_by_train:
        te_z = ((ev_te_raw_4d - mu) / sd).astype(np.float32)
        p_te_z = ((pre_te_raw_4d - p_mu) / p_sd).astype(np.float32)
    else:
        te_z, _, _ = zscore_session(ev_te_raw_4d)
        p_te_z, _, _ = zscore_session(pre_te_raw_4d)

    res = (tr_z - tr_z.mean(axis=1, keepdims=True)).reshape(-1, U, B)
    p_tr_flat = p_tr_z.reshape(-1, U, 2)
    tr_dn = fit_apply_causal_pre_cond(res, p_tr_flat, tr_z.reshape(-1, U, B), p_tr_flat, n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(tr_z.shape)
    te_dn = fit_apply_causal_pre_cond(res, p_tr_flat, te_z.reshape(-1, U, B), p_te_z.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(te_z.shape)

    tr_out, mu_c, sd_c = zscore_session(tr_dn)
    if zscore_test_by_train:
        te_out = ((te_dn - mu_c) / sd_c).astype(np.float32)
    else:
        te_out, _, _ = zscore_session(te_dn)
    return tr_out, te_out


def preprocess_train_and_test_cross_day(
    ev_tr_list: List[np.ndarray],
    pre_tr_list: List[np.ndarray],
    ev_te_4d: np.ndarray,
    pre_te_4d: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Leak-free cross-day z-score (each session standardized independently) + causal [0-35ms] pre-cond fitted on training days."""
    U, B = ev_tr_list[0].shape[-2], ev_tr_list[0].shape[-1]
    ev_tr_z = [zscore_session(x)[0] for x in ev_tr_list]
    pre_tr_z = [zscore_session(x)[0] for x in pre_tr_list]
    ev_te_z = zscore_session(ev_te_4d)[0]
    pre_te_z = zscore_session(pre_te_4d)[0]

    res_pc = np.concatenate([(x - x.mean(axis=1, keepdims=True)).reshape(-1, U, B) for x in ev_tr_z], axis=0)
    pre_pc = np.concatenate([x.reshape(-1, U, 2) for x in pre_tr_z], axis=0)

    tr_out = [
        zscore_session(
            fit_apply_causal_pre_cond(res_pc, pre_pc, x.reshape(-1, U, B), p.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(x.shape)
        )[0]
        for x, p in zip(ev_tr_z, pre_tr_z)
    ]
    te_out = zscore_session(
        fit_apply_causal_pre_cond(res_pc, pre_pc, ev_te_z.reshape(-1, U, B), pre_te_z.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(ev_te_z.shape)
    )[0]
    return tr_out, te_out


def load_o_dir_matrix(cache_dir=None) -> np.ndarray:
    """Load O_dir template similarity matrix for internal EOCF regularization and internal MBR.

    Priority: full exact O_dir -> top-128 hybrid -> top-64 exact + calibrated tail (ocf_near_exact_2748.npy).
    Never disguises proxy matrices under exact/hybrid filenames; logs which file is loaded.
    Final CV reporting in our packaging scripts always uses exact official src.ocf.score via pair_ocf.
    """
    from siclink_core import CACHE_DIR, load_ocf_matrix
    cd = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    for fname in ("ocf_exact_dir_2748.npy", "ocf_hybrid_2748.npy", "ocf_near_exact_2748.npy"):
        p = cd / fname
        if p.exists():
            print(f"  [O_dir] loading {p.name} from {p}", flush=True)
            return np.load(p).astype(np.float32)
    print("  [O_dir] falling back to siclink_core.load_ocf_matrix(prefer_exact=True)", flush=True)
    return np.asarray(load_ocf_matrix(prefer_exact=True), dtype=np.float32)


def fuse_calibrated_lls(ll_list: List[np.ndarray], weights: List[float], temps: List[float]) -> np.ndarray:
    """Global-temperature-calibrated LL fusion preserving heteroscedastic per-row SNR."""
    out = None
    w_sum = 0.0
    for ll, w, t in zip(ll_list, weights, temps):
        if w <= 0:
            continue
        x = ll.astype(np.float64)
        x = (x - x.mean(axis=1, keepdims=True)) / max(float(t), 1e-4)
        out = w * x if out is None else out + w * x
        w_sum += w
    return (out / max(w_sum, 1e-8)).astype(np.float32)


def load_test_fine_blocks(mouse: str, task: str) -> List[dict]:
    """Load test blocks as fine 24x10ms spike bins + [inv_latency, burst_count] aux features for Family C."""
    from neural_decoder import extract_fine_spike_tensors

    cat = load_catalog()
    blocks = sorted(
        [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == task and b["mouse"] == mouse],
        key=lambda x: x["session"],
    )
    out = []
    for b in blocks:
        U = b["n_units"]
        d = load_npz(b["path"])
        b24, aux = extract_fine_spike_tensors(d, U)
        gptr = d["group_ptr"]
        g_sizes = np.diff(gptr)
        assert len(np.unique(g_sizes)) == 1, f"Non-uniform trials/sample in {b['path']}: {np.unique(g_sizes)}"
        K = int(g_sizes[0])
        N = len(d["sample_ids"])
        out.append({
            "session": b["session"],
            "sample_ids": [str(s) for s in d["sample_ids"]],
            "b24": b24.reshape(N, K, U, 24),
            "aux": aux.reshape(N, K, U, 2),
        })
    return out


def gain_invariant_poisson_ll(counts: np.ndarray, rates: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact Gain-Invariant Multinomial/Quasi-Poisson Log-Likelihood maximizing out global trial arousal gain g > 0."""
    x = np.maximum(counts.astype(np.float64), 0.0)
    mu = np.maximum(rates.astype(np.float64), 1e-3)
    w = np.maximum(weights.astype(np.float64), 0.0)[None, :]
    xw = x * w
    muw = mu * w
    t1 = xw @ np.log(mu).T
    t2 = xw.sum(axis=1, keepdims=True) * np.log(np.maximum(muw.sum(axis=1), 1e-8))[None, :]
    return (t1 - t2).astype(np.float32)


def compute_t2_fano_qp_ll(
    ev_raw_tr_list: List[np.ndarray],
    ev_raw_target: np.ndarray,
    w_sess_u: np.ndarray,
    pred_a2_raw_z: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Zero-leakage Cross-Day Fano-Weighted Gain-Invariant Quasi-Poisson LL for Task 2."""
    N = ev_raw_target.shape[0]
    U, B = ev_raw_target.shape[-2], ev_raw_target.shape[-1]
    D = U * B
    s_tg_mean = np.maximum(ev_raw_target.mean(axis=(0, 1)), 0.02)
    s_tg_sd = np.maximum(ev_raw_target.std(axis=(0, 1)), 1e-6)
    E_raw_sc = np.stack([
        (ev_s.mean(axis=1) / np.maximum(ev_s.mean(axis=(0, 1))[None, :, :], 0.02)) * s_tg_mean[None, :, :]
        for ev_s in ev_raw_tr_list
    ], axis=-1)
    r_emp = np.einsum("mubs,us->mub", E_raw_sc, w_sess_u).reshape(N, D)
    if pred_a2_raw_z is not None:
        r_enc = np.maximum(pred_a2_raw_z.reshape(N, U, B) * s_tg_sd[None, :, :] + s_tg_mean[None, :, :], 0.005).reshape(N, D)
        rates = np.maximum(0.45 * r_enc + 0.55 * r_emp, 0.005).astype(np.float32)
    else:
        rates = np.maximum(r_emp, 0.005).astype(np.float32)

    R_tr = float(ev_raw_tr_list[0].shape[1])
    bessel = R_tr / max(R_tr - 1.0, 1.0)
    tr_f_var = np.mean([((ev_s - ev_s.mean(1, keepdims=True)) ** 2).mean((0, 1)) * bessel for ev_s in ev_raw_tr_list], axis=0).reshape(D)
    tr_f_mu = np.maximum(np.mean([ev_s.mean((0, 1)) for ev_s in ev_raw_tr_list], axis=0).reshape(D), 0.05)
    fano = np.clip(tr_f_var / tr_f_mu, 0.5, 6.0)
    m_tr = [ev_s.mean(1).reshape(N, D) for ev_s in ev_raw_tr_list]
    corrs = []
    for i in range(len(m_tr)):
        for j in range(i + 1, len(m_tr)):
            xa = m_tr[i] - m_tr[i].mean(0, keepdims=True)
            xb = m_tr[j] - m_tr[j].mean(0, keepdims=True)
            corrs.append((xa * xb).sum(0) / np.sqrt(np.maximum((xa ** 2).sum(0) * (xb ** 2).sum(0), 1e-8)))
    rel = np.power(np.clip(np.mean(corrs, axis=0), 0.0, 1.0), 0.5)
    w_qp = (rel / fano).astype(np.float32)
    x_mean = ev_raw_target.mean(axis=1).reshape(N, D)
    return gain_invariant_poisson_ll(x_mean, rates, w_qp)


def build_t3_fano_qp_rates_and_weights(
    ev_raw_tr: np.ndarray,
    preds_raw_z: np.ndarray,
    s_idx: int,
    use_fano: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map z-scored raw-count predictions into non-negative physical rates + Fano-weighted reliability."""
    from session_adapt import compute_rate_sim_session_weights

    N, R, U, B = ev_raw_tr[s_idx].shape
    D = U * B
    tr_s = ev_raw_tr[s_idx]
    mu_raw = tr_s.mean(axis=(0, 1)).reshape(1, D)
    sd_raw = np.maximum(tr_s.std(axis=(0, 1)).reshape(1, D), 1e-6)

    r_enc = np.maximum(preds_raw_z * sd_raw + mu_raw, 0.005)
    r_same = tr_s.mean(axis=1).reshape(N, D)

    oth_ss = [os for os in range(4) if os != s_idx]
    w_rs = compute_rate_sim_session_weights([ev_raw_tr[os] for os in oth_ss], tr_s, tau=0.60)
    s_mean = np.maximum(tr_s.mean(axis=(0, 1))[None, :, :], 0.02)
    E_oth = np.stack([
        (ev_raw_tr[os].mean(axis=1) / np.maximum(ev_raw_tr[os].mean(axis=(0, 1))[None, :, :], 0.02)) * s_mean
        for os in oth_ss
    ], axis=-1)
    r_oth = np.einsum("mubs,us->mub", E_oth, w_rs).reshape(N, D)
    rates = np.maximum(0.55 * r_enc + 0.30 * r_same + 0.15 * r_oth, 0.005).astype(np.float32)

    pc = r_enc - r_enc.mean(axis=0, keepdims=True)
    oc = r_same - r_same.mean(axis=0, keepdims=True)
    corr = (pc * oc).sum(axis=0) / np.sqrt(np.maximum((pc ** 2).sum(axis=0) * (oc ** 2).sum(axis=0), 1e-8))
    w_pois = np.power(np.clip(corr, 0.0, 1.0), 0.5)
    if use_fano:
        tr_flat = tr_s.reshape(N, R, D)
        bessel = float(R) / max(float(R) - 1.0, 1.0)
        var_w = ((tr_flat - tr_flat.mean(axis=1, keepdims=True)) ** 2).mean(axis=(0, 1)) * bessel
        mu_w = np.maximum(tr_flat.mean(axis=(0, 1)), 0.05)
        fano = np.clip(var_w / mu_w, 0.5, 6.0)
        w_pois = w_pois / fano
    return rates, w_pois.astype(np.float32)
