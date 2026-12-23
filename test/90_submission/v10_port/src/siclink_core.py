"""Core shared library for SiClink Mouse Visual Reconstruction BCI Challenge.

Provides:
- Unified, leak-free spike representation extraction (hard bins, anti-aliased raised-cosine
  temporal bases, raw/Anscombe/Box-Cox transforms, causal pre-evoked [0-35ms] state covariates,
  and latency/burst features).
- Compact, zero-leakage causal pre-evoked noise conditioning (self-unit + top-K arousal PCs).
- Calibrated error-aware whitened likelihood (diagonal/shrinkage/drift-aware + per-trial
  latent-gain / Student-t robust multi-trial pooling + anomalous-unit gating).
- Exact log-space Sinkhorn bijective assignment & expected-OCF MBR selection.
- Mandatory SwapGuard evaluation harness using the official unmodified CUDA OCF scorer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score as official_ocf_score

RAW_DIR = Path("/data/siclink/raw_data/siclink_chinese_character_decoding_dataset")
CACHE_DIR = Path("/data/siclink/work/cache")
EXT_DIR = Path("/data/siclink/external_public")

N_CHARS_TRAIN = 2748
N_UNSEEN_T1 = 340
UNSEEN_340_SEED = 2026
PROXY_T3_HELD_REP = 3


def get_unseen_340_split() -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic character-disjoint split: (train_2408_idx, unseen_340_idx)."""
    rng = np.random.default_rng(UNSEEN_340_SEED)
    perm = rng.permutation(N_CHARS_TRAIN)
    unseen = np.sort(perm[:N_UNSEEN_T1])
    seen = np.sort(perm[N_UNSEEN_T1:])
    return seen, unseen


def load_catalog() -> dict:
    return json.loads((RAW_DIR / "catalog.json").read_text(encoding="utf-8"))


def load_train_pictures() -> Tuple[np.ndarray, np.ndarray]:
    """Return (raw_uint8 (2748,64,64), bin_float32 (2748,64,64) in {0,1})."""
    pics = np.load(RAW_DIR / "train/pictures.npz", allow_pickle=False)["images"]
    bin_pics = (pics >= 128).astype(np.float32)
    return pics, bin_pics


def load_ocf_matrix(prefer_exact: bool = True) -> np.ndarray:
    """Load cached 2748x2748 exact (preferred) or hybrid exact-registered OCF matrix."""
    p_exact = CACHE_DIR / "ocf_exact_2748.npy"
    if prefer_exact and p_exact.exists():
        return np.load(p_exact)
    p = CACHE_DIR / "ocf_hybrid_2748.npy"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run build_ocf_exact.py or build_ocf_cache.py first.")
    return np.load(p)


def load_npz(rel_path: str) -> Dict[str, np.ndarray]:
    with np.load(RAW_DIR / rel_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _bin_per_trial(d: dict, n_units: int, edges_ms, sr: int = 30000) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    edges_samp = np.asarray(edges_ms, dtype=np.float64) * (sr / 1000.0)
    n_bins = len(edges_ms) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    b_idx = np.searchsorted(edges_samp, d["spike_samples"], side="right") - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    flat = (trial_idx[valid] * n_units + d["unit_index"][valid]) * n_bins + b_idx[valid]
    return np.bincount(flat, minlength=n_trials * n_units * n_bins).reshape(n_trials, n_units, n_bins).astype(np.float32)


def _raised_cos_per_trial(d: dict, n_units: int, centers_ms, width_ms: float, sr: int = 30000) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    K = len(centers_ms)
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_trials, n_units, K), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_ms - float(c))
        m = dist < width_ms
        if m.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
            out[:, :, k] = np.bincount(trial_idx[m] * n_units + u_idx[m], weights=w, minlength=n_trials * n_units).reshape(n_trials, n_units)
    return out


def extract_trial_features(
    d: dict,
    n_units: int,
    rep_name: str = "rc12",
    transform: str = "anscombe",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-trial evoked features (N_trials, U, B) and pre-evoked [0-35ms] counts (N_trials, U, 2).

    Supported rep_name:
      - 'bin5':   5 x 42ms hard bins [40, 250]
      - 'bin10':  10 x 21ms hard bins [40, 250]
      - 'rc10':   10 smooth raised-cosine kernels centered on [42..242] ms, half-width 28ms
      - 'rc12':   12 smooth raised-cosine kernels centered on [38..245] ms, half-width 24ms
      - 'rc12_ns': 12 non-uniform physiological raised-cosine kernels denser near 45-120ms onset!
    Supported transform:
      - 'anscombe': sqrt(x + 0.375)
      - 'raw':      x
      - 'pow75':    (x + 0.1) ** 0.75
      - 'log1p':    log1p(x)
    """
    if rep_name == "bin5":
        ev = _bin_per_trial(d, n_units, np.linspace(40.0, 250.0, 6))
    elif rep_name == "bin10":
        ev = _bin_per_trial(d, n_units, np.linspace(40.0, 250.0, 11))
    elif rep_name == "rc10":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(42.0, 242.0, 10), 28.0)
    elif rep_name == "rc12":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 12), 24.0)
    elif rep_name == "rc12_ns":
        # Non-uniform physiological centers: denser in 45-125ms onset transient, broader in sustained tail
        centers = [42.0, 56.0, 70.0, 84.0, 98.0, 114.0, 132.0, 152.0, 174.0, 198.0, 222.0, 242.0]
        ev = _raised_cos_per_trial(d, n_units, centers, 24.0)
    else:
        raise ValueError(f"Unknown rep_name: {rep_name}")

    pre = _bin_per_trial(d, n_units, [0.0, 18.0, 35.0])  # (N_trials, U, 2)

    if transform == "anscombe":
        ev = np.sqrt(ev + 0.375)
        pre = np.sqrt(pre + 0.375)
    elif transform == "raw":
        pass
    elif transform == "pow75":
        ev = np.power(ev + 0.1, 0.75).astype(np.float32)
        pre = np.sqrt(pre + 0.375)
    elif transform == "log1p":
        ev = np.log1p(ev)
        pre = np.log1p(pre)
    else:
        raise ValueError(f"Unknown transform: {transform}")
    return ev.astype(np.float32), pre.astype(np.float32)


def load_mouse_train_tensors(
    mouse: str,
    rep_name: str = "rc12",
    transform: str = "anscombe",
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Load organized training data for one mouse (cached on disk for <0.2s reload).

    Returns:
      ev_all:  (4_sess, 2748_char, 4_rep, U, B) raw-transformed (NOT yet z-scored!)
      pre_all: (4_sess, 2748_char, 4_rep, U, 2) raw-transformed pre-evoked [0-35ms]
      n_units: int (134 for mice1, 78 for mice2)
    """
    cache_file = CACHE_DIR / f"train_{mouse}_{rep_name}_{transform}.npz"
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as z:
            return z["ev_all"], z["pre_all"], int(z["n_units"])

    cat = load_catalog()
    blocks = sorted(
        [b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse],
        key=lambda x: x["session"],
    )
    U = blocks[0]["n_units"]
    ev_sess, pre_sess = [], []
    for b in blocks:
        d = load_npz(b["path"])
        ev, pre = extract_trial_features(d, U, rep_name=rep_name, transform=transform)
        B = ev.shape[-1]
        arr_ev = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
        arr_pre = np.zeros((N_CHARS_TRAIN, 4, U, 2), dtype=np.float32)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            r = cnt[c]
            arr_ev[c, r] = ev[i]
            arr_pre[c, r] = pre[i]
            cnt[c] += 1
        assert np.all(cnt == 4)
        ev_sess.append(arr_ev)
        pre_sess.append(arr_pre)
    ev_all = np.stack(ev_sess, axis=0)
    pre_all = np.stack(pre_sess, axis=0)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, ev_all=ev_all, pre_all=pre_all, n_units=U)
    return ev_all, pre_all, U


def load_mouse_test_blocks(
    mouse: str,
    task: str,
    rep_name: str = "rc12",
    transform: str = "anscombe",
) -> List[dict]:
    """Load test blocks for (mouse, task) returning per-sample per-trial arrays (N_samples, K_trials, U, B)."""
    cat = load_catalog()
    blocks = sorted(
        [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == task and b["mouse"] == mouse],
        key=lambda x: x["session"],
    )
    out = []
    for b in blocks:
        U = b["n_units"]
        d = load_npz(b["path"])
        ev, pre = extract_trial_features(d, U, rep_name=rep_name, transform=transform)
        gptr = d["group_ptr"]
        g_sizes = np.diff(gptr)
        assert len(np.unique(g_sizes)) == 1, f"Non-uniform trials/sample in {b['path']}: {np.unique(g_sizes)}"
        K = int(g_sizes[0])
        N = len(d["sample_ids"])
        out.append({
            "mouse": mouse,
            "session": b["session"],
            "n_units": U,
            "sample_ids": [str(s) for s in d["sample_ids"]],
            "ev": ev.reshape(N, K, U, -1),
            "pre": pre.reshape(N, K, U, 2),
        })
    return out


def zscore_session(X: np.ndarray, ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-(unit, bin) z-score across all trials in a session (or using ref stats for leak-free split).

    X shape: (..., U, B). Mean/std computed over all leading axes of ref (or X).
    """
    src = X if ref is None else ref
    axes = tuple(range(src.ndim - 2))
    mu = src.mean(axis=axes, keepdims=True)
    sd = src.std(axis=axes, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def fit_apply_causal_pre_cond(
    ev_tr_resid: np.ndarray,
    pre_tr: np.ndarray,
    ev_target: np.ndarray,
    pre_target: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 200.0,
) -> np.ndarray:
    """Low-variance causal pre-evoked [0-35ms] residualization (ZERO stimulus leakage!).

    Models each unit-bin's evoked noise residual from:
      1) That SAME unit's own pre-evoked [0-18, 18-35] ms activity (2 features: self-autocorrelation/refractory!)
      2) The top `n_pop_pcs` population pre-evoked PCs (global arousal/locomotion state!)
    Total parameters per unit-bin = only (2 + n_pop_pcs) ~ 10 params on ~8,000+ training trials -> zero overfit!

    Args:
      ev_tr_resid: (N_tr, U, B) evoked training noise residuals (y - char_mean)
      pre_tr:      (N_tr, U, 2) z-scored pre-evoked training features
      ev_target:   (N_te, U, B) target evoked features to denoise
      pre_target:  (N_te, U, 2) z-scored target pre-evoked features
    """
    N_tr, U, B = ev_tr_resid.shape
    N_te = ev_target.shape[0]
    P_tr = pre_tr.reshape(N_tr, U * 2).astype(np.float64)
    P_te = pre_target.reshape(N_te, U * 2).astype(np.float64)
    # Center P
    p_mu = P_tr.mean(axis=0, keepdims=True)
    P_tr_c = P_tr - p_mu
    P_te_c = P_te - p_mu
    # Top K population arousal PCs from training pre-evoked cov
    cov_p = (P_tr_c.T @ P_tr_c) / max(N_tr, 1)
    evals, evecs = np.linalg.eigh(cov_p)
    V_pop = evecs[:, -n_pop_pcs:]  # (2U, K)
    Z_pop_tr = P_tr_c @ V_pop  # (N_tr, K)
    Z_pop_te = P_te_c @ V_pop  # (N_te, K)

    out = ev_target.astype(np.float64).copy()
    # Fit compact (2 + K) -> B regression per unit!
    K_tot = 2 + n_pop_pcs
    reg = ridge * np.eye(K_tot, dtype=np.float64)
    for u in range(U):
        Xu_tr = np.concatenate([pre_tr[:, u, :].astype(np.float64), Z_pop_tr], axis=1)  # (N_tr, 2+K)
        Xu_te = np.concatenate([pre_target[:, u, :].astype(np.float64), Z_pop_te], axis=1)
        Yu_tr = ev_tr_resid[:, u, :].astype(np.float64)  # (N_tr, B)
        Wu = np.linalg.solve(Xu_tr.T @ Xu_tr + reg, Xu_tr.T @ Yu_tr)  # (2+K, B)
        out[:, u, :] -= Xu_te @ Wu
    return out.astype(np.float32)


def sinkhorn_log(ll: np.ndarray, temp: float = 1.0, n_iters: int = 40, device: str = "cuda:0") -> np.ndarray:
    """Exact log-domain Sinkhorn on square (N, N) or rectangular (N, M) log-likelihood matrix (GPU-accelerated)."""
    use_gpu = (device is not None and str(device).startswith("cuda") and torch.cuda.is_available())
    if use_gpu:
        with torch.inference_mode():
            L = torch.as_tensor(ll, dtype=torch.float32, device=device) / max(float(temp), 1e-6)
            N, M = L.shape
            if M == N:
                L = L - L.max(dim=1, keepdim=True).values
                log_u = torch.zeros(N, dtype=torch.float32, device=device)
                log_v = torch.zeros(M, dtype=torch.float32, device=device)
                for _ in range(n_iters):
                    log_u = -torch.logsumexp(L + log_v[None, :], dim=1)
                    log_v = -torch.logsumexp(L + log_u[:, None], dim=0)
                P = torch.exp(L + log_u[:, None] + log_v[None, :])
                P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
                return P.cpu().numpy().astype(np.float32)
            else:
                assert M > N, "Rectangular Sinkhorn requires M >= N"
                L_pad = torch.cat([L - L.max(dim=1, keepdim=True).values, torch.zeros((1, M), dtype=torch.float32, device=device)], dim=0)
                log_r = torch.zeros(N + 1, dtype=torch.float32, device=device)
                log_r[-1] = float(np.log(float(M - N)))
                log_u = torch.zeros(N + 1, dtype=torch.float32, device=device)
                log_v = torch.zeros(M, dtype=torch.float32, device=device)
                for _ in range(n_iters):
                    log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
                    log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
                P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
                P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
                return P.cpu().numpy().astype(np.float32)
    L = (ll / max(float(temp), 1e-6)).astype(np.float64)
    N, M = L.shape
    if M == N:
        L = L - L.max(axis=1, keepdims=True)
        log_u = np.zeros(N, dtype=np.float64)
        log_v = np.zeros(M, dtype=np.float64)
        for _ in range(n_iters):
            m_r = (L + log_v[None, :]).max(axis=1)
            log_u = -(m_r + np.log(np.exp(L + log_v[None, :] - m_r[:, None]).sum(axis=1)))
            m_c = (L + log_u[:, None]).max(axis=0)
            log_v = -(m_c + np.log(np.exp(L + log_u[:, None] - m_c[None, :]).sum(axis=0)))
        P = np.exp(L + log_u[:, None] + log_v[None, :])
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        return P.astype(np.float32)
    else:
        assert M > N, "Rectangular Sinkhorn requires M >= N"
        L_pad = np.vstack([L - L.max(axis=1, keepdims=True), np.zeros((1, M), dtype=np.float64)])
        log_r = np.zeros(N + 1, dtype=np.float64)
        log_r[-1] = np.log(float(M - N))
        log_u = np.zeros(N + 1, dtype=np.float64)
        log_v = np.zeros(M, dtype=np.float64)
        for _ in range(n_iters):
            m_r = (L_pad + log_v[None, :]).max(axis=1)
            log_u = log_r - (m_r + np.log(np.exp(L_pad + log_v[None, :] - m_r[:, None]).sum(axis=1)))
            m_c = (L_pad + log_u[:, None]).max(axis=0)
            log_v = -(m_c + np.log(np.exp(L_pad + log_u[:, None] - m_c[None, :]).sum(axis=0)))
        P = np.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        return P.astype(np.float32)


def mbr_select(P: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Discrete Minimum Bayes Risk selection: argmax_j sum_i P[r, i] * O_mat[j, i]."""
    with torch.inference_mode():
        Pt = torch.as_tensor(P, dtype=torch.float32, device=device)
        Ot = torch.as_tensor(O_mat, dtype=torch.float32, device=device)
        # Expected OCF (N, M_cand) = Pt @ Ot.T
        exp_ocf = Pt @ Ot.T
        return exp_ocf.argmax(dim=1).cpu().numpy()


def compute_mi_bits(ll: np.ndarray, gt_idx: np.ndarray, temps=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0), device: str = "cuda:0") -> Tuple[float, float]:
    """Compute calibrated mutual information gain in bits: log2(M) - min_T NLL_bits(T)."""
    N, M = ll.shape
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        with torch.inference_mode():
            Lt = torch.as_tensor(ll, dtype=torch.float32, device=device)
            gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=device)
            rows_t = torch.arange(N, device=device)
            gt_vals = Lt[rows_t, gt_t]
            best_mi, best_t = -1e9, 1.0
            for t in temps:
                s = Lt / t
                logp = gt_vals / t - torch.logsumexp(s, dim=1)
                mi = float(np.log2(M) + logp.mean().item() / np.log(2.0))
                if mi > best_mi:
                    best_mi, best_t = mi, float(t)
            return best_mi, best_t
    rows = np.arange(N)
    best_mi = -1e9
    best_t = 1.0
    for t in temps:
        s = (ll / t).astype(np.float64)
        s = s - s.max(axis=1, keepdims=True)
        lse = np.log(np.exp(s).sum(axis=1))
        logp = s[rows, gt_idx] - lse
        mi = np.log2(M) + logp.mean() / np.log(2.0)
        if mi > best_mi:
            best_mi = mi
            best_t = float(t)
    return float(best_mi), best_t


def eval_ll_with_swapguard(
    ll: np.ndarray,
    gt_idx: np.ndarray,
    bin_pics_cand: np.ndarray,
    O_mat: np.ndarray,
    sink_temp: float = 2.0,
    device: str = "cuda:0",
    swap_seed: int = 12345,
    eval_ocf: bool = True,
) -> Dict[str, float]:
    """Full evaluation + mandatory SwapGuard spike-permutation null audit.

    Args:
      ll: (N, M) log-likelihood / score matrix
      gt_idx: (N,) ground-truth candidate index in 0..M-1
      bin_pics_cand: (M, 64, 64) float32 in {0, 1} binarized candidate glyphs
      O_mat: (M, M) OCF similarity matrix for MBR
      sink_temp: Sinkhorn temperature
    """
    N, M = ll.shape
    rows = np.arange(N)
    mi_bits, opt_t = compute_mi_bits(ll, gt_idx, device=device)

    # Raw (pre-Sinkhorn) metrics
    raw_pred = ll.argmax(axis=1)
    top1_raw = float((raw_pred == gt_idx).mean())
    gt_scores = ll[rows, gt_idx][:, None]
    ranks = (ll > gt_scores).sum(axis=1) + 1
    mrr_raw = float((1.0 / ranks).mean())

    # Sinkhorn posterior + MAP & MBR
    P = sinkhorn_log(ll, temp=sink_temp, device=device)
    sink_map = P.argmax(axis=1)
    top1_sink = float((sink_map == gt_idx).mean())
    mbr_idx = mbr_select(P, O_mat, device=device)

    out = {
        "MI_bits": mi_bits,
        "opt_temp": opt_t,
        "Top1_raw": top1_raw * 100.0,
        "MRR_raw": mrr_raw,
        "Top1_sink": top1_sink * 100.0,
        "mean_maxP": float(P.max(axis=1).mean()),
    }

    if eval_ocf:
        gt_imgs = bin_pics_cand[gt_idx]
        ocf_map = float(official_ocf_score(bin_pics_cand[sink_map], gt_imgs, device=device, batch_size=256).mean())
        ocf_mbr = float(official_ocf_score(bin_pics_cand[mbr_idx], gt_imgs, device=device, batch_size=256).mean())

        # MANDATORY SWAPGUARD: permute rows of neural input (LL rows) and run identical Sinkhorn + MBR!
        rng = np.random.default_rng(swap_seed)
        perm = rng.permutation(N)
        P_swap = P[perm]
        mbr_swap = mbr_idx[perm]
        top1_swap = float((sink_map[perm] == gt_idx).mean())
        ocf_swap = float(official_ocf_score(bin_pics_cand[mbr_swap], gt_imgs, device=device, batch_size=256).mean())

        out.update({
            "OCF_map": ocf_map,
            "OCF_mbr": ocf_mbr,
            "OCF_swap": ocf_swap,
            "Top1_swap": top1_swap * 100.0,
            "Delta_SwapGuard": ocf_mbr - ocf_swap,
        })
    return out


class CalibratedWhitenedScorer:
    """Error-aware calibrated Gaussian likelihood in generalized whitening eigenbasis.

    Follows exact Bayesian generative likelihood:
      y | c ~ N(a + b * mu_c, V / n + kappa * H)
    in the eigenbasis that simultaneously diagonalizes shrinkage trial-noise covariance
    Sigma_a = (1 - alpha) * S + alpha * diag(S) and template signal covariance!
    """

    def __init__(self, alpha: float = 0.30, eps: float = 1e-4):
        self.alpha = alpha
        self.eps = eps
        self.W = None  # whitening+rotation matrix (D, K)
        self.a = None
        self.b = None
        self.H = None
        self.V_base = None

    def fit_basis(self, residuals: np.ndarray, templates: np.ndarray):
        """Fit whitening matrix from noise residuals (N_res, D) and template signal (M, D)."""
        D = residuals.shape[1]
        S = (residuals.T.astype(np.float64) @ residuals.astype(np.float64)) / max(len(residuals), 1)
        Sigma_a = (1.0 - self.alpha) * S + self.alpha * np.diag(np.diag(S)) + self.eps * np.eye(D)
        # Symmetric inverse square root of Sigma_a
        evals_s, evecs_s = np.linalg.eigh(Sigma_a)
        evals_s = np.maximum(evals_s, self.eps)
        inv_sqrt = (evecs_s / np.sqrt(evals_s)[None, :]) @ evecs_s.T  # (D, D)

        # Rotate into principal signal directions of whitened templates
        T_c = templates.astype(np.float64) - templates.mean(axis=0, keepdims=True)
        T_w = T_c @ inv_sqrt
        C_sig = (T_w.T @ T_w) / max(len(T_w), 1)
        _, U_sig = np.linalg.eigh(C_sig)
        U_sig = U_sig[:, ::-1]  # descending signal variance
        self.W = (inv_sqrt @ U_sig).astype(np.float64)  # (D, D)

        # Base single-trial noise variance per eigen-direction
        res_w = residuals.astype(np.float64) @ self.W
        self.V_base = (res_w ** 2).mean(axis=0)
        return self

    def fit_calibration(
        self,
        Y_cal: np.ndarray,
        Mu_cal: np.ndarray,
        V_cal: Optional[np.ndarray] = None,
        n_trials: float = 1.0,
        min_b: float = 0.0,
    ):
        """Estimate per-direction slope b_k, intercept a_k, and model-error variance H_k on held-out proxy."""
        Yw = Y_cal.astype(np.float64) @ self.W  # (N, D)
        Mw = Mu_cal.astype(np.float64) @ self.W  # (N, D)
        y_m = Yw.mean(axis=0)
        m_m = Mw.mean(axis=0)
        yc = Yw - y_m
        mc = Mw - m_m
        var_m = (mc ** 2).mean(axis=0)
        cov_ym = (yc * mc).mean(axis=0)
        b = np.where(var_m > 1e-8, cov_ym / var_m, 0.0)
        b = np.maximum(b, min_b)
        a = y_m - b * m_m
        err_tot = ((Yw - (a[None, :] + b[None, :] * Mw)) ** 2).mean(axis=0)
        V_ref = self.V_base if V_cal is None else V_cal
        H = np.maximum(0.0, err_tot - V_ref / float(n_trials))
        self.a = a
        self.b = b
        self.H = H
        return self

    def score_ll(
        self,
        Y_query: np.ndarray,
        Mu_cand: np.ndarray,
        V_query: Optional[np.ndarray] = None,
        n_trials: float = 1.0,
        kappa: float = 1.0,
        use_calibration: bool = True,
        robust_df: Optional[float] = None,
        gain_sigma: float = 0.0,
        prior_gain: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return exact log-likelihood matrix (N_query, M_cand).

        Supports:
        - Standard calibrated Gaussian likelihood (gain_sigma=0, robust_df=None)
        - Exact Bayesian multiplicative trial-gain marginalization (gain_sigma > 0):
            y | (c, g) ~ N(g * mu_c, Sigma),  g ~ N(g0_t, gain_sigma^2)
          solved in closed form via Sherman-Morrison + Matrix Determinant Lemma!
        - Heavy-tail Multivariate Student-t log-likelihood (robust_df > 0) for saccade/blink robustness.
        """
        Yw = Y_query.astype(np.float64) @ self.W  # (N, D)
        Mw = Mu_cand.astype(np.float64) @ self.W  # (M, D)
        V = self.V_base if V_query is None else V_query
        if use_calibration and self.b is not None:
            # Subtract intercept a from Yw so multiplicative gain scales the pure visual signal b * Mw!
            Yc = Yw - self.a[None, :]
            pred = self.b[None, :] * Mw
            var = np.maximum(V / float(n_trials) + float(kappa) * self.H, 1e-5)
        else:
            Yc = Yw
            pred = Mw
            var = np.maximum(V / float(n_trials), 1e-5)

        inv_std = 1.0 / np.sqrt(var)
        Yq_s = Yc * inv_std[None, :]  # (N, D)
        P_s = pred * inv_std[None, :]  # (M, D)

        y_norm2 = (Yq_s ** 2).sum(axis=1)[:, None]  # (N, 1)
        p_norm2 = (P_s ** 2).sum(axis=1)[None, :]  # (1, M)
        yp = Yq_s @ P_s.T  # (N, M)

        if prior_gain is not None:
            g0 = np.asarray(prior_gain, dtype=np.float64)[:, None]  # (N, 1)
        else:
            g0 = 1.0

        # Squared Mahalanobis distance ||Yq_s - g0 * P_s||^2
        d2 = np.maximum(y_norm2 + (g0 ** 2) * p_norm2 - 2.0 * g0 * yp, 0.0)

        if gain_sigma > 0.0:
            # Exact Sherman-Morrison Bayesian marginalization of g ~ N(g0, gain_sigma^2):
            # dot(P_s, Yq_s - g0 * P_s) = yp - g0 * p_norm2
            sg2 = float(gain_sigma) ** 2
            proj = yp - g0 * p_norm2
            denom = 1.0 + sg2 * p_norm2  # (1, M)
            d2_marg = np.maximum(d2 - (sg2 * (proj ** 2)) / denom, 0.0)
            logdet = np.log(denom)  # (1, M)
            if robust_df is not None and robust_df > 0:
                D = Yw.shape[1]
                ll = -0.5 * (robust_df + D) * np.log1p(d2_marg / robust_df) - 0.5 * logdet
            else:
                ll = -0.5 * (d2_marg + logdet)
        else:
            if robust_df is not None and robust_df > 0:
                D = Yw.shape[1]
                ll = -0.5 * (robust_df + D) * np.log1p(d2 / robust_df)
            else:
                ll = -0.5 * d2
        return ll.astype(np.float32)

    def estimate_trial_var_from_block(self, Y_trials: np.ndarray) -> np.ndarray:
        """Estimate per-eigen-direction single-trial noise variance V from multi-trial test block (N, K, D)."""
        K = Y_trials.shape[1]
        assert K >= 2
        res = (Y_trials - Y_trials.mean(axis=1, keepdims=True)).reshape(-1, Y_trials.shape[-1])
        res_w = res.astype(np.float64) @ self.W
        return (res_w ** 2).mean(axis=0) * (K / (K - 1.0))
