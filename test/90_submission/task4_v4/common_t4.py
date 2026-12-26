"""Shared data loading, session6 feature caching, preprocessing, and official OCF evaluation for Task 4.

Independent implementation: only local self-trained / closed-form models and public priors are used.
Data root points to the official 2026-12-25 full competition files (contains session6).
"""
from __future__ import annotations

import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(r"D:\WORK\siclink")
DATA_ROOT = REPO_ROOT / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
PKG_ZH = REPO_ROOT / "data" / "siclink_competition_files" / "participant_package_zh"
ADAPTER_DIR = REPO_ROOT / "data" / "siclink_competition_files" / "kaggle_submission_adapter"
WORK_DIR = Path(r"D:\data\siclink\work\t4_v4")
FONT_PATH = Path(r"D:\data\siclink\external_public\SourceHanSansSC-Regular.otf")

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ocf.score import score as official_ocf_score  # noqa: E402
from src.ocf.ocf_cuda import directional_fields, gaussian_fields, blur  # noqa: E402


@contextmanager
def gpu_clock_lock(min_mhz: int = 1200, max_mhz: int = 1200):
    """Lock GPU SM clock during heavy GPU work to prevent laptop hard power-off; always unlock in finally."""
    locked = False
    try:
        r = subprocess.run(["nvidia-smi", "-lgc", f"{min_mhz},{max_mhz}"], capture_output=True, text=True, timeout=30)
        locked = (r.returncode == 0)
        print(f"[GPU] clock lock {min_mhz}MHz: ok={locked} {r.stdout.strip()[:120]}", flush=True)
    except Exception as e:
        print(f"[GPU] clock lock warning: {e}", flush=True)
    try:
        yield
    finally:
        if locked:
            try:
                r = subprocess.run(["nvidia-smi", "-rgc"], capture_output=True, text=True, timeout=30)
                print(f"[GPU] clock reset: rc={r.returncode}", flush=True)
            except Exception as e:
                print(f"[GPU] clock reset warning: {e}", flush=True)


def load_pictures() -> Tuple[np.ndarray, np.ndarray]:
    with np.load(DATA_ROOT / "train" / "pictures.npz", allow_pickle=False) as z:
        pics_u8 = z["images"]
    assert pics_u8.shape == (2748, 64, 64) and pics_u8.dtype == np.uint8
    return pics_u8, (pics_u8 >= 128).astype(np.float32)


def _bin_edges_ms(d: dict, n_units: int, edges_ms) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    edges_samp = np.asarray(edges_ms, dtype=np.float64) * 30.0  # 30 samples per ms
    n_bins = len(edges_ms) - 1
    ep = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), ep)
    b_idx = np.searchsorted(edges_samp, d["spike_samples"], side="right") - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    flat = (trial_idx[valid] * n_units + d["unit_index"][valid].astype(np.int64)) * n_bins + b_idx[valid]
    return np.bincount(flat, minlength=n_trials * n_units * n_bins).reshape(n_trials, n_units, n_bins).astype(np.float32)


def _rc_ms(d: dict, n_units: int, centers_ms, width_ms: float) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    K = len(centers_ms)
    ep = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), ep)
    t_ms = d["spike_samples"].astype(np.float32) * (1.0 / 30.0)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_trials, n_units, K), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_ms - float(c))
        m = dist < width_ms
        if m.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
            out[:, :, k] = np.bincount(trial_idx[m] * n_units + u_idx[m], weights=w, minlength=n_trials * n_units).reshape(n_trials, n_units)
    return out


def _aux_features(d: dict, n_units: int) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse first-spike latency exp(-(t-35)/40) in [35,250) and burst count (ISI<=10ms)."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    ep = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), ep)
    t_ms = d["spike_samples"].astype(np.float32) * (1.0 / 30.0)
    u_idx = d["unit_index"].astype(np.int64)
    m = (t_ms >= 35.0) & (t_ms < 250.0)
    tr, ui, tm = trial_idx[m], u_idx[m], t_ms[m]
    key = tr * n_units + ui
    order = np.lexsort((tm, key))
    key_s, tm_s = key[order], tm[order]
    inv_lat = np.zeros(n_trials * n_units, dtype=np.float32)
    burst = np.zeros(n_trials * n_units, dtype=np.float32)
    if len(key_s):
        first_m = np.empty(len(key_s), dtype=bool)
        first_m[0] = True
        first_m[1:] = key_s[1:] != key_s[:-1]
        inv_lat[key_s[first_m]] = np.exp(-(tm_s[first_m] - 35.0) / 40.0)
        same = key_s[1:] == key_s[:-1]
        is_b = same & ((tm_s[1:] - tm_s[:-1]) <= 10.0)
        if is_b.any():
            burst = np.bincount(key_s[1:][is_b], minlength=n_trials * n_units).astype(np.float32)
    return inv_lat.reshape(n_trials, n_units), np.sqrt(burst.reshape(n_trials, n_units) + 0.375)


def _extract_raw_npz(d: dict, n_units: int) -> dict:
    rc12 = np.sqrt(_rc_ms(d, n_units, np.linspace(38.0, 245.0, 12), 24.0) + 0.375)
    centers_ns = [42.0, 56.0, 70.0, 84.0, 98.0, 114.0, 132.0, 152.0, 174.0, 198.0, 222.0, 242.0]
    rc12ns = np.sqrt(_rc_ms(d, n_units, centers_ns, 24.0) + 0.375)
    pre = np.sqrt(_bin_edges_ms(d, n_units, [0.0, 18.0, 35.0]) + 0.375)
    b10 = _bin_edges_ms(d, n_units, np.linspace(30.0, 250.0, 23))  # 22 bins of 10ms [30, 250]
    b10_ans = np.sqrt(b10 + 0.375).astype(np.float32)
    b5_ev = np.sqrt(_bin_edges_ms(d, n_units, np.linspace(35.0, 250.0, 44)) + 0.375).astype(np.float32)  # 43 bins of 5ms [35,250]
    inv_lat, burst = _aux_features(d, n_units)
    return dict(rc12=rc12, rc12ns=rc12ns, pre=pre, b10=b10_ans, b5=b5_ev, aux=np.stack([inv_lat, burst], axis=-1))


def load_session6_arrays(mouse: str) -> dict:
    """Return cached session6 train/test arrays for one mouse.

    Train keys: {feat}: (2748, 5, U, F), target: (2748,), char_ids
    Test keys:  te_{feat}: (300, 20, U, F), te_sample_ids: (300,)
    """
    assert mouse in ("mice1", "mice2")
    cf = WORK_DIR / f"s6_{mouse}_features_v1.npz"
    if not cf.exists():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with np.load(DATA_ROOT / "train" / mouse / "session6.npz", allow_pickle=False) as z:
            d_tr = {k: z[k] for k in z.files}
        with np.load(DATA_ROOT / "test" / "task4" / mouse / "session6.npz", allow_pickle=False) as z:
            d_te = {k: z[k] for k in z.files}
        U_tr = int(d_tr["unit_index"].max()) + 1
        U_te = int(d_te["unit_index"].max()) + 1
        assert U_tr == U_te
        U = U_tr
        assert np.all(np.diff(d_tr["group_ptr"]) == 1)
        assert np.all(np.diff(d_te["group_ptr"]) == 20)

        tr_raw = _extract_raw_npz(d_tr, U)
        te_raw = _extract_raw_npz(d_te, U)
        N_tr = len(d_tr["target"])
        assert N_tr == 2748 * 5
        out = {"n_units": np.int64(U)}
        for k, v in tr_raw.items():
            arr = np.zeros((2748, 5, U, v.shape[-1]), dtype=np.float32)
            cnt = np.zeros(2748, dtype=np.int32)
            for i, c in enumerate(d_tr["target"]):
                r = cnt[c]
                arr[c, r] = v[i]
                cnt[c] += 1
            assert np.all(cnt == 5)
            out[f"tr_{k}"] = arr
        for k, v in te_raw.items():
            out[f"te_{k}"] = v.reshape(300, 20, U, v.shape[-1])
        out["te_sample_ids"] = d_te["sample_ids"]
        np.savez(cf, **out)
        print(f"[cache] wrote {cf} in {time.time()-t0:.1f}s", flush=True)
    with np.load(cf, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def zscore_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=tuple(range(X.ndim - 2)), keepdims=True)
    sd = X.std(axis=tuple(range(X.ndim - 2)), keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def zscore_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)


def fit_causal_pre_conditioner(ev_tr_z: np.ndarray, pre_tr_z: np.ndarray, n_pop_pcs: int = 8, ridge: float = 300.0) -> dict:
    """ev_tr_z: (N_c, R, U, B) z-scored training evoked; pre_tr_z: (N_c, R, U, 2)."""
    N_c, R, U, B = ev_tr_z.shape
    res = (ev_tr_z - ev_tr_z.mean(axis=1, keepdims=True)).reshape(-1, U, B)
    N_tr = N_c * R
    P_tr = pre_tr_z.reshape(N_tr, U * 2).astype(np.float64)
    p_mu = P_tr.mean(axis=0, keepdims=True)
    P_c = P_tr - p_mu
    cov_p = (P_c.T @ P_c) / N_tr
    _, evecs = np.linalg.eigh(cov_p)
    V_pop = evecs[:, -n_pop_pcs:]
    Z_pop = P_c @ V_pop
    K_tot = 2 + n_pop_pcs
    reg = ridge * np.eye(K_tot, dtype=np.float64)
    W_all = np.zeros((U, K_tot, B), dtype=np.float64)
    for u in range(U):
        Xu = np.concatenate([pre_tr_z[:, :, u, :].reshape(N_tr, 2).astype(np.float64), Z_pop], axis=1)
        Yu = res[:, u, :].astype(np.float64)
        W_all[u] = np.linalg.solve(Xu.T @ Xu + reg, Xu.T @ Yu)
    return dict(p_mu=p_mu, V_pop=V_pop, W_all=W_all, n_pop_pcs=n_pop_pcs, U=U)


def apply_causal_pre_conditioner(cond: dict, ev_z: np.ndarray, pre_z: np.ndarray) -> np.ndarray:
    shape = ev_z.shape
    U, B = cond["U"], shape[-1]
    N_tot = int(np.prod(shape[:-2]))
    P = pre_z.reshape(N_tot, U * 2).astype(np.float64)
    P_c = P - cond["p_mu"]
    Z_pop = P_c @ cond["V_pop"]
    out = ev_z.reshape(N_tot, U, B).astype(np.float64).copy()
    for u in range(U):
        Xu = np.concatenate([pre_z[..., u, :].reshape(N_tot, 2).astype(np.float64), Z_pop], axis=1)
        out[:, u, :] -= Xu @ cond["W_all"][u]
    return out.reshape(shape).astype(np.float32)


def preprocess_view(
    ev_tr: np.ndarray,
    pre_tr: np.ndarray,
    ev_te: np.ndarray,
    pre_te: np.ndarray,
    use_pre_cond: bool = True,
    n_pop_pcs: int = 8,
    pre_ridge: float = 300.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """ev_tr: (N_c, R_tr, U, B); ev_te: (N_te, K_te, U, B). Leak-free z-score + optional pre-cond.

    Returns (tr_out, te_out) in same 4D shapes, z-scored by training char-mean stats at the end.
    """
    mu, sd = zscore_fit(ev_tr)
    tr_z = zscore_apply(ev_tr, mu, sd)
    te_z = zscore_apply(ev_te, mu, sd)
    if use_pre_cond:
        pmu, psd = zscore_fit(pre_tr)
        p_tr_z = zscore_apply(pre_tr, pmu, psd)
        p_te_z = zscore_apply(pre_te, pmu, psd)
        cond = fit_causal_pre_conditioner(tr_z, p_tr_z, n_pop_pcs=n_pop_pcs, ridge=pre_ridge)
        tr_z = apply_causal_pre_conditioner(cond, tr_z, p_tr_z)
        te_z = apply_causal_pre_conditioner(cond, te_z, p_te_z)
    # Final normalization by training TRIAL-level mean/std (never char-mean std, which blows up pure-noise dims!)
    N_c, R_tr, U, B = tr_z.shape
    mu2 = tr_z.mean(axis=(0, 1), keepdims=True)  # (1, 1, U, B)
    sd2 = np.maximum(tr_z.std(axis=(0, 1), keepdims=True), 1e-6)
    tr_out = ((tr_z - mu2) / sd2).astype(np.float32)
    te_out = ((te_z - mu2) / sd2).astype(np.float32)
    assert tr_out.shape == (N_c, R_tr, U, B) and te_out.shape == (ev_te.shape[0], ev_te.shape[1], U, B)
    return tr_out, te_out


@torch.inference_mode()
def ocf_mean(pred_01: np.ndarray, gt_bin01: np.ndarray, device: str = "cuda:0", batch_size: int = 256) -> float:
    pred_01 = np.asarray(pred_01, dtype=np.float32)
    gt_bin01 = np.asarray(gt_bin01, dtype=np.float32)
    out = np.empty(len(pred_01), dtype=np.float64)
    for s in range(0, len(pred_01), batch_size):
        e = min(s + batch_size, len(pred_01))
        out[s:e] = official_ocf_score(pred_01[s:e], gt_bin01[s:e], device=device, batch_size=batch_size)
    return float(out.mean())


@torch.inference_mode()
def ocf_per_image(pred_01: np.ndarray, gt_bin01: np.ndarray, device: str = "cuda:0", batch_size: int = 256) -> np.ndarray:
    pred_01 = np.asarray(pred_01, dtype=np.float32)
    gt_bin01 = np.asarray(gt_bin01, dtype=np.float32)
    out = np.empty(len(pred_01), dtype=np.float64)
    for s in range(0, len(pred_01), batch_size):
        e = min(s + batch_size, len(pred_01))
        out[s:e] = official_ocf_score(pred_01[s:e], gt_bin01[s:e], device=device, batch_size=batch_size)
    return out
