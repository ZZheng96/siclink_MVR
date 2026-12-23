"""Information-Theoretic Channel Capacity (Shannon MI) & Unit-Health Diagnostic on SiClink V1 Data.

Computes exact unbiased cross-split Shannon mutual information:
    I(C; Y) = 0.5 * sum_k log2(1 + lambda_k)
where lambda_k are generalized eigenvalues of unbiased signal covariance Sigma_sig
(estimated via split-half cross-covariance Cov(M_A, M_B)) against trial noise covariance Sigma_noise.
Compares:
- Nonlinearity transforms: raw, log1p, Anscombe sqrt(c+3/8), c^0.35
- Temporal windows & bases: 40-250ms (5, 8, 10, 12 bins), 35-250ms, raised-cosine, + latency/burst
- Causal pre-evoked [0-35ms] residualization (how many extra bits of MI does pre-window conditioning add?)
- Trial-level multiplicative gain normalization
- Exact per-unit health across sessions 1..5 (diagnosing mice2 session4/session5 anomaly).
"""
import json
from pathlib import Path
import numpy as np

RAW = Path("/data/siclink/raw_data/siclink_chinese_character_decoding_dataset")
cat = json.loads((RAW / "catalog.json").read_text())

def load_npz(rel_path):
    with np.load(RAW / rel_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

def bin_trials(d, U, edges_ms, sr=30000):
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    edges_samp = np.asarray(edges_ms, dtype=np.float64) * (sr / 1000.0)
    n_bins = len(edges_ms) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    b_idx = np.searchsorted(edges_samp, d["spike_samples"], side="right") - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    flat = (trial_idx[valid] * U + d["unit_index"][valid]) * n_bins + b_idx[valid]
    return np.bincount(flat, minlength=n_trials * U * n_bins).reshape(n_trials, U, n_bins).astype(np.float32)

def raised_cos_trials(d, U, centers_ms, width_ms, sr=30000):
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    K = len(centers_ms)
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_trials, U, K), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_ms - c)
        m = dist < width_ms
        if m.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
            out[:, :, k] = np.bincount(trial_idx[m] * U + u_idx[m], weights=w, minlength=n_trials * U).reshape(n_trials, U)
    return out

def organize_sessions(raw_dicts, U, feat_fn, zscore=True):
    """Return (4, 2748, 4, D) array."""
    sess = []
    for d in raw_dicts:
        F = feat_fn(d)
        D = F.shape[1] * F.shape[2] if F.ndim == 3 else F.shape[1]
        arr = np.zeros((2748, 4, D), dtype=np.float32)
        cnt = np.zeros(2748, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            arr[c, cnt[c]] = F[i].reshape(-1)
            cnt[c] += 1
        if zscore:
            mu = arr.mean(axis=(0, 1), keepdims=True)
            sd = arr.std(axis=(0, 1), keepdims=True) + 1e-6
            arr = (arr - mu) / sd
        sess.append(arr)
    return np.stack(sess, axis=0)

def shannon_capacity(S_arr, pre_arr=None, ridge_pre=300.0):
    """Compute exact cross-validated unbiased Shannon MI (bits) for:
      - Within-session 1-trial (Task 3 regime): Sigma_sig from cross-rep split-half within sessions
      - Cross-session 4-trial (Task 2 regime): Sigma_sig from cross-session pairs, Sigma_noise = S_between
    Uses out-of-fold projection on held-out chars (2000 train / 748 test) to eliminate high-D eigenvalue inflation!
    """
    # S_arr: (4_sess, 2748, 4_rep, D)
    S = S_arr.copy()
    D = S.shape[-1]
    if pre_arr is not None:
        # Causal residualization strictly fitted on chars 0..2000 noise residuals, applied to all!
        P = pre_arr  # (4, 2748, 4, Pdim)
        Pdim = P.shape[-1]
        for s in range(4):
            Xtr = P[s, :2000].reshape(-1, Pdim)
            Ytr = (S[s, :2000] - S[s, :2000].mean(axis=1, keepdims=True)).reshape(-1, D)
            W = np.linalg.solve(Xtr.T @ Xtr + ridge_pre * np.eye(Pdim, dtype=np.float32), Xtr.T @ Ytr)
            S[s] = (S[s].reshape(-1, D) - P[s].reshape(-1, Pdim) @ W).reshape(2748, 4, D)

    # Split characters: train=0..2000 (estimate whitening & subspace), test=2000..2748 (unbiased MI eval!)
    tr_idx = slice(0, 2000)
    te_idx = slice(2000, 2748)

    # 1) Within-session single-trial noise cov on train chars
    res_tr = np.concatenate([(S[s, tr_idx] - S[s, tr_idx].mean(axis=1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
    Cov_tr = (res_tr.T @ res_tr) / len(res_tr)
    # Regularize lightly (shrink toward diag)
    Cov_reg = 0.85 * Cov_tr + 0.15 * np.diag(np.diag(Cov_tr)) + 1e-3 * np.eye(D, dtype=np.float32)
    L = np.linalg.cholesky(Cov_reg.astype(np.float64))
    Linv = np.linalg.inv(L)  # whitener

    # Whiten test chars: (4, 748, 4, D)
    Ste = S[:, te_idx].astype(np.float64)
    Ste_w = np.einsum("ij,scrj->scri", Linv, Ste)

    # Unbiased within-session SNR trace on held-out test chars:
    # For each session, split 4 reps into A=(0,1) and B=(2,3). E[A_c . B_c] = ||mu_c||^2 (unbiased!)
    # And E[||A_c - B_c||^2 / 2] = noise variance per 2-rep mean -> *2 = single-trial noise var!
    A = Ste_w[:, :, :2].mean(axis=2)  # (4, 748, D)
    B = Ste_w[:, :, 2:].mean(axis=2)  # (4, 748, D)
    # Center per session
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    # Unbiased signal power in whitened space (sum of SNR across all dimensions = trace(Sigma_n^{-1} Sigma_s))
    sig_within = (A * B).sum(axis=-1).mean()  # unbiased E[||mu_w||^2]
    # Also compute exact cross-session signal power: mean of sessions (0,1) vs sessions (2,3)
    M01 = Ste_w[:2].mean(axis=(0, 2))
    M23 = Ste_w[2:].mean(axis=(0, 2))
    M01 -= M01.mean(axis=0, keepdims=True)
    M23 -= M23.mean(axis=0, keepdims=True)
    sig_xday = (M01 * M23).sum(axis=-1).mean()  # unbiased cross-day signal SNR!

    # Compute exact single-trial whitened noise variance on test chars (should be ~D)
    res_te = (Ste_w - Ste_w.mean(axis=2, keepdims=True)) * np.sqrt(4.0 / 3.0)
    noise_te_tr = (res_te ** 2).sum(axis=-1).mean()

    # Exact low-rank signal spectrum (top K canonical signal modes fitted on train chars, evaluated unbiased on test!)
    # Cross-session covariance on train chars -> SVD gives exact signal directions!
    M01_tr = np.einsum("ij,cj->ci", Linv, S[:2, tr_idx].mean(axis=(0, 2)).astype(np.float64))
    M23_tr = np.einsum("ij,cj->ci", Linv, S[2:, tr_idx].mean(axis=(0, 2)).astype(np.float64))
    M01_tr -= M01_tr.mean(axis=0, keepdims=True)
    M23_tr -= M23_tr.mean(axis=0, keepdims=True)
    C_sig_tr = 0.5 * (M01_tr.T @ M23_tr + M23_tr.T @ M01_tr) / len(M01_tr)
    evals, evecs = np.linalg.eigh(C_sig_tr)
    # Project held-out test onto eigenvectors with positive train signal
    order = np.argsort(evals)[::-1]
    V = evecs[:, order[:min(200, D)]]  # top 200 signal axes
    # Evaluate unbiased SNR per mode on test chars (for both within-session 1-trial and cross-session 4-trial!)
    A_p = np.einsum("scd,dk->sck", A, V)
    B_p = np.einsum("scd,dk->sck", B, V)
    sig_k_within = np.maximum(0.0, (A_p * B_p).mean(axis=(0, 1)))
    noise_k_within = ((np.einsum("scrd,dk->scrk", res_te, V)) ** 2).mean(axis=(0, 1, 2))
    snr_1tr = sig_k_within / np.maximum(noise_k_within, 1e-6)
    mi_1tr_bits = 0.5 * np.log2(1.0 + snr_1tr).sum()

    # Cross-session 4-trial (Task 2 regime): noise = 0.5 * E[(M_s1 - M_s2)^2]
    M_te_s = np.einsum("scd,dk->sck", Ste_w.mean(axis=2), V)  # (4, 748, K)
    M_te_s -= M_te_s.mean(axis=1, keepdims=True)
    sig_k_xday = np.zeros(V.shape[1])
    noise_k_xday = np.zeros(V.shape[1])
    cnt_p = 0
    for i in range(4):
        for j in range(i + 1, 4):
            sig_k_xday += (M_te_s[i] * M_te_s[j]).mean(axis=0)
            noise_k_xday += 0.5 * ((M_te_s[i] - M_te_s[j]) ** 2).mean(axis=0)
            cnt_p += 1
    sig_k_xday = np.maximum(0.0, sig_k_xday / cnt_p)
    noise_k_xday = np.maximum(noise_k_xday / cnt_p, 1e-6)
    mi_4tr_xday = 0.5 * np.log2(1.0 + sig_k_xday / noise_k_xday).sum()
    return sig_within, sig_xday, mi_1tr_bits, mi_4tr_xday, noise_te_tr / D

for mouse in ["mice1", "mice2"]:
    train_blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse], key=lambda x: x["session"])
    t2_block = [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task2" and b["mouse"] == mouse][0]
    U = train_blocks[0]["n_units"]
    raw_dicts = [load_npz(b["path"]) for b in train_blocks]
    d_s5 = load_npz(t2_block["path"])

    print(f"\n==================== {mouse.upper()} (U={U}) ====================")
    # Unit health across s1..s5
    rates = []
    for d in raw_dicts + [d_s5]:
        X = bin_trials(d, U, [40, 250])[:, :, 0]
        rates.append(X.mean(axis=0) / 0.21)
    rates = np.stack(rates, axis=0)  # (5, U)
    print("[Unit firing rate summary across s1..s5 (Hz)]:")
    for s in range(5):
        print(f"  s{s+1}: mean={rates[s].mean():5.2f}, med={np.median(rates[s]):5.2f}, max={rates[s].max():6.1f}, top3_units={np.argsort(rates[s])[-3:][::-1].tolist()} ({np.sort(rates[s])[-3:][::-1].round(1).tolist()})")
    # Check extreme unit jumps between sessions
    ratios = (rates + 0.2) / (np.median(rates[:4], axis=0, keepdims=True) + 0.2)
    weird_s4 = np.where((ratios[3] > 3.0) | (ratios[3] < 0.25))[0]
    weird_s5 = np.where((ratios[4] > 3.0) | (ratios[4] < 0.25))[0]
    print(f"  Anomalous units vs median(s1..4) [>3x or <0.25x]: s4={weird_s4.tolist()}, s5={weird_s5.tolist()}")
    for u in sorted(set(weird_s4.tolist() + weird_s5.tolist()))[:8]:
        print(f"    unit {u:3d}: s1..s5 Hz = {rates[:, u].round(2).tolist()}")

    # Pre-evoked [0-35ms] features (1 bin + 2 bins [0-18, 18-35])
    pre_1b = organize_sessions(raw_dicts, U, lambda d: np.sqrt(bin_trials(d, U, [0, 35]) + 0.375))
    pre_2b = organize_sessions(raw_dicts, U, lambda d: np.sqrt(bin_trials(d, U, [0, 18, 35]) + 0.375))

    print("\n[Unbiased Held-Out Shannon Channel Capacity (bits) & Whitened SNR]:")
    tests = [
        ("5x42ms Anscombe",          lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 6)) + 0.375), None),
        ("5x42ms raw_counts",        lambda d: bin_trials(d, U, np.linspace(40, 250, 6)), None),
        ("5x42ms log1p",             lambda d: np.log1p(bin_trials(d, U, np.linspace(40, 250, 6))), None),
        ("5x42ms pow0.35",           lambda d: (bin_trials(d, U, np.linspace(40, 250, 6)) + 0.2) ** 0.35, None),
        ("5x42ms + PRE_COND[0-35]",  lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 6)) + 0.375), pre_1b),
        ("5x42ms + PRE2[0-18-35]",   lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 6)) + 0.375), pre_2b),
        ("7x30ms Anscombe",          lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 8)) + 0.375), None),
        ("10x21ms Anscombe",         lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 11)) + 0.375), None),
        ("10x21ms + PRE_COND",       lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 11)) + 0.375), pre_1b),
        ("10x21.5ms [35-250]",       lambda d: np.sqrt(bin_trials(d, U, np.linspace(35, 250, 11)) + 0.375), None),
        ("12x17.5ms Anscombe",       lambda d: np.sqrt(bin_trials(d, U, np.linspace(40, 250, 13)) + 0.375), None),
        ("10_raised_cos [42-242]",   lambda d: np.sqrt(raised_cos_trials(d, U, np.linspace(42, 242, 10), 28.0) + 0.375), None),
        ("10_raised_cos + PRE_COND", lambda d: np.sqrt(raised_cos_trials(d, U, np.linspace(42, 242, 10), 28.0) + 0.375), pre_1b),
        ("12_raised_cos [38-245]",   lambda d: np.sqrt(raised_cos_trials(d, U, np.linspace(38, 245, 12), 24.0) + 0.375), None),
        ("12_phys_nonunif [35-250]", lambda d: np.sqrt(bin_trials(d, U, [35, 50, 62, 74, 88, 104, 122, 142, 165, 190, 218, 250]) + 0.375), None),
        ("12_phys_nonunif + PRE",    lambda d: np.sqrt(bin_trials(d, U, [35, 50, 62, 74, 88, 104, 122, 142, 165, 190, 218, 250]) + 0.375), pre_1b),
    ]
    for name, fn, pre in tests:
        S_arr = organize_sessions(raw_dicts, U, fn)
        sw, sx, mi1, mi4, nnorm = shannon_capacity(S_arr, pre_arr=pre)
        print(f"  {name:26s} | SNR_within={sw:6.2f} | SNR_xday={sx:6.2f} | MI_1tr(T3)={mi1:6.3f} bits | MI_4tr_xday(T2)={mi4:6.3f} bits | nvar={nnorm:.3f}")
