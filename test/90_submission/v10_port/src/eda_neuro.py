"""Deep Neurophysiological & Information-Theoretic EDA on SiClink Mouse V1 Dataset.

Measures:
1. Exact dataset structure, shapes, and unit counts across all train & test splits (incl. session5).
2. Fine-grained 5ms PSTH & stimulus SNR (ANOVA R^2) across 0-250 ms for mice1 & mice2.
3. Causal pre-evoked brain-state conditioning test: does 0-35 ms predict evoked trial-to-trial noise?
4. Temporal resolution information curve (5 vs 10 vs 15 vs raised-cosine vs +latency/burst) via LOTO & LOSO MI/Top-1.
5. Trial-noise covariance eigenspectrum (arousal/locomotion shared modes) & Fano factor / overdispersion.
6. Cross-day drift analysis across sessions 1..4 (and marginal stats on session5): per-unit stability, day-lag decay, and drift covariance spectrum.
"""
import json
from pathlib import Path
import numpy as np

RAW = Path("/data/siclink/raw_data/siclink_chinese_character_decoding_dataset")
cat = json.loads((RAW / "catalog.json").read_text())
print("Catalog:", {k: v for k, v in cat.items() if k != "blocks"})
print(f"Total blocks: {len(cat['blocks'])}")

pics = np.load(RAW / "train/pictures.npz", allow_pickle=False)["images"]
print(f"pictures.npz: shape={pics.shape}, dtype={pics.dtype}, min={pics.min()}, max={pics.max()}, "
      f"frac_gray={((pics > 0) & (pics < 255)).mean():.4f}, mean_fg={(pics >= 128).mean():.4f}")

def load_npz(rel_path):
    with np.load(RAW / rel_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

def bin_trials_per_trial(d, n_units, edges_ms, sr=30000):
    """Return (n_trials, n_units, n_bins) raw counts per individual trial."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    edges_samp = np.asarray(edges_ms, dtype=np.float64) * (sr / 1000.0)
    n_bins = len(edges_ms) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_samp = d["spike_samples"]
    u_idx = d["unit_index"]
    # Digitize into bins
    b_idx = np.searchsorted(edges_samp, t_samp, side="right") - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    flat = (trial_idx[valid] * n_units + u_idx[valid]) * n_bins + b_idx[valid]
    out = np.bincount(flat, minlength=n_trials * n_units * n_bins)
    return out.reshape(n_trials, n_units, n_bins).astype(np.float32)

def raised_cosine_features(d, n_units, centers_ms, width_ms, sr=30000):
    """Smooth anti-aliased raised-cosine temporal projection per trial: (n_trials, n_units, K)."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    K = len(centers_ms)
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_trials, n_units, K), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_ms - c)
        mask = dist < width_ms
        if mask.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[mask] / width_ms))
            flat = trial_idx[mask] * n_units + u_idx[mask]
            out[:, :, k] = np.bincount(flat, weights=w, minlength=n_trials * n_units).reshape(n_trials, n_units)
    return out

def latency_and_burst_features(d, n_units, t_start_ms=35.0, t_end_ms=250.0, burst_isi_ms=10.0, sr=30000):
    """Extract per-trial per-unit (1) inverse-latency of first spike in [t_start, t_end], (2) burst spike count (ISI < burst_isi_ms)."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)

    mask = (t_ms >= t_start_ms) & (t_ms < t_end_ms)
    tr = trial_idx[mask]
    ui = u_idx[mask]
    tm = t_ms[mask]
    # Sort by (trial, unit, time)
    key = tr * n_units + ui
    order = np.lexsort((tm, key))
    key_s = key[order]
    tm_s = tm[order]

    # First spike per (trial, unit)
    first_mask = np.empty(len(key_s), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = key_s[1:] != key_s[:-1]
    inv_lat = np.zeros(n_trials * n_units, dtype=np.float32)
    # Transform latency into bounded decaying score: exp(-(t - t_start)/40ms)
    inv_lat[key_s[first_mask]] = np.exp(-(tm_s[first_mask] - t_start_ms) / 40.0)

    # Burst spikes: consecutive spikes in same (trial, unit) with ISI <= burst_isi_ms
    same_tu = (key_s[1:] == key_s[:-1])
    isi = tm_s[1:] - tm_s[:-1]
    is_burst = same_tu & (isi <= burst_isi_ms)
    burst_cnt = np.bincount(key_s[1:][is_burst], minlength=n_trials * n_units).astype(np.float32)
    return inv_lat.reshape(n_trials, n_units), burst_cnt.reshape(n_trials, n_units)

# 1. Inspect block sizes & structure
print("\n=== 1. BLOCK INVENTORY ===")
for b in cat["blocks"]:
    d = load_npz(b["path"])
    n_s = len(d["sample_ids"])
    n_tr = len(d["trial_ptr"]) - 1
    g_sizes = np.unique(np.diff(d["group_ptr"]))
    t_info = f"n_uniq_targets={len(np.unique(d['target']))}" if "target" in d else "unlabeled"
    print(f"  {b['split']:5s} {str(b.get('task','')):5s} {b['mouse']} {b['session']} | "
          f"U={b['n_units']:3d} samples={n_s:5d} trials={n_tr:5d} tr/samp={g_sizes.tolist()} {t_info}")

# 2. Deep analysis per mouse
for mouse in ["mice1", "mice2"]:
    train_blocks = [b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse]
    t2_block = [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task2" and b["mouse"] == mouse][0]
    t3_blocks = [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task3" and b["mouse"] == mouse]
    U = train_blocks[0]["n_units"]
    print(f"\n==================== {mouse.upper()} (U={U}) ====================")

    # Load 5ms bins for all 4 train sessions -> (4, 2748, 4_reps, U, 50_bins)
    edges_5ms = np.arange(0, 255, 5)
    sess_arrays = []
    sess_raw_dicts = []
    for b in sorted(train_blocks, key=lambda x: x["session"]):
        d = load_npz(b["path"])
        sess_raw_dicts.append(d)
        X = bin_trials_per_trial(d, U, edges_5ms)  # (N_trials, U, 50)
        targets = d["target"]
        # Organize into (2748, 4, U, 50)
        arr = np.zeros((2748, 4, U, 50), dtype=np.float32)
        cnt = np.zeros(2748, dtype=np.int32)
        for i, c in enumerate(targets):
            arr[c, cnt[c]] = X[i]
            cnt[c] += 1
        assert np.all(cnt == 4), f"Expected 4 reps per char, got {np.unique(cnt)}"
        sess_arrays.append(arr)
    # Shape: (4_sess, 2748_char, 4_rep, U, 50_bins)
    S_all = np.stack(sess_arrays, axis=0)
    print(f"Loaded S_all shape={S_all.shape}, total spikes/trial mean={S_all.sum(axis=(3,4)).mean():.1f}")

    # 2A. 5ms PSTH & Signal-to-Noise (ANOVA R^2 = Var_between_chars / Var_total)
    # Compute on Anscombe-transformed 5ms counts pooled across sessions
    A5 = np.sqrt(S_all + 0.375)
    # Within-session char means: (4, 2748, U, 50)
    char_means = A5.mean(axis=2)
    # Total variance per bin (averaged over sessions and units)
    tot_var = A5.var(axis=(1, 2))  # (4, U, 50)
    noise_var = ((A5 - char_means[:, :, None, :, :]) ** 2).sum(axis=2) / 3.0  # unbiased within-char trial var (4, 2748, U, 50)
    noise_var_mean = noise_var.mean(axis=1)  # (4, U, 50)
    sig_var = np.maximum(0.0, tot_var - noise_var_mean)  # unbiased signal var
    r2_bin = (sig_var.sum(axis=(0, 1)) / np.maximum(tot_var.sum(axis=(0, 1)), 1e-12))
    rate_hz = S_all.mean(axis=(0, 1, 2, 3)) / 0.005  # Hz per unit
    print("\n[2A] 5ms PSTH & Unbiased Signal Fraction (Var_sig / Var_tot) across 0-250 ms:")
    for b_idx in range(0, 50, 2):  # print every 10ms summary (pair of 5ms bins)
        t0, t1 = edges_5ms[b_idx], edges_5ms[b_idx + 2]
        print(f"  {t0:3d}-{t1:3d} ms: rate={rate_hz[b_idx:b_idx+2].mean():5.2f} Hz | "
              f"sig_frac_5ms=({r2_bin[b_idx]:.4f}, {r2_bin[b_idx+1]:.4f})")

    # 2B. CAUSAL PRE-EVOKED BRAIN-STATE CONDITIONING TEST!
    # Split each trial into pre=[0, 35ms] (bins 0..7) and evoked=[40, 250ms] (5 bins of 42ms -> approx bins 8..50 grouped into 7x30ms or 5x42ms)
    print("\n[2B] CAUSAL PRE-EVOKED [0-35ms] BRAIN-STATE CONDITIONING TEST:")
    pre_tr = np.sqrt(S_all[:, :, :, :, 0:7].sum(axis=-1) + 0.375)  # (4, 2748, 4, U)
    # Evoked 7 bins of 30ms: [40..250] = bins 8..50 (42 bins = 7 x 6 bins of 5ms = 7 x 30ms)
    ev_tr = np.sqrt(S_all[:, :, :, :, 8:50].reshape(4, 2748, 4, U, 7, 6).sum(axis=-1) + 0.375)  # (4, 2748, 4, U, 7)
    # Check stimulus R^2 of pre_tr itself (sanity check: should be ~0!)
    pre_cm = pre_tr.mean(axis=2)
    pre_tv = pre_tr.var(axis=(1, 2))
    pre_nv = (((pre_tr - pre_cm[:, :, None, :]) ** 2).sum(axis=2) / 3.0).mean(axis=1)
    pre_sf = np.maximum(0, pre_tv - pre_nv).sum() / pre_tv.sum()
    print(f"  Sanity check — Pre [0-35ms] unbiased stimulus signal fraction: {pre_sf:.5f} (expect ~0.000)")

    # Residual evoked activity after removing stimulus mean (using other 3 repeats to avoid in-sample bias!)
    # Check session 0..3: train linear ridge pre -> ev_residual on chars 0..2000, eval R^2 on chars 2000..2748
    r2_same_unit_list, r2_pop_list, r2_full_list, gain_corr_list = [], [], [], []
    for s in range(4):
        # Use rep 0 as target trial, mean of reps 1..3 as stimulus mean proxy -> wait: even cleaner,
        # compute residual e_k = y_k - mean(y_all) (for train/test split by character, zero leakage!)
        Y_ev = ev_tr[s]  # (2748, 4, U, 7)
        Y_res = (Y_ev - Y_ev.mean(axis=1, keepdims=True)).reshape(2748 * 4, U * 7)
        X_pre = (pre_tr[s] - pre_tr[s].mean(axis=(0, 1), keepdims=True)).reshape(2748 * 4, U)
        # Split by character: first 2000 train, last 748 test
        ntr = 2000 * 4
        Xtr, Xte = X_pre[:ntr], X_pre[ntr:]
        Ytr, Yte = Y_res[:ntr], Y_res[ntr:]
        # 1) Population mean pre -> evoked residual
        p_tr = Xtr.mean(axis=1, keepdims=True)
        p_te = Xte.mean(axis=1, keepdims=True)
        w_p = np.linalg.lstsq(p_tr, Ytr, rcond=None)[0]
        r2_pop = 1.0 - ((Yte - p_te @ w_p) ** 2).sum() / (Yte ** 2).sum()
        # 2) Full U-dim ridge pre -> evoked residual
        reg = 500.0 * np.eye(U, dtype=np.float32)
        W_full = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
        r2_full = 1.0 - ((Yte - Xte @ W_full) ** 2).sum() / (Yte ** 2).sum()
        # 3) Correlation between population pre-rate and evoked trial residual mean (arousal/locomotion!)
        ev_pop_res = Yte.reshape(-1, U, 7).mean(axis=(1, 2))
        gc = np.corrcoef(p_te[:, 0], ev_pop_res)[0, 1]
        r2_pop_list.append(r2_pop)
        r2_full_list.append(r2_full)
        gain_corr_list.append(gc)
    print(f"  Out-of-char evoked residual R^2 from pop-mean [0-35ms]: {np.mean(r2_pop_list)*100:.2f}% | "
          f"full-U ridge [0-35ms]: {np.mean(r2_full_list)*100:.2f}% | "
          f"corr(pop_pre, pop_evoked_residual) = {np.mean(gain_corr_list):+.4f}")

    # 2C. NOISE COVARIANCE EIGENSPECTRUM & TRIAL-TO-TRIAL GAIN / FANO FACTOR
    print("\n[2C] NOISE COVARIANCE EIGENSPECTRUM & OVERDISPERSION (5x42ms bins):")
    # 40-250ms in 5 bins of 42ms -> bins 8..50 (approx 40-250ms; exact 42ms via raw)
    edges_5x42 = np.linspace(40, 250, 6)
    X5_sess = []
    for s, d in enumerate(sess_raw_dicts):
        X = bin_trials_per_trial(d, U, edges_5x42)  # (N, U, 5)
        targets = d["target"]
        arr = np.zeros((2748, 4, U, 5), dtype=np.float32)
        cnt = np.zeros(2748, dtype=np.int32)
        for i, c in enumerate(targets):
            arr[c, cnt[c]] = X[i]
            cnt[c] += 1
        X5_sess.append(arr)
    X5_sess = np.stack(X5_sess, axis=0)  # (4, 2748, 4, U, 5)
    # Fano factor on raw 40-250ms total spike count per unit
    tot_ev = X5_sess.sum(axis=-1)  # (4, 2748, 4, U)
    mean_u = tot_ev.mean(axis=2)  # (4, 2748, U)
    var_u = tot_ev.var(axis=2, ddof=1)  # (4, 2748, U)
    fano = var_u.mean(axis=(0, 1)) / np.maximum(mean_u.mean(axis=(0, 1)), 1e-6)
    print(f"  Raw 40-250ms Fano factor across units: median={np.median(fano):.3f}, p90={np.percentile(fano,90):.3f}, max={fano.max():.3f}")

    # Z-scored Anscombe noise covariance (dim = U * 5)
    A5x = np.sqrt(X5_sess + 0.375)
    D = U * 5
    res_list = []
    for s in range(4):
        z = A5x[s].reshape(2748, 4, D)
        mu_s = z.mean(axis=(0, 1), keepdims=True)
        sd_s = z.std(axis=(0, 1), keepdims=True) + 1e-6
        z = (z - mu_s) / sd_s
        r = z - z.mean(axis=1, keepdims=True)  # scaled by sqrt(3/4)
        res_list.append(r.reshape(-1, D) * np.sqrt(4.0 / 3.0))
    R_all = np.concatenate(res_list, axis=0)
    S_trial = (R_all.T @ R_all) / len(R_all)
    evals = np.linalg.eigvalsh(S_trial)[::-1]
    cum = np.cumsum(evals) / evals.sum()
    print(f"  Trial-noise cov (D={D}) top evals: {evals[:5].round(2).tolist()} | "
          f"cumVar top1={cum[0]*100:.1f}%, top5={cum[4]*100:.1f}%, top20={cum[19]*100:.1f}%, cond={evals[0]/max(evals[-1],1e-6):.1f}")

    # 2D. CROSS-DAY DRIFT ANALYSIS (sessions 1..4 + session5 marginal check!)
    print("\n[2D] CROSS-DAY DRIFT & SESSION-5 UNIT HEALTH CHECK:")
    # Session means of char means (4, 2748, D) after per-session z-scoring
    M_sess = []
    for s in range(4):
        z = A5x[s].reshape(2748, 4, D)
        z = (z - z.mean(axis=(0, 1), keepdims=True)) / (z.std(axis=(0, 1), keepdims=True) + 1e-6)
        M_sess.append(z.mean(axis=1))  # (2748, D)
    M_sess = np.stack(M_sess, axis=0)  # (4, 2748, D)
    print("  Pairwise cross-session mean tuning correlation (across all 2748 x D):")
    for i in range(4):
        row = []
        for j in range(4):
            c = np.corrcoef(M_sess[i].ravel(), M_sess[j].ravel())[0, 1]
            row.append(f"{c:.4f}")
        print(f"    s{i+1}: " + "  ".join(row))
    # Cross-day drift covariance = Cov(M_sess[i] - M_sess[j]) / 2 - S_trial/4
    diffs = []
    for i in range(4):
        for j in range(i + 1, 4):
            diffs.append((M_sess[i] - M_sess[j]) / np.sqrt(2.0))
    Diff_all = np.concatenate(diffs, axis=0)
    S_between = (Diff_all.T @ Diff_all) / len(Diff_all)
    S_drift = S_between - S_trial / 4.0
    ev_d = np.linalg.eigvalsh(S_drift)[::-1]
    ev_d_pos = np.maximum(ev_d, 0.0)
    cum_d = np.cumsum(ev_d_pos) / max(ev_d_pos.sum(), 1e-12)
    print(f"  Cross-day drift trace={np.trace(S_drift):.2f} vs S_trial/4 trace={np.trace(S_trial)/4.0:.2f} "
          f"(ratio={np.trace(S_drift)/(np.trace(S_trial)/4.0):.2f}x!)")
    print(f"  Drift cov top evals: {ev_d[:5].round(3).tolist()} | top1={cum_d[0]*100:.1f}%, top10={cum_d[9]*100:.1f}%, top50={cum_d[49]*100:.1f}%")

    # Compare raw per-unit firing rate in sessions 1..4 vs test/task2 session5!
    d_s5 = load_npz(t2_block["path"])
    X5_s5 = bin_trials_per_trial(d_s5, U, edges_5x42)  # (2748*4, U, 5)
    rates_14 = [X5_sess[s].sum(axis=-1).mean(axis=(0, 1)) / 0.21 for s in range(4)]
    rate_5 = X5_s5.sum(axis=-1).mean(axis=0) / 0.21
    corrs_rate = [np.corrcoef(r, rate_5)[0, 1] for r in rates_14]
    ratio_5_vs_4 = (rate_5 + 0.1) / (rates_14[3] + 0.1)
    print(f"  Session5 unit firing-rate corr with s1..s4: {[round(x, 4) for x in corrs_rate]}")
    print(f"  Session5/Session4 rate ratio: min={ratio_5_vs_4.min():.2f}, p05={np.percentile(ratio_5_vs_4,5):.2f}, "
          f"med={np.median(ratio_5_vs_4):.2f}, p95={np.percentile(ratio_5_vs_4,95):.2f}, max={ratio_5_vs_4.max():.2f}, "
          f"n_silent(<0.5Hz)={(rate_5 < 0.5).sum()}/{U}")

    # 2E. TEMPORAL REPRESENTATION INFORMATION COMPARISON (Model-Free Whitened Gaussian Template Test!)
    # Evaluate on BOTH:
    #   (i) Task 3 Proxy (Single trial: hold out rep 3 in s1..s4, template from reps 0..2 in same session + mean of other 3 sessions)
    #   (ii) Task 2 Proxy (Cross-day: train s1..s3, test s4 with 4 trials/char)
    print("\n[2E] MODEL-FREE TEMPORAL REPRESENTATION BENCHMARK (Task-2 s1-3->s4 & Task-3 LOTO rep3):")
    configs = [
        ("5x42ms_hard", lambda d: np.sqrt(bin_trials_per_trial(d, U, np.linspace(40, 250, 6)) + 0.375)),
        ("8x26ms_hard", lambda d: np.sqrt(bin_trials_per_trial(d, U, np.linspace(40, 250, 9)) + 0.375)),
        ("10x21ms_hard", lambda d: np.sqrt(bin_trials_per_trial(d, U, np.linspace(40, 250, 11)) + 0.375)),
        ("12x17.5ms_hard", lambda d: np.sqrt(bin_trials_per_trial(d, U, np.linspace(40, 250, 13)) + 0.375)),
        ("10_raised_cos", lambda d: np.sqrt(raised_cosine_features(d, U, np.linspace(45, 240, 10), 28.0) + 0.375)),
        ("12_phys_nonunif", lambda d: np.sqrt(bin_trials_per_trial(d, U, [35, 50, 62, 74, 88, 104, 122, 142, 165, 190, 218, 250]) + 0.375)),
        ("10x21+lat+burst", lambda d: np.concatenate([
            np.sqrt(bin_trials_per_trial(d, U, np.linspace(40, 250, 11)) + 0.375),
            latency_and_burst_features(d, U)[0][:, :, None],
            np.sqrt(latency_and_burst_features(d, U)[1][:, :, None] + 0.375),
        ], axis=-1)),
    ]
    for name, fn in configs:
        # Build (4, 2748, 4, D)
        feats_s = []
        for d in sess_raw_dicts:
            F = fn(d)  # (N_tr, U, B)
            B = F.shape[-1]
            arr = np.zeros((2748, 4, U * B), dtype=np.float32)
            cnt = np.zeros(2748, dtype=np.int32)
            for i, c in enumerate(d["target"]):
                arr[c, cnt[c]] = F[i].reshape(-1)
                cnt[c] += 1
            # Per-session z-score
            mu = arr.mean(axis=(0, 1), keepdims=True)
            sd = arr.std(axis=(0, 1), keepdims=True) + 1e-6
            feats_s.append((arr - mu) / sd)
        # Task-2 proxy: train s0,s1,s2 -> test s3 (4 trials mean)
        M_tr = np.mean([feats_s[s].mean(axis=1) for s in range(3)], axis=0)  # (2748, D)
        Y_te = feats_s[3].mean(axis=1)  # (2748, D)
        # Estimate noise cov from s0,s1,s2 residuals + shrinkage
        D = M_tr.shape[1]
        res_tr = np.concatenate([(feats_s[s] - feats_s[s].mean(axis=1, keepdims=True)).reshape(-1, D) for s in range(3)], axis=0) * np.sqrt(4.0 / 3.0)
        S_tr = (res_tr.T @ res_tr) / len(res_tr)
        # Also include cross-day drift cov from s0,s1,s2!
        diffs_tr = [(feats_s[i].mean(axis=1) - feats_s[j].mean(axis=1)) / np.sqrt(2.0) for i in range(3) for j in range(i+1, 3)]
        D_tr = np.concatenate(diffs_tr, axis=0)
        S_tot_t2 = (D_tr.T @ D_tr) / len(D_tr)  # = S_drift + S_trial/4 !
        # Shrinkage Ledoit-Wolf style: 0.7 * S + 0.3 * diag(S)
        def eval_ll(X_query, Templates, Cov, shrink=0.25):
            C_reg = (1 - shrink) * Cov + shrink * np.diag(np.diag(Cov)) + 1e-3 * np.eye(D, dtype=np.float32)
            # Cholesky solve
            L = np.linalg.cholesky(C_reg.astype(np.float64))
            # Solve L @ Z = X.T
            Zq = np.linalg.solve(L, X_query.T.astype(np.float64)).T
            Zt = np.linalg.solve(L, Templates.T.astype(np.float64)).T
            # Log-likelihood up to const: -0.5 * ||Zq - Zt||^2 = Zq @ Zt.T - 0.5 ||Zt||^2
            ll = Zq @ Zt.T - 0.5 * (Zt ** 2).sum(axis=1)[None, :] - 0.5 * (Zq ** 2).sum(axis=1)[:, None]
            # Top-1, Top-5, MRR, and Bits of MI (calibrated temp)
            preds = ll.argmax(axis=1)
            gt = np.arange(len(X_query))
            top1 = (preds == gt).mean()
            # MRR
            ranks = (ll > ll[gt, gt][:, None]).sum(axis=1) + 1
            mrr = (1.0 / ranks).mean()
            # Optimal temperature NLL -> MI in bits
            best_mi = -1e9
            for temp in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
                l = ll / temp
                l = l - l.max(axis=1, keepdims=True)
                logp = l[gt, gt] - np.log(np.exp(l).sum(axis=1))
                mi = np.log2(len(Templates)) + logp.mean() / np.log(2.0)
                if mi > best_mi:
                    best_mi = mi
            return top1, mrr, best_mi

        t2_t1_trial, t2_mrr_trial, t2_mi_trial = eval_ll(Y_te, M_tr, S_tr / 4.0)
        t2_t1_drift, t2_mrr_drift, t2_mi_drift = eval_ll(Y_te, M_tr, S_tot_t2)

        # Task-3 proxy on s3: query = rep 3 (single trial), template = 0.5*mean(s3 reps 0..2) + 0.5*mean(s0..2)
        T3_tmpl = 0.5 * feats_s[3][:, :3].mean(axis=1) + 0.5 * M_tr
        Y_t3 = feats_s[3][:, 3]
        t3_t1, t3_mrr, t3_mi = eval_ll(Y_t3, T3_tmpl, S_tr)
        print(f"  {name:16s} (D={D:4d}) | "
              f"T2(trialCov): Top1={t2_t1_trial*100:5.2f}% MRR={t2_mrr_trial:.4f} MI={t2_mi_trial:.3f}b | "
              f"T2(DRIFTcov): Top1={t2_t1_drift*100:5.2f}% MRR={t2_mrr_drift:.4f} MI={t2_mi_drift:.3f}b | "
              f"T3(1tr): Top1={t3_t1*100:5.2f}% MRR={t3_mrr:.4f} MI={t3_mi:.3f}b")
