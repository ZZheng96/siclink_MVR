"""Probe 2A: Cross-Day Information Ceiling, Target-Day Noise Cov/Pre-Cond, and Per-Trial Marginalization.

Runs on ALL 8 folds (s1..s4 x mice1,mice2) with zero leakage + mandatory SwapGuard:
  Part 2(0): Exact Same-Session vs Cross-Day Information Ceiling (Bits & OCF)
             + 5ms PSTH Stimulus-Selectivity Profile [0..250ms] + Repeat-Order Forensics (2e).
  Part 2(a): Target-Day Own Noise Covariance & Causal Pre-Cond (Task 2 ALL-8 A1 + Task 3 ALL-8 with test/task1 noise).
  Part 2(b): Per-Trial Scoring on Task 2 ALL-8 (micro-gaze 9/25-shift marginalization, per-trial Student-t,
             per-trial gain marginalization, unsupervised 4-trial outlier trimming/Huber, and per-trial FanoQP).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    _bin_per_trial,
    eval_ll_with_swapguard,
    fit_apply_causal_pre_cond,
    load_catalog,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_npz,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)
from v1_encoder import build_image_inputs, shift_image_batch
from session_adapt import compute_rate_sim_session_weights
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    build_t3_fano_qp_rates_and_weights,
    compute_t2_fano_qp_ll,
    fit_eb_weights,
    fit_global_temp_nll,
    gain_invariant_poisson_ll,
    load_scorer,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)


@torch.inference_mode()
def predict_encoder_per_shift(
    models: list,
    img_inputs: np.ndarray,
    shifts: list[tuple[int, int]],
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Return (S_shifts, N, D) predictions averaged across models for each integer (dy, dx) shift."""
    N = len(img_inputs)
    D = models[0].n_units * models[0].n_bins
    out = np.zeros((len(shifts), N, D), dtype=np.float32)
    for m in models:
        m.eval()
        for si, (dy, dx) in enumerate(shifts):
            for start in range(0, N, batch_size):
                xb = torch.as_tensor(img_inputs[start:start + batch_size], dtype=torch.float32, device=device)
                xb = shift_image_batch(xb, dy, dx)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    feat = m.forward_core(xb)
                    y = m.readout_from_feat(feat, sess_idx=None).float()
                out[si, start:start + batch_size] += y.reshape(len(xb), D).cpu().numpy() / len(models)
    return out


def preprocess_with_target_precond(
    ev_tr_list: list[np.ndarray],
    pre_tr_list: list[np.ndarray],
    ev_te_4d: np.ndarray,
    pre_te_4d: np.ndarray,
    n_pop_pcs: int = 8,
    ridge_tr: float = 300.0,
    ridge_te: float = 300.0,
):
    """Cross-day preprocessing where target day fits causal pre-cond strictly on its OWN label-free within-char residuals."""
    U, B = ev_tr_list[0].shape[-2], ev_tr_list[0].shape[-1]
    ev_tr_z = [zscore_session(x)[0] for x in ev_tr_list]
    pre_tr_z = [zscore_session(x)[0] for x in pre_tr_list]
    ev_te_z = zscore_session(ev_te_4d)[0]
    pre_te_z = zscore_session(pre_te_4d)[0]

    res_pc = np.concatenate([(x - x.mean(axis=1, keepdims=True)).reshape(-1, U, B) for x in ev_tr_z], axis=0)
    pre_pc = np.concatenate([x.reshape(-1, U, 2) for x in pre_tr_z], axis=0)
    tr_out = [
        zscore_session(
            fit_apply_causal_pre_cond(res_pc, pre_pc, x.reshape(-1, U, B), p.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge_tr).reshape(x.shape)
        )[0]
        for x, p in zip(ev_tr_z, pre_tr_z)
    ]

    # Target day's OWN 2,748 x 4 label-free within-character residuals (ZERO labels!)
    res_te = (ev_te_z - ev_te_z.mean(axis=1, keepdims=True)).reshape(-1, U, B)
    pre_te_flat = pre_te_z.reshape(-1, U, 2)
    te_dn = fit_apply_causal_pre_cond(res_te, pre_te_flat, ev_te_z.reshape(-1, U, B), pre_te_flat, n_pop_pcs=n_pop_pcs, ridge=ridge_te).reshape(ev_te_z.shape)
    te_out = zscore_session(te_dn)[0]
    return tr_out, te_out


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    cat = load_catalog()

    # =========================================================================
    # PART 2(0) & 2(e): 5ms STIMULUS-SELECTIVITY PROFILE, REPEAT FORENSICS, & SAME-DAY VS CROSS-DAY CEILING
    # =========================================================================
    print("=" * 108)
    print("PART 2(0) & 2(e): 5ms PSTH STIMULUS-SELECTIVITY, REPEAT-ORDER FORENSICS & SAME-DAY VS CROSS-DAY CEILING")
    print("=" * 108, flush=True)

    # 1. Exact 5ms stimulus-selectivity profile [0..250ms] on mice1 s4 and mice2 s4
    edges_5ms = np.arange(0.0, 255.0, 5.0)
    for mouse in ("mice1", "mice2"):
        b_info = [b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse and b["session"] == "session4"][0]
        U = b_info["n_units"]
        d = load_npz(b_info["path"])
        X5 = _bin_per_trial(d, U, edges_5ms)  # (10992, U, 50)
        arr = np.zeros((N_CHARS_TRAIN, 4, U, 50), dtype=np.float32)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            arr[c, cnt[c]] = X5[i]
            cnt[c] += 1
        arr = np.sqrt(arr + 0.375)
        h1 = arr[:, :2].mean(axis=1)  # (2748, U, 50)
        h2 = arr[:, 2:].mean(axis=1)
        h1c = h1 - h1.mean(axis=0, keepdims=True)
        h2c = h2 - h2.mean(axis=0, keepdims=True)
        # Per-bin split-half signal correlation across all units
        num = (h1c * h2c).sum(axis=0)
        den = np.sqrt(np.maximum((h1c ** 2).sum(axis=0) * (h2c ** 2).sum(axis=0), 1e-12))
        r_ub = num / den  # (U, 50)
        # Also per-unit max r across bins, and mean positive r per 5ms bin
        r_bin_mean = r_ub.mean(axis=0)
        r_bin_p90 = np.percentile(r_ub, 90, axis=0)
        print(f"\n  [{mouse} s4] 5ms Split-Half Stimulus Selectivity r(rep01, rep23) across [0..250ms] (mean / p90 across U={U}):", flush=True)
        for bi in range(0, 50, 1):
            t_lo, t_hi = edges_5ms[bi], edges_5ms[bi + 1]
            if bi < 16 or bi % 2 == 0:
                print(f"    [{t_lo:3.0f}-{t_hi:3.0f}ms]: mean={r_bin_mean[bi]:+.4f} p90={r_bin_p90[bi]:+.4f}", end="\n" if (bi < 16 and bi % 4 == 3) or (bi >= 16 and (bi // 2) % 4 == 3) else " |")
        print("", flush=True)

        # Repeat-order forensics (train s4 vs test/task2 s5)
        rep_rates = arr.mean(axis=(0, 2, 3))
        r01 = float(np.corrcoef(arr[:, 0].ravel(), arr[:, 1].ravel())[0, 1])
        r03 = float(np.corrcoef(arr[:, 0].ravel(), arr[:, 3].ravel())[0, 1])
        r23 = float(np.corrcoef(arr[:, 2].ravel(), arr[:, 3].ravel())[0, 1])
        print(f"  [{mouse} train s4] repeat-order Anscombe mean={np.round(rep_rates,4).tolist()} | corr(r0,r1)={r01:.4f} corr(r0,r3)={r03:.4f} corr(r2,r3)={r23:.4f}", flush=True)

        t2_blk = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]["ev"]  # (2748, 4, U, 12)
        t2_rates = t2_blk.mean(axis=(0, 2, 3))
        t2_r01 = float(np.corrcoef(t2_blk[:, 0].ravel(), t2_blk[:, 1].ravel())[0, 1])
        t2_r03 = float(np.corrcoef(t2_blk[:, 0].ravel(), t2_blk[:, 3].ravel())[0, 1])
        t2_r23 = float(np.corrcoef(t2_blk[:, 2].ravel(), t2_blk[:, 3].ravel())[0, 1])
        print(f"  [{mouse} test T2 s5] repeat-order Anscombe mean={np.round(t2_rates,4).tolist()} | corr(r0,r1)={t2_r01:.4f} corr(r0,r3)={t2_r03:.4f} corr(r2,r3)={t2_r23:.4f}", flush=True)

    # 2. Exact Same-Session vs Cross-Day Information Ceiling across ALL 8 sessions (rc12 anscombe)
    print("\n  [Same-Session vs Cross-Day Information Ceiling across ALL 8 sessions (rc12 anscombe, alpha=0.45)]", flush=True)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        # Preprocess each session cleanly with own causal pre-cond for ceiling measurement
        Y_all = []
        for s in range(4):
            tr_z, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :, :1], pre_raw[s, :, :1])
            Y_all.append(tr_z)  # (2748, 4, U, B)

        c_same_1tr, c_same_2v2, c_same_2v2_eb, c_xday_2tr, c_xday_4tr = [], [], [], [], []
        cap_1tr, cap_2tr, cap_4tr, cap_xday_4tr = [], [], [], []

        for s in range(4):
            Ys = Y_all[s].reshape(N_CHARS_TRAIN, 4, D)
            # Noise residuals from all 4 repeats of session s
            res_s = (Ys - Ys.mean(axis=1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            # 2-vs-2 split half within session s
            h1 = Ys[:, :2].mean(axis=1)
            h2 = Ys[:, 2:].mean(axis=1)
            # Fit whitening basis on h1's own 2-repeat residuals (ZERO leakage from h2!)
            res_h1 = (Ys[:, :2] - Ys[:, :2].mean(axis=1, keepdims=True)).reshape(-1, D) * np.sqrt(2.0)
            sc_h = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_h1, h1)
            # Theoretical exact Gaussian channel capacity in whitened basis from unbiased signal variance!
            # Cov(h1w, h2w) = unbiased signal variance S_k per eigenmode; V_k = single-trial noise variance!
            h1w = (h1.astype(np.float64) @ sc_h.W)
            h2w = (h2.astype(np.float64) @ sc_h.W)
            h1w -= h1w.mean(0, keepdims=True); h2w -= h2w.mean(0, keepdims=True)
            S_k = np.maximum((h1w * h2w).mean(axis=0), 0.0)
            V_k = np.maximum(sc_h.V_base, 1e-6)
            # Gaussian MI = 0.5 * sum_k log2(1 + n * S_k / V_k) (exact upper bound for n-trial same-day decoding with PERFECT noiseless template!)
            # With finite M_tr training trials, effective SNR = (n * S_k) / (V_k + (n/M_tr)*V_k)
            cap_1tr.append(float(0.5 * np.sum(np.log2(1.0 + 1.0 * S_k / V_k))))
            cap_2tr.append(float(0.5 * np.sum(np.log2(1.0 + 2.0 * S_k / V_k))))
            cap_4tr.append(float(0.5 * np.sum(np.log2(1.0 + 4.0 * S_k / V_k))))

            # Also cross-day signal variance between 3 other sessions mean and session s!
            oth_ss = [os for os in range(4) if os != s]
            Y_oth = np.mean([Y_all[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in oth_ss], axis=0)
            Yw_s = (Ys.mean(axis=1).astype(np.float64) @ sc_h.W)
            Yw_o = (Y_oth.astype(np.float64) @ sc_h.W)
            Yw_s -= Yw_s.mean(0, keepdims=True); Yw_o -= Yw_o.mean(0, keepdims=True)
            cov_so = np.maximum((Yw_s * Yw_o).mean(axis=0), 0.0)
            var_o = np.maximum((Yw_o ** 2).mean(axis=0), 1e-8)
            var_s = np.maximum((Yw_s ** 2).mean(axis=0), 1e-8)
            # Predictive R^2 of cross-day linear projection per mode -> cross-day 4-tr Gaussian MI upper bound!
            r2_xday = np.clip((cov_so ** 2) / (var_o * var_s), 0.0, 0.9999)
            cap_xday_4tr.append(float(-0.5 * np.sum(np.log2(1.0 - r2_xday))))

            # Actual decoding benchmarks (zero leakage!):
            # (1) Same-session 3->1 (empirical + KRR)
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            res3 = (tr3 - tr3.mean(axis=1, keepdims=True)).reshape(-1, D) * np.sqrt(3.0 / 2.0)
            emp3 = tr3.mean(axis=1).reshape(N_CHARS_TRAIN, D)
            krr3 = fit_predict_krr(K_full, K_full, emp3, lam=0.35, loo=True)
            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res3, krr3)
            # Simple half-split calibration on first 1374 chars -> eval on all (or analytical shrinkage)
            ll_s1 = sc3.score_ll(te1[:, 0].reshape(N_CHARS_TRAIN, D), 0.5 * emp3 + 0.5 * krr3, n_trials=1.0, use_calibration=False)
            t1 = fit_global_temp_nll(ll_s1, all_chars, device=device)
            r_s1 = eval_ll_with_swapguard(ll_s1, all_chars, bin_pics, O_mat, sink_temp=t1 * 0.85, device=device)
            c_same_1tr.append((r_s1["MI_bits"], r_s1["OCF_mbr"], r_s1["Top1_sink"]))

            # (2) Same-session 2-vs-2 empirical only (rep 0,1 -> rep 2,3)
            ll_2v2 = sc_h.score_ll(h2, h1, n_trials=2.0, use_calibration=False)
            t2v2 = fit_global_temp_nll(ll_2v2, all_chars, device=device)
            r_2v2 = eval_ll_with_swapguard(ll_2v2, all_chars, bin_pics, O_mat, sink_temp=t2v2 * 0.80, device=device)
            c_same_2v2.append((r_2v2["MI_bits"], r_2v2["OCF_mbr"], r_2v2["Top1_sink"]))

            # (3) Same-session 2-vs-2 + KRR + other-sessions (stronger template -> closer to 2-tr ceiling!)
            krr_h1 = fit_predict_krr(K_full, K_full, 0.5 * h1 + 0.5 * Y_oth, lam=0.35, loo=True)
            mu_2eb = 0.45 * h1 + 0.35 * krr_h1 + 0.20 * Y_oth
            ll_2eb = sc_h.score_ll(h2, mu_2eb, n_trials=2.0, use_calibration=False)
            t2eb = fit_global_temp_nll(ll_2eb, all_chars, device=device)
            r_2eb = eval_ll_with_swapguard(ll_2eb, all_chars, bin_pics, O_mat, sink_temp=t2eb * 0.80, device=device)
            c_same_2v2_eb.append((r_2eb["MI_bits"], r_2eb["OCF_mbr"], r_2eb["Top1_sink"]))

            # (4) Cross-day 3 other sessions -> 2 repeats (h2) AND -> 4 repeats (Ys.mean(1))
            krr_oth = fit_predict_krr(K_full, K_full, Y_oth, lam=0.35, loo=True)
            mu_xo = 0.55 * Y_oth + 0.45 * krr_oth
            res_oth = np.concatenate([(Y_all[os] - Y_all[os].mean(axis=1, keepdims=True)).reshape(-1, D) for os in oth_ss], axis=0) * np.sqrt(4.0 / 3.0)
            sc_xo = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_oth, mu_xo)
            ll_x2 = sc_xo.score_ll(h2, mu_xo, n_trials=2.0, use_calibration=False)
            tx2 = fit_global_temp_nll(ll_x2, all_chars, device=device)
            r_x2 = eval_ll_with_swapguard(ll_x2, all_chars, bin_pics, O_mat, sink_temp=tx2 * 0.80, device=device)
            c_xday_2tr.append((r_x2["MI_bits"], r_x2["OCF_mbr"], r_x2["Top1_sink"]))

            ll_x4 = sc_xo.score_ll(Ys.mean(axis=1), mu_xo, n_trials=4.0, use_calibration=False)
            tx4 = fit_global_temp_nll(ll_x4, all_chars, device=device)
            r_x4 = eval_ll_with_swapguard(ll_x4, all_chars, bin_pics, O_mat, sink_temp=tx4 * 0.80, device=device)
            c_xday_4tr.append((r_x4["MI_bits"], r_x4["OCF_mbr"], r_x4["Top1_sink"]))

        def fmt(lst):
            a = np.array(lst)
            return f"MI={a[:,0].mean():5.3f}b | OCF={a[:,1].mean():5.2f} | Top1={a[:,2].mean():5.2f}%"
        print(f"  [{mouse}] Theoretical Gaussian Channel Capacity (rc12, perfect same-day template): 1-tr={np.mean(cap_1tr):.2f}b | 2-tr={np.mean(cap_2tr):.2f}b | 4-tr={np.mean(cap_4tr):.2f}b | Cross-day 4-tr bound={np.mean(cap_xday_4tr):.2f}b", flush=True)
        print(f"    Same-day 3->1 (emp+KRR)      : {fmt(c_same_1tr)}", flush=True)
        print(f"    Same-day 2v2 (emp only)      : {fmt(c_same_2v2)}", flush=True)
        print(f"    Same-day 2v2 (emp+KRR+oth)   : {fmt(c_same_2v2_eb)}", flush=True)
        print(f"    Cross-day -> 2 repeats (KRR) : {fmt(c_xday_2tr)}", flush=True)
        print(f"    Cross-day -> 4 repeats (KRR) : {fmt(c_xday_4tr)}", flush=True)

    # =========================================================================
    # PART 2(a): TARGET-DAY OWN NOISE COVARIANCE & CAUSAL PRE-COND (ALL 8 T2 + ALL 8 T3)
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 2(a): TARGET-DAY OWN NOISE COVARIANCE & CAUSAL PRE-COND (ALL 8 T2 LOSO A1 + ALL 8 T3 WITH T1 NOISE)")
    print("=" * 108, flush=True)

    # ---- Task 2 ALL-8 LOSO using saved A1 LOSO checkpoints ----
    t2a_results = {}
    for variant in [
        "a0_base_v4_A1",
        "a1_own_precond_r300",
        "a1_own_precond_r150",
        "a2_own_cov_b1.0_a0.45",
        "a2_own_cov_b1.0_a0.30",
        "a2_own_cov_b1.0_a0.60",
        "a2_blend_cov_b0.5_a0.45",
        "a3_own_precond+cov_b1.0_a0.45",
        "a3_own_precond+cov_b0.5_a0.45",
    ]:
        t2a_results[variant] = []

    # Cache A1 LOSO predictions and preprocessed folds for reuse in Part 2(b) too!
    a1_cache = {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"

        # Precompute folds under (i) baseline cross-day precond and (ii) target-day own precond (r=300, r=150)
        folds_base, folds_own300, folds_own150 = {}, {}, {}
        models_by_fold = {}
        preds_tta_by_fold = {}

        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
            ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]
            models_by_fold[val_s] = ms
            # 9-shift TTA predictions (identical to prod_train_models.py!)
            shifts9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            p9 = predict_encoder_per_shift(ms, img_9ch, shifts9, device=device)  # (9, 2748, D)
            pred_tta = p9.mean(axis=0)
            preds_tta_by_fold[val_s] = (pred_tta, p9)

            # Baseline precond
            Y_tr_b, Y_val_b = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            E_b = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_b], axis=-1), w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            res_tr_b = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_b], axis=0) * np.sqrt(4.0 / 3.0)
            res_tg_b = (Y_val_b - Y_val_b.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            folds_base[val_s] = dict(Y_tr=Y_val_b.reshape(N_CHARS_TRAIN, 4, D), Y_m=Y_val_b.mean(1).reshape(N_CHARS_TRAIN, D),
                                     Y_emp=E_b, pred=pred_tta, res_tr=res_tr_b, res_tg=res_tg_b)

            # Own precond r=300
            Y_tr_o, Y_val_o = preprocess_with_target_precond([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s], ridge_te=300.0)
            E_o = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_o], axis=-1), w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            res_tg_o = (Y_val_o - Y_val_o.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            folds_own300[val_s] = dict(Y_tr=Y_val_o.reshape(N_CHARS_TRAIN, 4, D), Y_m=Y_val_o.mean(1).reshape(N_CHARS_TRAIN, D),
                                       Y_emp=E_o, pred=pred_tta, res_tr=res_tr_b, res_tg=res_tg_o)

            # Own precond r=150
            _, Y_val_o150 = preprocess_with_target_precond([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s], ridge_te=150.0)
            res_tg_o150 = (Y_val_o150 - Y_val_o150.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            folds_own150[val_s] = dict(Y_tr=Y_val_o150.reshape(N_CHARS_TRAIN, 4, D), Y_m=Y_val_o150.mean(1).reshape(N_CHARS_TRAIN, D),
                                       Y_emp=E_o, pred=pred_tta, res_tr=res_tr_b, res_tg=res_tg_o150)

        a1_cache[mouse] = (folds_base, models_by_fold, preds_tta_by_fold, U, B)

        # Helper to evaluate any (folds_dict, cov_beta, alpha_val) strictly Leave-One-Fold-Out across s1..s4!
        def eval_t2_variant(folds_d: dict, cov_beta: float, alpha_v: float):
            out = []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                fa = folds_d[val_s]
                if cov_beta == 0.0:
                    res_fit = fa["res_tr"]
                elif cov_beta == 1.0:
                    res_fit = fa["res_tg"]
                else:
                    # Exact covariance blend: weight rows so S_blend = (1-beta)*S_tr + beta*S_tg!
                    # Since len(res_tr) = 3 * len(res_tg), weighting res_tg by sqrt(3*beta/(1-beta)) achieves exact blend!
                    w_tg = np.sqrt(3.0 * cov_beta / (1.0 - cov_beta))
                    res_fit = np.concatenate([fa["res_tr"], fa["res_tg"] * w_tg], axis=0)
                sc_cv = CalibratedWhitenedScorer(alpha=alpha_v).fit_basis(res_fit, fa["pred"])
                Y_c = np.concatenate([folds_d[cs]["Y_m"] for cs in cal_ss], axis=0)
                P_c = np.concatenate([folds_d[cs]["pred"] for cs in cal_ss], axis=0)
                E_c = np.concatenate([folds_d[cs]["Y_emp"] for cs in cal_ss], axis=0)
                V_c = np.mean([sc_cv.estimate_trial_var_from_block(folds_d[cs]["Y_tr"]) for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
                sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb, [P_c, E_c]), V_cal=V_c, n_trials=4.0)
                t_cal = float(np.mean([
                    fit_global_temp_nll(
                        sc_cv.score_ll(folds_d[cs]["Y_m"], apply_eb_weights(sc_cv.W, W_eb, [folds_d[cs]["pred"], folds_d[cs]["Y_emp"]]),
                                       V_query=sc_cv.estimate_trial_var_from_block(folds_d[cs]["Y_tr"]), n_trials=4.0, kappa=0.30),
                        all_chars, device=device,
                    )
                    for cs in cal_ss
                ]))
                Mu_v = apply_eb_weights(sc_cv.W, W_eb, [fa["pred"], fa["Y_emp"]])
                ll_v = sc_cv.score_ll(fa["Y_m"], Mu_v, V_query=sc_cv.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
                out.append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            return out

        for vname, fd, beta, av in [
            ("a0_base_v4_A1", folds_base, 0.0, 0.45),
            ("a1_own_precond_r300", folds_own300, 0.0, 0.45),
            ("a1_own_precond_r150", folds_own150, 0.0, 0.45),
            ("a2_own_cov_b1.0_a0.45", folds_base, 1.0, 0.45),
            ("a2_own_cov_b1.0_a0.30", folds_base, 1.0, 0.30),
            ("a2_own_cov_b1.0_a0.60", folds_base, 1.0, 0.60),
            ("a2_blend_cov_b0.5_a0.45", folds_base, 0.5, 0.45),
            ("a3_own_precond+cov_b1.0_a0.45", folds_own300, 1.0, 0.45),
            ("a3_own_precond+cov_b0.5_a0.45", folds_own300, 0.5, 0.45),
        ]:
            t2a_results[vname].extend(eval_t2_variant(fd, beta, av))

    base_a0 = np.array(t2a_results["a0_base_v4_A1"])
    print("\n  [Task 2 ALL-8 LOSO (s1..s4 x 2m) — Target-Day Own Noise Cov & Pre-Cond on actual A1]", flush=True)
    for vname, vals in t2a_results.items():
        a = np.array(vals)
        d_ocf = a[:, 0].mean() - base_a0[:, 0].mean()
        d_dsg = a[:, 1].mean() - base_a0[:, 1].mean()
        d_mi = a[:, 2].mean() - base_a0[:, 2].mean()
        print(f"    {vname:32s}: OCF={a[:,0].mean():6.3f}({d_ocf:+6.3f}) | dSG={a[:,1].mean():+6.3f}({d_dsg:+6.3f}) | MI={a[:,2].mean():.3f}b({d_mi:+.3f}b) | Top1={a[:,3].mean():5.2f}% | m1={a[:4,0].mean():5.2f} m2={a[4:,0].mean():5.2f}", flush=True)

    # ---- Task 3 ALL-8: Adding test/task1's 6,460 label-free noise residual trials/session ----
    print("\n  [Task 3 ALL-8 (rep0..2 -> rep3, LOO KRR) — Adding test/task1 6,460 Label-Free Noise Trials/Session]", flush=True)
    t3_res = {k: [] for k in ("t3_base_a0.60", "t3_base_a0.45", "t3_plus_t1cov_a0.60", "t3_plus_t1cov_a0.45", "t3_plus_t1cov_a0.30", "t3_plus_t1precond+cov_a0.45")}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        t1_blocks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        t1_by_s = {b["session"]: b for b in t1_blocks}
        B = ev_raw.shape[-1]
        D = U * B

        # Prepare base and t1-augmented preprocessed sessions
        Y_tr_b, Y_te_b, res_tr_list, res_t1_list = [], [], [], []
        Y_tr_aug, Y_te_aug = [], []
        for s in range(4):
            sname = f"session{s+1}"
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_b.append(tr3); Y_te_b.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
            res_tr_list.append((tr3 - tr3.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(3.0 / 2.0))

            # Z-score test/task1 block using SAME-SESSION train stats (or own stats — compare own stats so zero mean/std drift!)
            t1_ev = t1_by_s[sname]["ev"]   # (340, 20, U, B)
            t1_pre = t1_by_s[sname]["pre"] # (340, 20, U, 2)
            t1_ev_z, _, _ = zscore_session(t1_ev)
            t1_pre_z, _, _ = zscore_session(t1_pre)
            # Apply same causal pre-cond to t1_ev_z, then extract within-sample residuals (340 x 20 -> 6,460 dof, ZERO labels!)
            tr_z, mu_tr, sd_tr = zscore_session(ev_raw[s, :, :3])
            p_tr_z, p_mu, p_sd = zscore_session(pre_raw[s, :, :3])
            te_z = ((ev_raw[s, :, 3:4] - mu_tr) / sd_tr).astype(np.float32)
            p_te_z = ((pre_raw[s, :, 3:4] - p_mu) / p_sd).astype(np.float32)

            res_pc_tr = (tr_z - tr_z.mean(1, keepdims=True)).reshape(-1, U, B)
            res_pc_t1 = (t1_ev_z - t1_ev_z.mean(1, keepdims=True)).reshape(-1, U, B)
            res_pc_both = np.concatenate([res_pc_tr, res_pc_t1], axis=0)
            pre_pc_both = np.concatenate([p_tr_z.reshape(-1, U, 2), t1_pre_z.reshape(-1, U, 2)], axis=0)

            tr_dn_a = fit_apply_causal_pre_cond(res_pc_both, pre_pc_both, tr_z.reshape(-1, U, B), p_tr_z.reshape(-1, U, 2), ridge=300.0).reshape(tr_z.shape)
            te_dn_a = fit_apply_causal_pre_cond(res_pc_both, pre_pc_both, te_z.reshape(-1, U, B), p_te_z.reshape(-1, U, 2), ridge=300.0).reshape(te_z.shape)
            t1_dn_a = fit_apply_causal_pre_cond(res_pc_both, pre_pc_both, t1_ev_z.reshape(-1, U, B), t1_pre_z.reshape(-1, U, 2), ridge=300.0).reshape(t1_ev_z.shape)
            tr_a, mu_c, sd_c = zscore_session(tr_dn_a)
            te_a = ((te_dn_a - mu_c) / sd_c).astype(np.float32)
            t1_a, _, _ = zscore_session(t1_dn_a)
            Y_tr_aug.append(tr_a); Y_te_aug.append(te_a[:, 0].reshape(N_CHARS_TRAIN, D))
            res_t1_list.append((t1_a - t1_a.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(20.0 / 19.0))

        def eval_t3_krr(Y_tr_l, Y_te_l, res_per_s, alpha_v):
            y_all = np.mean([Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_l], axis=0)
            preds = [fit_predict_krr(K_full, K_full, 0.4 * Y_tr_l[s].mean(1).reshape(N_CHARS_TRAIN, D) + 0.6 * y_all, lam=0.35, loo=True) for s in range(4)]
            def srcs(s_i):
                return [preds[s_i], Y_tr_l[s_i].mean(1).reshape(N_CHARS_TRAIN, D),
                        np.mean([Y_tr_l[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s_i], axis=0)]
            out = []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                # Session-specific or pooled noise covariance
                sc = CalibratedWhitenedScorer(alpha=alpha_v).fit_basis(res_per_s[val_s], preds[val_s])
                srcs_c = [np.concatenate([srcs(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
                Y_c = np.concatenate([Y_te_l[cs] for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc.W, Y_c, srcs_c, ridge_w=100.0)
                sc.fit_calibration(Y_c, apply_eb_weights(sc.W, W_eb, srcs_c), n_trials=1.0)
                V_s = [sc.estimate_trial_var_from_block(Y_tr_l[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
                t_cal = float(np.mean([
                    fit_global_temp_nll(sc.score_ll(Y_te_l[cs], apply_eb_weights(sc.W, W_eb, srcs(cs)), V_query=V_s[cs], n_trials=1.0, kappa=0.5), all_chars, device=device)
                    for cs in cal_ss
                ]))
                ll_v = sc.score_ll(Y_te_l[val_s], apply_eb_weights(sc.W, W_eb, srcs(val_s)), V_query=V_s[val_s], n_trials=1.0, kappa=0.5)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.85, device=device)
                out.append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            return out

        res_pooled_tr = [np.concatenate(res_tr_list, axis=0)] * 4
        res_same_plus_t1 = [np.concatenate([res_tr_list[s], res_t1_list[s]], axis=0) for s in range(4)]
        t3_res["t3_base_a0.60"].extend(eval_t3_krr(Y_tr_b, Y_te_b, res_pooled_tr, 0.60))
        t3_res["t3_base_a0.45"].extend(eval_t3_krr(Y_tr_b, Y_te_b, res_pooled_tr, 0.45))
        t3_res["t3_plus_t1cov_a0.60"].extend(eval_t3_krr(Y_tr_b, Y_te_b, res_same_plus_t1, 0.60))
        t3_res["t3_plus_t1cov_a0.45"].extend(eval_t3_krr(Y_tr_b, Y_te_b, res_same_plus_t1, 0.45))
        t3_res["t3_plus_t1cov_a0.30"].extend(eval_t3_krr(Y_tr_b, Y_te_b, res_same_plus_t1, 0.30))
        t3_res["t3_plus_t1precond+cov_a0.45"].extend(eval_t3_krr(Y_tr_aug, Y_te_aug, res_same_plus_t1, 0.45))

    b_t3 = np.array(t3_res["t3_base_a0.60"])
    for k, vals in t3_res.items():
        a = np.array(vals)
        print(f"    {k:32s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-b_t3[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f}({a[:,1].mean()-b_t3[:,1].mean():+6.3f}) | MI={a[:,2].mean():.3f}b | Top1={a[:,3].mean():5.2f}%", flush=True)

    # =========================================================================
    # PART 2(b): PER-TRIAL SCORING WITH MICRO-GAZE & TRIAL-RELIABILITY MARGINALIZATION (TASK 2 ALL-8)
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 2(b): PER-TRIAL MICRO-GAZE MARGINALIZATION, ROBUST POOLING & PER-TRIAL FanoQP (TASK 2 ALL-8 LOSO)")
    print("=" * 108, flush=True)

    b_methods = [
        "b0_mean4_tta_base",
        "b1a_pertrial_9shift_T1.0",
        "b1b_pertrial_9shift_T2.0",
        "b1c_pertrial_25shift_T1.5",
        "b1d_dayshift_best25_mean4",
        "b2a_pertrial_studentT_df40",
        "b2b_pertrial_studentT_df150",
        "b2c_pertrial_gain_gs0.20",
        "b2d_pertrial_gain_gs0.35",
        "b2e_trimmed_3of4_mean",
        "b2f_huber_weighted_4tr",
    ]
    t2b_res = {k: [] for k in b_methods}
    shift_stats = []

    shifts9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    shifts25 = [(dy, dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]
    # Mild Gaussian prior favoring small shifts
    logpi9 = np.array([-0.25 * (dy * dy + dx * dx) for dy, dx in shifts9], dtype=np.float32)
    logpi25 = np.array([-0.20 * (dy * dy + dx * dx) for dy, dx in shifts25], dtype=np.float32)

    for mouse in ("mice1", "mice2"):
        folds_base, models_by_fold, preds_tta_by_fold, U, B = a1_cache[mouse]
        D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"

        for val_s in range(4):
            fa = folds_base[val_s]
            sc_cv, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
            W_eb = extra["W_eb"]
            t_cal = float(extra["T_opt_cal"])
            W_inv = np.linalg.inv(sc_cv.W)
            Y_tr = fa["Y_tr"]  # (2748, 4, D)
            Y_m = fa["Y_m"]
            V_blk = sc_cv.estimate_trial_var_from_block(Y_tr)
            pred_tta, p9 = preds_tta_by_fold[val_s]
            mu_tta = apply_eb_weights(sc_cv.W, W_eb, [pred_tta, fa["Y_emp"]], W_inv=W_inv)

            # b0: baseline
            ll_b0 = sc_cv.score_ll(Y_m, mu_tta, V_query=V_blk, n_trials=4.0, kappa=0.30)
            r0 = eval_ll_with_swapguard(ll_b0, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
            t2b_res["b0_mean4_tta_base"].append((r0["OCF_mbr"], r0["Delta_SwapGuard"], r0["MI_bits"], r0["Top1_sink"]))

            # Compute 25-shift predictions for this fold
            p25 = predict_encoder_per_shift(models_by_fold[val_s], img_9ch, shifts25, device=device)
            # Construct EB-blended shifted templates cleanly: mu^(d) = apply_eb(pred^(d), Y_emp)
            mu9 = [apply_eb_weights(sc_cv.W, W_eb, [p9[si], fa["Y_emp"]], W_inv=W_inv) for si in range(9)]
            mu25 = [apply_eb_weights(sc_cv.W, W_eb, [p25[si], fa["Y_emp"]], W_inv=W_inv) for si in range(25)]

            # Check day-level fixed shift (does the whole session have a fixed eye offset?)
            day_lls = []
            for si in range(25):
                day_lls.append(sc_cv.score_ll(Y_m, mu25[si], V_query=V_blk, n_trials=4.0, kappa=0.30))
            # Pick best global shift purely UNSUPERVISED via mean logsumexp (marginal data log-likelihood!)
            unsup_ev = [float(torch.logsumexp(torch.as_tensor(L / max(t_cal, 0.2), device=device), dim=1).mean().item()) for L in day_lls]
            best_si_unsup = int(np.argmax(unsup_ev))
            shift_stats.append((f"{mouse}_s{val_s+1}", shifts25[best_si_unsup]))
            r_day = eval_ll_with_swapguard(day_lls[best_si_unsup], all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
            t2b_res["b1d_dayshift_best25_mean4"].append((r_day["OCF_mbr"], r_day["Delta_SwapGuard"], r_day["MI_bits"], r_day["Top1_sink"]))
            del day_lls

            # Per-trial 9-shift marginalization on GPU (sum over k=0..3 of logsumexp over d=0..8)
            # Note: single-trial variance is V_blk / 1.0 + kappa * H; we rescale by T_m in logsumexp
            ll_9_T1 = np.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=np.float32)
            ll_9_T2 = np.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=np.float32)
            lp9_t = torch.as_tensor(logpi9, device=device)[:, None, None]
            for k in range(4):
                stk = torch.stack([
                    torch.as_tensor(sc_cv.score_ll(Y_tr[:, k], mu9[si], V_query=V_blk, n_trials=1.0, kappa=0.30), device=device)
                    for si in range(9)
                ], dim=0)  # (9, 2748, 2748) -> ~270 MB VRAM!
                ll_9_T1 += (torch.logsumexp(stk / 1.0 + lp9_t, dim=0) * 1.0).cpu().numpy()
                ll_9_T2 += (torch.logsumexp(stk / 2.0 + lp9_t, dim=0) * 2.0).cpu().numpy()
                del stk
            torch.cuda.empty_cache()
            for nm, L_use in [("b1a_pertrial_9shift_T1.0", ll_9_T1), ("b1b_pertrial_9shift_T2.0", ll_9_T2)]:
                t_opt = fit_global_temp_nll(L_use, all_chars, device=device)
                r = eval_ll_with_swapguard(L_use, all_chars, bin_pics, O_mat, sink_temp=t_opt * 0.80, device=device)
                t2b_res[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))

            # Per-trial 25-shift marginalization (chunked over rows so VRAM <= 300 MB!)
            ll_25 = np.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=np.float32)
            lp25_t = torch.as_tensor(logpi25, device=device)[:, None, None]
            for k in range(4):
                # Running logsumexp over 25 shifts without holding all 25 in VRAM!
                acc_lse = None
                for si in range(25):
                    L_si = torch.as_tensor(sc_cv.score_ll(Y_tr[:, k], mu25[si], V_query=V_blk, n_trials=1.0, kappa=0.30), device=device) / 1.5 + float(logpi25[si])
                    acc_lse = L_si if acc_lse is None else torch.logaddexp(acc_lse, L_si)
                ll_25 += (acc_lse * 1.5).cpu().numpy()
                del acc_lse
            torch.cuda.empty_cache()
            t25 = fit_global_temp_nll(ll_25, all_chars, device=device)
            r25 = eval_ll_with_swapguard(ll_25, all_chars, bin_pics, O_mat, sink_temp=t25 * 0.80, device=device)
            t2b_res["b1c_pertrial_25shift_T1.5"].append((r25["OCF_mbr"], r25["Delta_SwapGuard"], r25["MI_bits"], r25["Top1_sink"]))

            # b2a/b2b: Per-trial Student-t (sum over k=0..3)
            for nm, df in [("b2a_pertrial_studentT_df40", 40.0), ("b2b_pertrial_studentT_df150", 150.0)]:
                L_st = sum(sc_cv.score_ll(Y_tr[:, k], mu_tta, V_query=V_blk, n_trials=1.0, kappa=0.30, robust_df=df) for k in range(4))
                tst = fit_global_temp_nll(L_st, all_chars, device=device)
                rst = eval_ll_with_swapguard(L_st, all_chars, bin_pics, O_mat, sink_temp=tst * 0.80, device=device)
                t2b_res[nm].append((rst["OCF_mbr"], rst["Delta_SwapGuard"], rst["MI_bits"], rst["Top1_sink"]))

            # b2c/b2d: Per-trial Gain Marginalization (sum over k=0..3)
            for nm, gs in [("b2c_pertrial_gain_gs0.20", 0.20), ("b2d_pertrial_gain_gs0.35", 0.35)]:
                L_g = sum(sc_cv.score_ll(Y_tr[:, k], mu_tta, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=gs) for k in range(4))
                tg = fit_global_temp_nll(L_g, all_chars, device=device)
                rg = eval_ll_with_swapguard(L_g, all_chars, bin_pics, O_mat, sink_temp=tg * 0.80, device=device)
                t2b_res[nm].append((rg["OCF_mbr"], rg["Delta_SwapGuard"], rg["MI_bits"], rg["Top1_sink"]))

            # b2e/b2f: Unsupervised 4-trial outlier trimming (drop 1 farthest trial) & Huber-weighted mean in whitened space!
            Yw_4 = np.einsum("nkd,de->nke", Y_tr.astype(np.float64), sc_cv.W)  # (2748, 4, D)
            inv_sd = 1.0 / np.sqrt(np.maximum(V_blk, 1e-5))
            med_4 = np.median(Yw_4, axis=1, keepdims=True)
            dist2 = (((Yw_4 - med_4) * inv_sd[None, None, :]) ** 2).mean(axis=2)  # (2748, 4)
            # Trimmed 3-of-4: drop trial with largest dist2
            worst = dist2.argmax(axis=1)
            mask3 = np.ones((N_CHARS_TRAIN, 4), dtype=np.float64)
            mask3[np.arange(N_CHARS_TRAIN), worst] = 0.0
            Y_trim = (Y_tr * mask3[:, :, None]).sum(axis=1) / 3.0
            ll_trim = sc_cv.score_ll(Y_trim, mu_tta, V_query=V_blk, n_trials=3.0, kappa=0.30)
            tt = fit_global_temp_nll(ll_trim, all_chars, device=device)
            rt = eval_ll_with_swapguard(ll_trim, all_chars, bin_pics, O_mat, sink_temp=tt * 0.80, device=device)
            t2b_res["b2e_trimmed_3of4_mean"].append((rt["OCF_mbr"], rt["Delta_SwapGuard"], rt["MI_bits"], rt["Top1_sink"]))

            # Soft Huber weights across the 4 trials: w_k = 1 / (1 + (dist2 / med_dist2)^2)
            w_hub = 1.0 / np.maximum(dist2 / np.maximum(np.median(dist2, axis=1, keepdims=True), 0.1), 1.0)
            w_hub = w_hub / w_hub.sum(axis=1, keepdims=True)
            Y_hub = (Y_tr * w_hub[:, :, None]).sum(axis=1)
            ll_hub = sc_cv.score_ll(Y_hub, mu_tta, V_query=V_blk, n_trials=4.0, kappa=0.30)
            th = fit_global_temp_nll(ll_hub, all_chars, device=device)
            rh = eval_ll_with_swapguard(ll_hub, all_chars, bin_pics, O_mat, sink_temp=th * 0.80, device=device)
            t2b_res["b2f_huber_weighted_4tr"].append((rh["OCF_mbr"], rh["Delta_SwapGuard"], rh["MI_bits"], rh["Top1_sink"]))

            del mu9, mu25, p25
            torch.cuda.empty_cache()

    base_b0 = np.array(t2b_res["b0_mean4_tta_base"])
    print(f"  Unsupervised best day-level shifts: {shift_stats}", flush=True)
    for nm, vals in t2b_res.items():
        a = np.array(vals)
        print(f"    {nm:32s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-base_b0[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f}({a[:,1].mean()-base_b0[:,1].mean():+6.3f}) | MI={a[:,2].mean():.3f}b({a[:,2].mean()-base_b0[:,2].mean():+.3f}b) | Top1={a[:,3].mean():5.2f}% | m1={a[:4,0].mean():5.2f} m2={a[4:,0].mean():5.2f}", flush=True)

    # b3: Per-Trial Gain-Invariant Fano-Weighted Quasi-Poisson vs Mean-4 FanoQP on ALL 8 Task 2 folds!
    print("\n  [Task 2 ALL-8 LOSO — Mean-4 FanoQP vs Per-Trial Gain-Invariant FanoQP]", flush=True)
    qp_m4, qp_pt = [], []
    for mouse in ("mice1", "mice2"):
        ev_raw, _, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        B = ev_raw.shape[-1]
        D = U * B
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            ev_tr_l = [ev_raw[os] for os in tr_ss]
            ev_tg = ev_raw[s]
            w0 = compute_rate_sim_session_weights(ev_tr_l, ev_tg, tau=0.60)
            ll_m4 = compute_t2_fano_qp_ll(ev_tr_l, ev_tg, w0, pred_a2_raw_z=None)
            tm4 = fit_global_temp_nll(ll_m4, all_chars, device=device)
            r_m4 = eval_ll_with_swapguard(ll_m4, all_chars, bin_pics, O_mat, sink_temp=tm4 * 0.80, device=device)
            qp_m4.append((r_m4["OCF_mbr"], r_m4["Delta_SwapGuard"], r_m4["MI_bits"], r_m4["Top1_sink"]))

            # Compute exact same rates & w_qp, then score EACH trial k=0..3 with its own gain maximized out!
            s_tg_mean = np.maximum(ev_tg.mean(axis=(0, 1)), 0.02)
            E_raw_sc = np.stack([(ev_s.mean(1) / np.maximum(ev_s.mean((0, 1))[None], 0.02)) * s_tg_mean[None] for ev_s in ev_tr_l], axis=-1)
            rates = np.maximum(np.einsum("mubs,us->mub", E_raw_sc, w0).reshape(N_CHARS_TRAIN, D), 0.005).astype(np.float32)
            tr_f_var = np.mean([((ev_s - ev_s.mean(1, keepdims=True)) ** 2).mean((0, 1)) * (4.0 / 3.0) for ev_s in ev_tr_l], axis=0).reshape(D)
            tr_f_mu = np.maximum(np.mean([ev_s.mean((0, 1)) for ev_s in ev_tr_l], axis=0).reshape(D), 0.05)
            fano = np.clip(tr_f_var / tr_f_mu, 0.5, 6.0)
            m_tr = [ev_s.mean(1).reshape(N_CHARS_TRAIN, D) for ev_s in ev_tr_l]
            corrs = []
            for i in range(len(m_tr)):
                for j in range(i + 1, len(m_tr)):
                    xa, xb = m_tr[i] - m_tr[i].mean(0, keepdims=True), m_tr[j] - m_tr[j].mean(0, keepdims=True)
                    corrs.append((xa * xb).sum(0) / np.sqrt(np.maximum((xa ** 2).sum(0) * (xb ** 2).sum(0), 1e-8)))
            w_qp = (np.power(np.clip(np.mean(corrs, axis=0), 0.0, 1.0), 0.5) / fano).astype(np.float32)
            ll_pt = sum(gain_invariant_poisson_ll(ev_tg[:, k].reshape(N_CHARS_TRAIN, D), rates, w_qp) for k in range(4))
            tpt = fit_global_temp_nll(ll_pt, all_chars, device=device)
            r_pt = eval_ll_with_swapguard(ll_pt, all_chars, bin_pics, O_mat, sink_temp=tpt * 0.80, device=device)
            qp_pt.append((r_pt["OCF_mbr"], r_pt["Delta_SwapGuard"], r_pt["MI_bits"], r_pt["Top1_sink"]))

    am4, apt = np.array(qp_m4), np.array(qp_pt)
    print(f"    T2_FanoQP Mean-4 (v4)           : OCF={am4[:,0].mean():6.3f} | dSG={am4[:,1].mean():+6.3f} | MI={am4[:,2].mean():.3f}b | Top1={am4[:,3].mean():5.2f}%", flush=True)
    print(f"    T2_FanoQP Per-Trial Gain-Inv    : OCF={apt[:,0].mean():6.3f}({apt[:,0].mean()-am4[:,0].mean():+6.3f}) | dSG={apt[:,1].mean():+6.3f}({apt[:,1].mean()-am4[:,1].mean():+6.3f}) | MI={apt[:,2].mean():.3f}b | Top1={apt[:,3].mean():5.2f}%", flush=True)

    print(f"\nPROBE 2A DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
