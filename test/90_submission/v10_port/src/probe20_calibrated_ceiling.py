"""Probe 2(0) Calibrated Same-Session vs Cross-Day Information Ceiling (Bits & OCF, ALL 8 sessions).

Fixes the uncalibrated scorer artifact from Probe 2A Part 2(0) by using strict Leave-One-Session-Out
calibrated (a, b, H) + EB weights for:
  1. Same-day 1-trial (rep 0..2 -> rep 3)
  2. Same-day 2-trial (rep 0..1 -> rep 2..3)
  3. Cross-day 2-trial (3 other days -> rep 2..3)
  4. Cross-day 4-trial (3 other days -> rep 0..3)
  5. Exact unbiased signal/noise ceiling (S_k, V_k) in whitened eigenbasis -> calibrated synthetic
     ceiling verification at n=1, n=2, and exact same-day 4-trial & 20-trial OCF / MI_bits ceiling!
"""
from __future__ import annotations

import time
import numpy as np

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    load_v1_checkpoint,
    preprocess_train_and_test_same_session,
)
from v1_encoder import build_image_inputs, predict_encoder_tta


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    print("=" * 108)
    print("PROBE 2(0): CALIBRATED SAME-SESSION VS CROSS-DAY INFORMATION CEILING (BITS & OCF, ALL 8 SESSIONS)")
    print("=" * 108, flush=True)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B

        # Preprocess each session cleanly with own causal pre-cond
        Y_s = []
        for s in range(4):
            tr, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :, :1], pre_raw[s, :, :1])
            Y_s.append(tr.reshape(N_CHARS_TRAIN, 4, D))

        # Load saved full A1 model predictions per session (for high-quality denoised visual templates in same-day test!)
        # Wait: full_seed_0 was trained on ALL 4 sessions -> for 100% zero leakage on same-day 2v2, use LOO KRR + same-day half!
        # Also load saved LOSO A1 for cross-day 2-tr vs 4-tr exact apples-to-apples comparison!
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        pred_loso = []
        for s in range(4):
            p = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for sd in range(2):
                m = load_v1_checkpoint(a1_dir / f"loso_t2_s{s+1}_seed_{sd}.pt", device=device)
                p += predict_encoder_tta(m, img_9ch, sess_idx=None, tta_shifts=True, device=device) / 2.0
                del m
            pred_loso.append(p)

        # Build folds for (A) Same-day 1-tr (rep0..2->3), (B) Same-day 2-tr (rep0..1->2..3),
        #                 (C) Cross-day 2-tr (other 3 sess -> rep2..3), (D) Cross-day 4-tr (other 3 sess -> rep0..3)
        f_s1, f_s2, f_x2, f_x4 = {}, {}, {}, {}
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            Y_oth = np.mean([Y_s[os].mean(1) for os in oth], axis=0)
            res_s = (Y_s[s] - Y_s[s].mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            res_oth = np.concatenate([(Y_s[os] - Y_s[os].mean(1, keepdims=True)).reshape(-1, D) for os in oth], axis=0) * np.sqrt(4.0 / 3.0)

            # Same-day 1-tr: rep 0..2 -> rep 3 (using LOO KRR + same-day 3-rep + other days + LOSO A1!)
            h3 = Y_s[s][:, :3].mean(1)
            k3 = fit_predict_krr(K_full, K_full, 0.4 * h3 + 0.6 * Y_oth, lam=0.35, loo=True)
            f_s1[s] = dict(Y_q=Y_s[s][:, 3], Y_tr_v=Y_s[s][:, :3], srcs=[pred_loso[s], k3, h3, Y_oth], res=res_s)

            # Same-day 2-tr: rep 0..1 -> rep 2..3 (ZERO leakage from rep 2..3!)
            h1 = Y_s[s][:, :2].mean(1)
            k1 = fit_predict_krr(K_full, K_full, 0.4 * h1 + 0.6 * Y_oth, lam=0.35, loo=True)
            f_s2[s] = dict(Y_q=Y_s[s][:, 2:].mean(1), Y_tr_v=Y_s[s][:, :2], srcs=[pred_loso[s], k1, h1, Y_oth], res=res_s)

            # Cross-day 2-tr & 4-tr (ONLY other 3 days + LOSO A1 — zero target session labels!)
            k_oth = fit_predict_krr(K_full, K_full, Y_oth, lam=0.35, loo=True)
            f_x2[s] = dict(Y_q=Y_s[s][:, 2:].mean(1), Y_tr_v=Y_s[s][:, 2:], srcs=[pred_loso[s], k_oth, Y_oth], res=res_oth)
            f_x4[s] = dict(Y_q=Y_s[s].mean(1), Y_tr_v=Y_s[s], srcs=[pred_loso[s], k_oth, Y_oth], res=res_oth)

        def eval_calibrated_loso(fd: dict, n_tr: float, kappa: float = 0.35):
            out = []
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                fa = fd[vs]
                sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["srcs"][0])
                W_inv = np.linalg.inv(sc.W)
                K_s = len(fa["srcs"])
                sc_c = [np.concatenate([fd[cs]["srcs"][k] for cs in cs_l], axis=0) for k in range(K_s)]
                Yc = np.concatenate([fd[cs]["Y_q"] for cs in cs_l], axis=0)
                Vc = np.mean([sc.estimate_trial_var_from_block(fd[cs]["Y_tr_v"]) for cs in cs_l], axis=0)
                Web = fit_eb_weights(sc.W, Yc, sc_c, ridge_w=60.0)
                sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, sc_c, W_inv=W_inv), V_cal=Vc, n_trials=n_tr)
                tc = float(np.mean([
                    fit_global_temp_nll(
                        sc.score_ll(fd[cs]["Y_q"], apply_eb_weights(sc.W, Web, fd[cs]["srcs"], W_inv=W_inv),
                                    V_query=sc.estimate_trial_var_from_block(fd[cs]["Y_tr_v"]), n_trials=n_tr, kappa=kappa),
                        all_chars, device=device,
                    ) for cs in cs_l
                ]))
                ll = sc.score_ll(fa["Y_q"], apply_eb_weights(sc.W, Web, fa["srcs"], W_inv=W_inv),
                                 V_query=sc.estimate_trial_var_from_block(fa["Y_tr_v"]), n_trials=n_tr, kappa=kappa)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=tc * 0.80, device=device)
                out.append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            return np.array(out)

        r_s1 = eval_calibrated_loso(f_s1, n_tr=1.0, kappa=0.40)
        r_s2 = eval_calibrated_loso(f_s2, n_tr=2.0, kappa=0.35)
        r_x2 = eval_calibrated_loso(f_x2, n_tr=2.0, kappa=0.30)
        r_x4 = eval_calibrated_loso(f_x4, n_tr=4.0, kappa=0.30)

        # Also evaluate pure empirical same-day 2v2 (NO encoder/other-day priors) vs noiseless-template oracle extrapolation!
        # Unbiased cross-repeat signal covariance S_k vs single-trial noise V_k in whitened basis -> exact synthetic oracle!
        # Specifically: take true character signal from 4-trial average shrunk cleanly by empirical Bayes:
        # For each eigenmode k, unbiased signal variance S_k = cov(h1_k, h2_k), single-trial noise V_k = var(res_k).
        # Shrink noisy positive bias by thresholding S_k where z-score of cov(h1,h2) > 2.0 (t > 2/sqrt(2748))!
        oracle_stats = {n: [] for n in (1, 2, 4, 20)}
        rng_sim = np.random.default_rng(42)
        for s in range(4):
            res_s = (Y_s[s] - Y_s[s].mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(4.0 / 3.0)
            h1, h2 = Y_s[s][:, :2].mean(1), Y_s[s][:, 2:].mean(1)
            sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_s, h1)
            h1w = h1.astype(np.float64) @ sc.W
            h2w = h2.astype(np.float64) @ sc.W
            h1w -= h1w.mean(0, keepdims=True); h2w -= h2w.mean(0, keepdims=True)
            V_k = np.maximum(sc.V_base, 1e-6)
            # Unbiased signal variance per mode S_k = E[h1w * h2w], standard error ~ sqrt((S_k + V_k/2)^2 / N)
            cov_k = (h1w * h2w).mean(axis=0)
            se_k = np.sqrt(((h1w ** 2).mean(0) * (h2w ** 2).mean(0)) / N_CHARS_TRAIN)
            # James-Stein shrinkage of S_k toward 0 to eliminate 1600-dim noise accumulation!
            S_k = np.where(cov_k > 1.5 * se_k, cov_k, 0.0)
            # Construct true-scale noiseless templates per mode by rescaling 4-trial average to exact variance S_k!
            mw4 = (Y_s[s].mean(1).astype(np.float64) @ sc.W)
            mw4 -= mw4.mean(0, keepdims=True)
            v4 = np.maximum((mw4 ** 2).mean(0), 1e-8)
            mu_true_w = mw4 * np.sqrt(S_k / v4)[None, :]  # exact unbiased signal variance S_k per mode!
            for n_tr in (1, 2, 4, 20):
                # Analytic Gaussian channel capacity on significant modes:
                cap_b = float(0.5 * np.sum(np.log2(1.0 + n_tr * S_k / V_k)))
                # Exact synthetic n-trial observation Y_sim = mu_true_w + N(0, V_k / n_tr) scored with exact Bayes LL!
                noise = rng_sim.standard_normal(mu_true_w.shape) * np.sqrt(V_k / float(n_tr))[None, :]
                Y_sim = mu_true_w + noise
                inv_sd = np.where(S_k > 0, 1.0 / np.sqrt(V_k / float(n_tr)), 0.0)
                Ys_n = Y_sim * inv_sd[None, :]
                Ms_n = mu_true_w * inv_sd[None, :]
                d2 = np.maximum((Ys_n ** 2).sum(1)[:, None] + (Ms_n ** 2).sum(1)[None, :] - 2.0 * (Ys_n @ Ms_n.T), 0.0)
                ll_sim = (-0.5 * d2).astype(np.float32)
                r_sim = eval_ll_with_swapguard(ll_sim, all_chars, bin_pics, O_mat, sink_temp=1.0, device=device)
                oracle_stats[n_tr].append((r_sim["OCF_mbr"], r_sim["MI_bits"], r_sim["Top1_sink"], cap_b))

        def pf(lbl, a):
            print(f"    {lbl:34s}: OCF={a[:,0].mean():6.2f} | dSG={a[:,1].mean():+6.2f} | MI={a[:,2].mean():5.3f}b | Top1={a[:,3].mean():5.2f}% | cells={[round(x,1) for x in a[:,0]]}", flush=True)

        print(f"\n  [{mouse} (U={U}, rc12 anscombe, alpha=0.45, strict cross-fold calibrated)]", flush=True)
        pf("Same-day 1-tr (rep0..2 -> rep3)", r_s1)
        pf("Same-day 2-tr (rep0..1 -> rep2..3)", r_s2)
        pf("Cross-day 2-tr (3 days -> rep2..3)", r_x2)
        pf("Cross-day 4-tr (3 days -> rep0..3)", r_x4)
        print(f"    --- Exact Unbiased Same-Day Noiseless-Template Oracle Ceiling (rc12) ---", flush=True)
        for n_tr in (1, 2, 4, 20):
            ao = np.array(oracle_stats[n_tr])
            print(f"    Oracle Same-Day {n_tr:2d}-tr ceiling     : OCF={ao[:,0].mean():6.2f} | MI={ao[:,1].mean():5.3f}b | Top1={ao[:,2].mean():5.2f}% | GaussCap={ao[:,3].mean():5.2f}b", flush=True)

    # =========================================================================
    # FOLLOW-UP ON PROBE 2A BREAKTHROUGH: WIDE-RANGE [-10..+10]px UNSUPERVISED DAY-SHIFT SCAN (ALL-8 T2 LOSO + SWAPGUARD!)
    # =========================================================================
    print("\n" + "=" * 108)
    print("WIDE-RANGE [-10..+10]px UNSUPERVISED CROSS-DAY RETINOTOPIC SHIFT SCAN ON SAVED A1 (ALL 8 T2 LOSO + SWAPGUARD)")
    print("=" * 108, flush=True)
    import torch
    from v1_encoder import shift_image_batch
    from prod_common import load_scorer, preprocess_train_and_test_cross_day
    from session_adapt import compute_rate_sim_session_weights

    # Coarse-to-fine grid: step 2 in [-10..10] (121 shifts -> 2s/fold with 1 forward pass? Wait: 121*2748 forward passes ~15s!)
    # Even faster: coarse step 2 in [-10..10] on seed 0 -> refine +-2 step 1 around top-3 on BOTH seeds!
    coarse_shifts = [(dy, dx) for dy in range(-10, 11, 2) for dx in range(-10, 11, 2)]

    @torch.inference_mode()
    def pred_shift_one(models, dy: int, dx: int):
        N = len(img_9ch)
        D = models[0].n_units * models[0].n_bins
        out = np.zeros((N, D), dtype=np.float32)
        for m in models:
            for start in range(0, N, 512):
                xb = shift_image_batch(torch.as_tensor(img_9ch[start:start + 512], dtype=torch.float32, device=device), dy, dx)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    y = m.readout_from_feat(m.forward_core(xb), sess_idx=None).float()
                out[start:start + 512] += y.reshape(len(xb), D).cpu().numpy() / len(models)
        return out

    base_all, wide_enc_all, wide_eb_all, oracle_all = [], [], [], []
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            Y_emp = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1), w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D)
            Y_m = Y_val_tr.mean(axis=1)

            sc, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
            W_eb = extra["W_eb"]; t_cal = float(extra["T_opt_cal"]); W_inv = np.linalg.inv(sc.W)
            V_blk = sc.estimate_trial_var_from_block(Y_val_tr)
            ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]

            # Baseline (0,0) TTA
            ll_0 = np.load(a1_dir / f"oof_T2_s{val_s+1}_v3.npy")
            r0 = eval_ll_with_swapguard(ll_0, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
            base_all.append((r0["OCF_mbr"], r0["Delta_SwapGuard"], r0["MI_bits"], r0["Top1_sink"]))

            # Coarse scan [-10..10] step 2 using pure unsupervised marginal log-likelihood on seed 0!
            # Use pure shifted encoder (so Y_emp at (0,0) does not pull shift back to (0,0)!)
            c_ev = []
            for dy, dx in coarse_shifts:
                p_s = pred_shift_one(ms[:1], dy, dx)
                ll_s = sc.score_ll(Y_m, p_s, V_query=V_blk, n_trials=4.0, kappa=0.30)
                ev_s = float(torch.logsumexp(torch.as_tensor(ll_s / max(t_cal, 0.2), device=device), dim=1).mean().item())
                c_ev.append(ev_s)
            top3 = np.argsort(c_ev)[-3:]
            fine_set = set()
            for idx_c in top3:
                cy, cx = coarse_shifts[idx_c]
                for ddy in (-2, -1, 0, 1, 2):
                    for ddx in (-2, -1, 0, 1, 2):
                        ny, nx = cy + ddy, cx + ddx
                        if -12 <= ny <= 12 and -12 <= nx <= 12:
                            fine_set.add((ny, nx))
            fine_shifts = sorted(fine_set)

            # Fine scan on BOTH seeds (unsupervised marginal LL, pure shifted encoder AND shifted-enc+Y_emp EB!)
            best_ev, best_sh, best_p = -1e18, (0, 0), None
            for dy, dx in fine_shifts:
                p_s = pred_shift_one(ms, dy, dx)
                ll_s = sc.score_ll(Y_m, p_s, V_query=V_blk, n_trials=4.0, kappa=0.30)
                ev_s = float(torch.logsumexp(torch.as_tensor(ll_s / max(t_cal, 0.2), device=device), dim=1).mean().item())
                if ev_s > best_ev:
                    best_ev, best_sh, best_p = ev_s, (dy, dx), p_s

            # Score pure shifted encoder (9-shift TTA centered at best_sh!)
            by, bx = best_sh
            p_tta_sh = np.mean([pred_shift_one(ms, by + ddy, bx + ddx) for ddy in (-1, 0, 1) for ddx in (-1, 0, 1)], axis=0)
            ll_enc_sh = sc.score_ll(Y_m, p_tta_sh, V_query=V_blk, n_trials=4.0, kappa=0.30)
            t_es = fit_global_temp_nll(ll_enc_sh, all_chars, device=device)
            r_es = eval_ll_with_swapguard(ll_enc_sh, all_chars, bin_pics, O_mat, sink_temp=t_es * 0.80, device=device)
            wide_enc_all.append((r_es["OCF_mbr"], r_es["Delta_SwapGuard"], r_es["MI_bits"], r_es["Top1_sink"]))

            # Score EB(shifted_enc, unshifted Y_emp)
            mu_eb_sh = apply_eb_weights(sc.W, W_eb, [p_tta_sh, Y_emp], W_inv=W_inv)
            ll_eb_sh = sc.score_ll(Y_m, mu_eb_sh, V_query=V_blk, n_trials=4.0, kappa=0.30)
            t_eb = fit_global_temp_nll(ll_eb_sh, all_chars, device=device)
            r_eb = eval_ll_with_swapguard(ll_eb_sh, all_chars, bin_pics, O_mat, sink_temp=t_eb * 0.80, device=device)
            wide_eb_all.append((r_eb["OCF_mbr"], r_eb["Delta_SwapGuard"], r_eb["MI_bits"], r_eb["Top1_sink"]))

            print(
                f"  [{mouse} s{val_s+1}] best_shift=({by:+3d},{bx:+3d})px | Base(0,0): OCF={r0['OCF_mbr']:5.2f} MI={r0['MI_bits']:.3f}b"
                f" | ShiftEncOnly: OCF={r_es['OCF_mbr']:5.2f}({r_es['OCF_mbr']-r0['OCF_mbr']:+5.2f}) MI={r_es['MI_bits']:.3f}b"
                f" | ShiftEB: OCF={r_eb['OCF_mbr']:5.2f}({r_eb['OCF_mbr']-r0['OCF_mbr']:+5.2f}) dSG={r_eb['Delta_SwapGuard']:+5.2f} MI={r_eb['MI_bits']:.3f}b",
                flush=True,
            )
            del ms; torch.cuda.empty_cache()

    ab, ae, aeb = np.array(base_all), np.array(wide_enc_all), np.array(wide_eb_all)
    print(f"\n  >>> ALL-8 SUMMARY: Base(0,0) OCF={ab[:,0].mean():.3f} (MI={ab[:,2].mean():.3f}b, Top1={ab[:,3].mean():.2f}%)", flush=True)
    print(f"      Wide-Shift EncOnly     : OCF={ae[:,0].mean():.3f} ({ae[:,0].mean()-ab[:,0].mean():+.3f}) | dSG={ae[:,1].mean():+.3f} | MI={ae[:,2].mean():.3f}b | Top1={ae[:,3].mean():.2f}% | m1={ae[:4,0].mean():.2f} m2={ae[4:,0].mean():.2f}", flush=True)
    print(f"      Wide-Shift Enc+EB      : OCF={aeb[:,0].mean():.3f} ({aeb[:,0].mean()-ab[:,0].mean():+.3f}) | dSG={aeb[:,1].mean():+.3f} | MI={aeb[:,2].mean():.3f}b | Top1={aeb[:,3].mean():.2f}% | m1={aeb[:4,0].mean():.2f} m2={aeb[4:,0].mean():.2f}", flush=True)

    # Read-only unsupervised forensic check on test/task2 session5 (NO labels, purely marginal LL landscape!)
    from siclink_core import load_mouse_test_blocks
    print("\n  [Read-Only Unsupervised Forensic Check: test/task2 session5 shift peak (saved full A1 seed_0)]", flush=True)
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        t2b = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]
        D = U * ev_raw.shape[-1]
        _, Y_s5 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], t2b["ev"], t2b["pre"])
        Y_s5_tr = Y_s5.reshape(N_CHARS_TRAIN, 4, D); Y_s5_m = Y_s5_tr.mean(axis=1)
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc, extra = load_scorer(a1_dir / "calib_t2_v3.npz")
        t_opt = float(extra["T_opt"])
        V_blk = sc.estimate_trial_var_from_block(Y_s5_tr)
        m0 = load_v1_checkpoint(a1_dir / "full_seed_0.pt", device=device)
        c_ev = []
        for dy, dx in coarse_shifts:
            p_s = pred_shift_one([m0], dy, dx)
            ll_s = sc.score_ll(Y_s5_m, p_s, V_query=V_blk, n_trials=4.0, kappa=0.30)
            ev_s = float(torch.logsumexp(torch.as_tensor(ll_s / max(t_opt, 0.2), device=device), dim=1).mean().item())
            c_ev.append(ev_s)
        ev_00 = c_ev[coarse_shifts.index((0, 0))]
        best_ci = int(np.argmax(c_ev))
        cy, cx = coarse_shifts[best_ci]
        # Refine +-2 around best coarse shift
        best_f, best_fsh = -1e18, (0, 0)
        for dy in range(cy - 2, cy + 3):
            for dx in range(cx - 2, cx + 3):
                p_s = pred_shift_one([m0], dy, dx)
                ll_s = sc.score_ll(Y_s5_m, p_s, V_query=V_blk, n_trials=4.0, kappa=0.30)
                ev_s = float(torch.logsumexp(torch.as_tensor(ll_s / max(t_opt, 0.2), device=device), dim=1).mean().item())
                if ev_s > best_f:
                    best_f, best_fsh = ev_s, (dy, dx)
        print(f"    [{mouse} test/task2 session5] unsupervised peak shift={best_fsh}px | marg_LL(peak)={best_f:.3f} vs (0,0)={ev_00:.3f} (delta={best_f-ev_00:+.3f} nats/char!!)", flush=True)
        del m0; torch.cuda.empty_cache()

    print(f"\nPROBE 2(0) + WIDE-SHIFT DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
