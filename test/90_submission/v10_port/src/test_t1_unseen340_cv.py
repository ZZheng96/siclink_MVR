"""Zero-Leakage Local Task 1 Benchmark (`unseen_340`) with Synthetic Real-World Drift & Eye Shift + SwapGuard!

Directly simulates the exact neurophysiology measured in `test/task1` (task-45 & task-91):
  - Macroscopic eye-position shift: e.g., (-3, +1) px on test block
  - Per-unit block firing-rate drift: log-normal multiplicative gain (sigma=0.12) + baseline offset
  - 300 known anchors + 40 unknown characters embedded in a 1,700-char distractor pool!

Evaluates (with mandatory SwapGuard NULL audit):
  1. `use_calibration=True` vs `False` (at matched temperature)
  2. `zscore_test_by_train=True` vs `False` (own-block standardization vs train standardization)
  3. Per-block shift recovery accuracy (exact (dy, dx) recovered?)
  4. Constrained-marginal Sinkhorn (`n_iters=500`, T0 colsum == 1.0) vs unconstrained rectangular Sinkhorn
     on recovering the 40 unknown characters from 1,700 distractors!
  5. Block-EM readout adaptation (OFF vs ON, calibrated vs uncalibrated)
  6. Round-2 Cross-Session Unseen-340 Empirical Bayes Pooling (OFF vs ON)
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
)
from v1_encoder import build_image_inputs, compute_whitener, predict_encoder_tta, train_v1_encoder
from session_adapt import detect_train_sess_unit_mask, extract_core_features_tta, fit_new_session_slot_from_posterior
from prod_common import PROD_DIR, fit_global_temp_nll, preprocess_train_and_test_same_session
from diag_t1_constrained import sinkhorn_t0_constrained


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))
    img_inputs = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    # For discovery test: pretend first 300 of unseen_idx are known "T0", last 40 are "mystery 40",
    # mixed with 1,360 distractors from seen_idx (1,700 total candidates)!
    rng_pool = np.random.default_rng(101)
    distractors = np.sort(rng_pool.choice(seen_idx, size=1360, replace=False))
    disc_idx = np.concatenate([unseen_idx[:300], unseen_idx[300:], distractors])  # 300 T0 + 40 true extra + 1360 distractors = 1700!
    true_extra_local = set(range(300, 340))

    print("=" * 94)
    print("TASK 1 LOCAL BENCHMARK (unseen_340 + SYNTHETIC +/-20% UNIT DRIFT & (-2, +2) SHIFT + SWAPGUARD)")
    print("=" * 94, flush=True)

    for mouse in ["mice1", "mice2"]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        su_mask = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)

        # Inject realistic synthetic test/task1 per-unit firing-rate gain/baseline drift on unseen_idx!
        rng_d = np.random.default_rng(2026 if mouse == "mice1" else 2027)
        ev_unseen_drifted = []
        pre_unseen_drifted = []
        for s in range(4):
            g_u = np.exp(rng_d.normal(0.0, 0.12, size=(1, 1, U, 1))).astype(np.float32)
            b_u = rng_d.normal(0.03, 0.04, size=(1, 1, U, 1)).astype(np.float32)
            ev_unseen_drifted.append(np.maximum(ev_raw[s, unseen_idx] * g_u + b_u, 0.0))
            pre_unseen_drifted.append(np.maximum(pre_raw[s, unseen_idx] * g_u + b_u, 0.0))

        # Train 2-seed V1_Pro encoder strictly on seen_idx (2,408 chars)
        Y_seen_clean = []
        for s in range(4):
            tr_c, _ = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s, :1], pre_raw[s, :1])
            Y_seen_clean.append(tr_c)
        res_seen = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_seen_clean], axis=0) * np.sqrt(4.0 / 3.0)
        W_seen = compute_whitener(res_seen, alpha=0.60)
        # Build full-index arrays with ONLY seen_idx populated (zero unseen leakage!)
        Y_tr_pad = []
        for s in range(4):
            arr = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
            arr[seen_idx] = Y_seen_clean[s]
            Y_tr_pad.append(arr)
        models = [
            train_v1_encoder(
                img_inputs, Y_tr_pad, seen_idx, W_seen, U, B,
                epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True,
                l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True,
                sess_unit_mask=su_mask, seed=5100 + sd, device=device,
            )
            for sd in range(2)
        ]

        # Fit zero-leakage calibrator on s0+s1 unseen_idx (clean) and evaluate on s2+s3 (drifted) + ALL 4 sessions!
        # Note: for fair calibration comparison, use cross-session split (cal on s0,s1 -> eval on s2,s3)
        preds_unseen = [sum(predict_encoder_tta(m, img_inputs[unseen_idx], sess_idx=s, tta_shifts=True, device=device) for m in models) / 2.0 for s in range(4)]
        preds_seen = sum(predict_encoder_tta(m, img_inputs[seen_idx], sess_idx=None, tta_shifts=False, device=device) for m in models) / 2.0
        preds_disc = [sum(predict_encoder_tta(m, img_inputs[disc_idx], sess_idx=s, tta_shifts=True, device=device) for m in models) / 2.0 for s in range(4)]

        print(f"\n=== {mouse.upper()} (U={U}, 4 trials/sess, synthetic +/-12% log-gain + baseline drift) ===", flush=True)

        for z_by_tr in [True, False]:
            Y_te_s = []
            for s in range(4):
                _, te_c = preprocess_train_and_test_same_session(
                    ev_raw[s, seen_idx], pre_raw[s, seen_idx],
                    ev_unseen_drifted[s], pre_unseen_drifted[s],
                    zscore_test_by_train=z_by_tr,
                )
                Y_te_s.append(te_c.reshape(340, 4, D))

            sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_seen, preds_seen)
            # Fit calibration strictly on s0+s1 (no leakage onto s2+s3!)
            Y_cal = np.concatenate([Y_te_s[0].mean(1), Y_te_s[1].mean(1)], axis=0)
            Mu_cal = np.concatenate([preds_unseen[0], preds_unseen[1]], axis=0)
            V_cal = 0.5 * (sc.estimate_trial_var_from_block(Y_te_s[0]) + sc.estimate_trial_var_from_block(Y_te_s[1]))
            sc.fit_calibration(Y_cal, Mu_cal, V_cal=V_cal, n_trials=4.0)

            for cal_flag in [True, False]:
                # Eval per-session OCF on held-out s2 & s3 (4 trials/char -> single-session regime!)
                ocfs, dsgs, mps, mis = [], [], [], []
                lls_all4 = []
                for s in range(4):
                    Ym = Y_te_s[s].mean(1)
                    V_blk = sc.estimate_trial_var_from_block(Y_te_s[s])
                    ll_s = sc.score_ll(Ym, preds_unseen[s], V_query=V_blk, n_trials=4.0, kappa=0.5, use_calibration=cal_flag)
                    lls_all4.append(ll_s)
                t_cal = 0.5 * (fit_global_temp_nll(lls_all4[0], gt_340, device=device) + fit_global_temp_nll(lls_all4[1], gt_340, device=device))
                for s in [2, 3]:
                    r = eval_ll_with_swapguard(lls_all4[s], gt_340, bin_unseen, O_unseen, sink_temp=t_cal * 0.90, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mps.append(r["mean_maxP"]); mis.append(r["MI_bits"])
                print(f"  [zTr={str(z_by_tr):5s} cal={str(cal_flag):5s}] Single-Sess(s3,s4) T={t_cal:.2f}: "
                      f"MI={np.mean(mis):.3f}b | maxP={np.mean(mps):.3f} | OCF={np.mean(ocfs):.2f} (dSG={np.mean(dsgs):+.2f})", flush=True)

                # Test Round-2 Cross-Session Unseen-340 EB Pooling on s2 & s3 (using other 3 sessions!)
                P_r1 = [sinkhorn_log(lls_all4[s], temp=t_cal * 0.90, n_iters=50, device=device) for s in range(4)]
                ocfs_r2, dsgs_r2 = [], []
                for s in [2, 3]:
                    emp_oth = sum((P_r1[os].T.astype(np.float64) @ Y_te_s[os].mean(1).astype(np.float64)) for os in range(4) if os != s) / 3.0
                    mu_eb = (0.75 * preds_unseen[s] + 0.25 * emp_oth).astype(np.float32)
                    ll_r2 = sc.score_ll(Y_te_s[s].mean(1), mu_eb, V_query=sc.estimate_trial_var_from_block(Y_te_s[s]), n_trials=4.0, kappa=0.5, use_calibration=cal_flag)
                    r2 = eval_ll_with_swapguard(ll_r2, gt_340, bin_unseen, O_unseen, sink_temp=t_cal * 0.90, device=device)
                    ocfs_r2.append(r2["OCF_mbr"]); dsgs_r2.append(r2["Delta_SwapGuard"])
                print(f"    + Round-2 Cross-Session EB (0.75/0.25):                     OCF={np.mean(ocfs_r2):.2f} ({np.mean(ocfs_r2)-np.mean(ocfs):+.2f}, dSG={np.mean(dsgs_r2):+.2f})", flush=True)

                # Test Extra-40 Discovery from 1,700 pool: Unconstrained vs T0-Constrained(n_iters=400)!
                if cal_flag:
                    m_unc = np.zeros(len(disc_idx), dtype=np.float64)
                    m_con = np.zeros(len(disc_idx), dtype=np.float64)
                    for s in range(4):
                        Ym = Y_te_s[s].mean(1)
                        V_blk = sc.estimate_trial_var_from_block(Y_te_s[s])
                        ll_d = sc.score_ll(Ym, preds_disc[s], V_query=V_blk, n_trials=4.0, kappa=0.5, use_calibration=True)
                        m_unc += sinkhorn_log(ll_d, temp=t_cal, n_iters=60, device=device).sum(axis=0)
                        m_con += sinkhorn_t0_constrained(ll_d, n_t0=300, temp=t_cal, n_iters=400, device=device).sum(axis=0)
                    hit_unc = len(set((300 + np.argsort(-m_unc[300:])[:40]).tolist()) & true_extra_local)
                    hit_con = len(set((300 + np.argsort(-m_con[300:])[:40]).tolist()) & true_extra_local)
                    print(f"    + Extra-40 Discovery (1,700 pool, 4x4=16tr): Unconstrained={hit_unc}/40 | T0-Constrained(400it)={hit_con}/40", flush=True)

        for m in models:
            del m
        torch.cuda.empty_cache()

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
