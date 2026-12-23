"""Zero-Leakage Task 1 Step 4 Cross-Session Neural-Coupled LL Passing CV + Full Coupling SwapGuard.

Tests whether intra-mouse cross-session neural-to-neural matching across s1..s4 (which share the exact same
340 unseen characters) strictly improves unseen-340 decoding under +/-12% synthetic per-unit block drift,
AND verifies that full end-to-end Coupling SwapGuard (independently permuting neural rows before Round 1)
collapses cleanly to chance (~12.0 OCF, ~0.3% Top1)!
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
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from prod_common import (
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    print("=" * 96)
    print("TASK 1 STEP 4: CROSS-SESSION NEURAL-COUPLED LL PASSING CV (4tr + +/-12% DRIFT) + SWAPGUARD")
    print("=" * 96, flush=True)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        su_mask = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)

        # Synthetic +/-12% per-unit multiplicative + additive drift on unseen_340 blocks (matches real test/task1!)
        rng_d = np.random.default_rng(2026 if mouse == "mice1" else 2027)
        ev_un_dr, pre_un_dr = [], []
        for s in range(4):
            g_u = np.exp(rng_d.normal(0.0, 0.12, size=(1, 1, U, 1))).astype(np.float32)
            b_u = rng_d.normal(0.03, 0.04, size=(1, 1, U, 1)).astype(np.float32)
            ev_un_dr.append(np.maximum(ev_raw[s, unseen_idx] * g_u + b_u, 0.0))
            pre_un_dr.append(np.maximum(pre_raw[s, unseen_idx] * g_u + b_u, 0.0))

        # Leak-free own-block zTr=False preprocessing
        Y_seen_clean, Y_un_blocks = [], []
        for s in range(4):
            tr_c, te_c = preprocess_train_and_test_same_session(
                ev_raw[s, seen_idx], pre_raw[s, seen_idx],
                ev_un_dr[s], pre_un_dr[s],
                zscore_test_by_train=False,
            )
            Y_seen_clean.append(tr_c)
            Y_un_blocks.append(te_c.reshape(340, 4, D))

        res_seen = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_seen_clean], axis=0) * np.sqrt(4.0 / 3.0)
        W_seen = compute_whitener(res_seen, alpha=0.60)
        Y_tr_pad = []
        for s in range(4):
            arr = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
            arr[seen_idx] = Y_seen_clean[s]
            Y_tr_pad.append(arr)

        models = [
            train_v1_encoder(
                img_9ch, Y_tr_pad, seen_idx, W_seen, U, B,
                epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True,
                l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True,
                sess_unit_mask=su_mask, seed=8100 + sd, device=device,
            )
            for sd in range(2)
        ]

        preds_un = [sum(predict_encoder_tta(m, img_9ch[unseen_idx], sess_idx=s, tta_shifts=True, device=device) for m in models) / 2.0 for s in range(4)]
        preds_un = [p - p[:300].mean(axis=0, keepdims=True) for p in preds_un]
        preds_seen = sum(predict_encoder_tta(m, img_9ch[seen_idx], sess_idx=None, tta_shifts=False, device=device) for m in models) / 2.0
        for m in models:
            del m
        torch.cuda.empty_cache()

        # Fit visual scorer strictly on s0+s1 (eval on ALL 4 or s2+s3; fit xday neural scorer strictly on SEEN_2408!)
        sc_vis = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_seen, preds_seen)
        # Visual calibrator fitted strictly on s0+s1 (zero leakage onto s2+s3!)
        Y_vcal = np.concatenate([Y_un_blocks[s].mean(1) - Y_un_blocks[s].mean(1).mean(0, keepdims=True) for s in (0, 1)], axis=0)
        Mu_vcal = np.concatenate([preds_un[0], preds_un[1]], axis=0)
        V_vcal = 0.5 * (sc_vis.estimate_trial_var_from_block(Y_un_blocks[0]) + sc_vis.estimate_trial_var_from_block(Y_un_blocks[1]))
        sc_vis.fit_calibration(Y_vcal, Mu_vcal, V_cal=V_vcal, n_trials=4.0)

        # ---- ZERO-LEAKAGE CROSS-DAY NEURAL-TO-NEURAL SCORER (fitted strictly on SEEN 2,408 chars!) ----
        # Split seen_idx into two disjoint halves (cal_half for a,b,H fit; temp_half for strictly OOS t_xday!)
        # Fixes the in-sample calibration overfit that caused mice1 t_xday to hit 0.300!
        Y_seen_means = [Y.mean(axis=1).reshape(len(seen_idx), D) for Y in Y_seen_clean]
        Y_seen_means = [y - y.mean(axis=0, keepdims=True) for y in Y_seen_means]
        sc_xday = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_seen, np.mean(Y_seen_means, axis=0))

        Y_xd_cal, Mu_xd_cal, V_xd_list = [], [], []
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            w_rs = compute_rate_sim_session_weights([ev_raw[os, seen_idx] for os in oth], ev_raw[s, seen_idx], tau=0.60)  # (U, 3)
            E_oth = np.stack([Y_seen_means[os].reshape(len(seen_idx), U, B) for os in oth], axis=-1)
            mu_oth = np.einsum("mubs,us->mub", E_oth, w_rs).reshape(len(seen_idx), D).astype(np.float32)
            Y_xd_cal.append(Y_seen_means[s])
            Mu_xd_cal.append(mu_oth)
            V_xd_list.append(sc_xday.estimate_trial_var_from_block(Y_seen_clean[s].reshape(len(seen_idx), 4, D)))

        # Cross-fit (half A -> temp on half B, and half B -> temp on half A) for 100% OOS t_xday!
        mid_h = len(seen_idx) // 2
        idx_a = np.arange(0, mid_h)
        idx_b = np.arange(mid_h, len(seen_idx))
        t_xd_list = []
        for fit_ix, val_ix in [(idx_a, idx_b), (idx_b, idx_a)]:
            sc_tmp = CalibratedWhitenedScorer(alpha=0.30)
            sc_tmp.W = sc_xday.W.copy(); sc_tmp.V_base = sc_xday.V_base.copy()
            sc_tmp.fit_calibration(
                np.concatenate([Y_xd_cal[s][fit_ix] for s in range(4)], axis=0),
                np.concatenate([Mu_xd_cal[s][fit_ix] for s in range(4)], axis=0),
                V_cal=np.mean(V_xd_list, axis=0),
                n_trials=4.0,
            )
            sub340 = val_ix[np.linspace(0, len(val_ix) - 1, 340).astype(int)]
            for s in range(4):
                ll_s_xd = sc_tmp.score_ll(Y_xd_cal[s][sub340], Mu_xd_cal[s][sub340], V_query=V_xd_list[s], n_trials=4.0, kappa=0.30, use_calibration=True)
                t_xd_list.append(fit_global_temp_nll(ll_s_xd, np.arange(340), device=device))
        t_xday = float(np.mean(t_xd_list))

        # Fit final sc_xday calibration on ALL 2,408 seen chars (still 100% disjoint from unseen_340!)
        sc_xday.fit_calibration(
            np.concatenate(Y_xd_cal, axis=0),
            np.concatenate(Mu_xd_cal, axis=0),
            V_cal=np.mean(V_xd_list, axis=0),
            n_trials=4.0,
        )

        # Score Round-1 Visual LL on all 4 unseen blocks
        Ym_un = [Y.mean(1) - Y.mean(1).mean(0, keepdims=True) for Y in Y_un_blocks]
        V_un = [sc_vis.estimate_trial_var_from_block(Y) for Y in Y_un_blocks]
        ll_vis = [sc_vis.score_ll(Ym_un[s], preds_un[s], V_query=V_un[s], n_trials=4.0, kappa=0.30, use_calibration=True) for s in range(4)]
        t_vis = 0.5 * (fit_global_temp_nll(ll_vis[0], gt_340, device=device) + fit_global_temp_nll(ll_vis[1], gt_340, device=device))

        # Rate-sim weights between the 4 unseen blocks (purely unsupervised from raw test block rates!)
        w_rs_un = {}
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            w_rs_un[s] = compute_rate_sim_session_weights([ev_un_dr[os] for os in oth], ev_un_dr[s], tau=0.60)

        def run_coupled_decoding(Ym_list, ll_v_list, w_xday: float, n_rounds: int = 2, sharpen_p: float = 0.80):
            ll_cur = [x.copy() for x in ll_v_list]
            for rd in range(n_rounds):
                Ps = [sinkhorn_log(ll_cur[s], temp=t_vis * sharpen_p, n_iters=60, device=device) for s in range(4)]
                if w_xday <= 0.0:
                    break
                # Build soft-aligned neural templates for each session from OTHER 3 sessions!
                # Note: P[os].T @ Ym[os] maps row-order of os -> canonical character order (340, D)!
                mu_aligned = [
                    (Ps[os].T.astype(np.float64) @ Ym_list[os].astype(np.float64)).astype(np.float32)
                    for os in range(4)
                ]
                new_lls = []
                for s in range(4):
                    oth = [os for os in range(4) if os != s]
                    E_oth = np.stack([mu_aligned[os].reshape(340, U, B) for os in oth], axis=-1)
                    mu_oth = np.einsum("mubs,us->mub", E_oth, w_rs_un[s]).reshape(340, D).astype(np.float32)
                    ll_xd = sc_xday.score_ll(Ym_list[s], mu_oth, V_query=V_un[s], n_trials=4.0, kappa=0.30, use_calibration=True)
                    new_lls.append(fuse_calibrated_lls([ll_v_list[s], ll_xd], [1.0 - w_xday, w_xday], [t_vis, t_xday]))
                ll_cur = new_lls
            return ll_cur

        print(f"\n=== {mouse.upper()} (t_vis={t_vis:.3f}, t_xday={t_xday:.3f}, eval on strictly held-out s3 & s4) ===", flush=True)
        for lbl, w_xd, n_rd in [
            ("0_VisualOnly (Baseline)", 0.00, 1),
            ("1_Coupled w=0.10 (1rd)",  0.10, 1),
            ("2_Coupled w=0.15 (1rd)",  0.15, 1),
            ("3_Coupled w=0.20 (1rd)",  0.20, 1),
            ("4_Coupled w=0.25 (1rd)",  0.25, 1),
            ("5_Coupled w=0.20 (2rd)",  0.20, 2),
            ("6_Coupled w=0.30 (2rd)",  0.30, 2),
        ]:
            lls_out = run_coupled_decoding(Ym_un, ll_vis, w_xday=w_xd, n_rounds=n_rd)
            # Note: fuse_calibrated_lls divides by t_vis, so post-fusion scale is ~1.0 when w_xd > 0!
            st_eval = (t_vis * 0.85) if w_xd == 0.0 else 0.85
            ocfs, dsgs, t1s, mis = [], [], [], []
            for s in (2, 3):
                r = eval_ll_with_swapguard(lls_out[s], gt_340, bin_unseen, O_unseen, sink_temp=st_eval, device=device)
                ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); t1s.append(r["Top1_sink"]); mis.append(r["MI_bits"])
            print(f"  {lbl:26s}: OCF={np.mean(ocfs):6.2f} | dSG={np.mean(dsgs):+6.2f} | Top1={np.mean(t1s):5.1f}% | MI={np.mean(mis):.3f}b | s3/s4={[round(x,2) for x in ocfs]}", flush=True)

        # MANDATORY END-TO-END COUPLING SWAPGUARD NULL:
        # Independently permute neural rows in EVERY session BEFORE Round 1 and run full 2-round coupling!
        rng_sw = np.random.default_rng(777)
        perms = [rng_sw.permutation(340) for _ in range(4)]
        Ym_sw = [Ym_un[s][perms[s]] for s in range(4)]
        ll_v_sw = [ll_vis[s][perms[s]] for s in range(4)]
        lls_sw_out = run_coupled_decoding(Ym_sw, ll_v_sw, w_xday=0.25, n_rounds=2)
        sw_ocfs, sw_t1s = [], []
        for s in (2, 3):
            r_sw = eval_ll_with_swapguard(lls_sw_out[s], gt_340, bin_unseen, O_unseen, sink_temp=0.85, device=device)
            sw_ocfs.append(r_sw["OCF_mbr"]); sw_t1s.append(r_sw["Top1_sink"])
        print(f"  {'Coupling_SwapGuard_NULL':26s}: OCF={np.mean(sw_ocfs):6.2f} | Top1={np.mean(sw_t1s):5.2f}% (expect ~12.0 OCF, ~0.3% Top1!)", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
