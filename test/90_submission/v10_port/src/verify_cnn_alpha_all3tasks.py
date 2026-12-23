"""Verify Optimal CalibratedWhitenedScorer(alpha) on ACTUAL V1_Pro CNN across ALL 3 Tasks + Test Gain-Inv Quasi-Poisson on Task 2!

Strict zero-leakage CV + SwapGuard across:
  - Task 1: unseen_340 with +/-12% synthetic drift (mice1 & mice2)
  - Task 2: ALL 8 LOSO folds (s1..s4 x mice1,mice2) — tests alpha in (0.30, 0.45, 0.55, 0.65, 0.75, 0.85)
            AND tests Gain-Invariant Fano-Weighted Quasi-Poisson on Task 2 (standalone & fused!)
  - Task 3: ALL 8 blocks (s1..s4 x mice1,mice2) — tests alpha in (0.30, 0.45, 0.55, 0.65, 0.75)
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
)
from v1_encoder import build_image_inputs, compute_whitener, predict_encoder_tta, train_v1_encoder
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3 import gain_invariant_poisson_ll


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_un = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))

    res_t1, res_t2, res_t3 = {}, {}, {}
    res_t2_qp = {"CNN_best_alpha": [], "T2_FanoQP_only": [], "CNN+5%FanoQP": [], "CNN+10%FanoQP": []}

    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_r, pre_r, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        B = ev_a.shape[-1]; D = U * B
        su_full = detect_train_sess_unit_mask([ev_r[s] for s in range(4)], ratio_thresh=4.0)

        # ---- TASK 1 (unseen_340 with +/-12% synthetic drift, 1 seed V1_Pro) ----
        rng_d = np.random.default_rng(2026 if mouse == "mice1" else 2027)
        Y_seen_c, Y_un_blks = [], []
        for s in range(4):
            g_u = np.exp(rng_d.normal(0.0, 0.12, size=(1, 1, U, 1))).astype(np.float32)
            b_u = rng_d.normal(0.03, 0.04, size=(1, 1, U, 1)).astype(np.float32)
            ev_dr = np.maximum(ev_a[s, unseen_idx] * g_u + b_u, 0.0)
            pr_dr = np.maximum(pre_a[s, unseen_idx] * g_u + b_u, 0.0)
            tr_c, te_c = preprocess_train_and_test_same_session(ev_a[s, seen_idx], pre_a[s, seen_idx], ev_dr, pr_dr, zscore_test_by_train=False)
            Y_seen_c.append(tr_c); Y_un_blks.append(te_c.reshape(340, 4, D))
        res_seen = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_seen_c], axis=0) * np.sqrt(4.0 / 3.0)
        W_seen = compute_whitener(res_seen, alpha=0.60)
        Y_pad = []
        for s in range(4):
            a = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32); a[seen_idx] = Y_seen_c[s]; Y_pad.append(a)
        m1 = train_v1_encoder(img_9ch, Y_pad, seen_idx, W_seen, U, B, epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True, sess_unit_mask=su_full, seed=4101, device=device)
        preds_un = [predict_encoder_tta(m1, img_9ch[unseen_idx], sess_idx=s, tta_shifts=True, device=device) for s in range(4)]
        preds_un = [p - p[:300].mean(0, keepdims=True) for p in preds_un]
        preds_seen = predict_encoder_tta(m1, img_9ch[seen_idx], sess_idx=None, tta_shifts=False, device=device)
        del m1; torch.cuda.empty_cache()

        for alp in (0.30, 0.45, 0.55, 0.65, 0.75):
            sc = CalibratedWhitenedScorer(alpha=alp).fit_basis(res_seen, preds_seen)
            Y_c = np.concatenate([Y_un_blks[s].mean(1) - Y_un_blks[s].mean(1).mean(0, keepdims=True) for s in (0, 1)], axis=0)
            V_c = 0.5 * (sc.estimate_trial_var_from_block(Y_un_blks[0]) + sc.estimate_trial_var_from_block(Y_un_blks[1]))
            sc.fit_calibration(Y_c, np.concatenate([preds_un[0], preds_un[1]], axis=0), V_cal=V_c, n_trials=4.0)
            t_c = 0.5 * sum(
                fit_global_temp_nll(sc.score_ll(Y_un_blks[s].mean(1) - Y_un_blks[s].mean(1).mean(0, keepdims=True), preds_un[s], V_query=sc.estimate_trial_var_from_block(Y_un_blks[s]), n_trials=4.0, kappa=0.30), gt_340, device=device)
                for s in (0, 1)
            )
            for s in (2, 3):
                Ym = Y_un_blks[s].mean(1) - Y_un_blks[s].mean(1).mean(0, keepdims=True)
                ll = sc.score_ll(Ym, preds_un[s], V_query=sc.estimate_trial_var_from_block(Y_un_blks[s]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll, gt_340, bin_un, O_un, sink_temp=t_c * 0.85, device=device)
                res_t1.setdefault(alp, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

        # ---- TASK 2 ALL-4 LOSO FOLDS (1 seed V1_Pro + Fano-Weighted Quasi-Poisson test!) ----
        folds_2 = {}
        t2_qp_lls = []
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            su_m = detect_train_sess_unit_mask([ev_r[s] for s in tr_ss], ratio_thresh=4.0)
            w0_rate = compute_rate_sim_session_weights([ev_r[s] for s in tr_ss], ev_r[val_s], tau=0.60)
            Y_tr2, Y_val2 = preprocess_train_and_test_cross_day([ev_a[s] for s in tr_ss], [pre_a[s] for s in tr_ss], ev_a[val_s], pre_a[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr2], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            m2 = train_v1_encoder(img_9ch, Y_tr2, all_chars, W_2, U, B, epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True, sess_unit_mask=su_m, seed=4200 + val_s, device=device)
            pred2 = predict_encoder_tta(m2, img_9ch, sess_idx=None, tta_shifts=True, device=device)
            del m2; torch.cuda.empty_cache()
            E_s = np.stack([Y.mean(1) for Y in Y_tr2], axis=-1)
            Y_emp0 = np.einsum("mubs,us->mub", E_s, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            folds_2[val_s] = {
                "Y_val_tr": Y_val2.reshape(N_CHARS_TRAIN, 4, D),
                "Y_val_m": Y_val2.mean(1).reshape(N_CHARS_TRAIN, D),
                "Y_emp0": Y_emp0, "pred": pred2, "res": res_2,
            }

            # Zero-leakage Cross-Day Fano-Weighted Gain-Invariant Quasi-Poisson on raw counts!
            # Scale each training day's raw empirical rate to target day's unsupervised marginal unit-bin mean!
            s_tg_mean = np.maximum(ev_r[val_s].mean(axis=(0, 1))[None, :, :], 0.02)  # (1, U, B) purely unsupervised!
            E_raw_sc = np.stack([
                (ev_r[os].mean(axis=1) / np.maximum(ev_r[os].mean(axis=(0, 1))[None, :, :], 0.02)) * s_tg_mean
                for os in tr_ss
            ], axis=-1)  # (2748, U, B, 3)
            rates_t2 = np.maximum(np.einsum("mubs,us->mub", E_raw_sc, w0_rate).reshape(N_CHARS_TRAIN, D), 0.005).astype(np.float32)
            # Within-char Fano factor + cross-day reliability strictly from training days tr_ss!
            tr_f_var = np.mean([((ev_r[os] - ev_r[os].mean(1, keepdims=True)) ** 2).mean((0, 1)) * (4.0 / 3.0) for os in tr_ss], axis=0).reshape(D)
            tr_f_mu = np.maximum(np.mean([ev_r[os].mean((0, 1)) for os in tr_ss], axis=0).reshape(D), 0.05)
            fano_t2 = np.clip(tr_f_var / tr_f_mu, 0.5, 6.0)
            # Signal-to-noise weight from cross-session correlation strictly among tr_ss!
            m_tr_list = [ev_r[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in tr_ss]
            corrs = []
            for a_i in range(len(m_tr_list)):
                for b_i in range(a_i + 1, len(m_tr_list)):
                    xa = m_tr_list[a_i] - m_tr_list[a_i].mean(0, keepdims=True)
                    xb = m_tr_list[b_i] - m_tr_list[b_i].mean(0, keepdims=True)
                    corrs.append((xa * xb).sum(0) / np.sqrt(np.maximum((xa ** 2).sum(0) * (xb ** 2).sum(0), 1e-8)))
            rel_t2 = np.power(np.clip(np.mean(corrs, axis=0), 0.0, 1.0), 0.5)
            w_qp_t2 = (rel_t2 / fano_t2).astype(np.float32)
            x_val_sum = ev_r[val_s].sum(axis=1).reshape(N_CHARS_TRAIN, D)  # 4-trial summed raw counts!
            t2_qp_lls.append(gain_invariant_poisson_ll(x_val_sum, rates_t2, w_qp_t2))

        cnn_best_t2_lls = {}
        for alp in (0.30, 0.45, 0.55, 0.65, 0.75, 0.85):
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                fa = folds_2[val_s]
                sc = CalibratedWhitenedScorer(alpha=alp).fit_basis(fa["res"], fa["pred"])
                Y_c = np.concatenate([folds_2[cs]["Y_val_m"] for cs in cal_ss], axis=0)
                P_c = np.concatenate([folds_2[cs]["pred"] for cs in cal_ss], axis=0)
                E_c = np.concatenate([folds_2[cs]["Y_emp0"] for cs in cal_ss], axis=0)
                V_c = np.mean([sc.estimate_trial_var_from_block(folds_2[cs]["Y_val_tr"]) for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc.W, Y_c, [P_c, E_c], ridge_w=50.0)
                sc.fit_calibration(Y_c, apply_eb_weights(sc.W, W_eb, [P_c, E_c]), V_cal=V_c, n_trials=4.0)
                cal_lls_c = [
                    sc.score_ll(folds_2[cs]["Y_val_m"], apply_eb_weights(sc.W, W_eb, [folds_2[cs]["pred"], folds_2[cs]["Y_emp0"]]), V_query=sc.estimate_trial_var_from_block(folds_2[cs]["Y_val_tr"]), n_trials=4.0, kappa=0.30)
                    for cs in cal_ss
                ]
                t_c = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in cal_lls_c]))
                ll_v = sc.score_ll(fa["Y_val_m"], apply_eb_weights(sc.W, W_eb, [fa["pred"], fa["Y_emp0"]]), V_query=sc.estimate_trial_var_from_block(fa["Y_val_tr"]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.80, device=device)
                res_t2.setdefault(alp, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))
                if alp == 0.65:
                    cnn_best_t2_lls[val_s] = (ll_v, t_c, cal_lls_c, cal_ss)

        # Evaluate T2 Fano-Weighted Quasi-Poisson standalone & fused with CNN (alpha=0.65)!
        for val_s in range(4):
            ll_c, t_c, cal_lls_c, cal_ss = cnn_best_t2_lls[val_s]
            t_qp = float(np.mean([fit_global_temp_nll(t2_qp_lls[cs], all_chars, device=device) for cs in cal_ss]))
            r0 = eval_ll_with_swapguard(ll_c, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.80, device=device)
            rqp = eval_ll_with_swapguard(t2_qp_lls[val_s], all_chars, bin_pics, O_mat, sink_temp=t_qp * 0.80, device=device)
            res_t2_qp["CNN_best_alpha"].append((r0["OCF_mbr"], r0["Delta_SwapGuard"], r0["MI_bits"]))
            res_t2_qp["T2_FanoQP_only"].append((rqp["OCF_mbr"], rqp["Delta_SwapGuard"], rqp["MI_bits"]))
            for lbl, wq in [("CNN+5%FanoQP", 0.05), ("CNN+10%FanoQP", 0.10)]:
                tf = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls([cal_lls_c[i], t2_qp_lls[cs]], [1.0 - wq, wq], [t_c, t_qp]), all_chars, device=device) for i, cs in enumerate(cal_ss)]))
                ll_f = fuse_calibrated_lls([ll_c, t2_qp_lls[val_s]], [1.0 - wq, wq], [t_c, t_qp])
                rf = eval_ll_with_swapguard(ll_f, all_chars, bin_pics, O_mat, sink_temp=tf * 0.80, device=device)
                res_t2_qp[lbl].append((rf["OCF_mbr"], rf["Delta_SwapGuard"], rf["MI_bits"]))

        # ---- TASK 3 ALL-4 SESSIONS (1 seed V1_Pro) ----
        Y_tr3, Y_te3 = [], []
        for s in range(4):
            tr, te = preprocess_train_and_test_same_session(ev_a[s, :, :3], pre_a[s, :, :3], ev_a[s, :, 3:4], pre_a[s, :, 3:4])
            Y_tr3.append(tr); Y_te3.append(te[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_r[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        m3 = train_v1_encoder(img_9ch, Y_tr3, all_chars, W_3, U, B, epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True, sess_unit_mask=su_3, seed=4301, device=device)
        preds_3 = [predict_encoder_tta(m3, img_9ch, sess_idx=s, tta_shifts=True, device=device) for s in range(4)]
        del m3; torch.cuda.empty_cache()

        def srcs_t3(s_idx):
            same = Y_tr3[s_idx].mean(1).reshape(N_CHARS_TRAIN, D)
            oth = np.mean([Y_tr3[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s_idx], axis=0)
            return [preds_3[s_idx], same, oth]

        for alp in (0.30, 0.45, 0.55, 0.65, 0.75):
            sc = CalibratedWhitenedScorer(alpha=alp).fit_basis(res_3, np.mean(preds_3, axis=0))
            V_ss = [sc.estimate_trial_var_from_block(Y_tr3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                Y_c = np.concatenate([Y_te3[cs] for cs in cal_ss], axis=0)
                sc_c = [np.concatenate([srcs_t3(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
                W_eb = fit_eb_weights(sc.W, Y_c, sc_c, ridge_w=100.0)
                sc.fit_calibration(Y_c, apply_eb_weights(sc.W, W_eb, sc_c), n_trials=1.0)
                t_c = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te3[cs], apply_eb_weights(sc.W, W_eb, srcs_t3(cs)), V_query=V_ss[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                ll_v = sc.score_ll(Y_te3[val_s], apply_eb_weights(sc.W, W_eb, srcs_t3(val_s)), V_query=V_ss[val_s], n_trials=1.0, kappa=0.5)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.85, device=device)
                res_t3.setdefault(alp, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

        print(f"[{mouse.upper()}] Finished all 3 tasks ({time.time()-t0:.1f}s)", flush=True)

    print("\n" + "=" * 96)
    print("ACTUAL V1_PRO CNN SCORER ALPHA SWEEP (ALL 3 TASKS, ZERO LEAKAGE + SWAPGUARD)")
    print("=" * 96)
    print("--- TASK 1 (unseen_340 + +/-12% drift, s3 & s4 x 2 mice) ---")
    for alp, rows in res_t1.items():
        o = [x[0] for x in rows]; d = [x[1] for x in rows]; m = [x[2] for x in rows]
        print(f"  alpha={alp:.2f}: OCF={np.mean(o):6.3f} | dSG={np.mean(d):+6.3f} | MI={np.mean(m):.3f}b | m1={np.mean(o[:2]):5.2f} m2={np.mean(o[2:]):5.2f}")
    print("--- TASK 2 (ALL-8 LOSO s1..s4 x 2 mice) ---")
    for alp, rows in res_t2.items():
        o = [x[0] for x in rows]; d = [x[1] for x in rows]; m = [x[2] for x in rows]
        print(f"  alpha={alp:.2f}: OCF={np.mean(o):6.3f} | dSG={np.mean(d):+6.3f} | MI={np.mean(m):.3f}b | m1={np.mean(o[:4]):5.2f} m2={np.mean(o[4:]):5.2f}")
    print("--- TASK 2 FANO-WEIGHTED GAIN-INV QUASI-POISSON (ALL-8 LOSO) ---")
    for lbl, rows in res_t2_qp.items():
        o = [x[0] for x in rows]; d = [x[1] for x in rows]; m = [x[2] for x in rows]
        print(f"  {lbl:16s}: OCF={np.mean(o):6.3f} | dSG={np.mean(d):+6.3f} | MI={np.mean(m):.3f}b | m1={np.mean(o[:4]):5.2f} m2={np.mean(o[4:]):5.2f}")
    print("--- TASK 3 (ALL-8 blocks s1..s4 x 2 mice) ---")
    for alp, rows in res_t3.items():
        o = [x[0] for x in rows]; d = [x[1] for x in rows]; m = [x[2] for x in rows]
        print(f"  alpha={alp:.2f}: OCF={np.mean(o):6.3f} | dSG={np.mean(d):+6.3f} | MI={np.mean(m):.3f}b | m1={np.mean(o[:4]):5.2f} m2={np.mean(o[4:]):5.2f}")
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
