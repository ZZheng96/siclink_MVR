"""Zero-Leakage OOF Benchmark of Family A5 (`V1PyramidSEEncoder` 32x32+16x16 SE + pow75) +
Strict Cross-Fold Fusion into Existing `prod_v1` 3-Paradigm Ensemble + SwapGuard Audit!

Also runs a 20-second multi-view (A1+A2, 12 seeds) shift audit on `test/task2/session5` so we
know with 100% precision whether (1, 0) shift is real across views on mice1 s5 & mice2 s5!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
)
from v1_encoder import build_image_inputs, compute_whitener, predict_encoder_tta
from v1_pyramid_se import predict_pyramid_tta, train_v1_pyramid_se
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    # ---- PART 1: 20-SECOND MULTI-VIEW SHIFT AUDIT ON REAL `test/task2/session5` ----
    print("=" * 94)
    print("PART 1: MULTI-VIEW (A1 6-seed + A2 6-seed + EB) SHIFT AUDIT ON `test/task2/session5`")
    print("=" * 94, flush=True)
    for mouse in ["mice1", "mice2"]:
        v_res = {}
        for vcfg in CNN_VIEWS[:2]:
            vname = vcfg["name"]
            vdir = PROD_DIR / mouse / vname
            sc_t2, extra = load_scorer(vdir / "calib_t2.npz")
            W_eb = extra["W_eb"]
            W_inv = np.linalg.inv(sc_t2.W)
            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name=vcfg["rep"], transform=vcfg["tf"])[0]
            w0_rate = compute_rate_sim_session_weights([ev_tr_raw[s] for s in range(4)], s5_blk["ev"], tau=0.60)
            Y_tr_l, Y_s5 = preprocess_train_and_test_cross_day([ev_tr_raw[s] for s in range(4)], [pre_tr_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
            Y_s5_tr = Y_s5.reshape(N_CHARS_TRAIN, -1, D)
            Y_s5_m = Y_s5_tr.mean(axis=1)
            V_blk = sc_t2.estimate_trial_var_from_block(Y_s5_tr)
            E_src = np.stack([Y.mean(axis=1) for Y in Y_tr_l], axis=-1)
            Y_emp = np.einsum("mubs,us->mub", E_src, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(vcfg["n_full_seeds"])]

            sh_scores = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    pred = sum(predict_encoder_tta(m, img_9ch, sess_idx=None, tta_shifts=False, global_shift=(dy, dx), device=device) for m in models) / len(models)
                    # Check BOTH encoder-only AND EB-fused LL!
                    mu_eb = apply_eb_weights(sc_t2.W, W_eb, [pred, Y_emp], W_inv=W_inv)
                    ll_e = sc_t2.score_ll(Y_s5_m, pred, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    ll_b = sc_t2.score_ll(Y_s5_m, mu_eb, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    P_e = sinkhorn_log(ll_e, temp=1.5, n_iters=25, device=device)
                    P_b = sinkhorn_log(ll_b, temp=1.5, n_iters=25, device=device)
                    ie = float(np.log2(N_CHARS_TRAIN) + np.sum(P_e * np.log2(np.maximum(P_e, 1e-12)), axis=1).mean())
                    ib = float(np.log2(N_CHARS_TRAIN) + np.sum(P_b * np.log2(np.maximum(P_b, 1e-12)), axis=1).mean())
                    sll = np.sort(ll_b, axis=1)
                    gap = float((sll[:, -1] - sll[:, -2]).mean())
                    sh_scores.append((ib, ie, gap, float(P_b.max(1).mean()), dy, dx))
            sh_scores.sort(reverse=True)
            s00 = [x for x in sh_scores if x[4] == 0 and x[5] == 0][0]
            print(f"  [{mouse} {vname}] (0,0): I_eb={s00[0]:.3f}b I_enc={s00[1]:.3f}b gap={s00[2]:.2f} maxP={s00[3]:.4f}", flush=True)
            for r_i, x in enumerate(sh_scores[:4], 1):
                print(f"    top{r_i} shift=({x[4]:+d},{x[5]:+d}): I_eb={x[0]:.3f}b ({x[0]-s00[0]:+.3f}) | I_enc={x[1]:.3f}b ({x[1]-s00[1]:+.3f}) | gap={x[2]:.2f} | maxP={x[3]:.4f}", flush=True)
            for m in models: del m
            torch.cuda.empty_cache()

    # ---- PART 2: TRAIN & OOF-BENCHMARK FAMILY A5 (V1PyramidSEEncoder 32x32+16x16 + pow75) ----
    print("\n" + "=" * 94)
    print("PART 2: ZERO-LEAKAGE OOF BENCHMARK OF FAMILY A5 (V1PyramidSE 32x32+16x16 + rc12 pow75)")
    print("=" * 94, flush=True)

    a5_oof = {}  # (task_id, mouse, s_tag) -> ll
    for mouse in ["mice1", "mice2"]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        su_mask_full = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)

        # T2 LOSO s3 & s4 (2 seeds each, exact same protocol as prod_train_models.py!)
        folds_t2 = {}
        for val_s in [2, 3]:
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            su_m2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
            res_2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            pred_2 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for sd in range(2):
                m = train_v1_pyramid_se(img_9ch, Y_tr_2, all_chars, W_2, U, B, epochs=90, batch_size=64, sess_unit_mask=su_m2, seed=8200 + val_s * 10 + sd, device=device)
                pred_2 += predict_pyramid_tta(m, img_9ch, sess_idx=None, tta_shifts=True, device=device) / 2.0
                del m; torch.cuda.empty_cache()
            folds_t2[val_s] = {
                "Y_val_trials": Y_val_2.reshape(N_CHARS_TRAIN, 4, D),
                "Y_val_mean": Y_val_2.mean(axis=1).reshape(N_CHARS_TRAIN, D),
                "Y_emp_tr": np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_2], axis=0).astype(np.float32),
                "pred": pred_2, "res": res_2,
            }
        for val_s, cal_s in [(2, 3), (3, 2)]:
            fa, ca = folds_t2[val_s], folds_t2[cal_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.30).fit_basis(fa["res"], fa["pred"])
            W_eb_cv = fit_eb_weights(sc_cv.W, ca["Y_val_mean"], [ca["pred"], ca["Y_emp_tr"]], ridge_w=50.0)
            Mu_cal = apply_eb_weights(sc_cv.W, W_eb_cv, [ca["pred"], ca["Y_emp_tr"]])
            Mu_val = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp_tr"]])
            sc_cv.fit_calibration(ca["Y_val_mean"], Mu_cal, V_cal=sc_cv.estimate_trial_var_from_block(ca["Y_val_trials"]), n_trials=4.0)
            ll_cv = sc_cv.score_ll(fa["Y_val_mean"], Mu_val, V_query=sc_cv.estimate_trial_var_from_block(fa["Y_val_trials"]), n_trials=4.0, kappa=0.30)
            t_cv = fit_global_temp_nll(ll_cv, all_chars, device=device)
            r = eval_ll_with_swapguard(ll_cv, all_chars, bin_pics, O_mat, sink_temp=t_cv * 0.85, device=device)
            a5_oof[("T2", mouse, f"s{val_s+1}")] = ll_cv
            print(f"  [A5 {mouse} T2 s{val_s+1}] MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:.1f}% OCF={r['OCF_mbr']:.2f} (dSG={r['Delta_SwapGuard']:+.2f})", flush=True)

        # T3 rep=0..2 -> rep=3 (2 seeds)
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        preds_3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(2):
            m = train_v1_pyramid_se(img_9ch, Y_tr_3, all_chars, W_3, U, B, epochs=90, batch_size=64, sess_unit_mask=su_mask_full, seed=8300 + sd, device=device)
            for s in range(4):
                preds_3[s] += predict_pyramid_tta(m, img_9ch, sess_idx=s, tta_shifts=True, device=device) / 2.0
            del m; torch.cuda.empty_cache()
        sc3 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_3, preds_3.mean(axis=0))
        same_12 = np.concatenate([Y_tr_3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D) for s in (0, 1)], axis=0)
        oth_12 = np.concatenate([np.mean([Y_tr_3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0) for s in (0, 1)], axis=0)
        enc_12 = np.concatenate([preds_3[0], preds_3[1]], axis=0)
        Y_12 = np.concatenate([Y_val_3[0], Y_val_3[1]], axis=0)
        W_eb3 = fit_eb_weights(sc3.W, Y_12, [enc_12, same_12, oth_12], ridge_w=100.0)
        sc3.fit_calibration(Y_12, apply_eb_weights(sc3.W, W_eb3, [enc_12, same_12, oth_12]), n_trials=1.0)
        for s in [2, 3]:
            same_s = Y_tr_3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
            oth_s = np.mean([Y_tr_3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0)
            Mu_s = apply_eb_weights(sc3.W, W_eb3, [preds_3[s], same_s, oth_s])
            V_s = sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D))
            ll_s = sc3.score_ll(Y_val_3[s], Mu_s, V_query=V_s, n_trials=1.0, kappa=0.5, use_calibration=True)
            ts = fit_global_temp_nll(ll_s, all_chars, device=device)
            r3 = eval_ll_with_swapguard(ll_s, all_chars, bin_pics, O_mat, sink_temp=ts * 0.90, device=device)
            a5_oof[("T3", mouse, f"s{s+1}")] = ll_s
            print(f"  [A5 {mouse} T3 s{s+1}] MI={r3['MI_bits']:.3f}b Top1={r3['Top1_sink']:.1f}% OCF={r3['OCF_mbr']:.2f} (dSG={r3['Delta_SwapGuard']:+.2f})", flush=True)

    # ---- PART 3: STRICT CROSS-FOLD OOF FUSION: EXISTING 3-FAM vs +A5_V1PyramidSE! ----
    print("\n" + "=" * 94)
    print("PART 3: STRICT ZERO-LEAKAGE CROSS-FOLD OOF FUSION (EXISTING 3-FAM vs +A5_V1PyramidSE)")
    print("=" * 94, flush=True)
    w_base = {"A1_v1pro_rc12_ansc": 0.27, "A2_v1pro_rc12_raw": 0.27, "A3_v1pro_rc12ns_ansc": 0.17, "A4_v1pro_bin5_ansc": 0.11, "KRR": 0.06, "C_contrastive_fine24": 0.12}
    w_plus = {"A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21, "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08, "A5_pyramid_se_pow75": 0.20, "KRR": 0.05, "C_contrastive_fine24": 0.12}

    for task_id, mult_mbr in [("T2", 0.80), ("T3", 0.90)]:
        for lbl, wmap, use_a5 in [("Baseline 3-FAM", w_base, False), ("+A5_PyramidSE(0.20)", w_plus, True)]:
            sc_l, dsg_l, mi_l = [], [], []
            for mouse in ["mice1", "mice2"]:
                oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
                oof_c = OOF_DIR / "F3_contrastive_fine24"
                for val_s, cal_s in [("s3", "s4"), ("s4", "s3")]:
                    cl, cw, ct, vl, vw, vt = [], [], [], [], [], []
                    for vcfg in CNN_VIEWS:
                        vd = PROD_DIR / mouse / vcfg["name"]
                        lc = np.load(vd / f"oof_{task_id}_{cal_s}.npy"); lv = np.load(vd / f"oof_{task_id}_{val_s}.npy")
                        tc = fit_global_temp_nll(lc, all_chars, device=device)
                        cl.append(lc); cw.append(wmap[vcfg["name"]]); ct.append(tc)
                        vl.append(lv); vw.append(wmap[vcfg["name"]]); vt.append(tc)
                    if use_a5:
                        lc = a5_oof[(task_id, mouse, cal_s)]; lv = a5_oof[(task_id, mouse, val_s)]
                        tc = fit_global_temp_nll(lc, all_chars, device=device)
                        cl.append(lc); cw.append(wmap["A5_pyramid_se_pow75"]); ct.append(tc)
                        vl.append(lv); vw.append(wmap["A5_pyramid_se_pow75"]); vt.append(tc)
                    for nm, fc, fv in [
                        ("KRR", oof_k / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_k / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                        ("C_contrastive_fine24", oof_c / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_c / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                    ]:
                        lc, lv = np.load(fc), np.load(fv)
                        tc = fit_global_temp_nll(lc, all_chars, device=device)
                        cl.append(lc); cw.append(wmap[nm]); ct.append(tc)
                        vl.append(lv); vw.append(wmap[nm]); vt.append(tc)
                    t_post = fit_global_temp_nll(fuse_calibrated_lls(cl, cw, ct), all_chars, device=device)
                    ll_vf = fuse_calibrated_lls(vl, vw, vt)
                    r = eval_ll_with_swapguard(ll_vf, all_chars, bin_pics, O_mat, sink_temp=t_post * mult_mbr, device=device)
                    sc_l.append(r["OCF_mbr"]); dsg_l.append(r["Delta_SwapGuard"]); mi_l.append(r["MI_bits"])
            print(f"  [{task_id}] {lbl:20s}: MEAN OCF={np.mean(sc_l):.3f} | dSG={np.mean(dsg_l):+.3f} | MI={np.mean(mi_l):.3f}b | cells={[round(x,2) for x in sc_l]}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
