"""Stage 1B Production Trainer: Family A5 (`V1PyramidSEEncoder` 32x32+16x16 SE + rc12 pow75).

Trains and checkpoints to `/data/siclink/work/prod_v1/{mouse}/A5_v1pyramid_se_rc12_pow75/`:
  - 6 full-data seeds per mouse (all 4 sessions x 2,748 chars x 4 repeats)
  - Zero-leakage `calib_t1.npz` (unseen-340), `calib_t2.npz` (LOSO s3/s4), `calib_t3.npz` (rep=0..2 -> rep=3)
  - Exact zero-leakage `oof_T2_s3.npy`, `oof_T2_s4.npy`, `oof_T3_s3.npy`, `oof_T3_s4.npy`
Restartable per mouse/seed.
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
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from v1_encoder import build_image_inputs, compute_whitener
from v1_pyramid_se import V1PyramidSEEncoder, predict_pyramid_tta, train_v1_pyramid_se
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)


def save_pyramid_checkpoint(path: Path, model: V1PyramidSEEncoder):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_units": model.n_units,
        "n_bins": model.n_bins,
        "n_sessions": model.n_sessions,
        "in_ch": model.stage1[0].in_channels,
        "fine_ch": model.fine_ch,
        "core_ch": model.core_ch,
        "temp_rank": model.temp_rank,
        "fine_rank": model.fine_rank,
    }, path)


def load_pyramid_checkpoint(path: Path, device: str = "cuda:0") -> V1PyramidSEEncoder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V1PyramidSEEncoder(
        n_units=ck["n_units"], n_bins=ck["n_bins"], n_sessions=ck["n_sessions"],
        in_ch=ck["in_ch"], fine_ch=ck["fine_ch"], core_ch=ck["core_ch"],
        temp_rank=ck["temp_rank"], fine_rank=ck["fine_rank"],
    )
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device)


def main():
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    all_chars = np.arange(N_CHARS_TRAIN)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))
    n_full_seeds = 6

    for mouse in ["mice1", "mice2"]:
        out_dir = PROD_DIR / mouse / "A5_v1pyramid_se_rc12_pow75"
        done_flag = out_dir / "done_v3_4sess.json"
        if done_flag.exists():
            print(f"[SKIP] {mouse}/A5_v1pyramid_se_rc12_pow75 v3 4-sess already done!", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"\n{'='*90}\nTRAIN / 4-SESS CALIB FAMILY A5 (V1PyramidSE 32x32+16x16 + pow75): {mouse.upper()}\n{'='*90}", flush=True)

        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        su_mask_full = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
        np.save(out_dir / "sess_unit_mask.npy", su_mask_full)

        # 1) Full-data production models (6 seeds; reuse existing if present!)
        Y_full_list = []
        for s in range(4):
            tr_s, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])
            Y_full_list.append(tr_s)
        res_full = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_full_list], axis=0) * np.sqrt(4.0 / 3.0)
        W_full = compute_whitener(res_full, alpha=0.60)
        np.save(out_dir / "whitener_full.npy", W_full)

        t_f = time.time()
        n_tr_f = 0
        for sd in range(n_full_seeds):
            ckpt = out_dir / f"full_seed_{sd}.pt"
            if ckpt.exists():
                continue
            m = train_v1_pyramid_se(img_9ch, Y_full_list, all_chars, W_full, U, B, epochs=95, batch_size=64, sess_unit_mask=su_mask_full, seed=9100 + sd * 17, device=device)
            save_pyramid_checkpoint(ckpt, m)
            n_tr_f += 1
            del m; torch.cuda.empty_cache()
        print(f"  [{mouse}/A5] Full seeds: trained {n_tr_f}/{n_full_seeds} ({time.time()-t_f:.1f}s)", flush=True)

        # 2) Zero-leakage Task 1 unseen-340 calibrator (reuse if already built at alpha=0.30!)
        if (out_dir / "calib_t1.npz").exists() and (out_dir / "done.json").exists():
            old_m = json.loads((out_dir / "done.json").read_text())
            t1_ocf_val = float(old_m.get("T1_ocf", 0.0))
            t_opt_t1 = float(old_m.get("T_opt_t1_sess", 1.4))
            print(f"  [{mouse}/A5] Reused existing T1 Calib: OCF={t1_ocf_val:.2f} T_sess={t_opt_t1:.3f}", flush=True)
        else:
            Y_t1_list = []
            for s in range(4):
                tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
                arr = ev_s.copy(); arr[seen_idx] = tr_s
                Y_t1_list.append(arr)
            res_t1 = np.concatenate([(Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(axis=1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
            W_t1 = compute_whitener(res_t1, alpha=0.60)
            preds_t1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            for sd in range(2):
                m = train_v1_pyramid_se(img_9ch, Y_t1_list, seen_idx, W_t1, U, B, epochs=85, batch_size=64, sess_unit_mask=su_mask_full, seed=9200 + sd, device=device)
                for s in range(4):
                    preds_t1[s] += predict_pyramid_tta(m, img_9ch, sess_idx=s, tta_shifts=True, device=device) / 2.0
                del m; torch.cuda.empty_cache()
            sc_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
            ll_t1_uncal = sum(
                sc_t1.score_ll(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D).mean(1), preds_t1[s, unseen_idx],
                               V_query=sc_t1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)),
                               n_trials=4.0, use_calibration=False)
                for s in range(4)
            )
            r_t1 = eval_ll_with_swapguard(ll_t1_uncal, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device)
            t1_ocf_val = float(r_t1["OCF_mbr"])
            Y_un_cal = np.concatenate([Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)], axis=0)
            Mu_un_cal = np.concatenate([preds_t1[s, unseen_idx] for s in range(4)], axis=0)
            V_un_cal = np.mean([sc_t1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)], axis=0)
            sc_t1.fit_calibration(Y_un_cal, Mu_un_cal, V_cal=V_un_cal, n_trials=4.0)
            sc_t1_cv = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
            sc_t1_cv.fit_calibration(
                np.concatenate([Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in (0, 1)], axis=0),
                np.concatenate([preds_t1[s, unseen_idx] for s in (0, 1)], axis=0),
                V_cal=0.5 * (sc_t1_cv.estimate_trial_var_from_block(Y_t1_list[0][unseen_idx].reshape(len(unseen_idx), 4, D)) + sc_t1_cv.estimate_trial_var_from_block(Y_t1_list[1][unseen_idx].reshape(len(unseen_idx), 4, D))),
                n_trials=4.0,
            )
            t_opt_t1 = float(np.mean([
                fit_global_temp_nll(sc_t1_cv.score_ll(Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D), preds_t1[s, unseen_idx],
                                                      V_query=sc_t1_cv.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)),
                                                      n_trials=4.0, kappa=0.5, use_calibration=True), gt_340, device=device)
                for s in (2, 3)
            ]))
            save_scorer(out_dir / "calib_t1.npz", sc_t1, extra={"T_opt_sess": np.array(t_opt_t1, dtype=np.float64)})
            print(f"  [{mouse}/A5] T1 Calib: OCF={t1_ocf_val:.2f} T_sess={t_opt_t1:.3f}", flush=True)

        # 3) FULL 4-SESSION Zero-leakage Task 2 LOSO (s1..s4) calibrator + OOF LLs + saved LOSO models (alpha=0.45!)
        folds_t2 = {}
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            su_m2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
            res_2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            pred_2 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for sd in range(2):
                loso_ck = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
                if loso_ck.exists():
                    m = load_pyramid_checkpoint(loso_ck, device=device)
                else:
                    m = train_v1_pyramid_se(img_9ch, Y_tr_2, all_chars, W_2, U, B, epochs=90, batch_size=64, sess_unit_mask=su_m2, seed=9300 + val_s * 10 + sd, device=device)
                    save_pyramid_checkpoint(loso_ck, m)
                pred_2 += predict_pyramid_tta(m, img_9ch, sess_idx=None, tta_shifts=True, device=device) / 2.0
                del m; torch.cuda.empty_cache()
            E_src = np.stack([Y.mean(axis=1) for Y in Y_tr_2], axis=-1)
            Y_emp_w0 = np.einsum("mubs,us->mub", E_src, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            folds_t2[val_s] = {
                "Y_val_trials": Y_val_2.reshape(N_CHARS_TRAIN, 4, D),
                "Y_val_mean": Y_val_2.mean(axis=1).reshape(N_CHARS_TRAIN, D),
                "Y_emp_tr": Y_emp_w0,
                "pred": pred_2, "res": res_2, "W_tr": W_2,
            }
        t2_ts, t2_ocfs = [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fa = folds_t2[val_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["pred"])
            Y_c = np.concatenate([folds_t2[cs]["Y_val_mean"] for cs in cal_ss], axis=0)
            P_c = np.concatenate([folds_t2[cs]["pred"] for cs in cal_ss], axis=0)
            E_c = np.concatenate([folds_t2[cs]["Y_emp_tr"] for cs in cal_ss], axis=0)
            V_c = np.mean([sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]) for cs in cal_ss], axis=0)
            W_eb_cv = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
            sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb_cv, [P_c, E_c]), V_cal=V_c, n_trials=4.0)
            t_cal_fold = float(np.mean([
                fit_global_temp_nll(
                    sc_cv.score_ll(folds_t2[cs]["Y_val_mean"], apply_eb_weights(sc_cv.W, W_eb_cv, [folds_t2[cs]["pred"], folds_t2[cs]["Y_emp_tr"]]),
                                   V_query=sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]), n_trials=4.0, kappa=0.30),
                    all_chars, device=device,
                )
                for cs in cal_ss
            ]))
            Mu_val = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp_tr"]])
            ll_cv = sc_cv.score_ll(fa["Y_val_mean"], Mu_val, V_query=sc_cv.estimate_trial_var_from_block(fa["Y_val_trials"]), n_trials=4.0, kappa=0.30)
            t_cv = fit_global_temp_nll(ll_cv, all_chars, device=device)
            t2_ts.append(t_cv)
            r_cv = eval_ll_with_swapguard(ll_cv, all_chars, bin_pics, O_mat, sink_temp=t_cal_fold * 0.80, device=device)
            t2_ocfs.append(r_cv["OCF_mbr"])
            np.save(out_dir / f"oof_T2_s{val_s+1}_v3.npy", ll_cv)
            save_scorer(
                out_dir / f"loso_t2_calib_s{val_s+1}.npz", sc_cv,
                extra={"W_eb": W_eb_cv, "T_opt_cal": np.array(t_cal_fold, dtype=np.float64), "W_full_fold": fa["W_tr"]},
            )
            print(f"    [{mouse}/A5 LOSO T2 s{val_s+1} a=0.45] MI={r_cv['MI_bits']:.3f}b Top1={r_cv['Top1_sink']:.1f}% OCF={r_cv['OCF_mbr']:.2f} (dSG={r_cv['Delta_SwapGuard']:+.2f}) T_opt={t_cv:.3f}", flush=True)

        sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, np.mean([folds_t2[s]["pred"] for s in range(4)], axis=0))
        Y_c2 = np.concatenate([folds_t2[s]["Y_val_mean"] for s in range(4)], axis=0)
        P_c2 = np.concatenate([folds_t2[s]["pred"] for s in range(4)], axis=0)
        E_c2 = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in range(4)], axis=0)
        W_eb_t2 = fit_eb_weights(sc_t2.W, Y_c2, [P_c2, E_c2], ridge_w=50.0)
        V_c2 = np.mean([sc_t2.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in range(4)], axis=0)
        sc_t2.fit_calibration(Y_c2, apply_eb_weights(sc_t2.W, W_eb_t2, [P_c2, E_c2]), V_cal=V_c2, n_trials=4.0)
        t_opt_t2 = float(np.mean(t2_ts))
        save_scorer(out_dir / "calib_t2_v3.npz", sc_t2, extra={"W_eb": W_eb_t2, "T_opt": np.array(t_opt_t2, dtype=np.float64)})
        print(f"  [{mouse}/A5] T2 4-Sess Calib: ALL-4 LOSO OCF={np.mean(t2_ocfs):.2f} T_opt={t_opt_t2:.3f}", flush=True)

        # 4) FULL 4-SESSION Zero-leakage Task 3 rep=0..2 -> rep=3 calibrator + OOF LLs (alpha=0.45!)
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_mask_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        preds_3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for sd in range(2):
            m = train_v1_pyramid_se(img_9ch, Y_tr_3, all_chars, W_3, U, B, epochs=90, batch_size=64, sess_unit_mask=su_mask_3, seed=9400 + sd, device=device)
            for s in range(4):
                preds_3[s] += predict_pyramid_tta(m, img_9ch, sess_idx=s, tta_shifts=True, device=device) / 2.0
            del m; torch.cuda.empty_cache()

        def get_t3_srcs(s_idx: int):
            same_s = Y_tr_3[s_idx].mean(1).reshape(N_CHARS_TRAIN, D)
            oth_s = np.mean([Y_tr_3[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s_idx], axis=0)
            return [preds_3[s_idx], same_s, oth_s]

        sc3_base = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3.mean(axis=0))
        V_s3 = [sc3_base.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        t3_ts, t3_ocfs = [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc3_cv = CalibratedWhitenedScorer(alpha=0.45)
            sc3_cv.W = sc3_base.W.copy(); sc3_cv.V_base = sc3_base.V_base.copy()
            srcs_c = [np.concatenate([get_t3_srcs(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
            Y_c = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            W_eb_3cv = fit_eb_weights(sc3_cv.W, Y_c, srcs_c, ridge_w=100.0)
            sc3_cv.fit_calibration(Y_c, apply_eb_weights(sc3_cv.W, W_eb_3cv, srcs_c), n_trials=1.0)
            t_cal3 = float(np.mean([
                fit_global_temp_nll(sc3_cv.score_ll(Y_val_3[cs], apply_eb_weights(sc3_cv.W, W_eb_3cv, get_t3_srcs(cs)), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device)
                for cs in cal_ss
            ]))
            Mu_s = apply_eb_weights(sc3_cv.W, W_eb_3cv, get_t3_srcs(val_s))
            ll_s = sc3_cv.score_ll(Y_val_3[val_s], Mu_s, V_query=V_s3[val_s], n_trials=1.0, kappa=0.5, use_calibration=True)
            ts = fit_global_temp_nll(ll_s, all_chars, device=device)
            t3_ts.append(ts)
            r3 = eval_ll_with_swapguard(ll_s, all_chars, bin_pics, O_mat, sink_temp=t_cal3 * 0.85, device=device)
            t3_ocfs.append(r3["OCF_mbr"])
            np.save(out_dir / f"oof_T3_s{val_s+1}_v3.npy", ll_s)
            print(f"    [{mouse}/A5 T3 s{val_s+1} a=0.45] MI={r3['MI_bits']:.3f}b Top1={r3['Top1_sink']:.1f}% OCF={r3['OCF_mbr']:.2f} (dSG={r3['Delta_SwapGuard']:+.2f}) T_opt={ts:.3f}", flush=True)

        sc_t3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, preds_3.mean(axis=0))
        srcs_all = [np.concatenate([get_t3_srcs(s)[k] for s in range(4)], axis=0) for k in range(3)]
        Y_all3 = np.concatenate([Y_val_3[s] for s in range(4)], axis=0)
        W_eb_t3 = fit_eb_weights(sc_t3.W, Y_all3, srcs_all, ridge_w=100.0)
        sc_t3.fit_calibration(Y_all3, apply_eb_weights(sc_t3.W, W_eb_t3, srcs_all), n_trials=1.0)
        t_opt_t3 = float(np.mean(t3_ts))
        save_scorer(out_dir / "calib_t3_v3.npz", sc_t3, extra={"W_eb": W_eb_t3, "T_opt": np.array(t_opt_t3, dtype=np.float64)})
        print(f"  [{mouse}/A5] T3 4-Sess Calib: ALL-4 T3 OCF={np.mean(t3_ocfs):.2f} T_opt={t_opt_t3:.3f}", flush=True)

        meta = {
            "mouse": mouse, "n_full_seeds": n_full_seeds, "alpha_t2_t3": 0.45,
            "T1_ocf": t1_ocf_val, "T2_loso_all4_ocf": float(np.mean(t2_ocfs)), "T3_rep3_all4_ocf": float(np.mean(t3_ocfs)),
            "T_opt_t1_sess": t_opt_t1, "T_opt_t2": t_opt_t2, "T_opt_t3": t_opt_t3, "elapsed_s": float(time.time() - t0),
        }
        done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f">>> FINISHED v3 4-SESS {mouse}/A5 in {time.time()-t0:.1f}s | T1={meta['T1_ocf']:.2f} T2(all4)={meta['T2_loso_all4_ocf']:.2f} T3(all4)={meta['T3_rep3_all4_ocf']:.2f} <<<", flush=True)


if __name__ == "__main__":
    main()
