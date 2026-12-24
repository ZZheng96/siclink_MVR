"""T2-only production CNN view trainer producing byte-for-byte schema-compatible prod_v5 directories.

Formula, seeds, preprocessing, LOSO calibration and saved file names are taken verbatim from
prod_train_v5.train_cnn_view_v5 Part 1 (FULL) and Part 3 (LOSO T2); only T1/T3 CNN training blocks
are omitted (t1_shifts.npy / t3_shifts.npy are filled with coarse init_shifts solely as alignment
references for downstream KRR scripts). Checkpoints are cached per file, so reruns resume safely.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from v1_encoder import compute_whitener
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    load_o_dir_matrix,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)
from prod_train_v5 import V5_CNN_VIEWS, _train_one_model, _save_ckpt, _load_ckpt, ensure_init_shifts
from stn_v5 import PROD_V5_DIR, DifferentiableGabor, compute_shift_prox_weights, find_day_shift_v5, predict_stn_tta


def train_cnn_t2(mouse: str, vcfg: dict, raw_1ch: np.ndarray, bin_pics: np.ndarray, O_mat: np.ndarray, init_map: dict, device: str = "cuda:0", epochs_full=None, epochs_cal=None, batch_size: int = 64):
    vname = vcfg["name"]
    ep_f = int(epochs_full) if epochs_full is not None else vcfg["epochs_full"]
    ep_c = int(epochs_cal) if epochs_cal is not None else vcfg["epochs_cal"]
    out_dir = PROD_V5_DIR / mouse / vname
    done_flag = out_dir / "done_v5.json"
    if done_flag.exists():
        print(f"  [SKIP] {mouse}/{vname} already complete ({done_flag})", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    is_pyr = vcfg["is_pyramid"]
    gabor_mod = DifferentiableGabor(gabor_scales=vcfg["gabor_scales"]).to(device)
    print(f"\n{'='*96}\nT2-ONLY V5 SessionSTN_v2: {mouse.upper()} / {vname} (n_full={vcfg['n_full']}, n_t2={vcfg['n_t2']})\n{'='*96}", flush=True)

    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
    B = ev_raw.shape[-1]; D = U * B
    all_chars = np.arange(N_CHARS_TRAIN)
    su_mask_full = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
    np.save(out_dir / "sess_unit_mask.npy", su_mask_full)

    # ---- PART 1: FULL (identical to prod_train_v5) ----
    Y_full_list = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
    res_full = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full_list], axis=0) * np.sqrt(4.0 / 3.0)
    W_full = compute_whitener(res_full, alpha=0.60)
    np.save(out_dir / "whitener_full.npy", W_full)

    t_f = time.time()
    full_shs = []
    for sd in range(vcfg["n_full"]):
        ckpt_p = out_dir / f"full_seed_{sd}.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            full_shs.append(ck["sess_shifts"].astype(np.float32))
            continue
        m, sh = _train_one_model(vcfg, raw_1ch, Y_full_list, all_chars, W_full, init_map["full"], U, B, su_mask_full, gabor_mod, ep_f, 6000 + sd * 17, device, batch_size=batch_size)
        _save_ckpt(vcfg, ckpt_p, m, sh)
        full_shs.append(sh)
        del m; torch.cuda.empty_cache()
    full_sh_mean = np.mean(full_shs, axis=0).astype(np.float32)
    np.save(out_dir / "full_shifts.npy", full_sh_mean)
    # Coarse init shift placeholders for downstream scripts referencing t1/t3 alignment only
    np.save(out_dir / "t1_shifts.npy", np.asarray(init_map["t1"], dtype=np.float32))
    np.save(out_dir / "t3_shifts.npy", np.asarray(init_map["t3"], dtype=np.float32))
    print(f"  [{mouse}/{vname}] FULL done in {time.time()-t_f:.1f}s | shifts={np.round(full_sh_mean, 2).tolist()}", flush=True)

    # ---- PART 3: LOSO T2 (identical to prod_train_v5) ----
    t_c2 = time.time()
    folds_t2 = {}
    shift_sg_log = []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
        Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        su_m2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
        res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
        W_2 = compute_whitener(res_2, alpha=0.60)

        ms, sh_list = [], []
        for sd in range(vcfg["n_t2"]):
            loso_ck = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if loso_ck.exists():
                m, sh = _load_ckpt(vcfg, loso_ck, device)
            else:
                m, sh = _train_one_model(vcfg, raw_1ch, Y_tr_2, all_chars, W_2, init_map[f"t2_s{val_s+1}"], U, B, su_m2, gabor_mod, ep_c, 6200 + val_s * 10 + sd, device, batch_size=batch_size)
                _save_ckpt(vcfg, loso_ck, m, sh)
            ms.append(m); sh_list.append(sh)
        sh_tr = np.mean(sh_list, axis=0).astype(np.float32)

        Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); Y_m = Y_val_tr.mean(1)
        p_ref = predict_stn_tta(ms, raw_1ch, gabor_mod, 0.0, 0.0, tta=False, is_pyramid=is_pyr, batch_size=512, device=device)
        sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p_ref)
        V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
        inv_std_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
        dy_v, dx_v, sh_gain = find_day_shift_v5(ms, raw_1ch, gabor_mod, Y_m, sc_tmp.W, inv_std_tmp, b_cal=None, max_shift=7, is_pyramid=is_pyr, device=device)
        print(f"  [{mouse}/{vname} LOSO s{val_s+1}] found shift=({dy_v:+.1f},{dx_v:+.1f}) g={sh_gain:.4f} at {time.time()-t_c2:.1f}s", flush=True)

        pred_al = predict_stn_tta(ms, raw_1ch, gabor_mod, dy_v, dx_v, sess_idx=None, tta=True, is_pyramid=is_pyr, device=device)
        w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, (dy_v, dx_v), sigma_px=2.5)
        E_src = np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1)
        Y_emp_prox = np.einsum("mubs,us->mub", E_src, w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

        np.savez(
            out_dir / f"loso_t2_meta_s{val_s+1}.npz",
            tr_shifts=sh_tr, val_shift=np.array([dy_v, dx_v], dtype=np.float32),
            shift_gain=np.array(sh_gain, dtype=np.float32), w0_prox=w0_prox, pred_al=pred_al,
        )
        folds_t2[val_s] = {
            "Y_val_trials": Y_val_tr, "Y_val_mean": Y_m, "Y_emp_tr": Y_emp_prox,
            "pred": pred_al, "res": res_2, "W_tr": W_2, "sh_tr": sh_tr, "val_shift": (dy_v, dx_v),
        }
        del ms
        torch.cuda.empty_cache()

    t2_oof_ts, t2_oof_ts_g, t2_ocfs, t2_ocfs_g = [], [], [], []
    ll_t2_g_cache, sc_t2_fold_cache = {}, {}
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds_t2[val_s]
        sc_cv = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["pred"])
        W_inv = np.linalg.inv(sc_cv.W)
        Y_c = np.concatenate([folds_t2[cs]["Y_val_mean"] for cs in cal_ss], axis=0)
        P_c = np.concatenate([folds_t2[cs]["pred"] for cs in cal_ss], axis=0)
        E_c = np.concatenate([folds_t2[cs]["Y_emp_tr"] for cs in cal_ss], axis=0)
        V_c = np.mean([sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]) for cs in cal_ss], axis=0)
        W_eb_cv = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
        sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb_cv, [P_c, E_c], W_inv=W_inv), V_cal=V_c, n_trials=4.0)
        t_cal_fold = float(np.mean([
            fit_global_temp_nll(
                sc_cv.score_ll(folds_t2[cs]["Y_val_mean"], apply_eb_weights(sc_cv.W, W_eb_cv, [folds_t2[cs]["pred"], folds_t2[cs]["Y_emp_tr"]], W_inv=W_inv),
                               V_query=sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]), n_trials=4.0, kappa=0.30),
                all_chars, device=device,
            )
            for cs in cal_ss
        ]))
        V_val = sc_cv.estimate_trial_var_from_block(fa["Y_val_trials"])
        Mu_val = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp_tr"]], W_inv=W_inv)
        ll_cv = sc_cv.score_ll(fa["Y_val_mean"], Mu_val, V_query=V_val, n_trials=4.0, kappa=0.30)
        ll_cv_g = sum(sc_cv.score_ll(fa["Y_val_trials"][:, k], Mu_val, V_query=V_val, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
        ll_t2_g_cache[val_s] = ll_cv_g
        sc_t2_fold_cache[val_s] = (sc_cv, W_eb_cv, t_cal_fold, ll_cv)

    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        fa = folds_t2[val_s]
        sc_cv, W_eb_cv, t_cal_fold, ll_cv = sc_t2_fold_cache[val_s]
        ll_cv_g = ll_t2_g_cache[val_s]
        t_cv = fit_global_temp_nll(ll_cv, all_chars, device=device)
        t_cv_g = fit_global_temp_nll(ll_cv_g, all_chars, device=device)
        t_cal_g = float(np.mean([fit_global_temp_nll(ll_t2_g_cache[cs], all_chars, device=device) for cs in cal_ss]))
        t2_oof_ts.append(t_cv); t2_oof_ts_g.append(t_cv_g)
        r_cv = eval_ll_with_swapguard(ll_cv, all_chars, bin_pics, O_mat, sink_temp=t_cal_fold * 0.80, device=device)
        r_cvg = eval_ll_with_swapguard(ll_cv_g, all_chars, bin_pics, O_mat, sink_temp=t_cal_g * 0.80, device=device)
        t2_ocfs.append(r_cv["OCF_mbr"]); t2_ocfs_g.append(r_cvg["OCF_mbr"])
        np.save(out_dir / f"oof_T2_s{val_s+1}.npy", ll_cv)
        np.save(out_dir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_cv_g)
        save_scorer(out_dir / f"loso_t2_calib_s{val_s+1}.npz", sc_cv, extra={
            "W_eb": W_eb_cv, "T_opt_cal": np.array(t_cal_fold, dtype=np.float64),
            "T_opt_ptgain_cal": np.array(t_cal_g, dtype=np.float64),
            "W_full_fold": fa["W_tr"], "tr_shifts": fa["sh_tr"],
            "val_shift": np.array(fa["val_shift"], dtype=np.float32),
        })
        print(f"    [{mouse}/{vname} LOSO T2 s{val_s+1}] sh={fa['val_shift']} | OCF={r_cv['OCF_mbr']:5.2f} (+ptG={r_cvg['OCF_mbr']:5.2f}) dSG={r_cv['Delta_SwapGuard']:+5.2f} Top1={r_cv['Top1_sink']:.1f}%", flush=True)

    sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, np.mean([folds_t2[s]["pred"] for s in range(4)], axis=0))
    W_inv_t2 = np.linalg.inv(sc_t2.W)
    Y_c2 = np.concatenate([folds_t2[s]["Y_val_mean"] for s in range(4)], axis=0)
    P_c2 = np.concatenate([folds_t2[s]["pred"] for s in range(4)], axis=0)
    E_c2 = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in range(4)], axis=0)
    V_c2 = np.mean([sc_t2.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in range(4)], axis=0)
    W_eb_t2 = fit_eb_weights(sc_t2.W, Y_c2, [P_c2, E_c2], ridge_w=50.0)
    sc_t2.fit_calibration(Y_c2, apply_eb_weights(sc_t2.W, W_eb_t2, [P_c2, E_c2], W_inv=W_inv_t2), V_cal=V_c2, n_trials=4.0)
    save_scorer(out_dir / "calib_t2.npz", sc_t2, extra={"W_eb": W_eb_t2, "T_opt": np.array(float(np.mean(t2_oof_ts)), dtype=np.float64), "T_opt_ptgain": np.array(float(np.mean(t2_oof_ts_g)), dtype=np.float64)})

    meta = {
        "mouse": mouse, "view": vcfg, "t2_only": True,
        "T2_loso_all4_ocf": float(np.mean(t2_ocfs)), "T2_loso_all4_ptgain_ocf": float(np.mean(t2_ocfs_g)),
        "T_opt_t2": float(np.mean(t2_oof_ts)), "T_opt_t2_ptgain": float(np.mean(t2_oof_ts_g)),
        "full_shifts": full_sh_mean.tolist(), "shift_sg_log": shift_sg_log, "elapsed_s": float(time.time() - t0),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f">>> FINISHED T2 {mouse}/{vname} in {time.time()-t0:.1f}s | T2={meta['T2_loso_all4_ocf']:.2f} (+G={meta['T2_loso_all4_ptgain_ocf']:.2f}) <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    ap.add_argument("--views", nargs="+", default=[v["name"] for v in V5_CNN_VIEWS])
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--epochs-full", type=int, default=None)
    ap.add_argument("--epochs-cal", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(0.42, device=device)
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    view_map = {v["name"]: v for v in V5_CNN_VIEWS}
    for m in args.mice:
        init_map = ensure_init_shifts(m, pics_u8, device=device)
    if args.init_only:
        print("INIT SHIFTS ALL DONE", flush=True)
        return

    # O_mat is used ONLY for post-training eval_ll_with_swapguard reporting (never affects weights or LLs).
    # Use calibrated proxy here so CNN training runs in parallel with exact O_dir construction.
    O_mat = load_o_dir_matrix()
    for m in args.mice:
        init_map = ensure_init_shifts(m, pics_u8, device=device)
        for vn in args.views:
            train_cnn_t2(m, view_map[vn], raw_1ch, bin_pics, O_mat, init_map, device=device, epochs_full=args.epochs_full, epochs_cal=args.epochs_cal, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
