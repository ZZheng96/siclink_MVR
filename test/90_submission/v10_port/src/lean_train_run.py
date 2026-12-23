"""Clean, restartable SessionSTN lean training + blind inference + exact OCF CV.

Reproduces AlexBingo's A1-class V1 encoder recipe (Apache-2.0) on a single GPU budget:
- Full-fit models (all 4 sessions) for blind T2 & T3 inference.
- LOSO T2 models (leave-one-session-out) for zero-leakage T2 CV & blind calibration.
- T3 rep=0..2 -> rep=3 models for zero-leakage T3 CV & blind calibration.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    RAW_DIR,
    CalibratedWhitenedScorer,
    extract_trial_features,
    load_npz,
    load_train_pictures,
    load_mouse_train_tensors,
    mbr_select,
    sinkhorn_log,
)
from v1_encoder import compute_whitener
from prod_common import (
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    fit_global_temp_nll,
    fit_eb_weights,
    apply_eb_weights,
)
from stn_v5 import (
    DifferentiableGabor,
    find_day_shift_v5,
    predict_stn_tta,
    train_session_stn_v1pro,
)
from session_adapt import detect_train_sess_unit_mask
from ocf_helper import exact_ocf
from pair_ocf import score_pairs_exact

VIEWS = {
    "A1": dict(rep="rc12", tf="anscombe", gabor_scales=2, temp_rank=6, per_unit_temp=True, dilated_res=True, epochs=55, batch_size=128),
    "A2": dict(rep="rc12", tf="raw", gabor_scales=2, temp_rank=6, per_unit_temp=False, dilated_res=True, epochs=55, batch_size=128),
}


def shift_prox_weights(sh_tr: np.ndarray, val_shift: tuple, sigma_px: float = 2.5) -> np.ndarray:
    sh = np.asarray(sh_tr, dtype=np.float64).reshape(-1, 2)
    v = np.asarray(val_shift, dtype=np.float64).reshape(1, 2)
    d2 = ((sh - v) ** 2).sum(1)
    w = np.exp(-0.5 * d2 / (sigma_px ** 2))
    return (w / max(w.sum(), 1e-12)).astype(np.float32)


def train_model_cached(vcfg, raw_1ch, Y_list, all_chars, W, U, B, su_mask, gabor_mod, ckpt_path: Path, seed: int):
    if ckpt_path.exists():
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = obj["model"]
        sh = obj["sh"]
        model.to("cuda").eval()
        print(f"  [cache] {ckpt_path.name}", flush=True)
        return model, sh
    t0 = time.time()
    model, sh = train_session_stn_v1pro(
        raw_1ch, Y_list, all_chars, W, np.zeros((len(Y_list), 2), np.float32), U, B, su_mask, gabor_mod,
        temp_rank=vcfg["temp_rank"], per_unit_temp=vcfg["per_unit_temp"], dilated_res=vcfg["dilated_res"],
        epochs=vcfg["epochs"], batch_size=vcfg["batch_size"], lr=3e-3, seed=seed, device="cuda",
    )
    torch.save({"model": model.cpu(), "sh": sh}, ckpt_path)
    model.to("cuda").eval()
    print(f"  [trained] {ckpt_path.name} in {time.time() - t0:.1f}s sh={np.round(sh, 2).tolist()}", flush=True)
    return model, sh


def load_test_trials(mouse: str, task: str, session: int, U: int, rep_name: str, tf: str):
    d = load_npz(f"test/{task}/{mouse}/session{session}.npz")
    ev, pre = extract_trial_features(d, U, rep_name=rep_name, transform=tf)
    gp = d["group_ptr"]
    ns = len(gp) - 1
    nr = int(gp[1] - gp[0])
    return ev.reshape(ns, nr, U, -1).astype(np.float32), pre.reshape(ns, nr, U, 2).astype(np.float32), d["sample_ids"].astype(str)


def eval_rules_exact(ll_list: list[np.ndarray], gt_list: list[np.ndarray], bin_pics: np.ndarray, O_proxy: np.ndarray) -> dict:
    modes = ("argmax", "sk_argmax_tau1.0", "sk_argmax_tau2.0", "mbr_tau1.0", "mbr_tau2.0")
    res = {}
    for mode in modes:
        preds = []
        for ll in ll_list:
            if mode == "argmax":
                p = ll.argmax(1)
            elif mode.startswith("sk_argmax"):
                tau = float(mode.split("tau")[1])
                p = sinkhorn_log(ll, temp=tau, n_iters=40).argmax(1)
            else:
                tau = float(mode.split("tau")[1])
                P = sinkhorn_log(ll, temp=tau, n_iters=40)
                p = mbr_select(P, O_proxy)
            preds.append(p)
        pred_cat = np.concatenate(preds, 0)
        gt_cat = np.concatenate(gt_list, 0)
        s = score_pairs_exact(pred_cat, gt_cat)
        res[mode] = round(float(s.mean()), 4)
    return res


def run_view(vname: str, out_root: Path, mice: tuple = ("mice1", "mice2")):
    vcfg = VIEWS[vname]
    pics, bin_pics = load_train_pictures()
    bin_pics = np.asarray(bin_pics, dtype=np.float32)
    raw_1ch = bin_pics[:, None].astype(np.float32)
    O_proxy = np.load(r"D:\data\siclink\work\cache\ocf_fast_proxy_2748.npy")
    out_dir = out_root / vname
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    gabor_mod = DifferentiableGabor(gabor_scales=vcfg["gabor_scales"]).to(device).eval()
    all_chars = np.arange(len(bin_pics))
    N = len(bin_pics)
    summary = {"view": vname, "cv_t2": {}, "cv_t3": {}}

    for mouse in mice:
        t_mouse = time.time()
        print(f"\n================ {vname} / {mouse} ================", flush=True)
        mdir = out_dir / mouse
        mdir.mkdir(exist_ok=True)
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, vcfg["rep"], vcfg["tf"])
        ev_raw = np.asarray(ev_raw, dtype=np.float32)
        pre_raw = np.asarray(pre_raw, dtype=np.float32)
        B = ev_raw.shape[-1]
        D = U * B
        su_mask = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)

        # ---- 1. FULL-FIT (4 sessions, 4 reps) ----
        Y_full_list, V_full_list = [], []
        for s in range(4):
            tr4, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])
            Y_full_list.append(np.asarray(tr4, dtype=np.float32))
            # residual variance per eigen-dir approx from repeat residuals
        res_full = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full_list], axis=0) * np.sqrt(4.0 / 3.0)
        W_full = compute_whitener(res_full, alpha=0.60)
        full_models, full_shs = [], []
        for k in range(1):
            m, sh = train_model_cached(vcfg, raw_1ch, Y_full_list, all_chars, W_full, U, B, su_mask, gabor_mod,
                                       mdir / f"full_seed_{k}.pt", 6000 + k * 17)
            full_models.append(m)
            full_shs.append(sh)

        # ---- 2. T2 LOSO CV ----
        t2_folds = [2, 3]
        folds_t2 = {}
        for val_s in t2_folds:
            fcache = mdir / f"fold_t2_s{val_s + 1}_cache.npz"
            if fcache.exists():
                with np.load(fcache) as zf:
                    folds_t2[val_s] = {k: zf[k] for k in zf.files}
                print(f"  [fold cache] {fcache.name}", flush=True)
                continue
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr_list, Y_val_2 = preprocess_train_and_test_cross_day(
                [ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s]
            )
            Y_tr_list = [np.asarray(x, dtype=np.float32) for x in Y_tr_list]
            Y_val_2 = np.asarray(Y_val_2, dtype=np.float32)
            Y_val_tr = Y_val_2.reshape(N, 4, D)
            Y_m = Y_val_tr.mean(axis=1)
            res_2 = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, D) for x in Y_tr_list], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            su_mask_tr = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
            m, sh_tr = train_model_cached(vcfg, raw_1ch, Y_tr_list, all_chars, W_2, U, B, su_mask_tr, gabor_mod,
                                          mdir / f"t2_loso_seed_0_s{val_s + 1}.pt", 7000 + val_s * 13)
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, predict_stn_tta([m], raw_1ch, gabor_mod, sh_tr[0][0], sh_tr[0][1], sess_idx=0, tta=False))
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            inv_std_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
            dy_v, dx_v, _ = find_day_shift_v5([m], raw_1ch, gabor_mod, Y_m, sc_tmp.W, inv_std_tmp, b_cal=None, max_shift=7, n_null=3, device=device)[:3]
            print(f"  [T2 LOSO s{val_s + 1}] found shift=({dy_v:.2f}, {dx_v:.2f})", flush=True)
            pred_al = predict_stn_tta([m], raw_1ch, gabor_mod, dy_v, dx_v, sess_idx=None, tta=True)
            E_src = np.stack([Y_tr_list[i].mean(1) for i in range(len(tr_ss))], axis=-1)
            sh_w = np.exp(-0.5 * ((sh_tr[:, 0] - dy_v) ** 2 + (sh_tr[:, 1] - dx_v) ** 2) / (2.5 ** 2)).astype(np.float32)
            Y_emp_prox = (E_src * sh_w[None, None, None, :]).sum(-1).reshape(N, D).astype(np.float32)
            folds_t2[val_s] = dict(Y_val_trials=Y_val_tr, Y_val_mean=Y_m, Y_emp_tr=Y_emp_prox, pred=pred_al, res=res_2, dy_v=np.array(dy_v), dx_v=np.array(dx_v))
            np.savez(fcache, **folds_t2[val_s])

        oof_t2_std, oof_t2_ptg = [], []
        for val_s in t2_folds:
            cal_ss = [s for s in t2_folds if s != val_s]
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
                fit_global_temp_nll(sc_cv.score_ll(folds_t2[cs]["Y_val_mean"],
                    apply_eb_weights(sc_cv.W, W_eb_cv, [folds_t2[cs]["pred"], folds_t2[cs]["Y_emp_tr"]], W_inv=W_inv),
                    V_query=sc_cv.estimate_trial_var_from_block(folds_t2[cs]["Y_val_trials"]), n_trials=4.0, kappa=0.30), all_chars, device=device)
                for cs in cal_ss
            ]))
            V_val = sc_cv.estimate_trial_var_from_block(fa["Y_val_trials"])
            Mu_val = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp_tr"]], W_inv=W_inv)
            ll_cv = sc_cv.score_ll(fa["Y_val_mean"], Mu_val, V_query=V_val, n_trials=4.0, kappa=0.30)
            ll_cv_g = sum(sc_cv.score_ll(fa["Y_val_trials"][:, k], Mu_val, V_query=V_val, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
            t_cv = fit_global_temp_nll(ll_cv, all_chars, device=device)
            t_cv_g = fit_global_temp_nll(ll_cv_g, all_chars, device=device)
            oof_t2_std.append((ll_cv / t_cv).astype(np.float32))
            oof_t2_ptg.append((ll_cv_g / t_cv_g).astype(np.float32))
            np.save(mdir / f"oof_T2_s{val_s + 1}.npy", (ll_cv / t_cal_fold).astype(np.float32))
            np.save(mdir / f"oof_T2_ptg_s{val_s + 1}.npy", (ll_cv_g / t_cal_fold).astype(np.float32))
            print(f"  [T2 LOSO s{val_s + 1}] t_cv={t_cv:.3f} t_cv_g={t_cv_g:.3f}", flush=True)

        gt_t2 = [np.arange(N) for _ in t2_folds]
        summary["cv_t2"][f"{mouse}_std"] = eval_rules_exact(oof_t2_std, gt_t2, bin_pics, O_proxy)
        summary["cv_t2"][f"{mouse}_ptg"] = eval_rules_exact(oof_t2_ptg, gt_t2, bin_pics, O_proxy)
        print(f"[CV T2 {vname} {mouse}] std={summary['cv_t2'][f'{mouse}_std']} ptg={summary['cv_t2'][f'{mouse}_ptg']}", flush=True)

        # Blind T2 calibrator on OOF folds
        sc_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(np.concatenate([folds_t2[s]["res"] for s in t2_folds], 0),
                                                             np.concatenate([folds_t2[s]["pred"] for s in t2_folds], 0))
        W_inv_b = np.linalg.inv(sc_b.W)
        Y_all = np.concatenate([folds_t2[s]["Y_val_mean"] for s in t2_folds], 0)
        P_all = np.concatenate([folds_t2[s]["pred"] for s in t2_folds], 0)
        E_all = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in t2_folds], 0)
        V_all = np.mean([sc_b.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in t2_folds], 0)
        W_eb_b = fit_eb_weights(sc_b.W, Y_all, [P_all, E_all], ridge_w=50.0)
        sc_b.fit_calibration(Y_all, apply_eb_weights(sc_b.W, W_eb_b, [P_all, E_all], W_inv=W_inv_b), V_cal=V_all, n_trials=4.0)
        # Note: oof_t2_std already divided by t_cv -> T_opt on scaled LL is ~1; compute true T_opt on raw LLs instead
        t_opt_raw = []
        for val_s in t2_folds:
            fa = folds_t2[val_s]
            ll_raw = sc_b.score_ll(fa["Y_val_mean"], apply_eb_weights(sc_b.W, W_eb_b, [fa["pred"], fa["Y_emp_tr"]], W_inv=W_inv_b), V_query=V_all, n_trials=4.0, kappa=0.30)
            t_opt_raw.append(fit_global_temp_nll(ll_raw, all_chars, device=device))
        T_opt_b = float(np.mean(t_opt_raw))

        ev5, pre5, sids5 = load_test_trials(mouse, "task2", 5, U, vcfg["rep"], vcfg["tf"])
        Y_tr_b, Y_te5 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], ev5, pre5)
        Y_tr_b = [np.asarray(x, dtype=np.float32) for x in Y_tr_b]
        Y_te5 = np.asarray(Y_te5, dtype=np.float32).reshape(N, 4, D)
        Y_m5 = Y_te5.mean(axis=1)
        w_rate = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, D) for x in Y_tr_b], 0)
        res_b = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, D) for x in Y_tr_b], axis=0)
        V5_pre = sc_b.estimate_trial_var_from_block(Y_te5.reshape(N, 4, D))
        inv_std5 = 1.0 / np.sqrt(np.maximum(V5_pre / 4.0, 1e-5))
        sh_f0 = full_shs[0]
        dy5, dx5, _ = find_day_shift_v5(full_models, raw_1ch, gabor_mod, Y_m5, sc_b.W, inv_std5, b_cal=None, max_shift=7, n_null=3, device=device)[:3]
        pred5 = predict_stn_tta(full_models, raw_1ch, gabor_mod, dy5, dx5, sess_idx=None, tta=True)
        sh_w5 = np.exp(-0.5 * ((sh_f0[:, 0] - dy5) ** 2 + (sh_f0[:, 1] - dx5) ** 2) / (2.5 ** 2)).astype(np.float32)
        E_src5 = np.stack([Y_tr_b[s].mean(1) for s in range(4)], axis=-1)
        Y_emp5 = (E_src5 * sh_w5[None, None, None, :]).sum(-1).reshape(N, D).astype(np.float32)
        Mu5 = apply_eb_weights(sc_b.W, W_eb_b, [pred5, Y_emp5], W_inv=W_inv_b)
        V5 = sc_b.estimate_trial_var_from_block(Y_te5.reshape(N, 4, D))
        ll5_std = sc_b.score_ll(Y_m5, Mu5, V_query=V5, n_trials=4.0, kappa=0.30) / T_opt_b
        ll5_ptg = sum(sc_b.score_ll(Y_te5.reshape(N, 4, D)[:, k], Mu5, V_query=V5, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4)) / T_opt_b
        np.savez(mdir / "blind_t2.npz", ll_std=ll5_std.astype(np.float32), ll_ptg=ll5_ptg.astype(np.float32),
                 sample_ids=sids5, dy5=np.array(dy5), dx5=np.array(dx5))
        print(f"  [blind T2] shift=({dy5:.2f},{dx5:.2f}) saved", flush=True)

        # ---- 3. T3 rep=0..2 -> rep=3 OOF + blind T3 ----
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(np.asarray(tr3, dtype=np.float32))
            Y_val_3.append(np.asarray(te1[:, 0].reshape(N, D), dtype=np.float32))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        m3_list, sh3_list = [], []
        for k in range(1):
            m, sh = train_model_cached(vcfg, raw_1ch, Y_tr_3, all_chars, W_3, U, B, su_mask, gabor_mod,
                                       mdir / f"t3_cal_seed_{k}.pt", 8000 + k * 23)
            m3_list.append(m)
            sh3_list.append(sh)
        # average learned session shifts across seeds
        sh3_mean = np.mean(sh3_list, axis=0)
        preds_3 = np.zeros((4, N, D), dtype=np.float32)
        for s_idx in range(4):
            preds_3[s_idx] = predict_stn_tta(m3_list, raw_1ch, gabor_mod, sh3_mean[s_idx][0], sh3_mean[s_idx][1],
                                             sess_idx=s_idx, tta=True)
        sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3.mean(0))
        W_inv3 = np.linalg.inv(sc3_b.W)
        V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N, 3, D)) for s in range(4)]

        def get_t3_srcs(s_idx, sh_ref, pred_ref, y_tr_ref):
            same_s = y_tr_ref[s_idx].mean(1).reshape(N, D)
            oths = [o for o in range(4) if o != s_idx]
            ds = np.sqrt((sh_ref[oths, 0] - sh_ref[s_idx, 0]) ** 2 + (sh_ref[oths, 1] - sh_ref[s_idx, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= max(wp.sum(), 1e-8)
            oth_s = sum(wp[k] * y_tr_ref[os].mean(1).reshape(N, D) for k, os in enumerate(oths))
            return [pred_ref[s_idx], same_s, oth_s]

        oof_t3_ll, t3_ts = [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv3 = CalibratedWhitenedScorer(alpha=0.45); sc_cv3.W = sc3_b.W.copy(); sc_cv3.V_base = sc3_b.V_base.copy()
            srcs_c = [np.concatenate([get_t3_srcs(cs, sh3_mean, preds_3, Y_tr_3)[k] for cs in cal_ss], axis=0) for k in range(3)]
            Y_c = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            W_eb3 = fit_eb_weights(sc_cv3.W, Y_c, srcs_c, ridge_w=100.0)
            sc_cv3.fit_calibration(Y_c, apply_eb_weights(sc_cv3.W, W_eb3, srcs_c, W_inv=W_inv3), n_trials=1.0)
            t_cal3 = float(np.mean([fit_global_temp_nll(sc_cv3.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv3.W, W_eb3, get_t3_srcs(cs, sh3_mean, preds_3, Y_tr_3), W_inv=W_inv3), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
            ll_s = sc_cv3.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv3.W, W_eb3, get_t3_srcs(val_s, sh3_mean, preds_3, Y_tr_3), W_inv=W_inv3), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
            ts = fit_global_temp_nll(ll_s, all_chars, device=device)
            t3_ts.append(ts)
            oof_t3_ll.append((ll_s / ts).astype(np.float32))
            np.save(mdir / f"oof_T3_s{val_s + 1}.npy", (ll_s / t_cal3).astype(np.float32))
        summary["cv_t3"][mouse] = eval_rules_exact(oof_t3_ll, [np.arange(N) for _ in range(4)], bin_pics, O_proxy)
        T_opt_t3 = float(np.mean(t3_ts))
        print(f"[CV T3 {vname} {mouse}] {summary['cv_t3'][mouse]} T_opt={T_opt_t3:.3f}", flush=True)

        # Blind T3 scorer fitted on all 4 OOF sessions
        srcs_all = [np.concatenate([get_t3_srcs(s, sh3_mean, preds_3, Y_tr_3)[k] for s in range(4)], axis=0) for k in range(3)]
        Y_all3 = np.concatenate(Y_val_3, axis=0)
        W_eb_t3 = fit_eb_weights(sc3_b.W, Y_all3, srcs_all, ridge_w=100.0)
        sc_t3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3.mean(0))
        sc_t3.fit_calibration(Y_all3, apply_eb_weights(sc_t3.W, W_eb_t3, srcs_all), n_trials=1.0)
        V_t3_b = np.mean(V_s3, axis=0)

        for s_idx in range(4):
            sess_num = s_idx + 1
            ev_te, pre_te, sids_t3 = load_test_trials(mouse, "task3", sess_num, U, vcfg["rep"], vcfg["tf"])
            tr4_full, te4_full = preprocess_train_and_test_same_session(ev_raw[s_idx], pre_raw[s_idx], ev_te, pre_te)
            same_full = np.asarray(tr4_full, dtype=np.float32).mean(1).reshape(N, D)
            q_t3 = np.asarray(te4_full, dtype=np.float32)[:, 0].reshape(N, D)
            pf = predict_stn_tta(full_models, raw_1ch, gabor_mod, full_shs[0][s_idx][0], full_shs[0][s_idx][1],
                                 sess_idx=s_idx, tta=True)
            # use average shift of full models (sh_f average)
            sh_f_mean = np.mean(full_shs, axis=0)
            pf = predict_stn_tta(full_models, raw_1ch, gabor_mod, sh_f_mean[s_idx][0], sh_f_mean[s_idx][1],
                                 sess_idx=s_idx, tta=True)
            oths = [o for o in range(4) if o != s_idx]
            ds = np.sqrt((sh_f_mean[oths, 0] - sh_f_mean[s_idx, 0]) ** 2 + (sh_f_mean[oths, 1] - sh_f_mean[s_idx, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= max(wp.sum(), 1e-8)
            # other-session full templates (using Y_full_list which is preprocessed similarly)
            oth_full = sum(wp[k] * Y_full_list[os].mean(1).reshape(N, D) for k, os in enumerate(oths))
            Mu_t3 = apply_eb_weights(sc_t3.W, W_eb_t3, [pf, same_full, oth_full])
            ll_t3 = sc_t3.score_ll(q_t3, Mu_t3, V_query=V_t3_b, n_trials=1.0, kappa=0.5) / T_opt_t3
            np.savez(mdir / f"blind_t3_s{sess_num}.npz", ll=ll_t3.astype(np.float32), sample_ids=sids_t3)

        print(f"{vname}/{mouse} finished in {time.time() - t_mouse:.1f}s", flush=True)
        (out_dir / f"cv_summary_{mouse}.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "view"}, indent=2), encoding="utf-8")

    (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VIEW {vname} ALL DONE", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", default=["A1"])
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    args = ap.parse_args()
    out_root = Path(r"D:\data\siclink\work\lean_run")
    out_root.mkdir(parents=True, exist_ok=True)
    for vn in args.views:
        run_view(vn, out_root, mice=tuple(args.mice))


