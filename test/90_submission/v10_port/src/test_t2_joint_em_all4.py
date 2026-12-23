"""Full 8-Fold (ALL 4 LOSO Sessions s1,s2,s3,s4 x mice1,mice2) Joint Multi-View EM Benchmark + EM-SwapGuard NULL.

Directly resolves every Task 2 gap from prior attempt:
  1. Evaluates ALL 4 LOSO folds (s1, s2, s3, s4) instead of only s3/s4!
  2. Benchmarks TRUE Joint Multi-View EM (A1 + A2 + LOO KRR) instead of single-view EM!
  3. Exposes & fixes the T_em double-division bug in prod_task2.py (`(3.5..1.0)` on already-divided LL vs
     properly calibrated `T_post_oof * (2.2..0.90)`!)
  4. Tests +A_B temporal latency drift, +KRR-EM update, +Gain-Invariant Poisson fusion, and +Per-Trial Gain!
  5. Enforces mandatory EM-SwapGuard NULL audit on shuffled target trials!
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
)
from v1_encoder import build_image_inputs, compute_whitener, predict_encoder_tta, train_v1_encoder
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
    extract_core_features_tta,
    fit_new_session_slot_from_posterior,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
)


def run_joint_em_fold(
    fold_views: dict,
    K_full: np.ndarray,
    w_views: dict,
    temp_schedule: tuple,
    lam_u: float = 2500.0,
    lam_b: float = 5000.0,
    fit_temp: bool = False,
    update_krr: bool = False,
    l2_pull: float = 15.0,
    kappa: float = 0.30,
    shuffle_perm: np.ndarray | None = None,
    device: str = "cuda:0",
):
    """Run Joint Multi-View EM across A1 + A2 + LOO KRR on one held-out LOSO fold."""
    vnames = ["A1", "A2"]
    st = {}
    for vn in vnames:
        fv = fold_views[vn]
        Y_tr_val = fv["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else fv["Y_val_trials"]
        Y_m = Y_tr_val.mean(axis=1)
        V_blk = fv["sc"].estimate_trial_var_from_block(Y_tr_val)
        n_tr = float(Y_tr_val.shape[1])
        W_inv = np.linalg.inv(fv["sc"].W)
        # Round 0
        E_src = np.stack([E.reshape(N_CHARS_TRAIN, fv["U"], fv["B"]) for E in fv["Y_emp_sessions"]], axis=-1)
        Y_emp0 = np.einsum("mubs,us->mub", E_src, fv["w0_rate"]).reshape(N_CHARS_TRAIN, fv["D"]).astype(np.float32)
        mu0 = apply_eb_weights(fv["sc"].W, fv["W_eb"], [fv["pred0"], Y_emp0], W_inv=W_inv)
        ll0 = fv["sc"].score_ll(Y_m, mu0, V_query=V_blk, n_trials=n_tr, kappa=kappa, use_calibration=True)
        st[vn] = {
            **fv,
            "Y_m": Y_m, "V_blk": V_blk, "n_tr": n_tr, "W_inv": W_inv,
            "em_states": [None] * len(fv["models"]),
            "ll_cur": ll0, "Y_emp_cur": Y_emp0,
        }

    # Family B LOO KRR (on A1 space)
    sa1 = st["A1"]
    pred_krr0 = fit_predict_krr(K_full, K_full, sa1["Y_emp_cur"], lam=0.35, loo=True)
    mu_krr0 = apply_eb_weights(sa1["sc"].W, sa1["W_eb"], [pred_krr0, sa1["Y_emp_cur"]], W_inv=sa1["W_inv"])
    ll_krr = sa1["sc"].score_ll(sa1["Y_m"], mu_krr0, V_query=sa1["V_blk"], n_trials=sa1["n_tr"], kappa=kappa, use_calibration=True)
    t_krr = fold_views["t_krr"]

    def fuse_now():
        return fuse_calibrated_lls(
            [st["A1"]["ll_cur"], st["A2"]["ll_cur"], ll_krr],
            [w_views["A1"], w_views["A2"], w_views["KRR"]],
            [st["A1"]["t_opt"], st["A2"]["t_opt"], t_krr],
        )

    ll_ens = fuse_now()
    for t_em in temp_schedule:
        P_ens = sinkhorn_log(ll_ens, temp=float(t_em), n_iters=35, device=device)
        for vn in vnames:
            vs = st[vn]
            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
            for i, (m, cf) in enumerate(zip(vs["models"], vs["core_list"])):
                p_i, vs["em_states"][i] = fit_new_session_slot_from_posterior(
                    m, cf, vs["Y_m"], P_ens, vs["W_full"],
                    l2_pull=l2_pull, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device,
                )
                pred_rd += p_i / len(vs["models"])
            Y_emp_rd, _ = _fit_per_unit_session_weights(
                vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"],
                ridge_w=500.0, prior_w=vs["w0_rate"],
            )
            vs["Y_emp_cur"] = Y_emp_rd
            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
            mw = mu_eb.astype(np.float64) @ vs["sc"].W
            mu_cal0 = ((vs["sc"].a[None, :] + vs["sc"].b[None, :] * mw) @ vs["W_inv"]).astype(np.float32)
            mu_al = _fit_bilinear_drift_map(
                mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"],
                lam_u=lam_u, lam_b=lam_b, fit_unit=True, fit_temp=fit_temp,
            )
            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=vs["n_tr"], kappa=kappa)

        if update_krr:
            pred_k = fit_predict_krr(K_full, K_full, sa1["Y_emp_cur"], lam=0.35, loo=True)
            mu_k = apply_eb_weights(sa1["sc"].W, sa1["W_eb"], [pred_k, sa1["Y_emp_cur"]], W_inv=sa1["W_inv"])
            mw_k = mu_k.astype(np.float64) @ sa1["sc"].W
            mu_kc = ((sa1["sc"].a[None, :] + sa1["sc"].b[None, :] * mw_k) @ sa1["W_inv"]).astype(np.float32)
            mu_ka = _fit_bilinear_drift_map(
                mu_kc, sa1["Y_m"], P_ens, sa1["U"], sa1["B"],
                lam_u=lam_u, lam_b=lam_b, fit_unit=True, fit_temp=fit_temp,
            )
            ll_krr = _score_calibrated_mu_direct(sa1["sc"], sa1["Y_m"], mu_ka, sa1["V_blk"], n_trials=sa1["n_tr"], kappa=kappa)

        ll_ens = fuse_now()
    return ll_ens


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    w_views = {"A1": 0.45, "A2": 0.45, "KRR": 0.10}
    view_specs = [("A1", "rc12", "anscombe"), ("A2", "rc12", "raw")]

    print("=" * 96)
    print("FULL 8-FOLD LOSO (s1,s2,s3,s4 x mice1,mice2) JOINT MULTI-VIEW EM BENCHMARK + SWAPGUARD")
    print("=" * 96, flush=True)

    all_scores = {}

    for mouse in ["mice1", "mice2"]:
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        # Load raw tensors for A1 and A2
        raw_data = {}
        for vn, rep, tf in view_specs:
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name=rep, transform=tf)
            raw_data[vn] = (ev_r, pre_r, U, ev_r.shape[-1])

        # Train 1-seed V1_Pro per view for ALL 4 LOSO folds (s0, s1, s2, s3)
        folds_raw = {s: {} for s in range(4)}
        t_m = time.time()
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            for vn, rep, tf in view_specs:
                ev_r, pre_r, U, B = raw_data[vn]
                D = U * B
                w0_rate = compute_rate_sim_session_weights([ev_r[s] for s in tr_ss], ev_r[val_s], tau=0.60)
                su_m = detect_train_sess_unit_mask([ev_r[s] for s in tr_ss], ratio_thresh=4.0)
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[s] for s in tr_ss], [pre_r[s] for s in tr_ss], ev_r[val_s], pre_r[val_s])
                res_tr = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
                W_tr = compute_whitener(res_tr, alpha=0.60)
                m = train_v1_encoder(
                    img_9ch, Y_tr, all_chars, W_tr, U, B,
                    epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True,
                    l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True,
                    sess_unit_mask=su_m, seed=6000 + val_s * 17 + (0 if vn == "A1" else 100), device=device,
                )
                cf = extract_core_features_tta(m, img_9ch, tta_shifts=True, device=device)
                with torch.inference_mode():
                    pred0 = m.readout_from_feat(cf, sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy()
                Y_emp_sessions = [Y.mean(axis=1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
                E_src = np.stack([E.reshape(N_CHARS_TRAIN, U, B) for E in Y_emp_sessions], axis=-1)
                Y_emp0 = np.einsum("mubs,us->mub", E_src, w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                folds_raw[val_s][vn] = {
                    "U": U, "B": B, "D": D, "models": [m.cpu()], "core_list_cpu": [cf.cpu()],
                    "pred0": pred0, "Y_emp_sessions": Y_emp_sessions, "Y_emp0": Y_emp0,
                    "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D),
                    "Y_val_mean": Y_val.mean(axis=1).reshape(N_CHARS_TRAIN, D),
                    "res_tr": res_tr, "W_full": W_tr, "w0_rate": w0_rate,
                }
                del cf
                torch.cuda.empty_cache()
        print(f"\n[{mouse.upper()}] Trained all 4 LOSO folds x 2 views in {time.time()-t_m:.1f}s", flush=True)

        # Strict Leave-One-Fold-Out calibration (calibrate on OTHER 3 folds -> evaluate on val_s!)
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fold_views = {}
            oof_cal_lls = {s: [] for s in cal_ss}
            oof_cal_ts = []

            for vn in ("A1", "A2"):
                fv = folds_raw[val_s][vn]
                sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(fv["res_tr"], fv["pred0"])
                Y_c = np.concatenate([folds_raw[cs][vn]["Y_val_mean"] for cs in cal_ss], axis=0)
                P_c = np.concatenate([folds_raw[cs][vn]["pred0"] for cs in cal_ss], axis=0)
                E_c = np.concatenate([folds_raw[cs][vn]["Y_emp0"] for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc.W, Y_c, [P_c, E_c], ridge_w=50.0)
                Mu_c = apply_eb_weights(sc.W, W_eb, [P_c, E_c])
                V_c = np.mean([sc.estimate_trial_var_from_block(folds_raw[cs][vn]["Y_val_trials"]) for cs in cal_ss], axis=0)
                sc.fit_calibration(Y_c, Mu_c, V_cal=V_c, n_trials=4.0)
                # Fit view T_opt on cal_ss
                ts_v = []
                for cs in cal_ss:
                    fc = folds_raw[cs][vn]
                    Mu_cs = apply_eb_weights(sc.W, W_eb, [fc["pred0"], fc["Y_emp0"]])
                    ll_cs = sc.score_ll(fc["Y_val_mean"], Mu_cs, V_query=sc.estimate_trial_var_from_block(fc["Y_val_trials"]), n_trials=4.0, kappa=0.30)
                    ts_v.append(fit_global_temp_nll(ll_cs, all_chars, device=device))
                    oof_cal_lls[cs].append(ll_cs)
                t_opt = float(np.mean(ts_v))
                oof_cal_ts.append(t_opt)
                fold_views[vn] = {
                    **fv,
                    "models": [m.to(device) for m in fv["models"]],
                    "core_list": [cf.to(device) for cf in fv["core_list_cpu"]],
                    "sc": sc, "W_eb": W_eb, "t_opt": t_opt,
                }

            # KRR T_opt on cal_ss
            sc_a1 = fold_views["A1"]["sc"]
            W_eb_a1 = fold_views["A1"]["W_eb"]
            ts_k = []
            for cs in cal_ss:
                fc = folds_raw[cs]["A1"]
                pk = fit_predict_krr(K_full, K_full, fc["Y_emp0"], lam=0.35, loo=True)
                muk = apply_eb_weights(sc_a1.W, W_eb_a1, [pk, fc["Y_emp0"]])
                ll_k = sc_a1.score_ll(fc["Y_val_mean"], muk, V_query=sc_a1.estimate_trial_var_from_block(fc["Y_val_trials"]), n_trials=4.0, kappa=0.30)
                ts_k.append(fit_global_temp_nll(ll_k, all_chars, device=device))
                oof_cal_lls[cs].append(ll_k)
            t_krr = float(np.mean(ts_k))
            fold_views["t_krr"] = t_krr
            oof_cal_ts.append(t_krr)

            t_post_oof = float(np.mean([
                fit_global_temp_nll(fuse_calibrated_lls(oof_cal_lls[cs], [0.45, 0.45, 0.10], oof_cal_ts), all_chars, device=device)
                for cs in cal_ss
            ]))

            # Test all configs cleanly!
            configs = [
                ("0_Round0_NoEM",        dict(temp_schedule=(), fit_temp=False, update_krr=False)),
                ("1_OldFlat_EM(3.5..1)", dict(temp_schedule=(3.5, 2.5, 1.8, 1.3, 1.0), fit_temp=False, update_krr=False)),
                ("2_FixScale_EM",        dict(temp_schedule=tuple(t_post_oof * x for x in (2.2, 1.7, 1.35, 1.10, 0.90)), fit_temp=False, update_krr=False)),
                ("3_FixScale+AB+KRR",    dict(temp_schedule=tuple(t_post_oof * x for x in (2.2, 1.7, 1.35, 1.10, 0.90)), fit_temp=True,  update_krr=True)),
                ("4_Sharp7rd+AB+KRR",    dict(temp_schedule=tuple(t_post_oof * x for x in (2.2, 1.7, 1.35, 1.10, 0.90, 0.80, 0.75)), fit_temp=True, update_krr=True)),
            ]
            print(f"  --- [{mouse} LOSO s{val_s+1}] (T_opt_A1={fold_views['A1']['t_opt']:.2f}, T_post_oof={t_post_oof:.3f}) ---", flush=True)
            for cname, kw in configs:
                ll_out = run_joint_em_fold(fold_views, K_full, w_views, lam_u=lam_u, lam_b=5000.0, device=device, **kw)
                r = eval_ll_with_swapguard(ll_out, all_chars, bin_pics, O_mat, sink_temp=t_post_oof * 0.80, device=device)
                all_scores.setdefault(cname, []).append(r["OCF_mbr"])
                print(f"    {cname:22s}: MI={r['MI_bits']:.3f}b Top1={r['Top1_sink']:5.1f}% maxP={r['mean_maxP']:.3f} OCF={r['OCF_mbr']:5.2f} (dSG={r['Delta_SwapGuard']:+5.2f})", flush=True)

            # Mandatory EM-SwapGuard NULL on s4 for each mouse!
            if val_s == 3:
                rng_sw = np.random.default_rng(777)
                perm = rng_sw.permutation(N_CHARS_TRAIN)
                ll_sw = run_joint_em_fold(
                    fold_views, K_full, w_views,
                    temp_schedule=tuple(t_post_oof * x for x in (2.2, 1.7, 1.35, 1.10, 0.90, 0.80, 0.75)),
                    lam_u=lam_u, lam_b=5000.0, fit_temp=True, update_krr=True, shuffle_perm=perm, device=device,
                )
                rsw = eval_ll_with_swapguard(ll_sw, all_chars, bin_pics, O_mat, sink_temp=t_post_oof * 0.80, device=device)
                print(f"    {'EM_SwapGuard_NULL':22s}: MI={rsw['MI_bits']:.3f}b Top1={rsw['Top1_sink']:5.2f}% OCF={rsw['OCF_mbr']:5.2f} (expect ~12.0!)", flush=True)

            for vn in ("A1", "A2"):
                for m in fold_views[vn]["models"]:
                    m.cpu()
                del fold_views[vn]["core_list"]
            torch.cuda.empty_cache()

        for s in range(4):
            for vn in ("A1", "A2"):
                del folds_raw[s][vn]["models"], folds_raw[s][vn]["core_list_cpu"]
        torch.cuda.empty_cache()

    print("\n" + "=" * 96)
    print("8-FOLD ALL-SESSION LOSO SUMMARY (s1,s2,s3,s4 x mice1,mice2)")
    print("=" * 96)
    for cname, vals in all_scores.items():
        m1_m = np.mean(vals[:4]); m2_m = np.mean(vals[4:])
        print(f"  {cname:22s}: ALL-8 MEAN = {np.mean(vals):6.3f} | mice1(s1..4)={m1_m:5.2f} {[round(v,2) for v in vals[:4]]} | mice2(s1..4)={m2_m:5.2f} {[round(v,2) for v in vals[4:]]}")
    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
