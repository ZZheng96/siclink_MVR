"""Validate Super-EM readout self-training on held-out sessions (exact OCF) and apply to blind session5."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import CalibratedWhitenedScorer, load_mouse_train_tensors, load_train_pictures, mbr_select, sinkhorn_log
from v1_encoder import compute_whitener
from prod_common import (
    preprocess_train_and_test_cross_day,
    fit_global_temp_nll,
    fit_eb_weights,
    apply_eb_weights,
)
from stn_v5 import (
    DifferentiableGabor,
    find_day_shift_v5,
    fit_v1pro_slot_c1b_em,
    extract_stn_core_features_tta,
    predict_stn_tta,
)
from session_adapt import _fit_per_unit_session_weights, _score_calibrated_mu_direct
from exp_r6_track1_t2_upgrades import fit_bilinear_with_A_U
from ocf_helper import exact_ocf


def mbr_fast(P: np.ndarray, O_proxy: np.ndarray) -> np.ndarray:
    # Fast GPU matmul over full candidate pool
    Pt = torch.as_tensor(P, dtype=torch.float32, device="cuda")
    Op = torch.as_tensor(O_proxy, dtype=torch.float32, device="cuda")
    return (Pt @ Op).argmax(1).cpu().numpy()


def score_modes(ll_blocks: list[np.ndarray], temps: list[float], bin_pics: np.ndarray, O_proxy: np.ndarray) -> dict:
    modes = ("argmax", "sk_tau1.0", "sk_tau2.0", "mbr_tau1.5")
    out = {}
    for m in modes:
        ps = []
        for ll, t in zip(ll_blocks, temps):
            z = ll / max(float(t), 1e-6)
            if m == "argmax":
                p = z.argmax(1)
            elif m.startswith("sk_tau"):
                tau = float(m.split("tau")[1])
                p = sinkhorn_log(z, temp=tau, n_iters=40).argmax(1)
            else:
                P = sinkhorn_log(z, temp=1.5, n_iters=40)
                p = mbr_fast(P, O_proxy)
            ps.append(p)
        pred = np.concatenate(ps, 0)
        gt = np.tile(np.arange(len(bin_pics)), len(ll_blocks))
        s = exact_ocf(bin_pics[pred], bin_pics[gt])
        out[m] = round(float(s.mean()), 4)
    return out


def run_t2_em(mouse: str, lean_dir: Path, out_dir: Path):
    device = "cuda"
    pics, bin_pics = load_train_pictures()
    bin_pics = np.asarray(bin_pics, dtype=np.float32)
    raw_1ch = bin_pics[:, None]
    O_proxy = np.load(r"D:\data\siclink\work\cache\ocf_fast_proxy_2748.npy")
    vname = "A1"
    rep_name, tf = "rc12", "anscombe"
    U = 134 if mouse == "mice1" else 78
    B = 12
    D = U * B
    N = len(bin_pics)
    lam_u = 2500.0 if mouse == "mice1" else 3500.0
    gabor_mod = DifferentiableGabor(gabor_scales=2).to(device).eval()

    ev_raw, pre_raw, _ = load_mouse_train_tensors(mouse, rep_name, tf)
    ev_raw = np.asarray(ev_raw, dtype=np.float32)
    pre_raw = np.asarray(pre_raw, dtype=np.float32)

    t2_folds = [2, 3]
    folds = {}
    models_loso = {}
    for val_s in t2_folds:
        tr_ss = [s for s in range(4) if s != val_s]
        Y_tr_list, Y_val_2 = preprocess_train_and_test_cross_day(
            [ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s]
        )
        Y_tr_list = [np.asarray(x, dtype=np.float32) for x in Y_tr_list]
        Y_val_2 = np.asarray(Y_val_2, dtype=np.float32)
        Y_val_tr = Y_val_2.reshape(N, 4, D)
        Y_m = Y_val_tr.mean(1)
        res_2 = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, D) for x in Y_tr_list], 0) * np.sqrt(4.0 / 3.0)
        W_2 = compute_whitener(res_2, alpha=0.60)
        ck = torch.load(lean_dir / mouse / f"t2_loso_seed_0_s{val_s + 1}.pt", map_location="cpu", weights_only=False)
        m = ck["model"].to(device).eval()
        models_loso[val_s] = m
        sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, predict_stn_tta([m], raw_1ch, gabor_mod, 0.0, 0.0, sess_idx=0, tta=False))
        V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
        isd = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
        dy_v, dx_v, _ = find_day_shift_v5([m], raw_1ch, gabor_mod, Y_m, sc_tmp.W, isd, b_cal=None, max_shift=7, device=device)[:3]
        pred_al = predict_stn_tta([m], raw_1ch, gabor_mod, dy_v, dx_v, sess_idx=None, tta=True)
        E_src = np.stack([Y_tr_list[i].mean(1).reshape(N, D) for i in range(len(tr_ss))], 0)
        sh_tr = ck["sh"]
        sh_w = np.exp(-0.5 * ((sh_tr[:, 0] - dy_v) ** 2 + (sh_tr[:, 1] - dx_v) ** 2) / (2.5 ** 2)).astype(np.float32)
        sh_w /= max(sh_w.sum(), 1e-12)
        Y_emp_prox = sum(float(sh_w[i]) * Y_tr_list[i].mean(1).reshape(N, D) for i in range(len(tr_ss))).astype(np.float32)
        folds[val_s] = dict(
            Y_val_tr=Y_val_tr, Y_m=Y_m, Y_emp=Y_emp_prox, pred=pred_al, res=res_2, W=W_2, sh=(float(dy_v), float(dx_v)),
            Y_emp_sessions=[Y_tr_list[i].mean(1).reshape(N, D) for i in range(len(tr_ss))], W_src=W_2,
        )
        print(f"  [{mouse} fold s{val_s+1}] prepared shift={(round(dy_v,2), round(dx_v,2))}", flush=True)

    # Build LOFO calibrated sc and W_eb and base LL per fold (identical math to lean_train_run)
    base_lls = []
    base_sc = {}
    base_w_eb = {}
    base_t = []
    for val_s in t2_folds:
        cal_ss = [s for s in t2_folds if s != val_s]
        fa = folds[val_s]
        sc_cv = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["pred"])
        W_inv = np.linalg.inv(sc_cv.W)
        Y_c = np.concatenate([folds[cs]["Y_m"] for cs in cal_ss], 0)
        P_c = np.concatenate([folds[cs]["pred"] for cs in cal_ss], 0)
        E_c = np.concatenate([folds[cs]["Y_emp"] for cs in cal_ss], 0)
        V_c = np.mean([sc_cv.estimate_trial_var_from_block(folds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
        W_eb_cv = fit_eb_weights(sc_cv.W, Y_c, [P_c, E_c], ridge_w=50.0)
        sc_cv.fit_calibration(Y_c, apply_eb_weights(sc_cv.W, W_eb_cv, [P_c, E_c], W_inv=W_inv), V_cal=V_c, n_trials=4.0)
        V_val = sc_cv.estimate_trial_var_from_block(fa["Y_val_tr"])
        Mu_val = apply_eb_weights(sc_cv.W, W_eb_cv, [fa["pred"], fa["Y_emp"]], W_inv=W_inv)
        ll_cv = sc_cv.score_ll(fa["Y_m"], Mu_val, V_query=V_val, n_trials=4.0, kappa=0.30)
        t_cv = float(fit_global_temp_nll(ll_cv, np.arange(N), device=device))
        base_lls.append(ll_cv)
        base_sc[val_s] = (sc_cv, W_eb_cv, W_inv, V_val)
        base_w_eb[val_s] = W_eb_cv
        base_t.append(t_cv)
        print(f"  [{mouse} fold s{val_s+1}] reconstructed base t_cv={t_cv:.3f}", flush=True)

    # Run 5-round Super-EM on each CV fold and record LL after each round
    mults = (2.2, 1.7, 1.35, 1.10, 0.90)
    em_lls_by_rd = {0: list(base_lls)}
    for val_s in t2_folds:
        t_start = time.time()
        fa = folds[val_s]
        m = models_loso[val_s]
        sc_cv, W_eb_cv, W_inv, V_val = base_sc[val_s]
        core_feats = extract_stn_core_features_tta(m, raw_1ch, gabor_mod, fa["sh"][0], fa["sh"][1], tta=True)
        t_init = base_t[t2_folds.index(val_s)]
        em_state = None
        ll_cur = base_lls[t2_folds.index(val_s)]
        for rd, mult in enumerate(mults, start=1):
            z = ll_cur / t_init
            P_ens = sinkhorn_log(z, temp=float(mult), n_iters=35)
            pred_rd, em_state = fit_v1pro_slot_c1b_em(m, core_feats, fa["Y_m"], P_ens, fa["W_src"], l2_pull=5.0, steps=70, lr=2e-2, init_state=em_state, device=device)
            Y_emp_rd, _ = _fit_per_unit_session_weights(fa["Y_emp_sessions"], fa["Y_m"], P_ens, U, B, ridge_w=500.0, prior_w=None)
            mu_eb = apply_eb_weights(sc_cv.W, W_eb_cv, [pred_rd, Y_emp_rd], W_inv=W_inv)
            mw = mu_eb.astype(np.float64) @ sc_cv.W
            mu_cal0 = ((sc_cv.a[None] + sc_cv.b[None] * mw) @ W_inv).astype(np.float32)
            mu_al, _ = fit_bilinear_with_A_U(mu_cal0, fa["Y_m"], P_ens, U, B, lam_u=lam_u)
            ll_em = _score_calibrated_mu_direct(sc_cv, fa["Y_m"], mu_al, V_val, n_trials=4.0, kappa=0.30)
            # blend 50% EM LL with base LL (rescaled by t_init) for stability
            ll_em_norm = ll_em / t_init * t_init  # keep raw scale; rescale ll_em to match ll_cur variance
            scale = float(np.std(ll_cur) / (np.std(ll_em) + 1e-9))
            ll_cur = (0.5 * ll_cur + 0.5 * (ll_em * scale)).astype(np.float32)
            em_lls_by_rd.setdefault(rd, []).append(ll_cur)
        print(f"  [{mouse} fold s{val_s+1}] EM 5 rounds finished in {time.time()-t_start:.1f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"cv_t2_em_ll_{mouse}.npz", **{f"ll_rd{rd}": np.stack(lls, 0).astype(np.float32) for rd, lls in em_lls_by_rd.items()})
    from pair_ocf import score_pairs_exact
    from siclink_core import CalibratedWhitenedScorer as _CWS
    cv_results = {}
    for rd, lls in sorted(em_lls_by_rd.items()):
        res_rd = {}
        for mname, tau in (("argmax", 0.0), ("sk_t0.8", 0.8), ("sk_t1.0", 1.0), ("sk_t1.5", 1.5)):
            ps = []
            for ll in lls:
                t = float(fit_global_temp_nll(ll, np.arange(N), device=device))
                z = ll / max(t, 1e-6)
                if mname == "argmax":
                    ps.append(z.argmax(1))
                else:
                    ps.append(sinkhorn_log(z, temp=tau, n_iters=40).argmax(1))
            pred = np.concatenate(ps, 0)
            gt = np.tile(np.arange(N), len(lls))
            res_rd[mname] = round(float(score_pairs_exact(pred, gt).mean()), 4)
        cv_results[f"round_{rd}"] = res_rd
        print(f"[CV EM exact round {rd} {mouse}] {res_rd}", flush=True)
    (out_dir / f"em_cv_{mouse}.json").write_text(json.dumps(cv_results, indent=2), encoding="utf-8")

    # Blind session5: run full 5 rounds (and also record intermediate rounds so fusion can pick best CV round!)
    full_ck = torch.load(lean_dir / mouse / "full_seed_0.pt", map_location="cpu", weights_only=False)
    full_m = full_ck["model"].to(device).eval()
    full_sh = full_ck["sh"]
    # Calibrator on OOF folds (all t2_folds)
    sc_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(np.concatenate([folds[s]["res"] for s in t2_folds], 0),
                                                         np.concatenate([folds[s]["pred"] for s in t2_folds], 0))
    W_inv_b = np.linalg.inv(sc_b.W)
    Y_all = np.concatenate([folds[s]["Y_m"] for s in t2_folds], 0)
    P_all = np.concatenate([folds[s]["pred"] for s in t2_folds], 0)
    E_all = np.concatenate([folds[s]["Y_emp"] for s in t2_folds], 0)
    V_all = np.mean([sc_b.estimate_trial_var_from_block(folds[s]["Y_val_tr"]) for s in t2_folds], 0)
    W_eb_b = fit_eb_weights(sc_b.W, Y_all, [P_all, E_all], ridge_w=50.0)
    sc_b.fit_calibration(Y_all, apply_eb_weights(sc_b.W, W_eb_b, [P_all, E_all], W_inv=W_inv_b), V_cal=V_all, n_trials=4.0)

    from lean_train_run import load_test_trials
    ev5, pre5, sids5 = load_test_trials(mouse, "task2", 5, U, rep_name, tf)
    Y_tr_b, Y_te5 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], ev5, pre5)
    Y_tr_b = [np.asarray(x, dtype=np.float32) for x in Y_tr_b]
    Y_te5 = np.asarray(Y_te5, dtype=np.float32).reshape(N, 4, D)
    Y_m5 = Y_te5.mean(1)
    V5 = sc_b.estimate_trial_var_from_block(Y_te5.reshape(N, 4, D))
    isd5 = 1.0 / np.sqrt(np.maximum(V5 / 4.0, 1e-5))
    dy5, dx5, _ = find_day_shift_v5([full_m], raw_1ch, gabor_mod, Y_m5, sc_b.W, isd5, b_cal=None, max_shift=7, n_null=3, device=device)[:3]
    # fallback to training's detected shift if gated to 0
    bt_path = lean_dir / mouse / "blind_t2.npz"
    if bt_path.exists():
        bt = np.load(bt_path)
        if dy5 == 0.0 and dx5 == 0.0 and (float(bt["dy5"]) != 0.0 or float(bt["dx5"]) != 0.0):
            dy5, dx5 = float(bt["dy5"]), float(bt["dx5"])
    pred5 = predict_stn_tta([full_m], raw_1ch, gabor_mod, dy5, dx5, sess_idx=None, tta=True)
    Y_emp5_s = [Y_tr_b[s].mean(1).reshape(N, D) for s in range(4)]
    sh_w5 = np.exp(-0.5 * ((full_sh[:, 0] - dy5) ** 2 + (full_sh[:, 1] - dx5) ** 2) / (2.5 ** 2)).astype(np.float32)
    sh_w5 /= max(sh_w5.sum(), 1e-12)
    E_src5 = np.stack(Y_emp5_s, 0)
    Y_emp5 = sum(float(sh_w5[i]) * Y_emp5_s[i] for i in range(4)).astype(np.float32)

    # Use W matching full_m training: full fit used Y_full_list from same_session preproc
    from prod_common import preprocess_train_and_test_same_session
    Y_full_list = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0].astype(np.float32) for s in range(4)]
    res_full = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full_list], 0) * np.sqrt(4.0 / 3.0)
    W_full_real = compute_whitener(res_full, alpha=0.60)

    core_feats_b = extract_stn_core_features_tta(full_m, raw_1ch, gabor_mod, dy5, dx5, tta=True)
    Mu0 = apply_eb_weights(sc_b.W, W_eb_b, [pred5, Y_emp5], W_inv=W_inv_b)
    ll_base5 = sc_b.score_ll(Y_m5, Mu0, V_query=V5, n_trials=4.0, kappa=0.30)
    # Temperature for blind base LL from OOF NLL calibration:
    t_oof_scb = []
    for val_s in t2_folds:
        fa = folds[val_s]
        ll_t = sc_b.score_ll(fa["Y_m"], apply_eb_weights(sc_b.W, W_eb_b, [fa["pred"], fa["Y_emp"]], W_inv=W_inv_b), V_query=V_all, n_trials=4.0, kappa=0.30)
        t_oof_scb.append(float(fit_global_temp_nll(ll_t, np.arange(N), device=device)))
    t_init_b = float(np.mean(t_oof_scb))

    em_state_b = None
    ll_b = ll_base5
    blind_rd_lls = {0: (ll_base5 / t_init_b).astype(np.float32)}
    for rd, mult in enumerate(mults, start=1):
        z = ll_b / t_init_b
        P_ens = sinkhorn_log(z, temp=float(mult), n_iters=35)
        pred_rd, em_state_b = fit_v1pro_slot_c1b_em(full_m, core_feats_b, Y_m5, P_ens, W_full_real, l2_pull=5.0, steps=70, lr=2e-2, init_state=em_state_b, device=device)
        Y_emp_rd, _ = _fit_per_unit_session_weights(Y_emp5_s, Y_m5, P_ens, U, B, ridge_w=500.0, prior_w=None)
        mu_eb = apply_eb_weights(sc_b.W, W_eb_b, [pred_rd, Y_emp_rd], W_inv=W_inv_b)
        mw = mu_eb.astype(np.float64) @ sc_b.W
        mu_cal0 = ((sc_b.a[None] + sc_b.b[None] * mw) @ W_inv_b).astype(np.float32)
        mu_al, _ = fit_bilinear_with_A_U(mu_cal0, Y_m5, P_ens, U, B, lam_u=lam_u)
        ll_em = _score_calibrated_mu_direct(sc_b, Y_m5, mu_al, V5, n_trials=4.0, kappa=0.30)
        scale = float(np.std(ll_b) / (np.std(ll_em) + 1e-9))
        ll_b = (0.5 * ll_b + 0.5 * (ll_em * scale)).astype(np.float32)
        blind_rd_lls[rd] = (ll_b / t_init_b).astype(np.float32)
        P_chk = sinkhorn_log(ll_b / t_init_b, temp=1.5, n_iters=40)
        print(f"  [blind s5 {mouse} EM rd {rd}] maxP={P_chk.max(1).mean():.4f} >0.5={(P_chk.max(1)>0.5).sum()} >0.8={(P_chk.max(1)>0.8).sum()}", flush=True)

    np.savez(out_dir / f"blind_t2_em_{mouse}.npz", sample_ids=sids5, **{f"ll_rd{rd}": arr for rd, arr in blind_rd_lls.items()})
    print(f"Blind T2 EM saved for {mouse}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    args = ap.parse_args()
    lean_dir = Path(r"D:\data\siclink\work\lean_run\A1")
    out_dir = Path(r"D:\data\siclink\work\super_em")
    for m in args.mice:
        run_t2_em(m, lean_dir, out_dir)
