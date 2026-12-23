"""Recompute m2 blind T2 fix at shift (2.0, -3.0) with CONSISTENT convex normalization of sh_w and sh_w5.

Run AFTER rescore_a1_fix.py has completely finished (so it cannot overwrite rescore_a1_fix outputs or vice versa).
Uses identical LOFO/calibrator structure to lean_train_run.py (folds s=2,3 of t2_loso_seed_0_s{3,4}.pt),
with convex session-weight average E_src*sh_w / sum(sh_w) in BOTH fold calibration and blind inference
(so Y_emp has unit-sum template scaling and matches OOF's empirical-template contribution).
Writes atomically to work/a1_fix/blind_t2_fix_mice2_norm.npz (separate filename from rescore_a1_fix.py outputs -> zero write race; fusion_pipeline prefers _norm.npz when present).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import CalibratedWhitenedScorer, load_mouse_train_tensors
from prod_common import (
    preprocess_train_and_test_cross_day,
    fit_global_temp_nll,
    fit_eb_weights,
    apply_eb_weights,
)
from stn_v5 import DifferentiableGabor, predict_stn_tta, find_day_shift_v5
from lean_train_run import load_test_trials

A1 = Path(r"D:\data\siclink\work\lean_run\A1")
OUT = Path(r"D:\data\siclink\work\a1_fix")


def main():
    t0 = time.time()
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(0.12, device=device)
    OUT.mkdir(parents=True, exist_ok=True)

    mouse = "mice2"
    mdir = A1 / mouse
    U = 78
    B = 12
    D = U * B

    import sys
    from siclink_core import load_train_pictures
    _, bin_pics = load_train_pictures()
    raw_1ch_bin = np.asarray(bin_pics, dtype=np.float32)[:, None]
    N = len(raw_1ch_bin)
    all_chars = np.arange(N)
    gabor_mod = DifferentiableGabor(gabor_scales=2).to(device).eval()

    ev_raw, pre_raw, _ = load_mouse_train_tensors(mouse, "rc12", "anscombe")
    ev_raw = np.asarray(ev_raw, dtype=np.float32)
    pre_raw = np.asarray(pre_raw, dtype=np.float32)

    folds_t2 = {}
    for val_s in (2, 3):
        tr_ss = [s for s in range(4) if s != val_s]
        Y_tr_list, Y_val_2 = preprocess_train_and_test_cross_day(
            [ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s]
        )
        Y_tr_list = [np.asarray(x, dtype=np.float32) for x in Y_tr_list]
        Y_val_2 = np.asarray(Y_val_2, dtype=np.float32)
        Y_val_tr = Y_val_2.reshape(N, 4, D)
        Y_m = Y_val_tr.mean(axis=1)
        res_2 = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, D) for x in Y_tr_list], axis=0) * np.sqrt(4.0 / 3.0)
        ck_l = torch.load(mdir / f"t2_loso_seed_0_s{val_s + 1}.pt", map_location="cpu", weights_only=False)
        ml = ck_l["model"].to(device).eval()
        sh_tr = np.asarray(ck_l["sh"], dtype=np.float32)
        sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, predict_stn_tta([ml], raw_1ch_bin, gabor_mod, float(sh_tr[0, 0]), float(sh_tr[0, 1]), sess_idx=0, tta=False, device=device))
        V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
        inv_std_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
        dy_v, dx_v, _ = find_day_shift_v5([ml], raw_1ch_bin, gabor_mod, Y_m, sc_tmp.W, inv_std_tmp, b_cal=None, max_shift=7, n_null=3, device=device)[:3]
        print(f"[m2 fix norm] fold val_s={val_s} found shift=({dy_v:.2f},{dx_v:.2f}) at {time.time() - t0:.1f}s", flush=True)
        pred_al = predict_stn_tta([ml], raw_1ch_bin, gabor_mod, dy_v, dx_v, sess_idx=None, tta=True, device=device)
        E_src = np.stack([Y_tr_list[i].mean(1) for i in range(len(tr_ss))], axis=-1)
        sh_w = np.exp(-0.5 * ((sh_tr[:, 0] - dy_v) ** 2 + (sh_tr[:, 1] - dx_v) ** 2) / (2.5 ** 2)).astype(np.float32)
        sh_w /= max(sh_w.sum(), 1e-12)
        Y_emp_prox = (E_src * sh_w[None, None, None, :]).sum(-1).reshape(N, D).astype(np.float32)
        folds_t2[val_s] = dict(res=res_2, pred=pred_al, Y_val_mean=Y_m, Y_emp_tr=Y_emp_prox, Y_val_trials=Y_val_tr)
        del ml, sc_tmp
        torch.cuda.empty_cache()

    sc_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(
        np.concatenate([folds_t2[s]["res"] for s in (2, 3)], 0),
        np.concatenate([folds_t2[s]["pred"] for s in (2, 3)], 0),
    )
    W_inv_b = np.linalg.inv(sc_b.W)
    Y_all = np.concatenate([folds_t2[s]["Y_val_mean"] for s in (2, 3)], 0)
    P_all = np.concatenate([folds_t2[s]["pred"] for s in (2, 3)], 0)
    E_all = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in (2, 3)], 0)
    V_all = np.mean([sc_b.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in (2, 3)], 0)
    W_eb_b = fit_eb_weights(sc_b.W, Y_all, [P_all, E_all], ridge_w=50.0)
    sc_b.fit_calibration(Y_all, apply_eb_weights(sc_b.W, W_eb_b, [P_all, E_all], W_inv=W_inv_b), V_cal=V_all, n_trials=4.0)
    t_opt_raw = []
    for s in (2, 3):
        fa = folds_t2[s]
        ll_raw = sc_b.score_ll(fa["Y_val_mean"], apply_eb_weights(sc_b.W, W_eb_b, [fa["pred"], fa["Y_emp_tr"]], W_inv=W_inv_b),
                               V_query=V_all, n_trials=4.0, kappa=0.30)
        t_opt_raw.append(float(fit_global_temp_nll(ll_raw, all_chars, device=device)))
    T_opt_b = float(np.mean(t_opt_raw))

    ck_f = torch.load(mdir / "full_seed_0.pt", map_location="cpu", weights_only=False)
    mf = ck_f["model"].to(device).eval()
    sh_f0 = np.asarray(ck_f["sh"], dtype=np.float32)

    ev5, pre5, sids5 = load_test_trials(mouse, "task2", 5, U, "rc12", "anscombe")
    Y_tr_b, Y_te5 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], ev5, pre5)
    Y_tr_b = [np.asarray(x, dtype=np.float32) for x in Y_tr_b]
    Y_te5 = np.asarray(Y_te5, dtype=np.float32).reshape(N, 4, D)
    Y_m5 = Y_te5.mean(axis=1)
    V5 = sc_b.estimate_trial_var_from_block(Y_te5)

    dy5, dx5 = 2.0, -3.0
    pred5 = predict_stn_tta([mf], raw_1ch_bin, gabor_mod, dy5, dx5, sess_idx=None, tta=True, device=device)
    sh_w5 = np.exp(-0.5 * ((sh_f0[:, 0] - dy5) ** 2 + (sh_f0[:, 1] - dx5) ** 2) / (2.5 ** 2)).astype(np.float32)
    sh_w5 /= max(sh_w5.sum(), 1e-12)
    E_src5 = np.stack([Y_tr_b[s].mean(1) for s in range(4)], axis=-1)
    Y_emp5 = (E_src5 * sh_w5[None, None, None, :]).sum(-1).reshape(N, D).astype(np.float32)
    Mu5 = apply_eb_weights(sc_b.W, W_eb_b, [pred5, Y_emp5], W_inv=W_inv_b)
    ll5_std = sc_b.score_ll(Y_m5, Mu5, V_query=V5, n_trials=4.0, kappa=0.30) / T_opt_b
    ll5_ptg = sum(sc_b.score_ll(Y_te5[:, k], Mu5, V_query=V5, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4)) / T_opt_b

    tmp = OUT / f"blind_t2_fix_{mouse}_norm_writing.npz"
    np.savez(tmp, ll_std=ll5_std.astype(np.float32), ll_ptg=ll5_ptg.astype(np.float32),
             sample_ids=sids5, dy5=np.array(dy5), dx5=np.array(dx5))
    os.replace(tmp, OUT / f"blind_t2_fix_{mouse}_norm.npz")
    print(f"[m2 fix norm] saved blind_t2_fix_mice2_norm.npz sh_w5={np.round(sh_w5, 3).tolist()} T_opt_b={T_opt_b:.3f} ll_std={ll5_std.std():.3f} in {time.time() - t0:.1f}s", flush=True)
    print("M2 BLIND T2 NORM FIX DONE", flush=True)


if __name__ == "__main__":
    main()
