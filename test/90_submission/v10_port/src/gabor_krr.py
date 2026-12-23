"""Family B (Orthogonal Non-CNN Paradigm): Analytical V1 Multi-Scale Gabor/Contour Kernel Ridge Encoder.

Bio-plausible visual representation:
- Multi-scale Gaussian-blurred luminance (sigma = 1.5, 3.0, 6.0 -> 16x16 & 8x8)
- Multi-scale 4-orientation signed 2nd-derivative simple-cell responses (sigma = 1.5, 3.0 -> 16x16)
- Multi-scale 4-orientation unsigned complex-cell local contour energy (sigma = 1.0, 2.0, 4.0 -> 16x16)
Closed-form RBF + Laplacian Kernel Ridge Regression (zero SGD noise, blazing fast < 10s!).
Evaluated on the exact same zero-leakage 6-cell + SwapGuard benchmark and saves OOF LLs for fusion.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    fit_apply_causal_pre_cond,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)
from v1_encoder import optimal_eb_templates

OOF_DIR = Path("/data/siclink/work/oof_ll")


def _extract_v1_pyramid_raw(pics_u8: np.ndarray, device: str = "cuda:0"):
    """Extract raw unstandardized V1 simple + complex cell + luminance feature blocks."""
    with torch.inference_mode():
        x = torch.as_tensor(pics_u8, dtype=torch.float32, device=device)[:, None, :, :] / 255.0
        raw_blocks = []

        def gauss2d(inp, sigma):
            rad = int(math.ceil(3.0 * sigma))
            c = torch.arange(-rad, rad + 1, dtype=torch.float32, device=device)
            g1 = torch.exp(-0.5 * (c / sigma) ** 2)
            g1 = g1 / g1.sum()
            g2 = (g1[:, None] * g1[None, :])[None, None]
            return F.conv2d(inp, g2, padding=rad)

        kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32, device=device)[None, None]
        kyy = kxx.transpose(-1, -2)
        kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32, device=device)[None, None]

        # 1) Multi-scale blurred luminance (8x8 and 16x16)
        for sig, pool in [(1.5, 4), (3.0, 4), (6.0, 8)]:
            b = gauss2d(x, sig)
            f = F.avg_pool2d(b, pool).flatten(1)
            raw_blocks.append((f, 1.0))

        # 2) Multi-scale 4-orientation simple-cell signed & complex-cell energy
        for sig, pool in [(1.2, 4), (2.2, 4), (4.0, 8)]:
            xs = gauss2d(x, sig)
            dxx = F.conv2d(xs, kxx, padding=1)
            dyy = F.conv2d(xs, kyy, padding=1)
            dxy = F.conv2d(xs, kxy, padding=1)
            for deg in (0.0, 45.0, 90.0, 135.0):
                th = math.radians(deg)
                c, s = math.cos(th), math.sin(th)
                d_phi = c * c * dxx + 2.0 * s * c * dxy + s * s * dyy
                # Complex-cell energy (phase-invariant local contour energy!)
                e_phi = torch.sqrt(gauss2d(d_phi.square(), 1.5).clamp_min(1e-6))
                fe = F.avg_pool2d(e_phi, pool).flatten(1)
                raw_blocks.append((fe, 1.0))
                if sig <= 2.5:
                    # Simple-cell signed ON/OFF
                    fs = F.avg_pool2d(d_phi, pool).flatten(1)
                    raw_blocks.append((fs, 0.5))
        return raw_blocks


def extract_v1_pyramid_features(pics_u8: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Extract bio-inspired V1 simple + complex cell + luminance pyramid for (N, 64, 64) glyphs."""
    with torch.inference_mode():
        raw_blocks = _extract_v1_pyramid_raw(pics_u8, device=device)
        feats = [sc * f / (f.std(dim=0, keepdim=True) + 1e-4) for f, sc in raw_blocks]
        X = torch.cat(feats, dim=1)
        # Global L2 normalize each glyph feature vector
        X = X - X.mean(dim=0, keepdim=True)
        X = X / (X.norm(dim=1, keepdim=True) + 1e-6)
        return X.cpu().numpy().astype(np.float32)


def extract_v1_pyramid_features_with_ref(
    pics_ref_u8: np.ndarray,
    pics_query_u8: np.ndarray,
    device: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract V1 pyramid features for (ref, query) using STRICTLY ref per-feature std & mean.

    Prevents severe coordinate distortion when query glyphs are shifted or drawn from a different pool.
    """
    with torch.inference_mode():
        ref_blocks = _extract_v1_pyramid_raw(pics_ref_u8, device=device)
        qry_blocks = _extract_v1_pyramid_raw(pics_query_u8, device=device)
        xr_list, xq_list = [], []
        for (fr, sc), (fq, _) in zip(ref_blocks, qry_blocks):
            sd = fr.std(dim=0, keepdim=True) + 1e-4
            xr_list.append(sc * fr / sd)
            xq_list.append(sc * fq / sd)
        Xr = torch.cat(xr_list, dim=1)
        mu = Xr.mean(dim=0, keepdim=True)
        Xr = Xr - mu
        Xr = Xr / (Xr.norm(dim=1, keepdim=True) + 1e-6)
        Xq = torch.cat(xq_list, dim=1) - mu
        Xq = Xq / (Xq.norm(dim=1, keepdim=True) + 1e-6)
        return Xr.cpu().numpy().astype(np.float32), Xq.cpu().numpy().astype(np.float32)


def build_mixed_kernel(X_a: np.ndarray, X_b: np.ndarray, sigma_rbf: float = 0.0, sigma_lap: float = 0.0, device: str = "cuda:0"):
    """Build mixed RBF + Laplacian kernel (N_a, N_b) on GPU."""
    with torch.inference_mode():
        Xa = torch.as_tensor(X_a, dtype=torch.float32, device=device)
        Xb = torch.as_tensor(X_b, dtype=torch.float32, device=device)
        d2 = torch.cdist(Xa, Xb, p=2.0).square()
        d1 = torch.cdist(Xa, Xb, p=1.0)
        if sigma_rbf <= 0:
            sigma_rbf = float(torch.median(d2[d2 > 0]).item()) * 1.5
        if sigma_lap <= 0:
            sigma_lap = float(torch.median(d1[d1 > 0]).item()) * 1.5
        K = 0.5 * torch.exp(-d2 / max(sigma_rbf, 1e-6)) + 0.5 * torch.exp(-d1 / max(sigma_lap, 1e-6))
        return K.cpu().numpy().astype(np.float64), sigma_rbf, sigma_lap


def fit_predict_krr(K_tr: np.ndarray, K_te: np.ndarray, Y_tr: np.ndarray, lam: float = 0.15, loo: bool = False) -> np.ndarray:
    """Closed-form Kernel Ridge Regression.

    If loo=True (when K_te == K_tr), computes EXACT Leave-One-Out KRR predictions in closed form:
        y_loo[i] = y[i] - alpha[i] / diag(A^{-1})[i]
    completely eliminating in-sample hat-matrix leakage!
    """
    N = K_tr.shape[0]
    A = K_tr.astype(np.float64) + lam * np.eye(N, dtype=np.float64)
    L = np.linalg.cholesky(A)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, Y_tr.astype(np.float64)))
    if loo:
        # Exact diagonal of A^{-1} = sum_j (L^{-1}_{ji})^2
        Linv = np.linalg.solve(L, np.eye(N, dtype=np.float64))
        diag_Ainv = (Linv ** 2).sum(axis=0)  # (N,)
        y_loo = Y_tr.astype(np.float64) - alpha / np.maximum(diag_Ainv[:, None], 1e-12)
        return y_loo.astype(np.float32)
    return (K_te.astype(np.float64) @ alpha).astype(np.float32)


def run_gabor_krr(
    tag: str = "F2_gabor_krr_rc12",
    rep_name: str = "rc12",
    transform: str = "anscombe",
    use_pre_cond: bool = True,
    lam: float = 0.25,
    all4: bool = False,
    alpha_t2: float = 0.30,
    alpha_t3: float = 0.30,
    device: str = "cuda:0",
):
    t0 = time.time()
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    all_chars = np.arange(N_CHARS_TRAIN)
    gt_340 = np.arange(len(unseen_idx))

    save_dir = OOF_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)

    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    print(f"[{tag}] Extracted V1 pyramid features: {X_pyr.shape}", flush=True)
    K_full, s_rbf, s_lap = build_mixed_kernel(X_pyr, X_pyr, device=device)
    K_seen_seen = K_full[np.ix_(seen_idx, seen_idx)]
    K_all_seen = K_full[:, seen_idx]

    summary = {"tag": tag, "cells": {}}

    for mouse in ["mice1", "mice2"]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=rep_name, transform=transform)
        B = ev_raw.shape[-1]
        D = U * B
        ev_z = np.stack([zscore_session(ev_raw[s])[0] for s in range(4)], axis=0)
        pre_z = np.stack([zscore_session(pre_raw[s])[0] for s in range(4)], axis=0)

        def maybe_pre(ev_tr_4d, pre_tr_4d, ev_ev_4d, pre_ev_4d):
            if not use_pre_cond:
                return ev_tr_4d, ev_ev_4d
            res = (ev_tr_4d - ev_tr_4d.mean(axis=1, keepdims=True)).reshape(-1, U, B)
            p_tr = pre_tr_4d.reshape(-1, U, 2)
            tr_dn = fit_apply_causal_pre_cond(res, p_tr, ev_tr_4d.reshape(-1, U, B), p_tr, n_pop_pcs=8, ridge=300.0).reshape(ev_tr_4d.shape)
            ev_dn = fit_apply_causal_pre_cond(res, p_tr, ev_ev_4d.reshape(-1, U, B), pre_ev_4d.reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(ev_ev_4d.shape)
            tr_dn, mu_c, sd_c = zscore_session(tr_dn)
            ev_dn = ((ev_dn - mu_c) / sd_c).astype(np.float32)
            return tr_dn, ev_dn

        # ---- TASK 1: Unseen 340 ----
        Y_t1_list = []
        for s in range(4):
            tr_c, ev_c = maybe_pre(ev_z[s, seen_idx], pre_z[s, seen_idx], ev_z[s], pre_z[s])
            arr = ev_c.copy(); arr[seen_idx] = tr_c
            Y_t1_list.append(arr)
        res_t1 = np.concatenate([(Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(axis=1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        preds_t1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            # Pool 0.65 * same_sess + 0.35 * mean_all_sess target for better low-noise KRR fit!
            y_s = Y_t1_list[s][seen_idx].mean(axis=1).reshape(len(seen_idx), D)
            y_all = np.mean([Y_t1_list[os][seen_idx].mean(axis=1).reshape(len(seen_idx), D) for os in range(4)], axis=0)
            preds_t1[s] = fit_predict_krr(K_seen_seen, K_all_seen, 0.5 * y_s + 0.5 * y_all, lam=lam)

        sc_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_t1.mean(axis=0)[seen_idx])
        ll_t1_pool = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
        for s in range(4):
            Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
            V_blk = sc_t1.estimate_trial_var_from_block(Y_un_tr)
            ll_t1_pool += sc_t1.score_ll(Y_un_tr.mean(axis=1), preds_t1[s, unseen_idx], V_query=V_blk, n_trials=4.0, use_calibration=False)
        res_t1_m = eval_ll_with_swapguard(ll_t1_pool, gt_340, bin_unseen, O_unseen, sink_temp=1.5, device=device, eval_ocf=True)
        np.save(save_dir / f"ll_T1_{mouse}.npy", ll_t1_pool.astype(np.float32))
        print(f"  [{mouse} KRR T1-Unseen340] MI={res_t1_m['MI_bits']:.3f}b Top1={res_t1_m['Top1_raw']:.1f}%->{res_t1_m['Top1_sink']:.1f}% "
              f"OCF={res_t1_m['OCF_mbr']:.2f} (dSG={res_t1_m['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T1_{mouse}"] = res_t1_m

        # ---- TASK 2: LOSO (s1..s4 if all4 else s3..s4, strictly Leave-One-Fold-Out calibrated!) ----
        eval_t2 = [0, 1, 2, 3] if all4 else [2, 3]
        fold_art = {}
        for val_s in eval_t2:
            tr_ss = [s for s in range(4) if s != val_s]
            if use_pre_cond:
                res_pc = np.concatenate([(ev_z[s] - ev_z[s].mean(axis=1, keepdims=True)).reshape(-1, U, B) for s in tr_ss], axis=0)
                pre_pc = np.concatenate([pre_z[s].reshape(-1, U, 2) for s in tr_ss], axis=0)
                Y_tr_t2 = [zscore_session(fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[s].reshape(-1, U, B), pre_z[s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B))[0] for s in tr_ss]
                Y_val_t2 = zscore_session(fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[val_s].reshape(-1, U, B), pre_z[val_s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B))[0]
            else:
                Y_tr_t2 = [ev_z[s] for s in tr_ss]
                Y_val_t2 = ev_z[val_s]
            res_t2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t2], axis=0) * np.sqrt(4.0 / 3.0)
            Y_emp_tr = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_t2], axis=0)
            # Exact Leave-One-Out KRR on cross-session mean (zero diagonal hat-matrix leakage!)
            pred_krr = fit_predict_krr(K_full, K_full, Y_emp_tr, lam=max(lam, 0.30), loo=True)
            fold_art[val_s] = {
                "Y_val_trials": Y_val_t2.reshape(N_CHARS_TRAIN, 4, D),
                "Y_val_mean": Y_val_t2.mean(axis=1).reshape(N_CHARS_TRAIN, D),
                "pred_krr": pred_krr,
                "Y_emp_tr": Y_emp_tr,
                "res_t2": res_t2,
            }
        t2_res = []
        for val_s in eval_t2:
            cal_ss = [cs for cs in eval_t2 if cs != val_s]
            fa = fold_art[val_s]
            sc = CalibratedWhitenedScorer(alpha=alpha_t2).fit_basis(fa["res_t2"], fa["pred_krr"])
            Y_cal_2 = np.concatenate([fold_art[cs]["Y_val_mean"] for cs in cal_ss], axis=0)
            P_cal_2 = np.concatenate([fold_art[cs]["pred_krr"] for cs in cal_ss], axis=0)
            E_cal_2 = np.concatenate([fold_art[cs]["Y_emp_tr"] for cs in cal_ss], axis=0)
            V_cal_2 = np.mean([sc.estimate_trial_var_from_block(fold_art[cs]["Y_val_trials"]) for cs in cal_ss], axis=0)
            Mu_cal = optimal_eb_templates(P_cal_2, [E_cal_2], sc, Y_cal_2, P_cal_2, [E_cal_2], ridge_w=50.0)
            Mu_val = optimal_eb_templates(fa["pred_krr"], [fa["Y_emp_tr"]], sc, Y_cal_2, P_cal_2, [E_cal_2], ridge_w=50.0)
            sc.fit_calibration(Y_cal_2, Mu_cal, V_cal=V_cal_2, n_trials=4.0)
            ll = sc.score_ll(fa["Y_val_mean"], Mu_val, V_query=sc.estimate_trial_var_from_block(fa["Y_val_trials"]), n_trials=4.0, kappa=0.30 if all4 else 0.5, use_calibration=True)
            np.save(save_dir / f"ll_T2_{mouse}_s{val_s+1}.npy", ll.astype(np.float32))
            rf = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device, eval_ocf=True)
            t2_res.append(rf)
            print(f"  [{mouse} KRR T2 s{val_s+1}]     MI={rf['MI_bits']:.3f}b Top1={rf['Top1_raw']:.1f}%->{rf['Top1_sink']:.1f}% OCF={rf['OCF_mbr']:.2f} (dSG={rf['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T2_{mouse}"] = {k: float(np.mean([r[k] for r in t2_res])) for k in t2_res[0]}

        # ---- TASK 3: 1-trial rep=3 (all 4 sessions leave-one-session-out if all4, else s3 & s4 cal on s1 & s2) ----
        Y_tr_t3, Y_val_t3 = [], []
        for s in range(4):
            tr_z3, mu_z3, sd_z3 = zscore_session(ev_raw[s, :, :3])
            te_z1 = ((ev_raw[s, :, 3:4] - mu_z3) / sd_z3).astype(np.float32)
            p_tr3, p_mu3, p_sd3 = zscore_session(pre_raw[s, :, :3])
            p_te1 = ((pre_raw[s, :, 3:4] - p_mu3) / p_sd3).astype(np.float32)
            tr_z3, te_z1 = maybe_pre(tr_z3, p_tr3, te_z1, p_te1)
            Y_tr_t3.append(tr_z3)
            Y_val_t3.append(te_z1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_t3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr_t3], axis=0) * np.sqrt(3.0 / 2.0)
        preds_t3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        y_all3 = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_t3], axis=0)
        for s in range(4):
            ys = Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
            preds_t3[s] = fit_predict_krr(K_full, K_full, 0.4 * ys + 0.6 * y_all3, lam=max(lam, 0.30), loo=True)

        eval_t3 = [0, 1, 2, 3] if all4 else [2, 3]
        t3_res = []
        for s in eval_t3:
            cal_ss = [cs for cs in range(4) if cs != s] if all4 else [0, 1]
            sc3 = CalibratedWhitenedScorer(alpha=alpha_t3).fit_basis(res_t3, preds_t3.mean(axis=0))
            same_cal = np.concatenate([Y_tr_t3[cs].mean(axis=1).reshape(N_CHARS_TRAIN, D) for cs in cal_ss], axis=0)
            oth_cal = np.concatenate([np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != cs], axis=0) for cs in cal_ss], axis=0)
            enc_cal = np.concatenate([preds_t3[cs] for cs in cal_ss], axis=0)
            Y_cal = np.concatenate([Y_val_t3[cs] for cs in cal_ss], axis=0)
            Mu_cal = optimal_eb_templates(enc_cal, [same_cal, oth_cal], sc3, Y_cal, enc_cal, [same_cal, oth_cal], ridge_w=100.0)
            sc3.fit_calibration(Y_cal, Mu_cal, n_trials=1.0)
            same_s = Y_tr_t3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
            oth_s = np.mean([Y_tr_t3[os].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0)
            Mu_s = optimal_eb_templates(preds_t3[s], [same_s, oth_s], sc3, Y_cal, enc_cal, [same_cal, oth_cal], ridge_w=100.0)
            V_s = sc3.estimate_trial_var_from_block(Y_tr_t3[s].reshape(N_CHARS_TRAIN, 3, D)) if all4 else None
            ll = sc3.score_ll(Y_val_t3[s], Mu_s, V_query=V_s, n_trials=1.0, kappa=0.5, use_calibration=True)
            np.save(save_dir / f"ll_T3_{mouse}_s{s+1}.npy", ll.astype(np.float32))
            rf = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device, eval_ocf=True)
            t3_res.append(rf)
            print(f"  [{mouse} KRR T3 s{s+1}]     MI={rf['MI_bits']:.3f}b Top1={rf['Top1_raw']:.1f}%->{rf['Top1_sink']:.1f}% OCF={rf['OCF_mbr']:.2f} (dSG={rf['Delta_SwapGuard']:+.2f})", flush=True)
        summary["cells"][f"T3_{mouse}"] = {k: float(np.mean([r[k] for r in t3_res])) for k in t3_res[0]}

    c = summary["cells"]
    s1 = 0.5 * (c["T1_mice1"]["OCF_mbr"] + c["T1_mice2"]["OCF_mbr"])
    s2 = 0.5 * (c["T2_mice1"]["OCF_mbr"] + c["T2_mice2"]["OCF_mbr"])
    s3 = 0.5 * (c["T3_mice1"]["OCF_mbr"] + c["T3_mice2"]["OCF_mbr"])
    s_final = (s1 + s2 + s3) / 3.0
    print(f"\n>>> KRR SUMMARY [{tag}] ({time.time()-t0:.1f}s): S1={s1:.2f} | S2={s2:.2f} | S3={s3:.2f} | 6-CELL OCF={s_final:.3f} <<<", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="F2_gabor_krr_rc12")
    ap.add_argument("--rep", default="rc12")
    ap.add_argument("--tf", default="anscombe")
    ap.add_argument("--no-pre", action="store_true")
    ap.add_argument("--lam", type=float, default=0.35)
    ap.add_argument("--all4", action="store_true")
    ap.add_argument("--alpha-t2", type=float, default=0.30)
    ap.add_argument("--alpha-t3", type=float, default=0.30)
    args = ap.parse_args()
    run_gabor_krr(
        tag=args.tag, rep_name=args.rep, transform=args.tf, use_pre_cond=(not args.no_pre),
        lam=args.lam, all4=args.all4, alpha_t2=args.alpha_t2, alpha_t3=args.alpha_t3,
    )
