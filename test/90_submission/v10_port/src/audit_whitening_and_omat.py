"""Fast Bottleneck-First Audit:
  1. High-alpha covariance whitening sweep (alpha = 0.30 .. 1.00) + Structured Block-Temporal + Low-Rank
     Shared-Noise Covariance on ALL 8 Task 3 blocks (s1..s4 x mice1,mice2) AND ALL 8 Task 2 LOSO blocks!
  2. Exact O_mat vs Hybrid O_mat vs Fast Rigid-Only O_mat Ceiling Audit on a 512-char exact subproblem
     using actual production v2 T3 OOF posteriors (answers definitively whether upgrading O_mat gains OCF & dSG!).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.ocf_cuda import matched_energy, rigid_candidates

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"


@torch.inference_mode()
def rigid_only_ocf_score(preds: np.ndarray, targets: np.ndarray, device: str = "cuda:0", batch_size: int = 512) -> np.ndarray:
    """Fast rigid-registered OCF (skips 60-iter smooth_reference flow -> ~15x faster than full ocf_cuda!)."""
    N = len(preds)
    out = np.empty(N, dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        p = torch.as_tensor(preds[s:e], dtype=torch.float32, device=device)
        t = torch.as_tensor(targets[s:e], dtype=torch.float32, device=device)
        pred_pad, _, rigid, _, _ = rigid_candidates(p, t)
        p_ext = F.pad(pred_pad, (24,) * 4)
        t_ext = F.pad(rigid, (24,) * 4)
        energies = [matched_energy(p_ext, t_ext, sig) for sig in (1, 2, 4)]
        shared = sum(a for a, _ in energies)
        total = sum(b for _, b in energies)
        sc = torch.where(total > 0, 100.0 * shared / total, 100.0)
        out[s:e] = sc.cpu().numpy()
    return out


def build_structured_whitener_scorer(
    residuals: np.ndarray,
    templates: np.ndarray,
    U: int,
    B: int,
    alpha_within: float = 0.10,
    n_pop_factors: int = 12,
    eps: float = 1e-4,
) -> CalibratedWhitenedScorer:
    """Structured covariance: Exact per-unit B x B temporal covariance + top-K shared population noise factors!

    Eliminates noisy estimation of 1.3M off-diagonal unit-unit entries while preserving BOTH
    overlapping raised-cosine temporal correlations AND shared arousal/running population modes!
    """
    N_res, D = residuals.shape
    R = residuals.astype(np.float64)
    S = (R.T @ R) / max(N_res, 1)

    # 1) Block-diagonal within-unit B x B covariance (shrunk mildly by alpha_within)
    S_blk = np.zeros_like(S)
    for u in range(U):
        sl = slice(u * B, (u + 1) * B)
        Su = S[sl, sl]
        S_blk[sl, sl] = (1.0 - alpha_within) * Su + alpha_within * np.diag(np.diag(Su))

    if n_pop_factors > 0:
        # 2) Extract top-K residual shared population factors from S - S_blk (or from S directly in S_blk^{-1/2} whitened space!)
        ev_b, ec_b = np.linalg.eigh(S_blk + eps * np.eye(D))
        ev_b = np.maximum(ev_b, eps)
        inv_sqrt_b = (ec_b / np.sqrt(ev_b)[None, :]) @ ec_b.T
        sqrt_b = (ec_b * np.sqrt(ev_b)[None, :]) @ ec_b.T
        # Whitened full covariance: M = S_blk^{-1/2} S S_blk^{-1/2} (identity on diagonal blocks!)
        M = inv_sqrt_b @ S @ inv_sqrt_b
        evals_m, evecs_m = np.linalg.eigh(M)
        # Keep ONLY top-K eigenvalues > 1.0 (true shared population factors above independent noise floor!)
        top_ev = np.maximum(evals_m[-n_pop_factors:] - 1.0, 0.0)
        top_ec = evecs_m[:, -n_pop_factors:]
        M_struct = np.eye(D) + (top_ec * top_ev[None, :]) @ top_ec.T
        Sigma = sqrt_b @ M_struct @ sqrt_b + eps * np.eye(D)
    else:
        Sigma = S_blk + eps * np.eye(D)

    ev_s, ec_s = np.linalg.eigh(Sigma)
    ev_s = np.maximum(ev_s, eps)
    inv_sqrt = (ec_s / np.sqrt(ev_s)[None, :]) @ ec_s.T

    T_c = templates.astype(np.float64) - templates.mean(axis=0, keepdims=True)
    T_w = T_c @ inv_sqrt
    C_sig = (T_w.T @ T_w) / max(len(T_w), 1)
    _, U_sig = np.linalg.eigh(C_sig)
    U_sig = U_sig[:, ::-1]

    sc = CalibratedWhitenedScorer(alpha=0.30, eps=eps)
    sc.W = (inv_sqrt @ U_sig).astype(np.float64)
    res_w = R @ sc.W
    sc.V_base = (res_w ** 2).mean(axis=0)
    return sc


def part1_omat_exact_ceiling(bin_pics: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0"):
    print("=" * 96)
    print("PART 1: 100% EXACT O_MAT vs HYBRID O_MAT vs FAST RIGID-ONLY O_MAT CEILING AUDIT (M=512 SUBSET)")
    print("=" * 96, flush=True)
    rng = np.random.default_rng(77)
    # 1A) Compare Rigid-Only OCF vs Exact Official OCF on 2,000 random pairs!
    ra = rng.integers(0, N_CHARS_TRAIN, 2000)
    rb = rng.integers(0, N_CHARS_TRAIN, 2000)
    m = ra != rb; ra, rb = ra[m], rb[m]
    t0 = time.time()
    rig = rigid_only_ocf_score(bin_pics[ra], bin_pics[rb], device=device, batch_size=512)
    dt_rig = time.time() - t0
    ex = official_ocf_score(bin_pics[ra], bin_pics[rb], device=device, batch_size=512)
    hyb = O_mat[ra, rb]
    # Fit simple 2-param affine calibration on rigid -> exact
    w_r = np.polyfit(rig, ex, 1)
    rig_cal = np.clip(w_r[0] * rig + w_r[1], 0.0, 100.0)
    print(f"  Rigid-only speed: {len(ra)/dt_rig:.0f} pairs/s (vs ~1400 exact!)")
    print(f"  O_hybrid  vs Exact: r={np.corrcoef(hyb, ex)[0,1]:.4f} | MAE={np.abs(hyb - ex).mean():.3f}")
    print(f"  Rigid-raw vs Exact: r={np.corrcoef(rig, ex)[0,1]:.4f} | MAE={np.abs(rig - ex).mean():.3f} | bias={(rig-ex).mean():+.3f}")
    print(f"  Rigid-cal vs Exact: r={np.corrcoef(rig_cal, ex)[0,1]:.4f} | MAE={np.abs(rig_cal - ex).mean():.3f} (a={w_r[0]:.3f}, b={w_r[1]:+.3f})", flush=True)

    # 1B) Build 100% EXACT directed 384x384 O_exact AND 384x384 O_rigid on 384 random chars (~147k pairs -> ~95s)!
    # Wait: 384 chars gives 384*383/2 = 73,536 unordered pairs (~52s for symmetric exact, ~5s for rigid)!
    # Even better: do 320 chars -> 320*319 = 102,080 DIRECTED exact pairs (~70s!) so we test BOTH Exact-Sym AND Exact-Directed!
    M_sub = 320
    sub_idx = np.sort(rng.choice(N_CHARS_TRAIN, size=M_sub, replace=False))
    bin_sub = bin_pics[sub_idx]
    O_hyb_sub = O_mat[np.ix_(sub_idx, sub_idx)]

    t1 = time.time()
    ii, jj = np.where(~np.eye(M_sub, dtype=bool))
    O_ex_dir = np.eye(M_sub, dtype=np.float32) * 100.0
    ex_vals = np.empty(len(ii), dtype=np.float32)
    for st in range(0, len(ii), 16384):
        en = min(len(ii), st + 16384)
        ex_vals[st:en] = official_ocf_score(bin_sub[ii[st:en]], bin_sub[jj[st:en]], device=device, batch_size=512)
    O_ex_dir[ii, jj] = ex_vals
    O_ex_sym = 0.5 * (O_ex_dir + O_ex_dir.T)

    O_rig_dir = np.eye(M_sub, dtype=np.float32) * 100.0
    rig_vals = rigid_only_ocf_score(bin_sub[ii], bin_sub[jj], device=device, batch_size=512)
    O_rig_dir[ii, jj] = np.clip(w_r[0] * rig_vals + w_r[1], 0.0, 100.0)
    print(f"  Built 100% EXACT directed {M_sub}x{M_sub} O_mat + Rigid O_mat in {time.time()-t1:.1f}s!", flush=True)

    # Evaluate on ACTUAL v2 T3 OOF LLs restricted to sub_idx (all 4 cells: mice1/2 x s3/s4)!
    all_chars = np.arange(N_CHARS_TRAIN)
    w_v2 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24": 0.12,
    }
    oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
    oof_c = OOF_DIR / "F3_contrastive_fine24"
    gt_sub = np.arange(M_sub)

    res_mats = {k: [] for k in ["1_O_hybrid", "2_O_rigid_dir", "3_O_exact_sym", "4_O_exact_dir"]}
    for mouse in ("mice1", "mice2"):
        for val_s, cal_s in [("s3", "s4"), ("s4", "s3")]:
            cl, cw, ct, vl, vw, vt = [], [], [], [], [], []
            for vn in [v["name"] for v in CNN_VIEWS] + [A5_NAME]:
                vd = PROD_DIR / mouse / vn
                lc, lv = np.load(vd / f"oof_T3_{cal_s}.npy"), np.load(vd / f"oof_T3_{val_s}.npy")
                tc = fit_global_temp_nll(lc, all_chars, device=device)
                cl.append(lc); cw.append(w_v2[vn]); ct.append(tc)
                vl.append(lv); vw.append(w_v2[vn]); vt.append(tc)
            for nm, fc, fv in [
                ("KRR", oof_k / f"ll_T3_{mouse}_{cal_s}.npy", oof_k / f"ll_T3_{mouse}_{val_s}.npy"),
                ("C_contrastive_fine24", oof_c / f"ll_T3_{mouse}_{cal_s}.npy", oof_c / f"ll_T3_{mouse}_{val_s}.npy"),
            ]:
                lc, lv = np.load(fc), np.load(fv)
                tc = fit_global_temp_nll(lc, all_chars, device=device)
                cl.append(lc); cw.append(w_v2[nm]); ct.append(tc)
                vl.append(lv); vw.append(w_v2[nm]); vt.append(tc)
            t_post = fit_global_temp_nll(fuse_calibrated_lls(cl, cw, ct), all_chars, device=device)
            ll_sub = fuse_calibrated_lls(vl, vw, vt)[np.ix_(sub_idx, sub_idx)]
            P_sub = sinkhorn_log(ll_sub, temp=t_post * 0.85, n_iters=50, device=device)
            perm = np.random.default_rng(12345).permutation(M_sub)
            for mname, Om in [
                ("1_O_hybrid", O_hyb_sub),
                ("2_O_rigid_dir", O_rig_dir),
                ("3_O_exact_sym", O_ex_sym),
                ("4_O_exact_dir", O_ex_dir),
            ]:
                mbr = mbr_select(P_sub, Om, device=device)
                sr = float(official_ocf_score(bin_sub[mbr], bin_sub[gt_sub], device=device, batch_size=256).mean())
                ss = float(official_ocf_score(bin_sub[mbr[perm]], bin_sub[gt_sub], device=device, batch_size=256).mean())
                res_mats[mname].append((sr, sr - ss))

    print("\n  [M=320 T3 OOF MBR COMPARISON (4 cells: m1/m2 x s3/s4)]:", flush=True)
    for k, rows in res_mats.items():
        ocfs = [x[0] for x in rows]; dsgs = [x[1] for x in rows]
        print(f"    {k:16s}: OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | cells={[round(x,2) for x in ocfs]}", flush=True)


def part2_high_alpha_and_structured_cov(pics_u8: np.ndarray, bin_pics: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0"):
    print("\n" + "=" * 96)
    print("PART 2: HIGH-ALPHA (0.30..1.00) & STRUCTURED BLOCK-TEMPORAL + LOW-RANK COV ON ALL-8 T3 & T2!")
    print("=" * 96, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    configs = [
        ("alpha=0.30 (v2 base)",  "alpha", 0.30),
        ("alpha=0.45",            "alpha", 0.45),
        ("alpha=0.60",            "alpha", 0.60),
        ("alpha=0.75",            "alpha", 0.75),
        ("alpha=0.90",            "alpha", 0.90),
        ("alpha=1.00 (diag)",     "alpha", 1.00),
        ("Struct_BlkTemp_K0",     "struct", (0.10, 0)),
        ("Struct_BlkTemp_K8",     "struct", (0.10, 8)),
        ("Struct_BlkTemp_K24",    "struct", (0.10, 24)),
    ]

    res_t3 = {}
    res_t2 = {}

    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_a.shape[-1]; D = U * B

        # ---- TASK 3 ALL-4 SESSIONS ----
        Y_tr_3, Y_te_3 = [], []
        for s in range(4):
            tr, te = preprocess_train_and_test_same_session(ev_a[s, :, :3], pre_a[s, :, :3], ev_a[s, :, 3:4], pre_a[s, :, 3:4])
            Y_tr_3.append(tr); Y_te_3.append(te[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        y_all3 = np.mean([Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_3], axis=0)
        preds_3 = [fit_predict_krr(K_full, K_full, 0.4 * Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D) + 0.6 * y_all3, lam=0.35, loo=True) for s in range(4)]

        def srcs_t3(s_idx):
            same = Y_tr_3[s_idx].mean(1).reshape(N_CHARS_TRAIN, D)
            oth = np.mean([Y_tr_3[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s_idx], axis=0)
            return [preds_3[s_idx], same, oth]

        for cname, ctype, cval in configs:
            if ctype == "alpha":
                sc = CalibratedWhitenedScorer(alpha=cval).fit_basis(res_3, np.mean(preds_3, axis=0))
            else:
                sc = build_structured_whitener_scorer(res_3, np.mean(preds_3, axis=0), U, B, alpha_within=cval[0], n_pop_factors=cval[1])
            V_ss = [sc.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                Y_c = np.concatenate([Y_te_3[cs] for cs in cal_ss], axis=0)
                sc_c = [np.concatenate([srcs_t3(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
                W_eb = fit_eb_weights(sc.W, Y_c, sc_c, ridge_w=100.0)
                sc.fit_calibration(Y_c, apply_eb_weights(sc.W, W_eb, sc_c), n_trials=1.0)
                t_c = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te_3[cs], apply_eb_weights(sc.W, W_eb, srcs_t3(cs)), V_query=V_ss[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                ll_v = sc.score_ll(Y_te_3[val_s], apply_eb_weights(sc.W, W_eb, srcs_t3(val_s)), V_query=V_ss[val_s], n_trials=1.0, kappa=0.5)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.85, device=device)
                res_t3.setdefault(cname, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

        # ---- TASK 2 ALL-4 LOSO FOLDS ----
        folds_2 = {}
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr2, Y_val2 = preprocess_train_and_test_cross_day([ev_a[s] for s in tr_ss], [pre_a[s] for s in tr_ss], ev_a[val_s], pre_a[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr2], axis=0) * np.sqrt(4.0 / 3.0)
            Y_emp2 = np.mean([Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr2], axis=0).astype(np.float32)
            pred_2 = fit_predict_krr(K_full, K_full, Y_emp2, lam=0.35, loo=True)
            folds_2[val_s] = {
                "Y_val_tr": Y_val2.reshape(N_CHARS_TRAIN, 4, D),
                "Y_val_m": Y_val2.mean(1).reshape(N_CHARS_TRAIN, D),
                "Y_emp": Y_emp2, "pred": pred_2, "res": res_2,
            }
        for cname, ctype, cval in configs:
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                fa = folds_2[val_s]
                if ctype == "alpha":
                    sc = CalibratedWhitenedScorer(alpha=cval).fit_basis(fa["res"], fa["pred"])
                else:
                    sc = build_structured_whitener_scorer(fa["res"], fa["pred"], U, B, alpha_within=cval[0], n_pop_factors=cval[1])
                Y_c = np.concatenate([folds_2[cs]["Y_val_m"] for cs in cal_ss], axis=0)
                P_c = np.concatenate([folds_2[cs]["pred"] for cs in cal_ss], axis=0)
                E_c = np.concatenate([folds_2[cs]["Y_emp"] for cs in cal_ss], axis=0)
                V_c = np.mean([sc.estimate_trial_var_from_block(folds_2[cs]["Y_val_tr"]) for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc.W, Y_c, [P_c, E_c], ridge_w=50.0)
                sc.fit_calibration(Y_c, apply_eb_weights(sc.W, W_eb, [P_c, E_c]), V_cal=V_c, n_trials=4.0)
                t_c = float(np.mean([
                    fit_global_temp_nll(sc.score_ll(folds_2[cs]["Y_val_m"], apply_eb_weights(sc.W, W_eb, [folds_2[cs]["pred"], folds_2[cs]["Y_emp"]]), V_query=sc.estimate_trial_var_from_block(folds_2[cs]["Y_val_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device)
                    for cs in cal_ss
                ]))
                ll_v = sc.score_ll(fa["Y_val_m"], apply_eb_weights(sc.W, W_eb, [fa["pred"], fa["Y_emp"]]), V_query=sc.estimate_trial_var_from_block(fa["Y_val_tr"]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=t_c * 0.80, device=device)
                res_t2.setdefault(cname, []).append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"]))

    print("\n  [ALL-8 TASK 3 SUMMARY (s1..s4 x mice1,mice2)]:", flush=True)
    for k, rows in res_t3.items():
        ocfs = [x[0] for x in rows]; dsgs = [x[1] for x in rows]; mis = [x[2] for x in rows]
        print(f"    {k:22s}: OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)

    print("\n  [ALL-8 TASK 2 LOSO SUMMARY (s1..s4 x mice1,mice2)]:", flush=True)
    for k, rows in res_t2.items():
        ocfs = [x[0] for x in rows]; dsgs = [x[1] for x in rows]; mis = [x[2] for x in rows]
        print(f"    {k:22s}: OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    part1_omat_exact_ceiling(bin_pics, O_mat, device=device)
    part2_high_alpha_and_structured_cov(pics_u8, bin_pics, O_mat, device=device)
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
