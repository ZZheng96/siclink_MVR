"""Full Zero-Leakage 8-Block (s1..s4 x mice1,mice2) & 4-Cell (s3/s4) Head-to-Head CV + SwapGuard Audit:
Production v1 (3-FAM) vs v2 (4-Paradigm + A5) vs v3 (4-Sess Calib alpha=0.45 + KRR alpha=0.75/0.60 + C_v2 Gabor/Mask/EMA + Fano-Weighted Quasi-Poisson + Exact O_mat).
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np

from siclink_core import (
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from session_adapt import compute_rate_sim_session_weights
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    build_t3_fano_qp_rates_and_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"
ALL_CNN = [v["name"] for v in CNN_VIEWS] + [A5_NAME]


def build_t3_count_oof(mouse: str, K_full: np.ndarray, use_fano: bool = True) -> dict[str, np.ndarray]:
    ev_raw, _, U_r = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
    D_r = U_r * ev_raw.shape[-1]
    tr3 = ev_raw[:, :, :3]
    y_all = np.mean([tr3[os].mean(1).reshape(N_CHARS_TRAIN, D_r) for os in range(4)], axis=0)
    out = {}
    for s in range(4):
        y_s = tr3[s].mean(1).reshape(N_CHARS_TRAIN, D_r)
        mu_k = fit_predict_krr(K_full, K_full, 0.4 * y_s + 0.6 * y_all, lam=0.35, loo=True)
        mu_r = tr3[s].mean(axis=(0, 1)).reshape(1, D_r)
        sd_r = np.maximum(tr3[s].std(axis=(0, 1)).reshape(1, D_r), 1e-6)
        rates, w_use = build_t3_fano_qp_rates_and_weights(tr3, (mu_k - mu_r) / sd_r, s, use_fano=use_fano)
        out[f"s{s+1}"] = gain_invariant_poisson_ll(ev_raw[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates, w_use)
    return out


def build_t2_fano_qp_oof(mouse: str) -> dict[str, np.ndarray]:
    ev_raw, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
    out = {}
    for s in range(4):
        tr_ss = [os for os in range(4) if os != s]
        w0 = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[s], tau=0.60)
        out[f"s{s+1}"] = compute_t2_fano_qp_ll([ev_raw[os] for os in tr_ss], ev_raw[s], w0, pred_a2_raw_z=None)
    return out


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_hyb = load_ocf_matrix(prefer_exact=False)
    O_ex = load_ocf_matrix(prefer_exact=True)
    has_exact = (O_ex is not O_hyb) and (Path("/data/siclink/work/cache/ocf_exact_2748.npy").exists())
    print(f"Loaded O_hybrid & O_exact (exact_available={has_exact})", flush=True)

    all_chars = np.arange(N_CHARS_TRAIN)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    w_v1 = {
        "A1_v1pro_rc12_ansc": 0.27, "A2_v1pro_rc12_raw": 0.27,
        "A3_v1pro_rc12ns_ansc": 0.17, "A4_v1pro_bin5_ansc": 0.11,
        "KRR": 0.06, "C": 0.12,
    }
    w_base7 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }

    oof_t3_pois = {m: build_t3_count_oof(m, K_full, use_fano=False) for m in ("mice1", "mice2")}
    oof_t3_fqp = {m: build_t3_count_oof(m, K_full, use_fano=True) for m in ("mice1", "mice2")}
    oof_t2_fqp = {m: build_t2_fano_qp_oof(m) for m in ("mice1", "mice2")}

    # ---- SECTION 1: STRICT HEAD-TO-HEAD v1 vs v2 vs v3 ON IDENTICAL 4 CELLS (s3/s4 x mice1,mice2) ----
    print("\n" + "=" * 102)
    print("SECTION 1: STRICT CROSS-FOLD HEAD-TO-HEAD (s3/s4 x 2 mice): PROD v1 vs v2 vs v3 (with O_hyb & O_exact)")
    print("=" * 102, flush=True)

    def eval_config(task_id: str, sess_list: list[str], mode: str, w_qp: float, mult_mbr: float, O_use: np.ndarray, use_sink_nll: bool = False):
        ocfs, dsgs, mis, t1s = [], [], [], []
        for mouse in ("mice1", "mice2"):
            for val_s in sess_list:
                cal_ss = [s for s in sess_list if s != val_s]
                if mode == "v1":
                    cnn_names = [v["name"] for v in CNN_VIEWS]
                    suf, k_dir, c_dir, wmap = "", "F2_gabor_krr_rc12_loo", "F3_contrastive_fine24", w_v1
                elif mode == "v2":
                    cnn_names = ALL_CNN
                    suf, k_dir, c_dir, wmap = "", "F2_gabor_krr_rc12_loo", "F3_contrastive_fine24", w_base7
                else:  # v3
                    cnn_names = ALL_CNN
                    suf, k_dir, c_dir, wmap = "_v3", "F2_gabor_krr_rc12_loo_v3", "F3_contrastive_fine24_v2", w_base7

                # Load calibration & validation LLs strictly out-of-fold
                cal_by_s = {cs: ([], [], []) for cs in cal_ss}
                vl, vw, vt = [], [], []
                sc_main = 1.0 - w_qp
                for vn in cnn_names:
                    vd = PROD_DIR / mouse / vn
                    lcs = [np.load(vd / f"oof_{task_id}_{cs}{suf}.npy") for cs in cal_ss]
                    lv = np.load(vd / f"oof_{task_id}_{val_s}{suf}.npy")
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cal_ss, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(wmap[vn] * sc_main); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(wmap[vn] * sc_main); vt.append(tc)
                for nm, odir in [("KRR", OOF_DIR / k_dir), ("C", OOF_DIR / c_dir)]:
                    lcs = [np.load(odir / f"ll_{task_id}_{mouse}_{cs}.npy") for cs in cal_ss]
                    lv = np.load(odir / f"ll_{task_id}_{mouse}_{val_s}.npy")
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cal_ss, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(wmap[nm] * sc_main); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(wmap[nm] * sc_main); vt.append(tc)
                if w_qp > 0:
                    src_qp = (oof_t2_fqp[mouse] if task_id == "T2" else (oof_t3_fqp[mouse] if mode == "v3" else oof_t3_pois[mouse]))
                    lcs = [src_qp[cs] for cs in cal_ss]
                    lv = src_qp[val_s]
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cal_ss, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_qp); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(w_qp); vt.append(tc)

                if use_sink_nll:
                    t_post = float(np.mean([
                        fit_sinkhorn_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, n_iters=40, device=device) for cs in cal_ss
                    ]))
                else:
                    t_post = float(np.mean([
                        fit_global_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, device=device) for cs in cal_ss
                    ]))
                ll_vf = fuse_calibrated_lls(vl, vw, vt)
                r = eval_ll_with_swapguard(ll_vf, all_chars, bin_pics, O_use, sink_temp=t_post * mult_mbr, device=device)
                ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"]); t1s.append(r["Top1_sink"])
        return ocfs, dsgs, mis, t1s

    s34 = ["s3", "s4"]
    s14 = ["s1", "s2", "s3", "s4"]

    for lbl, tid, sl, md, wq, mm, Om in [
        ("T2 v1 (s3/4, O_hyb)",             "T2", s34, "v1", 0.00, 0.80, O_hyb),
        ("T2 v2 (s3/4, O_hyb)",             "T2", s34, "v2", 0.00, 0.80, O_hyb),
        ("T2 v3 7v (s3/4, O_hyb)",          "T2", s34, "v3", 0.00, 0.80, O_hyb),
        ("T2 v3 8v+5%FQP (s3/4, O_hyb)",    "T2", s34, "v3", 0.05, 0.80, O_hyb),
        ("T2 v3 8v+5%FQP (s3/4, O_ex)",     "T2", s34, "v3", 0.05, 0.80, O_ex),
        ("T3 v1 (s3/4, O_hyb)",             "T3", s34, "v1", 0.00, 0.90, O_hyb),
        ("T3 v2 +5%Pois (s3/4, O_hyb)",     "T3", s34, "v2", 0.05, 0.90, O_hyb),
        ("T3 v3 +5%FQP (s3/4, O_hyb)",      "T3", s34, "v3", 0.05, 0.85, O_hyb),
        ("T3 v3 +8%FQP (s3/4, O_hyb)",      "T3", s34, "v3", 0.08, 0.85, O_hyb),
        ("T3 v3 +5%FQP (s3/4, O_ex)",       "T3", s34, "v3", 0.05, 0.85, O_ex),
        ("T3 v3 +8%FQP (s3/4, O_ex)",       "T3", s34, "v3", 0.08, 0.85, O_ex),
    ]:
        if Om is O_ex and not has_exact:
            continue
        ocfs, dsgs, mis, t1s = eval_config(tid, sl, md, wq, mm, Om)
        print(f"  {lbl:32s}: OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | Top1={np.mean(t1s):5.2f}% | MI={np.mean(mis):.3f}b | cells={[round(x,2) for x in ocfs]}", flush=True)

    # ---- SECTION 2: FULL ALL-8 BLOCKS (s1..s4 x mice1,mice2) ZERO-LEAKAGE V3 AUDIT ----
    print("\n" + "=" * 102)
    print("SECTION 2: FULL ALL-8 BLOCKS (s1..s4 x 2 mice) ZERO-LEAKAGE V3 AUDIT (LEAVE-ONE-SESSION-OUT)")
    print("=" * 102, flush=True)
    for lbl, tid, wq, mm, Om, usn in [
        ("T2 v3 7v ALL-8 (O_hyb)",          "T2", 0.00, 0.80, O_hyb, False),
        ("T2 v3 8v+5%FQP ALL-8 (O_hyb)",    "T2", 0.05, 0.80, O_hyb, False),
        ("T2 v4 8v+8%FQP ALL-8 (O_ex,0.65)","T2", 0.08, 0.65, O_ex,  False),
        ("T3 v3 7v ALL-8 (O_hyb)",          "T3", 0.00, 0.85, O_hyb, False),
        ("T3 v3 +8%FQP ALL-8 (O_hyb)",      "T3", 0.08, 0.85, O_hyb, False),
        ("T3 v3 +8%FQP ALL-8 (O_ex,0.85)",  "T3", 0.08, 0.85, O_ex,  False),
        ("T3 v4 +8%FQP (O_ex,T_sink*0.90)", "T3", 0.08, 0.90, O_ex,  True),
    ]:
        if Om is O_ex and not has_exact:
            continue
        ocfs, dsgs, mis, t1s = eval_config(tid, s14, "v3", wq, mm, Om, use_sink_nll=usn)
        print(f"  {lbl:34s}: OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | Top1={np.mean(t1s):5.2f}% | MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
