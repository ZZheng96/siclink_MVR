"""Final Zero-Leakage OOF CV & SwapGuard Audit of Production v2 (4-Paradigm: A1..A4 + A5_V1PyramidSE + KRR + Contrastive + Gain-Invariant Poisson)."""
from __future__ import annotations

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
from prod_common import CNN_VIEWS, PROD_DIR, fit_global_temp_nll, fuse_calibrated_lls
from prod_task3 import build_physical_poisson_rates_and_weights, gain_invariant_poisson_ll

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"


def main():
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    w_v1 = {
        "A1_v1pro_rc12_ansc": 0.27, "A2_v1pro_rc12_raw": 0.27,
        "A3_v1pro_rc12ns_ansc": 0.17, "A4_v1pro_bin5_ansc": 0.11,
        "KRR": 0.06, "C_contrastive_fine24": 0.12,
    }
    w_v2_t2 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24": 0.12,
    }
    w_v2_t3 = {
        "A1_v1pro_rc12_ansc": 0.21 * 0.95, "A2_v1pro_rc12_raw": 0.21 * 0.95,
        "A3_v1pro_rc12ns_ansc": 0.13 * 0.95, "A4_v1pro_bin5_ansc": 0.08 * 0.95,
        A5_NAME: 0.20 * 0.95, "KRR": 0.05 * 0.95, "C_contrastive_fine24": 0.12 * 0.95, "GainInvPois": 0.05,
    }

    # Precompute leak-free Gain-Inv Poisson OOF LLs on rep=0..2 -> rep=3 (s3, s4)
    oof_pois = {}
    for mouse in ("mice1", "mice2"):
        ev_raw, _, U_r = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        D_r = U_r * ev_raw.shape[-1]
        tr3 = ev_raw[:, :, :3]
        y_all = np.mean([tr3[os].mean(1).reshape(N_CHARS_TRAIN, D_r) for os in range(4)], axis=0)
        for s in (2, 3):
            y_s = tr3[s].mean(1).reshape(N_CHARS_TRAIN, D_r)
            mu_k = fit_predict_krr(K_full, K_full, 0.4 * y_s + 0.6 * y_all, lam=0.35, loo=True)
            mu_r = tr3[s].mean(axis=(0, 1)).reshape(1, D_r)
            sd_r = np.maximum(tr3[s].std(axis=(0, 1)).reshape(1, D_r), 1e-6)
            rates, w_p = build_physical_poisson_rates_and_weights(tr3, (mu_k - mu_r) / sd_r, s)
            oof_pois[(mouse, f"s{s+1}")] = gain_invariant_poisson_ll(ev_raw[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates, w_p)

    print("=" * 96)
    print("FINAL ZERO-LEAKAGE CROSS-FOLD OOF CV + SWAPGUARD AUDIT: PROD V1 (3-FAM) vs PROD V2 (4-PARADIGM + A5)")
    print("=" * 96, flush=True)

    for task_id, mult_mbr, w_v2 in [("T2", 0.80, w_v2_t2), ("T3", 0.90, w_v2_t3)]:
        for lbl, wmap, use_a5, use_pois in [
            (f"Prod v1 ({task_id}, 3-FAM)", w_v1, False, False),
            (f"Prod v2 ({task_id}, +A5{'+Pois' if task_id=='T3' else ''})", w_v2, True, task_id == "T3"),
        ]:
            ocfs, dsgs, mis = [], [], []
            for mouse in ("mice1", "mice2"):
                oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
                oof_c = OOF_DIR / "F3_contrastive_fine24"
                for val_s, cal_s in [("s3", "s4"), ("s4", "s3")]:
                    cl, cw, ct, vl, vw, vt = [], [], [], [], [], []
                    names_cnn = [v["name"] for v in CNN_VIEWS] + ([A5_NAME] if use_a5 else [])
                    for vn in names_cnn:
                        vd = PROD_DIR / mouse / vn
                        lc = np.load(vd / f"oof_{task_id}_{cal_s}.npy")
                        lv = np.load(vd / f"oof_{task_id}_{val_s}.npy")
                        tc = fit_global_temp_nll(lc, all_chars, device=device)
                        cl.append(lc); cw.append(wmap[vn]); ct.append(tc)
                        vl.append(lv); vw.append(wmap[vn]); vt.append(tc)
                    for nm, fc, fv in [
                        ("KRR", oof_k / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_k / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                        ("C_contrastive_fine24", oof_c / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_c / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                    ]:
                        lc, lv = np.load(fc), np.load(fv)
                        tc = fit_global_temp_nll(lc, all_chars, device=device)
                        cl.append(lc); cw.append(wmap[nm]); ct.append(tc)
                        vl.append(lv); vw.append(wmap[nm]); vt.append(tc)
                    if use_pois:
                        lc = oof_pois[(mouse, cal_s)]; lv = oof_pois[(mouse, val_s)]
                        tc = fit_global_temp_nll(lc, all_chars, device=device)
                        cl.append(lc); cw.append(wmap["GainInvPois"]); ct.append(tc)
                        vl.append(lv); vw.append(wmap["GainInvPois"]); vt.append(tc)
                    t_post = fit_global_temp_nll(fuse_calibrated_lls(cl, cw, ct), all_chars, device=device)
                    ll_vf = fuse_calibrated_lls(vl, vw, vt)
                    r = eval_ll_with_swapguard(ll_vf, all_chars, bin_pics, O_mat, sink_temp=t_post * mult_mbr, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"])
            print(f"  {lbl:28s}: OCF={np.mean(ocfs):.3f} | dSG={np.mean(dsgs):+.3f} | MI={np.mean(mis):.3f}b | cells={[round(x,2) for x in ocfs]}", flush=True)


if __name__ == "__main__":
    main()
