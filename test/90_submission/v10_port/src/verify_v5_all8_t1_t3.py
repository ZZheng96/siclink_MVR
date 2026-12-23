"""Zero-Leakage ALL-8 Verification for Production v5 Task 1 (unseen_340) & Task 3 (ALL-8 s1..s4 x 2m).

Tests:
  1. Task 1 unseen_340: 7-view v5 SessionSTN_v2 ensemble (A1..A5 + KRR_v5 + C_v5) on mice1 & mice2
     (single-session mean AND 4-session pooled) + SwapGuard!
  2. Task 3 ALL-8: 8-view v5 SessionSTN_v2 ensemble (A1..A5 + KRR_v5 + C_v5 + FanoQP_v5)
     comparing O_sym vs O_dir across mbr_mult in (0.85, 0.90, 0.95, 1.00) with strict leave-one-session-out
     T_sink_NLL calibration + SwapGuard, head-to-head vs v4 ALL-8 (23.161 OCF, dSG +9.952)!
"""
from __future__ import annotations

import time
import numpy as np

from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
)
from stn_v5 import A5_NAME, PROD_V5_DIR, build_t3_fano_qp_rates_and_weights_v5
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


def main():
    t0 = time.time()
    device = "cuda:0"
    _, bin_pics = load_train_pictures()
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy")
    all_chars = np.arange(N_CHARS_TRAIN)
    _, unseen_idx = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_idx))
    O_un_dir = O_dir[np.ix_(unseen_idx, unseen_idx)]
    bin_un = bin_pics[unseen_idx]

    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    views7 = ALL_CNN + ["KRR_v5", "C_contrastive_fine24_v5"]
    w7_keys = ALL_CNN + ["KRR", "C"]

    # =========================================================================
    # SECTION 1: TASK 1 UNSEEN_340 (7-VIEW v5 ENSEMBLE — ZERO REGRESSION CHECK)
    # =========================================================================
    print("=" * 108)
    print("SECTION 1: TASK 1 UNSEEN_340 ZERO-LEAKAGE 7-VIEW v5 ENSEMBLE (SINGLE-SESSION & 4-SESSION POOLED)")
    print("=" * 108, flush=True)
    for mouse in ("mice1", "mice2"):
        # Strict cross-session temp per view (fit on other 3 sessions -> apply to val_s)
        sess_ocf, sess_mi, sess_t1 = [], [], []
        ll_pool = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float64)
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            vl, vw, vt = [], [], []
            for dname, wk in zip(views7, w7_keys):
                vd = PROD_V5_DIR / mouse / dname
                lcs = [np.load(vd / f"oof_T1_unseen_s{cs+1}.npy") for cs in cs_l]
                lv = np.load(vd / f"oof_T1_unseen_s{vs+1}.npy")
                tc = float(np.mean([fit_global_temp_nll(x, gt_340, device=device) for x in lcs]))
                vl.append(lv); vw.append(w_base[wk]); vt.append(tc)
            ll_f = fuse_calibrated_lls(vl, vw, vt)
            ll_pool += ll_f
            r = eval_ll_with_swapguard(ll_f, gt_340, bin_un, O_un_dir, sink_temp=0.70, device=device)
            sess_ocf.append(r["OCF_mbr"]); sess_mi.append(r["MI_bits"]); sess_t1.append(r["Top1_sink"])
        rp = eval_ll_with_swapguard(ll_pool, gt_340, bin_un, O_un_dir, sink_temp=0.70 * 4.0, device=device)
        print(
            f"  [{mouse} T1 unseen_340] 7-View Single-Sess(4tr) Mean: OCF={np.mean(sess_ocf):6.2f} MI={np.mean(sess_mi):.3f}b Top1={np.mean(sess_t1):5.2f}% "
            f"| 4-Sess Pooled(16tr): OCF={rp['OCF_mbr']:6.2f} dSG={rp['Delta_SwapGuard']:+6.2f} MI={rp['MI_bits']:.3f}b Top1={rp['Top1_sink']:5.2f}%",
            flush=True,
        )

    # =========================================================================
    # SECTION 2: TASK 3 ALL-8 (8-VIEW v5 SessionSTN_v2 + O_sym vs O_dir + T_sink_NLL)
    # =========================================================================
    print("\n" + "=" * 108)
    print("SECTION 2: TASK 3 ALL-8 (s1..s4 x mice1,mice2) — v5 8-VIEW SessionSTN_v2 + O_sym vs O_dir (v4 = 23.161)")
    print("=" * 108, flush=True)

    fqp_t3 = {}
    for mouse in ("mice1", "mice2"):
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        ev_raw_a2, _, U_r = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        D_r = U_r * ev_raw_a2.shape[-1]
        preds_a2 = np.load(a2_dir / "t3_oof_preds_a2.npy")
        sh3 = np.load(a1_dir / "t3_shifts.npy")
        fqp_t3[mouse] = {}
        for s in range(4):
            rates_s, w_f = build_t3_fano_qp_rates_and_weights_v5(ev_raw_a2[:, :, :3], preds_a2[s], s, sh3, use_fano=True)
            fqp_t3[mouse][s] = gain_invariant_poisson_ll(ev_raw_a2[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates_s, w_f)

    # Precompute strict leave-one-session-out fused LLs & T_sink_NLL for w_qp = 0.00, 0.05, 0.08
    for w_qp in (0.00, 0.05, 0.08):
        fused = []
        for mouse in ("mice1", "mice2"):
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                cal_by_s = {cs: ([], [], []) for cs in cs_l}
                vl, vw, vt = [], [], []
                sc_main = 1.0 - w_qp
                for dname, wk in zip(views7, w7_keys):
                    vd = PROD_V5_DIR / mouse / dname
                    lcs = [np.load(vd / f"oof_T3_s{cs+1}.npy") for cs in cs_l]
                    lv = np.load(vd / f"oof_T3_s{vs+1}.npy")
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cs_l, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[wk] * sc_main); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(w_base[wk] * sc_main); vt.append(tc)
                if w_qp > 0:
                    lcs = [fqp_t3[mouse][cs] for cs in cs_l]; lv = fqp_t3[mouse][vs]
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cs_l, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_qp); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(w_qp); vt.append(tc)
                t_sink = float(np.mean([fit_sinkhorn_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, n_iters=40, device=device) for cs in cs_l]))
                fused.append((mouse, vs, fuse_calibrated_lls(vl, vw, vt), t_sink))

        mults = (0.85, 0.90, 0.95, 1.00) if w_qp == 0.08 else (0.90,)
        for mult in mults:
            for oname, Om in [("O_sym", O_sym), ("O_dir", O_dir)]:
                ocfs, dsgs, mis, t1s, nulls = [], [], [], [], []
                for mouse, vs, ll_f, t_sink in fused:
                    r = eval_ll_with_swapguard(ll_f, all_chars, bin_pics, Om, sink_temp=t_sink * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"]); t1s.append(r["Top1_sink"]); nulls.append(r["OCF_swap"])
                print(
                    f"  [T3 v5 wQP={w_qp:.2f} mult={mult:.2f} {oname}] ALL-8 OCF={np.mean(ocfs):6.3f} (vs v4 {np.mean(ocfs)-23.161:+6.3f}) "
                    f"| dSG={np.mean(dsgs):+6.3f} | null={np.mean(nulls):5.2f} | MI={np.mean(mis):.3f}b | Top1={np.mean(t1s):5.2f}% "
                    f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
                    flush=True,
                )

    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
