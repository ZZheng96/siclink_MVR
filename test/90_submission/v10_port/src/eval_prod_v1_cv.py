"""Post-Training Zero-Leakage OOF Audit of Production V1_Pro 3-Paradigm Ensemble + Calibrated Expected-OCF SwapGuard Check."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from siclink_core import (
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from ocf_optimizer import optimize_expected_ocf_twophase
from prod_common import CNN_VIEWS, PROD_DIR, fit_global_temp_nll, fuse_calibrated_lls, load_scorer

OOF_DIR = Path("/data/siclink/work/oof_ll")


def main():
    device = "cuda:0"
    _, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)

    w_map = {
        "A1_v1pro_rc12_ansc": 0.27,
        "A2_v1pro_rc12_raw": 0.27,
        "A3_v1pro_rc12ns_ansc": 0.17,
        "A4_v1pro_bin5_ansc": 0.11,
        "KRR": 0.06,
        "C_contrastive_fine24": 0.12,
    }

    print("=" * 92)
    print("PRODUCTION V1_PRO 3-PARADIGM ZERO-LEAKAGE OOF CV AUDIT (PRE-EM, BINARY MBR)")
    print("=" * 92, flush=True)

    fused_oof = {}
    t_post_map = {}
    for task_id, mult_mbr in [("T2", 0.80), ("T3", 0.90)]:
        scores_m = []
        dsg_m = []
        for mouse in ["mice1", "mice2"]:
            oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
            oof_c = OOF_DIR / "F3_contrastive_fine24"
            # Strict cross-fold temps: evaluate s3 using temps fitted on s4, evaluate s4 using temps fitted on s3!
            for val_s, cal_s in [("s3", "s4"), ("s4", "s3")]:
                cal_lls, cal_ws, cal_ts = [], [], []
                val_lls, val_ws, val_ts = [], [], []
                for vcfg in CNN_VIEWS:
                    vdir = PROD_DIR / mouse / vcfg["name"]
                    ll_cal = np.load(vdir / f"oof_{task_id}_{cal_s}.npy")
                    ll_val = np.load(vdir / f"oof_{task_id}_{val_s}.npy")
                    t_c = fit_global_temp_nll(ll_cal, all_chars, device=device)
                    cal_lls.append(ll_cal); cal_ws.append(w_map[vcfg["name"]]); cal_ts.append(t_c)
                    val_lls.append(ll_val); val_ws.append(w_map[vcfg["name"]]); val_ts.append(t_c)
                for lbl, fn_cal, fn_val in [
                    ("KRR", oof_k / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_k / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                    ("C_contrastive_fine24", oof_c / f"ll_{task_id}_{mouse}_{cal_s}.npy", oof_c / f"ll_{task_id}_{mouse}_{val_s}.npy"),
                ]:
                    ll_cal = np.load(fn_cal); ll_val = np.load(fn_val)
                    t_c = fit_global_temp_nll(ll_cal, all_chars, device=device)
                    cal_lls.append(ll_cal); cal_ws.append(w_map[lbl]); cal_ts.append(t_c)
                    val_lls.append(ll_val); val_ws.append(w_map[lbl]); val_ts.append(t_c)

                ll_cal_f = fuse_calibrated_lls(cal_lls, cal_ws, cal_ts)
                ll_val_f = fuse_calibrated_lls(val_lls, val_ws, val_ts)
                t_post = fit_global_temp_nll(ll_cal_f, all_chars, device=device)
                r = eval_ll_with_swapguard(ll_val_f, all_chars, bin_pics, O_mat, sink_temp=t_post * mult_mbr, device=device)
                scores_m.append(r["OCF_mbr"])
                dsg_m.append(r["Delta_SwapGuard"])
                fused_oof[(task_id, mouse, val_s)] = ll_val_f
                t_post_map[(task_id, mouse, val_s)] = t_post
                print(f"  [{task_id} {mouse} {val_s}] MI={r['MI_bits']:.3f}b Top1={r['Top1_raw']:.1f}%->{r['Top1_sink']:.1f}% "
                      f"OCF={r['OCF_mbr']:.2f} (dSG={r['Delta_SwapGuard']:+.2f}) T_post={t_post:.3f}", flush=True)
        print(f"  >>> {task_id} MEAN (PRE-EM, BINARY MBR): OCF={np.mean(scores_m):.2f} | dSG={np.mean(dsg_m):+.2f} <<<\n", flush=True)

    # Check Calibrated Expected-OCF Continuous Optimization on ACTUAL V1_Pro 3-FAM posteriors (N=256)!
    print("=" * 92)
    print("CALIBRATED EXPECTED-OCF CONTINUOUS OPTIMIZATION + SWAPGUARD AUDIT (N=256)")
    print("=" * 92, flush=True)
    rng = np.random.default_rng(77)
    sl = np.sort(rng.choice(N_CHARS_TRAIN, size=256, replace=False))
    gt = bin_pics[sl]
    perm = rng.permutation(N_CHARS_TRAIN)[sl]

    for key in [("T3", "mice1", "s4"), ("T3", "mice2", "s3"), ("T2", "mice2", "s3")]:
        ll = fused_oof[key]
        t_post = t_post_map[key]
        mult_mbr = 0.80 if key[0] == "T2" else 0.90
        P_mbr = sinkhorn_log(ll, temp=t_post * mult_mbr, device=device)
        mbr = mbr_select(P_mbr, O_mat, device=device)
        o_m = float(official_ocf_score(bin_pics[mbr[sl]], gt, device=device, batch_size=64).mean())
        o_ms = float(official_ocf_score(bin_pics[mbr[perm]], gt, device=device, batch_size=64).mean())
        print(f"\n  [{key}] Binary MBR: real={o_m:.2f} | swap={o_ms:.2f} | dSG={o_m-o_ms:+.2f}", flush=True)

        for t_mult, nf, na, lr_v in [(1.10, 32, 0, 0.14), (1.25, 32, 0, 0.14)]:
            P_ocf = sinkhorn_log(ll, temp=t_post * t_mult, device=device)
            out_r, st_r = optimize_expected_ocf_twophase(
                P_ocf[sl], mbr[sl], bin_pics, maxp_thresh=0.80, mc_k=16,
                n_fast_steps=nf, n_align_steps=na, lr_fast=lr_v, eval_k=32, accept_margin=0.08,
                batch_rows=8, device=device, seed=42, verbose_every=0,
            )
            out_s, _ = optimize_expected_ocf_twophase(
                P_ocf[perm], mbr[perm], bin_pics, maxp_thresh=0.80, mc_k=16,
                n_fast_steps=nf, n_align_steps=na, lr_fast=lr_v, eval_k=32, accept_margin=0.08,
                batch_rows=8, device=device, seed=43, verbose_every=0,
            )
            or_ = float(official_ocf_score(out_r.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
            os_ = float(official_ocf_score(out_s.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
            spr = st_r["elapsed_s"] / max(st_r["n_opt"], 1)
            print(f"    T={t_mult:.2f}*T_post ({nf}f+{na}a): real={or_:.2f} ({or_-o_m:+.2f}) | swap={os_:.2f} | "
                  f"dSG={or_-os_:+.2f} ({(or_-os_)-(o_m-o_ms):+.2f}) | acc={st_r['accept_rate']*100:.0f}% | {spr:.3f}s/row", flush=True)


if __name__ == "__main__":
    main()
