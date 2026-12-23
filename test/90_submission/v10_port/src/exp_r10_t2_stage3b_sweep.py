"""Stage 3B Fast Post-EM GW Lambda Sweep (`lam in {1.50, 1.75, 2.00, 2.25}`) on Cached Stage 2 V10 EM Outputs.

Evaluates top Stage-3 candidates with 100% Strict Nested-LOFO, TRUE zero-leakage Fixed `(w, lam)` table,
7-fold non-Aff6 average, MI, and full 8/8 3-way `TrueUC_SG`, saving directly into
`/data/siclink/work/prod_v10/t2_v10_all8_summary.json` under `stage3b_lam_sweep`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import eval_ll_exact_analytical
from exp_r9_t2_super_em import OUT_DIR as SUP_R9_DIR
from exp_r10_neuroclip_v2_poc import PROD_V10_DIR
from prod_common import fit_global_temp_nll, fuse_calibrated_lls
from siclink_core import CACHE_DIR, N_CHARS_TRAIN, load_train_pictures
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v10_t2_all8_em import (
    NC_FAMS,
    V10_CV_DIR,
    _run_post_gw_dispatch,
    augment_b_with_nc,
    build_shared_fold_geometry,
    build_triple_nc_for_folds,
    eval_pregw_nc_strict_nested,
    load_all8_neuroclip_bundle,
)


def eval_true_zero_leak_fixed_grid(
    em_recs, nc_recs, nc_ts, nc_mode, mg_key, O_dir, all_chars,
    w_grid, lam_grid, w_b_nc, use_z_nc, gw_mode, device="cuda:0",
):
    """Exact zero-leakage fixed `(w, lam)` evaluation: outer fold `fi` never enters any denominator."""
    ts_base_all = [fit_global_temp_nll(r["ll_base"], all_chars, device=device) for r in em_recs]
    nc_lofo, _ = build_triple_nc_for_folds(nc_recs, nc_ts, nc_mode, mg_key, fams=NC_FAMS)
    b_nc_key = "B_nc_vis_aff6" if nc_mode == "ll_aff6" else "B_nc_vis_2dof"

    def _zb(fi):
        er, nr = em_recs[fi], nc_recs[fi]
        Zr = [(er["Z4_a"].to(device), er["Zm_a"].to(device), er["ww_a"].to(device)), (er["Z4_p"].to(device), er["Zm_p"].to(device), er["ww_p"].to(device))]
        if use_z_nc:
            Zr.append((nr["Z4_nc"].to(device), nr["Zm_nc"].to(device), nr["ww_nc"].to(device)))
        Br = augment_b_with_nc(er["B_em"].to(device), nr[b_nc_key].to(device), w_b_nc)
        Kv = er["K_vis"].to(device) if gw_mode == "joint_krr_g0.30_r20" else None
        Kev = (er["ev_k"].to(device), er["V_k"].to(device)) if gw_mode.startswith("par_krr") else None
        return Zr, Br, Kv, Kev

    # Precompute inner nc_in and t_nc_in for every outer fold fi
    outer_ctx = []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        icm = {cj: [k for k in cjs if k != cj] for cj in cjs}
        nc_in, _ = build_triple_nc_for_folds(nc_recs, nc_ts, nc_mode, mg_key, fams=NC_FAMS, cal_override=icm)
        t_nc_in = {cj: fit_global_temp_nll(nc_in[cj], all_chars, device=device) for cj in cjs}
        outer_ctx.append((cjs, icm, nc_in, t_nc_in))

    out = {}
    for w in w_grid:
        for lam in lam_grid:
            ocfs, dsgs, mis = [], [], []
            for fi in range(8):
                cjs, icm, nc_in, t_nc_in = outer_ctx[fi]
                in_u, in_tu = {}, {}
                for cj in cjs:
                    ic = icm[cj]
                    lu = em_recs[cj]["ll_base"] if w == 0.0 else fuse_calibrated_lls(
                        [em_recs[cj]["ll_base"], nc_in[cj]], [1.0 - w, w],
                        [float(np.mean([ts_base_all[k] for k in ic])), float(np.mean([t_nc_in[k] for k in ic]))],
                    )
                    in_u[cj] = lu
                    in_tu[cj] = fit_global_temp_nll(lu, all_chars, device=device)
                in_tpg = {}
                for cj in cjs:
                    ic = icm[cj]
                    Zc, Bc, Kvc, Kevc = _zb(cj)
                    lp_c = _run_post_gw_dispatch(in_u[cj], float(np.mean([in_tu[k] for k in ic])), Zc, Bc, Kvc, Kevc, gw_mode, lam, device=device)
                    in_tpg[cj] = fit_global_temp_nll(lp_c, all_chars, device=device)
                    del Zc, Bc, Kvc, Kevc
                lu_o = em_recs[fi]["ll_base"] if w == 0.0 else fuse_calibrated_lls(
                    [em_recs[fi]["ll_base"], nc_lofo[fi]], [1.0 - w, w],
                    [float(np.mean([ts_base_all[j] for j in cjs])), float(np.mean([t_nc_in[j] for j in cjs]))],
                )
                Zr, Br, Kv, Kev = _zb(fi)
                lp_o = _run_post_gw_dispatch(lu_o, float(np.mean(list(in_tu.values()))), Zr, Br, Kv, Kev, gw_mode, lam, device=device)
                ev = eval_ll_exact_analytical(lp_o, all_chars, O_dir, sink_temp=float(np.mean(list(in_tpg.values()))) * 0.65, device=device)
                ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"])
                del Zr, Br, Kv, Kev
            torch.cuda.empty_cache()
            out[f"w{w:.2f}_l{lam:.2f}"] = {
                "ALL8": round(float(np.mean(ocfs)), 4),
                "mean7_no_aff6": round(float(np.mean(ocfs[1:])), 4),
                "ex_dSG": round(float(np.mean(dsgs)), 4),
                "MI": round(float(np.mean(mis)), 4),
                "m1": round(float(np.mean(ocfs[:4])), 3),
                "m2": round(float(np.mean(ocfs[4:])), 3),
                "folds": [round(x, 2) for x in ocfs],
            }
    return out


def main():
    t0 = time.time()
    device = "cuda:0"
    wait_for_free_vram(2.5)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    affine_info = json.loads((SUP_R9_DIR / "r9_t2_super_em_summary.json").read_text())["affine6_diag"]
    nc_recs, nc_ts = load_all8_neuroclip_bundle(raw_1ch, fe_dog, affine_info, all_chars, n_seeds=5, device=device)
    geom = build_shared_fold_geometry(raw_1ch, ref_stats, device=device)

    def _load_s2(vname: str):
        cdir = V10_CV_DIR / vname
        r2, ra = [], []
        for g in geom:
            aff_trig = bool(affine_info["cv_folds"].get(g["fold_id"], {}).get("trig", False))
            with np.load(cdir / f"{g['fold_id']}_2dof.npz", allow_pickle=False) as z2:
                d2 = {
                    **g,
                    "ll_base": z2["ll_base"].astype(np.float32), "ll_base_sg": z2["ll_base_sg"].astype(np.float32),
                    "B_em": torch.as_tensor(z2["B_em"].astype(np.float32)), "B_em_sg": torch.as_tensor(z2["B_em_sg"].astype(np.float32)),
                }
            r2.append(d2)
            if aff_trig and (cdir / f"{g['fold_id']}_aff6.npz").exists():
                with np.load(cdir / f"{g['fold_id']}_aff6.npz", allow_pickle=False) as za:
                    da = {
                        **g,
                        "ll_base": za["ll_base"].astype(np.float32), "ll_base_sg": d2["ll_base_sg"],
                        "B_em": torch.as_tensor(za["B_em"].astype(np.float32)), "B_em_sg": d2["B_em_sg"],
                    }
                ra.append(da)
            else:
                ra.append(d2)
        return r2, ra

    _, recs_nc_a6 = _load_s2("inEM_nc")
    _, recs_v8c_a6 = _load_s2("inEM_nc_v8c")

    w_grid = (0.24, 0.28, 0.32, 0.36, 0.40)
    lam_grid = (1.50, 1.75, 2.00, 2.25)

    cands = [
        ("inEM_nc_Aff6_Bnc0.55_Znc_L1522",        recs_nc_a6,  0.55, True, "loo_r20"),
        ("inEM_nc_v8c_Aff6_baseB_Znc_L1522",      recs_v8c_a6, 0.00, True, "loo_r20"),
        ("inEM_nc_v8c_Aff6_baseB_Znc_par15_L1522",recs_v8c_a6, 0.00, True, "par_krr_w0.15_rk4"),
        ("inEM_nc_v8c_Aff6_baseB_Znc_jkrr30_L1522",recs_v8c_a6,0.00, True, "joint_krr_g0.30_r20"),
    ]

    sum_p = PROD_V10_DIR / "t2_v10_all8_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    s3b = {}

    print("=" * 124)
    print("STAGE 3B: TOP-4 CANDIDATES LAMBDA SWEEP (lam in {1.50, 1.75, 2.00, 2.25}, STRICT NESTED + TRUE ZERO-LEAK FIXED + 8/8 SG)")
    print("=" * 124, flush=True)

    for nm, recs_u, wbnc, uznc, gwm in cands:
        res = eval_pregw_nc_strict_nested(
            nm, recs_u, nc_recs, nc_ts, "ll_aff6", "mg49_t05",
            O_dir, all_chars, w_grid=w_grid, lam_grid=lam_grid,
            w_b_nc=wbnc, use_z_nc=uznc, gw_mode=gwm, run_sg=True, device=device,
        )
        tzl = eval_true_zero_leak_fixed_grid(
            recs_u, nc_recs, nc_ts, "ll_aff6", "mg49_t05", O_dir, all_chars,
            w_grid=(0.28, 0.32, 0.36), lam_grid=lam_grid,
            w_b_nc=wbnc, use_z_nc=uznc, gw_mode=gwm, device=device,
        )
        res["true_zero_leak_fixed"] = tzl
        best_tzl_k = max(tzl.keys(), key=lambda k: tzl[k]["ALL8"])
        bt = tzl[best_tzl_k]
        res["best_true_zero_leak_key"] = best_tzl_k
        res["best_true_zero_leak"] = bt
        s3b[nm] = res
        print(
            f"    -> TRUE_ZERO_LEAK PEAK [{nm}] {best_tzl_k}: ALL8={bt['ALL8']:.3f} (7f={bt['mean7_no_aff6']:.3f}, "
            f"ex_dSG={bt['ex_dSG']:+.3f}, MI={bt['MI']:.4f}b, m1={bt['m1']:.2f}, m2={bt['m2']:.2f}) folds={bt['folds']}",
            flush=True,
        )
        for lam in lam_grid:
            row_s = " | ".join([f"w{w:.2f}:{tzl[f'w{w:.2f}_l{lam:.2f}']['ALL8']:.3f}(7f:{tzl[f'w{w:.2f}_l{lam:.2f}']['mean7_no_aff6']:.3f},MI:{tzl[f'w{w:.2f}_l{lam:.2f}']['MI']:.4f})" for w in (0.28, 0.32, 0.36)])
            print(f"       lam={lam:.2f}: {row_s}", flush=True)

    summary["stage3b_lam_sweep"] = s3b
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> STAGE 3B COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved into {sum_p} <<<", flush=True)


if __name__ == "__main__":
    main()
