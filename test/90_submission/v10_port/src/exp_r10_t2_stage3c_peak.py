"""Stage 3C Interior-Peak Locator (`lam in {2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0}`) + 8/8 TrueUC_SG Audit.

Locates the exact interior peak on BOTH OCF and MI for the top-2 Stage 3B finalists
(`inEM_nc_Aff6_Bnc0.55_Znc` & `inEM_nc_v8c_Aff6_baseB_Znc`), verifying 8/8 3-way `TrueUC_SG` & `E2E_SG`
stay strictly at chance (~11.85) even at high `lam`. Saves directly into `t2_v10_all8_summary.json` under `stage3c_peak`.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from exp_r9_t2_super_em import OUT_DIR as SUP_R9_DIR
from exp_r10_neuroclip_v2_poc import PROD_V10_DIR
from exp_r10_t2_stage3b_sweep import eval_true_zero_leak_fixed_grid
from siclink_core import CACHE_DIR, N_CHARS_TRAIN, load_train_pictures
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v10_t2_all8_em import (
    V10_CV_DIR,
    build_shared_fold_geometry,
    eval_pregw_nc_strict_nested,
    load_all8_neuroclip_bundle,
)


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
        ra = []
        for g in geom:
            aff_trig = bool(affine_info["cv_folds"].get(g["fold_id"], {}).get("trig", False))
            with np.load(cdir / f"{g['fold_id']}_2dof.npz", allow_pickle=False) as z2:
                d2 = {
                    **g,
                    "ll_base": z2["ll_base"].astype(np.float32), "ll_base_sg": z2["ll_base_sg"].astype(np.float32),
                    "B_em": torch.as_tensor(z2["B_em"].astype(np.float32)), "B_em_sg": torch.as_tensor(z2["B_em_sg"].astype(np.float32)),
                }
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
        return ra

    recs_nc_a6 = _load_s2("inEM_nc")
    recs_v8c_a6 = _load_s2("inEM_nc_v8c")

    w_grid = (0.28, 0.32, 0.36)
    lam_grid = (2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00, 5.00)

    cands = [
        ("inEM_nc_Aff6_Bnc0.55_Znc_PEAK",   recs_nc_a6,  0.55, True, "loo_r20"),
        ("inEM_nc_v8c_Aff6_baseB_Znc_PEAK", recs_v8c_a6, 0.00, True, "loo_r20"),
    ]

    sum_p = PROD_V10_DIR / "t2_v10_all8_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    s3c = {}

    print("=" * 124)
    print("STAGE 3C: TRUE INTERIOR-PEAK LOCATOR (lam in {2.0..5.0}, STRICT NESTED + TRUE ZERO-LEAK + 8/8 3-WAY TrueUC_SG)")
    print("=" * 124, flush=True)

    for nm, recs_u, wbnc, uznc, gwm in cands:
        res = eval_pregw_nc_strict_nested(
            nm, recs_u, nc_recs, nc_ts, "ll_aff6", "mg49_t05",
            O_dir, all_chars, w_grid=w_grid, lam_grid=lam_grid,
            w_b_nc=wbnc, use_z_nc=uznc, gw_mode=gwm, run_sg=True, device=device,
        )
        tzl = eval_true_zero_leak_fixed_grid(
            recs_u, nc_recs, nc_ts, "ll_aff6", "mg49_t05", O_dir, all_chars,
            w_grid=w_grid, lam_grid=lam_grid,
            w_b_nc=wbnc, use_z_nc=uznc, gw_mode=gwm, device=device,
        )
        res["true_zero_leak_fixed"] = tzl
        best_tzl_k = max(tzl.keys(), key=lambda k: tzl[k]["ALL8"])
        bt = tzl[best_tzl_k]
        res["best_true_zero_leak_key"] = best_tzl_k
        res["best_true_zero_leak"] = bt
        s3c[nm] = res
        print(
            f"    -> TRUE_ZERO_LEAK PEAK [{nm}] {best_tzl_k}: ALL8={bt['ALL8']:.3f} (7f={bt['mean7_no_aff6']:.3f}, "
            f"ex_dSG={bt['ex_dSG']:+.3f}, MI={bt['MI']:.4f}b, m1={bt['m1']:.2f}, m2={bt['m2']:.2f}) folds={bt['folds']}",
            flush=True,
        )
        print(f"       NESTED chosen_w_lam={res['nested']['chosen_w_lam']}", flush=True)
        for lam in lam_grid:
            row_s = " | ".join([f"w{w:.2f}:{tzl[f'w{w:.2f}_l{lam:.2f}']['ALL8']:.3f}(7f:{tzl[f'w{w:.2f}_l{lam:.2f}']['mean7_no_aff6']:.3f},MI:{tzl[f'w{w:.2f}_l{lam:.2f}']['MI']:.4f})" for w in w_grid])
            print(f"       lam={lam:4.2f}: {row_s}", flush=True)

    summary["stage3c_peak"] = s3c
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> STAGE 3C COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved into {sum_p} <<<", flush=True)


if __name__ == "__main__":
    main()
