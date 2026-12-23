"""Round 6 — Track 1A Deep Sweep (`exp_r6_track1a_mg25_au_sweep.py`):
Tests `A_U`-mapped Post-EM MicroGaze (`mg25_au` +-2px across interior grid `t in {0.55, 0.65, 0.75, 0.85, 1.00}`
x `p in {0.05, 0.10, 0.15, 0.25}` PLUS `mg49_au` +-3px) with:
  - Strictly Nested LOFO hyperparameter selection (zero optimism!)
  - Exact analytical E[OCF_null]
  - Mandatory 4-Fold EM-SwapGuard NULL!
  - Saves winning `mg25_au` ALL-8 fold LLs to `prod_v6/track1a_mg25_au_cache/` for downstream stacking!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import (
    ALL_CNN,
    PROD_V6_DIR,
    W_CLEAN,
    _compute_em_shift_preds_gpu,
    eval_ll_exact_analytical,
    fuse_ctx,
    init_em_state,
    load_fold_bundle,
    run_em_rounds,
    score_post_em_microgaze_multi_gpu,
)
from neural_decoder import load_mouse_fine_train
from prod_common import compute_t2_fano_qp_ll, fit_global_temp_nll
from prod_task3_v5_p1 import GRID_25_2PX
from prod_train_v5 import V5_CNN_VIEWS
from siclink_core import CACHE_DIR, N_CHARS_TRAIN, load_mouse_train_tensors, load_train_pictures, zscore_session
from stn_v5 import PROD_V5_DIR, DifferentiableGabor

GRID_49_3PX = [(float(oy), float(ox)) for oy in range(-3, 4) for ox in range(-3, 4)]
TEMPS_AU = (0.55, 0.65, 0.75, 0.85, 1.00)
PRIORS_AU = (0.05, 0.10, 0.15, 0.25)


def score_au_grid_bundle(bundle, ctx, raw_1ch, g_map, include_49: bool, device: str) -> Dict[str, np.ndarray]:
    shift_coords = GRID_49_3PX if include_49 else GRID_25_2PX
    idx_25 = [shift_coords.index(sh) for sh in GRID_25_2PX]
    idx_49 = list(range(len(shift_coords)))
    configs = []
    for tg in TEMPS_AU:
        for pg in PRIORS_AU:
            configs.append((f"mg25_au_t{int(round(tg*100)):03d}_p{int(round(pg*100)):02d}", idx_25, tg, pg))
    if include_49:
        for tg in (0.65, 0.75, 0.85):
            for pg in (0.05, 0.10, 0.15):
                configs.append((f"mg49_au_t{int(round(tg*100)):03d}_p{int(round(pg*100)):02d}", idx_49, tg, pg))

    st = ctx["st"]
    view_lls = {cname: {} for cname, _, _, _ in configs}
    for vn in ALL_CNN:
        if W_CLEAN[vn] <= 0:
            continue
        vs = st[vn]
        preds_g = _compute_em_shift_preds_gpu(
            vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]],
            vs["cur_sh"], shift_coords, is_pyramid=vs["is_pyramid"], batch_size=256, device=device,
        )
        res_v = score_post_em_microgaze_multi_gpu(
            preds_g, shift_coords, vs["mu_al_cur"], vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"],
            configs=configs, A_U=vs["A_U_cur"], kappa=0.30, gain_sigma=0.20, device=device,
        )
        for cname, ll in res_v.items():
            view_lls[cname][vn] = ll
        del preds_g

    out = {}
    for cname, _, _, _ in configs:
        for vn in ALL_CNN:
            if W_CLEAN[vn] > 0:
                st[vn]["_tmp_ll"] = view_lls[cname][vn]
        out[cname] = fuse_ctx(bundle, ctx, key="_tmp_ll", use_tg=True, w_qp_use=0.08)
    for vn in ALL_CNN:
        st[vn].pop("_tmp_ll", None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift-mode", choices=["au", "skew_only", "skew_plus_au"], default="au")
    ap.add_argument("--skew-lam", type=float, default=5.0)
    ap.add_argument("--include-49", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    cache_dir = PROD_V6_DIR / f"track1a_au_cache_{args.drift_mode}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    m_all5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    buckets: Dict[str, List[np.ndarray]] = {}
    sg_nulls = []

    print("=" * 124)
    print(f"TRACK 1A DEEP SWEEP: A_U-MAPPED POST-EM MICROGAZE (25 & 49 SHIFTS, drift={args.drift_mode}, NESTED LOFO + 4-FOLD EM-SG)")
    print("=" * 124, flush=True)

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {v["name"]: load_mouse_train_tensors(mouse, rep_name=v["rep"], transform=v["tf"]) for v in V5_CNN_VIEWS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors["A2_v1pro_rc12_raw"][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        for val_s in range(4):
            cf = cache_dir / f"{mouse}_s{val_s+1}.npz"
            mf = cache_dir / f"{mouse}_s{val_s+1}_meta.json"
            if cf.exists() and mf.exists():
                with np.load(cf, allow_pickle=False) as z:
                    for k in z.files:
                        buckets.setdefault(k, []).append(z[k])
                meta = json.loads(mf.read_text())
                if "sg" in meta:
                    sg_nulls.append(meta["sg"])
                print(f"  [CACHE HIT {mouse} s{val_s+1}]", flush=True)
                continue

            t_f = time.time()
            bundle = load_fold_bundle(mouse, val_s, raw_1ch, raw_tensors, b24_z, aux_z, qp_oof, g_map, device)
            t_eval = bundle["t_post_oof"] * 0.70

            ctx = init_em_state(bundle, shuffle_perm=None)
            run_em_rounds(bundle, ctx, m_all5, lam_u=lam_u, drift_mode=args.drift_mode, skew_lam=args.skew_lam, device=device)
            res_f = score_au_grid_bundle(bundle, ctx, raw_1ch, g_map, include_49=args.include_49, device=device)
            del ctx

            for k, v in res_f.items():
                buckets.setdefault(k, []).append(v)

            r75 = eval_ll_exact_analytical(res_f["mg25_au_t075_p10"], all_chars, O_dir, t_eval, device=device)
            r65 = eval_ll_exact_analytical(res_f["mg25_au_t065_p10"], all_chars, O_dir, t_eval, device=device)
            r49 = eval_ll_exact_analytical(res_f["mg49_au_t075_p10"], all_chars, O_dir, t_eval, device=device) if args.include_49 else {"OCF": 0.0}
            print(f"  [{mouse} s{val_s+1}] ({time.time()-t_f:4.0f}s) mg25_au(0.75,.10)={r75['OCF']:5.2f} | (0.65,.10)={r65['OCF']:5.2f} | mg49_au(0.75,.10)={r49['OCF']:5.2f}", flush=True)

            meta = {}
            if (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3)):
                perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                ctx_n = init_em_state(bundle, shuffle_perm=perm_sg)
                run_em_rounds(bundle, ctx_n, m_all5, lam_u=lam_u, drift_mode=args.drift_mode, skew_lam=args.skew_lam, device=device)
                res_n = score_au_grid_bundle(bundle, ctx_n, raw_1ch, g_map, include_49=args.include_49, device=device)
                del ctx_n
                rn25 = eval_ll_exact_analytical(res_n["mg25_au_t075_p10"], all_chars, O_dir, t_eval, device=device)
                rn49 = eval_ll_exact_analytical(res_n["mg49_au_t075_p10"], all_chars, O_dir, t_eval, device=device) if args.include_49 else {"OCF": 0.0, "Top1": 0.0}
                sg_rec = {"fold": f"{mouse}_s{val_s+1}", "mg25_au_null": round(rn25["OCF"], 2), "mg25_au_t1": round(rn25["Top1"], 2), "mg49_au_null": round(rn49["OCF"], 2), "mg49_au_t1": round(rn49["Top1"], 2)}
                meta["sg"] = sg_rec
                sg_nulls.append(sg_rec)
                print(f"    [EM-SG NULL {mouse} s{val_s+1}] {sg_rec}", flush=True)

            np.savez(cf, **res_f)
            mf.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            del bundle, res_f
            torch.cuda.empty_cache()

    print("\n" + "-" * 124)
    print("ALL-8 SUMMARY & STRICTLY NESTED LOFO SELECTION (EXACT ANALYTICAL E[OCF_null], Tglob*0.65)")
    print("-" * 124, flush=True)
    keys = sorted(buckets.keys())
    fold_ocf = np.zeros((len(keys), 8), dtype=np.float64)
    fold_dsg = np.zeros((len(keys), 8), dtype=np.float64)
    summary = {}
    for ki, k in enumerate(keys):
        t_l = [fit_global_temp_nll(ll, all_chars, device=device, refine=True) for ll in buckets[k]]
        ocfs, dsgs, mis, t1s = [], [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([t_l[j] for j in range(bm, bm + 4) if j != fi]))
            r = eval_ll_exact_analytical(buckets[k][fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
        fold_ocf[ki] = ocfs; fold_dsg[ki] = dsgs
        summary[k] = {
            "ALL8": float(np.mean(ocfs)), "d_vs_v51": float(np.mean(ocfs) - 47.801),
            "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
            "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
            "folds": [round(x, 3) for x in ocfs],
            "T_oof_m1": float(np.mean(t_l[:4])), "T_oof_m2": float(np.mean(t_l[4:])),
        }
        print(
            f"  [{k:20s}] ALL8={np.mean(ocfs):6.3f} ({np.mean(ocfs)-47.801:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% "
            f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
            flush=True,
        )

    # Strictly Nested LOFO selection across all mg25_au (and across all mg25_au+mg49_au)
    for label, sub_keys in (("nested_mg25_au", [i for i, k in enumerate(keys) if k.startswith("mg25_")]), ("nested_all_au", list(range(len(keys))))):
        no, nd, chosen = [], [], []
        for fi in range(8):
            cal_idx = [j for j in range(8) if j != fi]
            best_ki = sub_keys[int(np.argmax(fold_ocf[sub_keys][:, cal_idx].mean(axis=1)))]
            chosen.append(keys[best_ki])
            no.append(float(fold_ocf[best_ki, fi])); nd.append(float(fold_dsg[best_ki, fi]))
        print(f"  >>> [{label:16s}] ALL8={np.mean(no):6.3f} ({np.mean(no)-47.801:+6.3f}) ex_dSG={np.mean(nd):+6.3f} | m1={np.mean(no[:4]):5.2f} m2={np.mean(no[4:]):5.2f} | chosen={chosen}", flush=True)
        summary[label] = {"ALL8": float(np.mean(no)), "ex_dSG": float(np.mean(nd)), "m1": float(np.mean(no[:4])), "m2": float(np.mean(no[4:])), "chosen": chosen}

    print(f"  4-Fold EM-SwapGuard NULL: {sg_nulls}", flush=True)
    out_p = PROD_V6_DIR / f"track1a_au_sweep_{args.drift_mode}.json"
    out_p.write_text(json.dumps({"summary": summary, "sg_nulls": sg_nulls}, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 1A DEEP SWEEP COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
