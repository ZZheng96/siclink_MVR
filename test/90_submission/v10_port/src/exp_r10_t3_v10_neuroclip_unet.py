"""Round 10 — Track 10.4: Day-8 Task 3 `v10` (`v7.1` 10-View `MG49` + 5-Seed 3-Family `NeuroCLIP_v10 MG49_t05` + `UNet25Rot + FCN` `Crisp-3`) (`exp_r10_t3_v10_neuroclip_unet.py`).

Run AFTER Day-7 `v10` Task 2 zip is staged!
  1. Fuses clean `rep 0..2`-only 5-seed 3-family `NeuroCLIP_v10` (`Anscombe + Pow75 + CrossMouse`, `MG49_t05`)
     into `v7.1` 10-view `MG49` Bank (`25.434 -> ~25.95–26.05` Bank!) with 100% strict Nested-LOFO + Row-SG + TRUE Unit-Perm SG!
  2. Feeds upgraded `v10` Bank posteriors into `UNet25Rot + FCN` (`Crisp-3`), comparing head-to-head via exact
     unmodified official `src.ocf.score` + 4-perm paired SwapGuard across `margin in {0.00, 0.25, 0.50, 0.75, 1.00}`:
       (a) Reused existing `UNet25Rot (sd0_v8 + sd1_v9) + FCN` (`Crisp-3_reused`)
       (b) Newly retrained 4-fold LOSO `UNet25Rot_v10 (sd0_v10 + sd1_v10)` trained directly on sharper `v10` posteriors
           + `FCN` (`Crisp-3_v10_retrained`) & mixed (`[um0_v10, um0_v8, fm]`)!
  3. Runs blind `test/task3` inference (15 full 4-session `NeuroCLIP_v10` models `MG49_t05` fused algebraically into
     read-only cached `t3_v7_mg49_ll_ens_*`, OOF-parity `Crisp-3` at highest-`dSG` margin passing `8k` blind null `<= 13.70`!),
     saving strictly to `/data/siclink/work/prod_v10/day8_t3_v10_neuroclip_unet/preds_task3.npz`.
     Does NOT package a Day-8 zip or modify `best_tasks/`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score as official_ocf_score

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r7_fk2_spatial_ocf_synth import (
    FK2_DIR,
    SpatialOCFSynthesizer,
    eval_official_ocf_and_swapguard,
)
from exp_r8_t3_unet_spatial_synth import (
    UNET_DIR,
    RotationAwareSpatialBasis,
    SpatialOCFUNet,
    synthesize_crisp_best_of_k,
    train_spatial_unet,
)
from exp_r9_neuroclip_poc import (
    NeuroCLIPNet,
    make_dual_channel_neural,
)
from exp_r9_t3_unet_audit import SD1_DIR as UNET_SD1_R9_DIR
from exp_r10_neuroclip_v2_poc import (
    CM_DIR,
    POW75_DIR,
    PROD_V10_DIR,
    NeuroCLIPCrossMouseNet,
    NeuroCLIPPow75Net,
    load_t3_base_10v,
    score_neuroclip_microgaze_multi_gpu,
)
from neural_decoder import load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v6 import W_V6_T3
from prod_task3_v7_mg49_fk2 import T3_V7_DIR
from prod_train_v10 import ANSC_DIR
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v10_t2_all8_em import NC_DIRS, NC_FAMS

NC_FAMILIES = (
    ("ansc", ANSC_DIR, "anscombe"),
    ("pow75", POW75_DIR, "pow75"),
    ("cm", CM_DIR, "anscombe"),
)

UNET_V10_DIR = PROD_V10_DIR / "t3_unet_v10"
DAY8_OUT_DIR = PROD_V10_DIR / "day8_t3_v10_neuroclip_unet"


def main():
    t0 = time.time()
    UNET_V10_DIR.mkdir(parents=True, exist_ok=True)
    DAY8_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(3.0)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    all_chars = np.arange(N_CHARS_TRAIN)
    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}

    print("=" * 126)
    print("TRACK 10.4: DAY-8 TASK 3 V10 (v7.1 10-View MG49 + 5-Seed 3-Fam NeuroCLIP_v10 MG49_t05 + UNet25Rot Crisp-3 Audit)")
    print("=" * 126, flush=True)

    # =========================================================================
    # 1) STRICT ZERO-LEAKAGE T3 BANK FUSION + NESTED-LOFO + TRUE UNIT-PERM SG
    # =========================================================================
    base_10v = load_t3_base_10v(raw_1ch, ref_stats, all_chars, device=device)
    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]

    # Load 5-seed x 3-family NeuroCLIP_v10 T3 (`rep 0..2`-only!) & fuse strictly LOFO!
    nc_t3_ens, nc_t3_up_ens, nc_t3_ts = {}, {}, {}
    nc_fam_t3_cal = {}
    st_o, st_d, st_mi, st_up = [], [], [], []
    v71_ll_s = {}

    for mouse in ("mice1", "mice2"):
        oof_lls, oof_ts = base_10v[mouse]
        v71_ll_s[mouse] = []
        for s in range(4):
            cal_ss = [cs for cs in range(4) if cs != s]
            t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v]
            v71_ll_s[mouse].append(fuse_calibrated_lls([oof_lls[k][s] for k in keys_10v], ws_10v, t_cal))

        fam_l, fam_u, fam_t = {}, {}, {}
        for fnm, fdir, _ in NC_FAMILIES:
            fam_l[fnm] = [np.load(fdir / f"oof_T3_{mouse}_s{s+1}_mg49_t05.npy").astype(np.float32) for s in range(4)]
            fam_u[fnm] = [np.load(fdir / f"oof_T3_{mouse}_s{s+1}_up_mg49_t05.npy").astype(np.float32) for s in range(4)]
            fam_t[fnm] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in fam_l[fnm]]
        nc_fam_t3_cal[mouse] = {fnm: float(np.mean(fam_t[fnm])) for fnm, _, _ in NC_FAMILIES}

        nc_t3_ens[mouse], nc_t3_up_ens[mouse] = [], []
        for s in range(4):
            cal_ss = [cs for cs in range(4) if cs != s]
            t_cal = [float(np.mean([fam_t[fnm][cs] for cs in cal_ss])) for fnm, _, _ in NC_FAMILIES]
            nc_t3_ens[mouse].append(fuse_calibrated_lls([fam_l[fnm][s] for fnm, _, _ in NC_FAMILIES], [1 / 3, 1 / 3, 1 / 3], t_cal))
            nc_t3_up_ens[mouse].append(fuse_calibrated_lls([fam_u[fnm][s] for fnm, _, _ in NC_FAMILIES], [1 / 3, 1 / 3, 1 / 3], t_cal))
        nc_t3_ts[mouse] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_t3_ens[mouse]]
        ts_sk = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in nc_t3_ens[mouse]]
        for vs in range(4):
            cs = [s for s in range(4) if s != vs]
            tc = float(np.mean([ts_sk[j] for j in cs]))
            r = eval_ll_exact_analytical(nc_t3_ens[mouse][vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
            ru = eval_ll_exact_analytical(nc_t3_up_ens[mouse][vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
            st_o.append(r["OCF"]); st_d.append(r["ex_dSG"]); st_mi.append(r["MI"]); st_up.append(ru["OCF"])

        # Assert exact algebraic identity between flat 11-view fusion and 2-stage `[v71_ll_s, nc_t3_ens]` fusion!
        cal0 = [1, 2, 3]
        t_v10 = [float(np.mean([oof_ts[k][cs] for cs in cal0])) for k in keys_10v]
        t_nc0 = float(np.mean([nc_t3_ts[mouse][cs] for cs in cal0]))
        ll_flat = fuse_calibrated_lls([oof_lls[k][0] for k in keys_10v] + [nc_t3_ens[mouse][0]], [w * 0.68 for w in ws_10v] + [0.32], t_v10 + [t_nc0])
        ll_2st = fuse_calibrated_lls([v71_ll_s[mouse][0], nc_t3_ens[mouse][0]], [0.68, 0.32], [1.0, t_nc0])
        max_alg_err = float(np.max(np.abs(ll_flat - ll_2st)))
        assert max_alg_err < 1e-4, f"Algebraic fusion parity FAIL: {max_alg_err}"

    print(
        f"  [T3 5-Seed 3-Fam NeuroCLIP_v10 MG49_t05 Standalone] ALL-8={np.mean(st_o):6.3f} (ex_dSG={np.mean(st_d):+6.3f}, "
        f"MI={np.mean(st_mi):.3f}b, m1={np.mean(st_o[:4]):5.2f}, m2={np.mean(st_o[4:]):5.2f} | TrueUnitSG={np.mean(st_up):5.2f})",
        flush=True,
    )

    w_grid = (0.0, 0.24, 0.28, 0.32, 0.36, 0.40)
    summary = {
        "nc_v10_t3_standalone": {
            "ALL8": round(float(np.mean(st_o)), 4), "ex_dSG": round(float(np.mean(st_d)), 4),
            "MI": round(float(np.mean(st_mi)), 4), "m1": round(float(np.mean(st_o[:4])), 3),
            "m2": round(float(np.mean(st_o[4:])), 3), "TrueUnitSG": round(float(np.mean(st_up)), 3),
        },
        "bank_fusion_sweep": {},
        "bank_nested_lofo": {},
        "oof_unet_sweep": {},
        "blind_audit": {},
    }

    fold_o, fold_d, fold_mi, fold_up = {w: [] for w in w_grid}, {w: [] for w in w_grid}, {w: [] for w in w_grid}, {w: [] for w in w_grid}
    fused_cache = {w: {} for w in w_grid}
    for w_nc in w_grid:
        sg_row = []
        for mouse in ("mice1", "mice2"):
            mult = mult_by_mouse[mouse]
            fused_s, ts_s, fused_up_s = [], [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                t_nc = float(np.mean([nc_t3_ts[mouse][cs] for cs in cal_ss]))
                ll_f = v71_ll_s[mouse][s] if w_nc == 0.0 else fuse_calibrated_lls([v71_ll_s[mouse][s], nc_t3_ens[mouse][s]], [1.0 - w_nc, w_nc], [1.0, t_nc])
                ll_up = v71_ll_s[mouse][s] if w_nc == 0.0 else fuse_calibrated_lls([v71_ll_s[mouse][s], nc_t3_up_ens[mouse][s]], [1.0 - w_nc, w_nc], [1.0, t_nc])
                fused_s.append(ll_f); fused_up_s.append(ll_up)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            fused_cache[w_nc][mouse] = (fused_s, ts_s)
            for vs in range(4):
                cal_ss = [cs for cs in range(4) if cs != vs]
                tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
                P = sinkhorn_log(fused_s[vs], temp=tc * mult, n_iters=50, device=device)
                act = mbr_select(P, O_exp, device=device)
                ocf = float(O_exp[act, all_chars].mean()); ex_n = float(O_exp[act].mean())
                r_mi = eval_ll_exact_analytical(fused_s[vs], all_chars, O_dir, sink_temp=tc * mult, device=device)
                fold_o[w_nc].append(ocf); fold_d[w_nc].append(ocf - ex_n); fold_mi[w_nc].append(r_mi["MI"])
                perm = np.random.default_rng(10480 + vs + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                act_sg = mbr_select(sinkhorn_log(fused_s[vs][perm], temp=tc * mult, n_iters=50, device=device), O_exp, device=device)
                sg_row.append(float(O_exp[act_sg, all_chars].mean()))
                act_up = mbr_select(sinkhorn_log(fused_up_s[vs], temp=tc * mult, n_iters=50, device=device), O_exp, device=device)
                fold_up[w_nc].append(float(O_exp[act_up, all_chars].mean()))
        summary["bank_fusion_sweep"][f"w{w_nc:.2f}"] = {
            "ALL8": round(float(np.mean(fold_o[w_nc])), 4), "d_vs_v71": round(float(np.mean(fold_o[w_nc])) - 25.434, 4),
            "ex_dSG": round(float(np.mean(fold_d[w_nc])), 4), "MI": round(float(np.mean(fold_mi[w_nc])), 4),
            "m1": round(float(np.mean(fold_o[w_nc][:4])), 3), "m2": round(float(np.mean(fold_o[w_nc][4:])), 3),
            "RowSG": round(float(np.mean(sg_row)), 3), "UnitPermAbl": round(float(np.mean(fold_up[w_nc])), 3),
            "causal_over_unitperm": round(float(np.mean(fold_o[w_nc])) - float(np.mean(fold_up[w_nc])), 3),
        }
        print(
            f"  [T3 v10 Bank w={w_nc:4.2f}] Spec435={np.mean(fold_o[w_nc]):6.3f} ({np.mean(fold_o[w_nc])-25.434:+6.3f}) "
            f"ex_dSG={np.mean(fold_d[w_nc]):+6.3f} MI={np.mean(fold_mi[w_nc]):.3f}b | m1={np.mean(fold_o[w_nc][:4]):5.2f} m2={np.mean(fold_o[w_nc][4:]):5.2f} "
            f"| RowSG={np.mean(sg_row):5.2f} | UnitPermAbl={np.mean(fold_up[w_nc]):6.3f} (causal={np.mean(fold_o[w_nc])-np.mean(fold_up[w_nc]):+5.3f})",
            flush=True,
        )

    # 100% strict Nested-LOFO weight selection on Bank
    no, nd, nmi, ch = [], [], [], []
    for mi, mouse in enumerate(("mice1", "mice2")):
        mult = mult_by_mouse[mouse]
        oof_lls, oof_ts = base_10v[mouse]
        for vs in range(4):
            fi = mi * 4 + vs
            cal_ss = [s for s in range(4) if s != vs]
            bw, bsc = 0.0, -1e9
            for w_nc in w_grid:
                in_f, in_t = {}, {}
                for cs in cal_ss:
                    in_cal = [k for k in cal_ss if k != cs]
                    t_c10 = [float(np.mean([oof_ts[k][kk] for kk in in_cal])) for k in keys_10v]
                    ll_10_in = fuse_calibrated_lls([oof_lls[k][cs] for k in keys_10v], ws_10v, t_c10)
                    if w_nc == 0.0:
                        lf = ll_10_in
                    else:
                        t_nc_in = float(np.mean([nc_t3_ts[mouse][kk] for kk in in_cal]))
                        lf = fuse_calibrated_lls([ll_10_in, nc_t3_ens[mouse][cs]], [1.0 - w_nc, w_nc], [1.0, t_nc_in])
                    in_f[cs] = lf
                    in_t[cs] = fit_sinkhorn_temp_nll(lf, all_chars, n_iters=40, device=device)
                sc_w = float(np.mean([
                    float(O_exp[mbr_select(sinkhorn_log(in_f[cs], temp=float(np.mean([in_t[kk] for kk in cal_ss if kk != cs])) * mult, n_iters=50, device=device), O_exp, device=device), all_chars].mean())
                    for cs in cal_ss
                ]))
                if sc_w > bsc:
                    bsc, bw = sc_w, w_nc
            ch.append(bw)
            no.append(fold_o[bw][fi]); nd.append(fold_d[bw][fi]); nmi.append(fold_mi[bw][fi])
    summary["bank_nested_lofo"] = {
        "ALL8": round(float(np.mean(no)), 4), "d_vs_v71": round(float(np.mean(no)) - 25.434, 4),
        "ex_dSG": round(float(np.mean(nd)), 4), "MI": round(float(np.mean(nmi)), 4),
        "m1": round(float(np.mean(no[:4])), 3), "m2": round(float(np.mean(no[4:])), 3), "chosen_w": ch,
    }
    print(
        f"  [T3 v10 Bank STRICT NESTED-LOFO] Spec435={np.mean(no):6.3f} ({np.mean(no)-25.434:+6.3f}) "
        f"ex_dSG={np.mean(nd):+6.3f} MI={np.mean(nmi):.3f}b | m1={np.mean(no[:4]):5.2f} m2={np.mean(no[4:]):5.2f} | w={ch}",
        flush=True,
    )

    # Select winning fixed `w_nc_best` (maximize MI-verified Bank ALL-8 / ex_dSG) for building v10 posteriors!
    w_nc_best = max(w_grid[1:], key=lambda w: float(np.mean(fold_o[w])))
    summary["selected_w_nc_bank"] = w_nc_best
    post_v10, bank_u8_v10 = {}, {}
    t_sink_oof_v10 = {}
    for mouse in ("mice1", "mice2"):
        fused_s, ts_s = fused_cache[w_nc_best][mouse]
        t_sink_oof_v10[mouse] = float(np.mean(ts_s))
        mult = mult_by_mouse[mouse]
        for vs in range(4):
            cal_ss = [cs for cs in range(4) if cs != vs]
            tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
            P = sinkhorn_log(fused_s[vs], temp=tc * mult, n_iters=50, device=device).astype(np.float32)
            post_v10[(mouse, vs)] = P
            bank_u8_v10[(mouse, vs)] = action_u8[mbr_select(P, O_exp, device=device)]
    summary["t_sink_oof_v10"] = t_sink_oof_v10

    # =========================================================================
    # 2) COMPARE REUSED `UNet25Rot + FCN` vs RETRAINED `UNet25Rot_v10 + FCN` (`Crisp-3`) ON OOF!
    # =========================================================================
    print("\n--- PART 2: ALL-8 OOF OFFICIAL `src.ocf.score` + 4-PERM SG: REUSED vs RETRAINED `UNet25Rot` ON V10 POSTERIORS ---", flush=True)
    basis = RotationAwareSpatialBasis(bin_pics, pad_total=24, max_shift=2, angles=(0, -6, 6, -10, 10), device=device)

    c3_reused_u8, c3_reused_es, c3_reused_eb = {}, {}, {}
    c3_hybrid_u8, c3_hybrid_es, c3_hybrid_eb = {}, {}, {}
    c3_retrain_u8, c3_retrain_es, c3_retrain_eb = {}, {}, {}

    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        P_tr = [post_v10[(m, s)] for m in ("mice1", "mice2") for s in tr_ss]
        B_tr = [bank_u8_v10[(m, s)] for m in ("mice1", "mice2") for s in tr_ss]

        # Load existing verified UNet25Rot sd0 (v8), sd1 (v9), & FCN (v7) read-only!
        ck0 = torch.load(UNET_DIR / f"unet25_rot_loso_s{val_s+1}_sd0.pt", map_location="cpu", weights_only=False)
        um0_old = SpatialOCFUNet(**ck0["cfg"]).to(device); um0_old.load_state_dict(ck0["state_dict"]); um0_old.eval()
        ck1 = torch.load(UNET_SD1_R9_DIR / f"unet25_rot_loso_s{val_s+1}_sd1.pt", map_location="cpu", weights_only=False)
        um1_old = SpatialOCFUNet(**ck1["cfg"]).to(device); um1_old.load_state_dict(ck1["state_dict"]); um1_old.eval()
        ckf = torch.load(FK2_DIR / f"fcn19_b00_loso_s{val_s+1}.pt", map_location="cpu", weights_only=False)
        fm = SpatialOCFSynthesizer(in_ch=ckf["in_ch"], hid=ckf["hid"]).to(device); fm.load_state_dict(ckf["state_dict"]); fm.eval()

        # Train or load 2 seeds of UNet25Rot_v10 on sharper v10 posteriors!
        um_v10 = []
        for sd in range(2):
            ck_p = UNET_V10_DIR / f"unet25_rot_v10_loso_s{val_s+1}_sd{sd}.pt"
            if ck_p.exists():
                ckv = torch.load(ck_p, map_location="cpu", weights_only=False)
                umv = SpatialOCFUNet(**ckv["cfg"]).to(device); umv.load_state_dict(ckv["state_dict"]); umv.eval()
            else:
                tf = time.time()
                wait_for_free_vram(3.0)
                umv = train_spatial_unet(
                    basis, P_tr, B_tr, use_rot_loss=True, in_ch=25,
                    epochs=20, batch_size=8, grad_accum=2, top_k=64, lr=2.0e-3,
                    seed=10900 + val_s * 10 + sd, device=device,
                )
                torch.save({"state_dict": {k: v.cpu() for k, v in umv.state_dict().items()}, "cfg": umv.cfg}, ck_p)
                print(f"  [Trained UNet25Rot_v10 LOSO s{val_s+1} sd{sd}] in {(time.time()-tf)/60.0:.2f}m", flush=True)
            um_v10.append(umv)

        for m in ("mice1", "mice2"):
            P_ms = post_v10[(m, val_s)]; b_u8 = bank_u8_v10[(m, val_s)]
            s_r, es_r, eb_r = synthesize_crisp_best_of_k([um0_old, um1_old], [fm], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            c3_reused_u8[(m, val_s)] = s_r; c3_reused_es[(m, val_s)] = es_r; c3_reused_eb[(m, val_s)] = eb_r

            s_h, es_h, eb_h = synthesize_crisp_best_of_k([um_v10[0], um0_old], [fm], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            c3_hybrid_u8[(m, val_s)] = s_h; c3_hybrid_es[(m, val_s)] = es_h; c3_hybrid_eb[(m, val_s)] = eb_h

            s_n, es_n, eb_n = synthesize_crisp_best_of_k([um_v10[0], um_v10[1]], [fm], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            c3_retrain_u8[(m, val_s)] = s_n; c3_retrain_es[(m, val_s)] = es_n; c3_retrain_eb[(m, val_s)] = eb_n

        del um0_old, um1_old, fm, um_v10
        torch.cuda.empty_cache()

    margins = (0.00, 0.25, 0.50, 0.75, 1.00)
    mode_maps = {
        "crisp3_reused_unet": (c3_reused_u8, c3_reused_es, c3_reused_eb),
        "crisp3_hybrid_v10_old": (c3_hybrid_u8, c3_hybrid_es, c3_hybrid_eb),
        "crisp3_retrained_v10": (c3_retrain_u8, c3_retrain_es, c3_retrain_eb),
    }
    for m_nm, (su_m, es_m, eb_m) in mode_maps.items():
        summary["oof_unet_sweep"][m_nm] = {}
        for mg in margins:
            ocfs, nulls, sfs, m1_l, m2_l = [], [], [], [], []
            for val_s in range(4):
                for m in ("mice1", "mice2"):
                    s_u8 = su_m[(m, val_s)]; b_u8 = bank_u8_v10[(m, val_s)]
                    use_s = ((es_m[(m, val_s)] - eb_m[(m, val_s)]) > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                    comb = np.where(use_s[:, None, None], s_u8, b_u8)
                    ev = eval_official_ocf_and_swapguard(comb, bin_pics, n_sg_perms=4, seed=10950 + val_s + (0 if m == "mice1" else 50), device=device, batch_size=128)
                    ocfs.append(ev["OCF"]); nulls.append(ev["OCF_null"]); sfs.append(float(use_s.mean() * 100.0))
                    (m1_l if m == "mice1" else m2_l).append(ev["OCF"])
            a8 = float(np.mean(ocfs)); n8 = float(np.mean(nulls)); d8 = a8 - n8
            summary["oof_unet_sweep"][m_nm][f"m{mg:.2f}"] = {
                "ALL8": round(a8, 4), "null": round(n8, 4), "dSG": round(d8, 4),
                "d_vs_v71": round(a8 - 25.643, 4), "dSG_vs_v71": round(d8 - 12.136, 4),
                "m1": round(float(np.mean(m1_l)), 3), "m2": round(float(np.mean(m2_l)), 3),
                "synth_pct": round(float(np.mean(sfs)), 2),
            }
            print(
                f"  [OOF {m_nm:22s} m={mg:4.2f}] ALL-8={a8:6.3f} (vs v7.1 {a8-25.643:+5.3f}) "
                f"| null={n8:6.3f} dSG={d8:+6.3f} (vs v7.1 {d8-12.136:+5.3f}) "
                f"| m1={np.mean(m1_l):5.2f} m2={np.mean(m2_l):5.2f} | synth%={np.mean(sfs):4.1f}%",
                flush=True,
            )

    # Pick winning Crisp-3 architecture strictly by peak OOF dSG across m in {0.25, 0.50, 0.75, 1.00}!
    best_mode = max(
        mode_maps.keys(),
        key=lambda k: max(summary["oof_unet_sweep"][k][f"m{mg:.2f}"]["dSG"] for mg in (0.25, 0.50, 0.75, 1.00)),
    )
    summary["selected_crisp3_mode"] = best_mode
    print(f"\n  >>> Selected Crisp-3 mode by peak OOF causal dSG: `{best_mode}` <<<", flush=True)

    # =========================================================================
    # 3) BLIND `test/task3` INFERENCE (15 FULL NEUROCLIP + CACHED v7.1 10v + OOF-PARITY CRISP-3 + 8k NULL <= 13.70!)
    # =========================================================================
    print("\n--- PART 3: BLIND `test/task3` V10 INFERENCE + 8K BLIND NULL GATE (<= 13.70) ---", flush=True)
    mg_cfg_t3 = [("mg49_t05", "mg49", 0.5, 0.15, "per_rep")]
    te_post_v10, te_bank_v10, sid_order = {}, {}, {}

    for mouse in ("mice1", "mice2"):
        sh_full = np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / "full_shifts.npy").astype(np.float32)
        _, aux_tr_raw, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task3")
        aux_te_z = []
        for s in range(4):
            av, _, _ = zscore_session(te_fine[s]["aux"], ref=aux_tr_raw[s])
            aux_te_z.append(av)

        te_ll_by_fam = {fnm: [] for fnm, _, _ in NC_FAMILIES}
        for fnm, fdir, tf in NC_FAMILIES:
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf)
            B_b = ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform=tf)
            W_u_full = np.load(fdir / f"whitener_full_{mouse}.npy")
            ms_nc = []
            for sd in range(5):
                if fnm == "ansc":
                    ck = torch.load(fdir / f"nc_ansc_full_{mouse}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPNet(U, B_b, 4, in_ch_vis=fe_dog.out_ch).to(device)
                elif fnm == "pow75":
                    ck = torch.load(fdir / f"nc_pow75_full_{mouse}_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPPow75Net(U, B_b, 4, in_ch_vis=fe_dog.out_ch).to(device)
                else:
                    ck = torch.load(fdir / f"nc_cm_full_joint_sd{sd}.pt", map_location="cpu", weights_only=False)
                    mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval(); ms_nc.append(mc)
            for s in range(4):
                sid_order[f"{mouse}_s{s+1}"] = te_blks[s]["sample_ids"]
                _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"])
                X_te = make_dual_channel_neural(Y_te, W_u_full)
                d_s = score_neuroclip_microgaze_multi_gpu(
                    ms_nc, raw_1ch, fe_dog, X_te, aux_te_z[s], float(sh_full[s, 0]), float(sh_full[s, 1]),
                    sess_idx=s, mouse=(mouse if fnm == "cm" else None), mg_configs=mg_cfg_t3, device=device,
                )
                te_ll_by_fam[fnm].append(d_s["mg49_t05"])
            for mc in ms_nc:
                del mc
            torch.cuda.empty_cache()

        t_fams = [nc_fam_t3_cal[mouse][fnm] for fnm, _, _ in NC_FAMILIES]
        t_nc_m = float(np.mean(nc_t3_ts[mouse]))
        t_sink_m = float(t_sink_oof_v10[mouse])
        mult = mult_by_mouse[mouse]
        for s in range(4):
            ll_nc_s = fuse_calibrated_lls([te_ll_by_fam[fnm][s] for fnm, _, _ in NC_FAMILIES], [1 / 3, 1 / 3, 1 / 3], t_fams)
            ll_v71_te = np.load(T3_V7_DIR / f"t3_v7_mg49_ll_ens_{mouse}_s{s+1}.npy").astype(np.float32)
            ll_v10_te = fuse_calibrated_lls([ll_v71_te, ll_nc_s], [1.0 - w_nc_best, w_nc_best], [1.0, t_nc_m])
            np.save(DAY8_OUT_DIR / f"t3_v10_ll_ens_{mouse}_s{s+1}.npy", ll_v10_te.astype(np.float32))
            P_mbr = sinkhorn_log(ll_v10_te, temp=t_sink_m * mult, n_iters=50, device=device).astype(np.float32)
            te_post_v10[f"{mouse}_s{s+1}"] = P_mbr
            te_bank_v10[f"{mouse}_s{s+1}"] = action_u8[mbr_select(P_mbr, O_exp, device=device)]
            print(f"  [Blind T3 v10 {mouse} s{s+1}] maxP={P_mbr.max(1).mean():.4f} | >0.5={(P_mbr.max(1)>0.5).sum()}", flush=True)

    # OOF-parity Crisp-3 blind synthesis per block s!
    raw_s, raw_de = {}, {}
    for s in range(4):
        ckf = torch.load(FK2_DIR / f"fcn19_b00_loso_s{s+1}.pt", map_location="cpu", weights_only=False)
        fm = SpatialOCFSynthesizer(in_ch=ckf["in_ch"], hid=ckf["hid"]).to(device); fm.load_state_dict(ckf["state_dict"]); fm.eval()
        if best_mode == "crisp3_reused_unet":
            pths = [UNET_DIR / f"unet25_rot_loso_s{s+1}_sd0.pt", UNET_SD1_R9_DIR / f"unet25_rot_loso_s{s+1}_sd1.pt"]
        elif best_mode == "crisp3_hybrid_v10_old":
            pths = [UNET_V10_DIR / f"unet25_rot_v10_loso_s{s+1}_sd0.pt", UNET_DIR / f"unet25_rot_loso_s{s+1}_sd0.pt"]
        else:
            pths = [UNET_V10_DIR / f"unet25_rot_v10_loso_s{s+1}_sd0.pt", UNET_V10_DIR / f"unet25_rot_v10_loso_s{s+1}_sd1.pt"]
        ums = []
        for p in pths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            um = SpatialOCFUNet(**ck["cfg"]).to(device); um.load_state_dict(ck["state_dict"]); um.eval(); ums.append(um)
        for mouse in ("mice1", "mice2"):
            key = f"{mouse}_s{s+1}"
            s_u8, es, eb = synthesize_crisp_best_of_k(ums, [fm], basis, te_post_v10[key], te_bank_v10[key], use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            raw_s[key] = s_u8; raw_de[key] = (es - eb).astype(np.float32)
        del ums, fm
        torch.cuda.empty_cache()

    def _eval_4seed_null(arr_u8: np.ndarray) -> Tuple[float, float, List[float]]:
        vals = []
        for sd_k in (8801, 8802, 8803, 8804):
            r_k = np.random.default_rng(sd_k)
            i_k = r_k.choice(21984, size=2000, replace=False)
            g_k = bin_pics[r_k.integers(0, N_CHARS_TRAIN, size=2000)]
            vals.append(float(official_ocf_score(arr_u8[i_k].astype(np.float32) / 255.0, g_k, device=device, batch_size=128).mean()))
        return vals[0], float(np.mean(vals)), [round(v, 3) for v in vals]

    # Audit Bank-only + Crisp-3 margins in {0.25, 0.50, 0.75, 1.00} on 8k blind null <= 13.70!
    b_map = {sid: te_bank_v10[k][ri] for k in sorted(te_bank_v10) for ri, sid in enumerate(sid_order[k])}
    b_ord = np.stack([b_map[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    b_s8801, b_8k, b_4s = _eval_4seed_null(b_ord)
    summary["blind_audit"]["v10_bank_only"] = {"s8801": round(b_s8801, 3), "null_8k": round(b_8k, 3), "seeds": b_4s}
    print(f"  [BLIND v10 Bank Only] s8801={b_s8801:6.3f} | 8k_mean={b_8k:6.3f} ({b_4s})", flush=True)

    oof_sel = summary["oof_unet_sweep"][best_mode]
    chosen_mg, chosen_arr = None, None
    for mg in (0.25, 0.50, 0.75, 1.00):
        pred_map, blk_synth = {}, {}
        for key in sorted(raw_s):
            s_u8, b_u8, dE = raw_s[key], te_bank_v10[key], raw_de[key]
            use_s = (dE > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
            comb = np.where(use_s[:, None, None], s_u8, b_u8)
            blk_synth[key] = round(float(use_s.mean() * 100.0), 2)
            for ri, sid in enumerate(sid_order[key]):
                pred_map[sid] = comb[ri]
        ordered = np.stack([pred_map[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
        assert ordered.dtype == np.uint8 and ordered.shape == (21984, 64, 64)
        assert int((ordered.max(axis=(1, 2)) == 0).sum()) == 0 and int((ordered.min(axis=(1, 2)) == 255).sum()) == 0
        ink = float((ordered >= 128).mean())
        n_gray = int((~np.all((ordered == 0) | (ordered == 255), axis=(1, 2))).sum())
        sc_null, mean_null4, vals_4s = _eval_4seed_null(ordered)
        rec = {
            "margin": mg, "s8801": round(sc_null, 3), "null_8k": round(mean_null4, 3), "seeds": vals_4s,
            "passes_8k_le_13.70": bool(mean_null4 <= 13.70), "mean_ink128": round(ink, 4), "n_gray": n_gray,
            "mean_synth_pct": round(float(np.mean(list(blk_synth.values()))), 2), "blocks_synth_pct": blk_synth,
            "oof_ALL8": oof_sel[f"m{mg:.2f}"]["ALL8"], "oof_dSG": oof_sel[f"m{mg:.2f}"]["dSG"],
        }
        summary["blind_audit"][f"m{mg:.2f}"] = rec
        print(
            f"  [BLIND v10 {best_mode} m={mg:4.2f}] s8801={sc_null:6.3f} 8k_mean={mean_null4:6.3f} (<=13.70: {str(mean_null4<=13.70):5s}) "
            f"| ink={ink:.4f} gray={n_gray:5d} synth%={rec['mean_synth_pct']:4.1f}% | OOF ALL-8={rec['oof_ALL8']:6.3f} dSG={rec['oof_dSG']:+6.3f}",
            flush=True,
        )
        if mean_null4 <= 13.70:
            if chosen_mg is None or rec["oof_dSG"] > summary["blind_audit"][f"m{chosen_mg:.2f}"]["oof_dSG"]:
                chosen_mg = mg
                chosen_arr = ordered

    if chosen_arr is None:
        chosen_mg = 1.00
        chosen_arr = ordered
    np.savez_compressed(DAY8_OUT_DIR / "preds_task3.npz", images=chosen_arr)
    np.savez_compressed(DAY8_OUT_DIR / "preds_task3_v10_bank_only.npz", images=b_ord)
    summary["selected_margin"] = chosen_mg
    summary["selected_stats"] = summary["blind_audit"][f"m{chosen_mg:.2f}"]
    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (DAY8_OUT_DIR / "r10_t3_v10_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n>>> TRACK 10.4 DAY-8 TASK 3 V10 COMPLETE in {(time.time()-t0)/60.0:.2f}m! "
        f"Selected `{best_mode}` m={chosen_mg:.2f} (OOF ALL-8={summary['selected_stats']['oof_ALL8']:.3f}, "
        f"dSG={summary['selected_stats']['oof_dSG']:+.3f}, 8k_null={summary['selected_stats']['null_8k']:.3f}) "
        f"-> {DAY8_OUT_DIR / 'preds_task3.npz'} <<<",
        flush=True,
    )


if __name__ == "__main__":
    main()
