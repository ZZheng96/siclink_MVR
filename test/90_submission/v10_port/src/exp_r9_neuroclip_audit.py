"""Round 9 — Deep Zero-Leakage Audit of Track 9.2 Breakthrough (`exp_r9_neuroclip_audit.py`).

Thoroughly stress-tests `NeuroCLIP` with zero shortcuts and fixes all POC/draft audit bugs:
  1. **Task 3 Strict Zero-Leakage Purity Check** (`rep 0..2`-only `A1 t3_cal` shifts + `rep 0..2`-only `aux` z-scoring
     + clean `apply_aug=False` BN refresh) + wide `w in {0.00..0.32}` **100% strictly nested LOFO** (inner fold
     calibration excludes outer fold!) onto `v7.1` 10-view T3 (`25.434`) + 8-Fold Row-SG & **TRUE Unit-Perm SG**!
  2. **Task 2 Deep Audit** (reusing saved LOSO `neuroclip_t2_*` checkpoints — 100% strictly 3-session -> held-out day):
     - Widens `w in {0.00..0.40}` to locate the true interior optimum (not clipped at `0.24`!).
     - Fixes 2nd-order inner-CV temperature nesting leak in Nested-LOFO (`post_zs`, `post_proc`, `preGW_zs`, `preGW_proc`).
     - Fixes DIRECT target-fold temperature leak in `preGW_zs + PostGW` (uses strictly LOFO `tc_u`, NEVER outer fold `t_u`!)
       and adds **FULL 8/8 3-Way Strict SwapGuard (`ColPermAbl`, `E2E_SG`, & TRUE unit-permuted `UC_SG`!)** through `PostGW`!
     - Replaces proxy `UC_SG` with **TRUE neural unit-permutation** (permuting `U` units of `Y_val` and `Aux_val` BEFORE
       whitening and `encode_neural`) + column permutation!
     - Runs a shift-free `(0, 0)` ablation (`ll_zs_noshift`) to isolate pure neural-visual gain from `A1` day-shift alignment.
  3. **Task 1 Strict Character-Disjoint `unseen_340` Zero-Shot Generalization Check** (`seen_2408 -> unseen_340`, 3 seeds)
     + Row-SG & TRUE Unit-Perm SG!

All artifacts saved strictly under `/data/siclink/work/prod_v9/neuroclip_audit/`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR
from exp_r8_t2_gw_and_transport import build_unsupervised_signal_subspace_4rep
from exp_r9_neuroclip_poc import (
    OUT_DIR as NC_DIR,
    NeuroCLIPNet,
    extract_neuroclip_embs_tta,
    fit_unit_spatial_whitener,
    make_dual_channel_neural,
    train_neuroclip,
)
from neural_decoder import adapt_contrastive_embeddings_from_posterior, load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v6 import CNN_T3_V6_SPECS, W_V6_T3, compute_krr_t3_ptgain_oof
from prod_train_v8 import PROD_V8_DIR
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    extract_v1_pyramid_features_warped,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v6_cross_mouse import DifferentiableGaborDoG
from verify_v8_t2_all8_em import run_post_em_dual_gw

AUD_DIR = Path("/data/siclink/work/prod_v9/neuroclip_audit")


def strict_nested_two_view_fuse_t2(
    recs: List[dict],
    base_key: str,
    nc_key: str,
    ts_base: List[float],
    ts_nc: List[float],
    w_grid: Tuple[float, ...],
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    device: str = "cuda:0",
) -> Tuple[Dict[float, dict], dict, List[float]]:
    """Evaluate fixed-w grid (strict LOFO) AND 100% strict Nested-LOFO (inner folds NEVER touch outer fold fi!)."""
    # 1) Fixed-w strict LOFO evaluation (each outer fold fi uses only cjs = [j != fi] for temps)
    fixed_res = {}
    for w in w_grid:
        ll_f_all, t_f_all = [], []
        for fi, rec in enumerate(recs):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tb = float(np.mean([ts_base[j] for j in cjs]))
            tn = float(np.mean([ts_nc[j] for j in cjs]))
            ll_f = rec[base_key] if w == 0.0 else fuse_calibrated_lls([rec[base_key], rec[nc_key]], [1.0 - w, w], [tb, tn])
            ll_f_all.append(ll_f)
            t_f_all.append(fit_global_temp_nll(ll_f, all_chars, device=device))
        ocfs, dsgs, mis = [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tc = float(np.mean([t_f_all[j] for j in cjs]))
            ev = eval_ll_exact_analytical(ll_f_all[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(ev["OCF"])
            dsgs.append(ev["ex_dSG"])
            mis.append(ev["MI"])
        fixed_res[w] = {
            "ALL8": round(float(np.mean(ocfs)), 4),
            "d_vs_v81": round(float(np.mean(ocfs)) - 50.755, 4),
            "ex_dSG": round(float(np.mean(dsgs)), 4),
            "MI": round(float(np.mean(mis)), 4),
            "m1": round(float(np.mean(ocfs[:4])), 3),
            "m2": round(float(np.mean(ocfs[4:])), 3),
            "folds": [round(x, 2) for x in ocfs],
            "ll_f_all": ll_f_all,
            "t_f_all": t_f_all,
        }

    # 2) 100% Strict Nested-LOFO: for each outer fold fi, inner folds cj in cjs use ONLY the other 2 inner folds (NEVER fi!)
    no, nd, nmi, chosen_ws, chosen_tcs = [], [], [], [], []
    for fi, rec in enumerate(recs):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        bw, bsc = 0.0, -1e9
        for w in w_grid:
            # Build strictly inner-only fused LLs and temps over cjs (zero touch of fi!)
            in_lls, in_ts = {}, {}
            for cj in cjs:
                in_cal = [k for k in cjs if k != cj]
                tb_in = float(np.mean([ts_base[k] for k in in_cal]))
                tn_in = float(np.mean([ts_nc[k] for k in in_cal]))
                ll_in = recs[cj][base_key] if w == 0.0 else fuse_calibrated_lls([recs[cj][base_key], recs[cj][nc_key]], [1.0 - w, w], [tb_in, tn_in])
                in_lls[cj] = ll_in
                in_ts[cj] = fit_global_temp_nll(ll_in, all_chars, device=device)
            sc_w = [
                eval_ll_exact_analytical(
                    in_lls[cj], all_chars, O_dir,
                    sink_temp=float(np.mean([in_ts[k] for k in cjs if k != cj])) * 0.65,
                    device=device,
                )["OCF"]
                for cj in cjs
            ]
            if float(np.mean(sc_w)) > bsc:
                bsc, bw = float(np.mean(sc_w)), w
        chosen_ws.append(bw)
        # Outer fold fi evaluated strictly with temps from cjs!
        tc_out = float(np.mean([fixed_res[bw]["t_f_all"][j] for j in cjs]))
        chosen_tcs.append(tc_out)
        ev = eval_ll_exact_analytical(fixed_res[bw]["ll_f_all"][fi], all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
        no.append(ev["OCF"])
        nd.append(ev["ex_dSG"])
        nmi.append(ev["MI"])

    nested_summary = {
        "ALL8": round(float(np.mean(no)), 4),
        "d_vs_v81_nested": round(float(np.mean(no)) - 50.697, 4),
        "ex_dSG": round(float(np.mean(nd)), 4),
        "MI": round(float(np.mean(nmi)), 4),
        "m1": round(float(np.mean(no[:4])), 3),
        "m2": round(float(np.mean(no[4:])), 3),
        "folds": [round(x, 2) for x in no],
        "chosen_w": chosen_ws,
        "chosen_tcs": chosen_tcs,
    }
    return fixed_res, nested_summary, chosen_ws


def main():
    t0 = time.time()
    AUD_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    all_chars = np.arange(N_CHARS_TRAIN)
    n_seeds = 3

    summary = {"t3_strict_purity": {}, "t2_deep_audit": {}, "t1_unseen340": {}}
    sum_p = AUD_DIR / "r9_neuroclip_audit_summary.json"

    # =========================================================================
    # 1) TASK 3 STRICT ZERO-LEAKAGE PURITY CHECK (`rep 0..2`-ONLY SHIFTS & AUX + CLEAN BN + TRUE UNIT-PERM SG!)
    # =========================================================================
    print("=" * 124)
    print("NEUROCLIP AUDIT 1: TASK 3 STRICT `rep 0..2`-ONLY PURITY + WIDE SWEEP (w=0.00..0.32) + STRICT NESTED-LOFO + TRUE UNIT-SG")
    print("=" * 124, flush=True)
    nc_t3_lls, nc_t3_lls_up, nc_t3_ts, base_10v = {}, {}, {}, {}
    st_o, st_d, st_mi, st_sg_row, st_sg_up = [], [], [], [], []

    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        # Strictly rep 0..2 shifts from A1_v6_eocf t3_cal_seed_0..1 (NEVER full_shifts.npy!)
        sh_t3 = np.mean(
            [load_v5_v1_checkpoint(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)],
            axis=0,
        ).astype(np.float32)

        Y_tr_l, Y_val_l, Aux_tr, Aux_val = [], [], [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_l.append(yt)
            Y_val_l.append(yv)
            # Strictly rep 0..2 ref stats for aux z-scoring!
            at, _, _ = zscore_session(aux_raw[s, :, :3], ref=aux_raw[s, :, :3])
            av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
            Aux_tr.append(at)
            Aux_val.append(av)
        W_u = fit_unit_spatial_whitener(Y_tr_l, alpha=0.45)
        X_tr = [make_dual_channel_neural(y, W_u) for y in Y_tr_l]
        X_val = [make_dual_channel_neural(y, W_u) for y in Y_val_l]

        ms = []
        for sd in range(n_seeds):
            ck_p = AUD_DIR / f"nc_t3_strict_{mouse}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mc = NeuroCLIPNet(U, ev_r.shape[-1], 4, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"])
                mc.eval()
            else:
                wait_for_free_vram(2.0)
                mc = train_neuroclip(
                    raw_1ch, fe_dog, X_tr, Aux_tr, sh_t3, O_dir,
                    epochs=100, batch_size=256, lr=2.0e-3,
                    seed=9400 + sd * 31 + (0 if mouse == "mice1" else 500), device=device,
                )
                torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}}, ck_p)
            ms.append(mc)

        lls_m, lls_up_m = [], []
        for s in range(4):
            lls_m.append(extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val[s], Aux_val[s], float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, tta=True, device=device)[3])
            # TRUE Unit-Permutation SG: permute U units of Y_val & Aux_val BEFORE whitening and encode_neural!
            pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(U)
            X_val_up = make_dual_channel_neural(Y_val_l[s][:, :, pu, :], W_u)
            Aux_val_up = Aux_val[s][:, :, pu, :]
            lls_up_m.append(extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val_up, Aux_val_up, float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, tta=True, device=device)[3])
        for mc in ms:
            del mc
        torch.cuda.empty_cache()

        nc_t3_lls[mouse] = lls_m
        nc_t3_lls_up[mouse] = lls_up_m
        nc_t3_ts[mouse] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_m]
        ts_sk = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_m]
        for vs in range(4):
            cs = [s for s in range(4) if s != vs]
            tc = float(np.mean([ts_sk[j] for j in cs]))
            r = eval_ll_exact_analytical(lls_m[vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
            st_o.append(r["OCF"])
            st_d.append(r["ex_dSG"])
            st_mi.append(r["MI"])
            perm = np.random.default_rng(9450 + vs + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            st_sg_row.append(eval_ll_exact_analytical(lls_m[vs][perm], all_chars, O_dir, sink_temp=tc * 0.90, device=device)["OCF"])
            st_sg_up.append(eval_ll_exact_analytical(lls_up_m[vs], all_chars, O_dir, sink_temp=tc * 0.90, device=device)["OCF"])

        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / mouse
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        oof_lls["C_v5"] = [np.load(PROD_V5_DIR / mouse / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        oof_lls["D_white_gated_v6"] = [np.load(PROD_V6_DIR / mouse / "D_white_gated_v6" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]
        base_10v[mouse] = (oof_lls, oof_ts)

    print(
        f"  [T3 STRICT PURITY STANDALONE] NeuroCLIP={np.mean(st_o):6.3f} (POC=23.114, ex_dSG={np.mean(st_d):+6.3f}, MI={np.mean(st_mi):.3f}b, "
        f"m1={np.mean(st_o[:4]):5.2f}, m2={np.mean(st_o[4:]):5.2f} | RowSG={np.mean(st_sg_row):5.2f}, TrueUnitSG={np.mean(st_sg_up):5.2f})",
        flush=True,
    )
    summary["t3_strict_purity"]["standalone"] = {
        "ALL8": round(float(np.mean(st_o)), 4),
        "ex_dSG": round(float(np.mean(st_d)), 4),
        "MI": round(float(np.mean(st_mi)), 4),
        "m1": round(float(np.mean(st_o[:4])), 3),
        "m2": round(float(np.mean(st_o[4:])), 3),
        "RowSG": round(float(np.mean(st_sg_row)), 3),
        "TrueUnitSG": round(float(np.mean(st_sg_up)), 3),
    }

    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]
    w_grid_t3 = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
    summary["t3_strict_purity"]["fusion_sweep"] = {}
    t3_fold_ocf = {w: [] for w in w_grid_t3}
    t3_fold_d = {w: [] for w in w_grid_t3}
    t3_fold_mi = {w: [] for w in w_grid_t3}
    t3_fold_up_ocf = {w: [] for w in w_grid_t3}
    t3_outer_cache = {w: {} for w in w_grid_t3}

    for w_nc in w_grid_t3:
        sg_l = []
        for mouse in ("mice1", "mice2"):
            mult = 0.85 if mouse == "mice1" else 0.95
            oof_lls, oof_ts = base_10v[mouse]
            fused_s, ts_s, fused_up_s = [], [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                if w_nc == 0.0:
                    ws = ws_10v
                    lls_s = [oof_lls[k][s] for k in keys_10v]
                    lls_up = lls_s
                    t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v]
                else:
                    ws = [w * (1.0 - w_nc) for w in ws_10v] + [w_nc]
                    lls_s = [oof_lls[k][s] for k in keys_10v] + [nc_t3_lls[mouse][s]]
                    lls_up = [oof_lls[k][s] for k in keys_10v] + [nc_t3_lls_up[mouse][s]]
                    t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v] + [float(np.mean([nc_t3_ts[mouse][cs] for cs in cal_ss]))]
                ll_f = fuse_calibrated_lls(lls_s, ws, t_cal)
                fused_s.append(ll_f)
                fused_up_s.append(fuse_calibrated_lls(lls_up, ws, t_cal))
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            t3_outer_cache[w_nc][mouse] = (fused_s, ts_s, fused_up_s)
            for vs in range(4):
                cal_ss = [cs for cs in range(4) if cs != vs]
                tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
                P = sinkhorn_log(fused_s[vs], temp=tc * mult, n_iters=50, device=device)
                act = mbr_select(P, O_exp, device=device)
                ocf = float(O_exp[act, all_chars].mean())
                ex_n = float(O_exp[act].mean())
                r_mi = eval_ll_exact_analytical(fused_s[vs], all_chars, O_dir, sink_temp=tc * mult, device=device)
                t3_fold_ocf[w_nc].append(ocf)
                t3_fold_d[w_nc].append(ocf - ex_n)
                t3_fold_mi[w_nc].append(r_mi["MI"])
                # Row-SG
                perm = np.random.default_rng(9480 + vs + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                act_sg = mbr_select(sinkhorn_log(fused_s[vs][perm], temp=tc * mult, n_iters=50, device=device), O_exp, device=device)
                sg_l.append(float(O_exp[act_sg, all_chars].mean()))
                # True Unit-Perm ablation on NeuroCLIP branch (keeps real 10v bank + unit-permuted NeuroCLIP!)
                act_up = mbr_select(sinkhorn_log(fused_up_s[vs], temp=tc * mult, n_iters=50, device=device), O_exp, device=device)
                t3_fold_up_ocf[w_nc].append(float(O_exp[act_up, all_chars].mean()))
        summary["t3_strict_purity"]["fusion_sweep"][f"w{w_nc:.2f}"] = {
            "ALL8": round(float(np.mean(t3_fold_ocf[w_nc])), 4),
            "d_vs_v71": round(float(np.mean(t3_fold_ocf[w_nc])) - 25.434, 4),
            "ex_dSG": round(float(np.mean(t3_fold_d[w_nc])), 4),
            "MI": round(float(np.mean(t3_fold_mi[w_nc])), 4),
            "m1": round(float(np.mean(t3_fold_ocf[w_nc][:4])), 3),
            "m2": round(float(np.mean(t3_fold_ocf[w_nc][4:])), 3),
            "RowSG": round(float(np.mean(sg_l)), 3),
            "UnitPermAbl": round(float(np.mean(t3_fold_up_ocf[w_nc])), 3),
            "causal_over_unitperm": round(float(np.mean(t3_fold_ocf[w_nc])) - float(np.mean(t3_fold_up_ocf[w_nc])), 3),
        }
        print(
            f"  [T3 STRICT Fusion w={w_nc:4.2f}] Spec435={np.mean(t3_fold_ocf[w_nc]):6.3f} ({np.mean(t3_fold_ocf[w_nc])-25.434:+6.3f}) "
            f"ex_dSG={np.mean(t3_fold_d[w_nc]):+6.3f} MI={np.mean(t3_fold_mi[w_nc]):.3f}b | m1={np.mean(t3_fold_ocf[w_nc][:4]):5.2f} m2={np.mean(t3_fold_ocf[w_nc][4:]):5.2f} "
            f"| RowSG={np.mean(sg_l):5.2f} | UnitPermAbl={np.mean(t3_fold_up_ocf[w_nc]):6.3f} (causal={np.mean(t3_fold_ocf[w_nc])-np.mean(t3_fold_up_ocf[w_nc]):+5.3f})",
            flush=True,
        )

    # 100% Strict Nested-LOFO weight selection for T3 (inner folds calibrate strictly excluding outer fold vs!)
    no, nd, nmi, ch = [], [], [], []
    for mi, mouse in enumerate(("mice1", "mice2")):
        mult = 0.85 if mouse == "mice1" else 0.95
        oof_lls, oof_ts = base_10v[mouse]
        for vs in range(4):
            fi = mi * 4 + vs
            cal_ss = [s for s in range(4) if s != vs]
            bw, bsc = 0.0, -1e9
            for w_nc in w_grid_t3:
                in_f, in_t = {}, {}
                for cs in cal_ss:
                    in_cal = [k for k in cal_ss if k != cs]
                    if w_nc == 0.0:
                        ws = ws_10v
                        lls_c = [oof_lls[k][cs] for k in keys_10v]
                        tc_in = [float(np.mean([oof_ts[k][kk] for kk in in_cal])) for k in keys_10v]
                    else:
                        ws = [w * (1.0 - w_nc) for w in ws_10v] + [w_nc]
                        lls_c = [oof_lls[k][cs] for k in keys_10v] + [nc_t3_lls[mouse][cs]]
                        tc_in = [float(np.mean([oof_ts[k][kk] for kk in in_cal])) for k in keys_10v] + [float(np.mean([nc_t3_ts[mouse][kk] for kk in in_cal]))]
                    lf_c = fuse_calibrated_lls(lls_c, ws, tc_in)
                    in_f[cs] = lf_c
                    in_t[cs] = fit_sinkhorn_temp_nll(lf_c, all_chars, n_iters=40, device=device)
                sc_w = []
                for cs in cal_ss:
                    tc_c = float(np.mean([in_t[kk] for kk in cal_ss if kk != cs]))
                    act_c = mbr_select(sinkhorn_log(in_f[cs], temp=tc_c * mult, n_iters=50, device=device), O_exp, device=device)
                    sc_w.append(float(O_exp[act_c, all_chars].mean()))
                if float(np.mean(sc_w)) > bsc:
                    bsc, bw = float(np.mean(sc_w)), w_nc
            ch.append(bw)
            no.append(t3_fold_ocf[bw][fi])
            nd.append(t3_fold_d[bw][fi])
            nmi.append(t3_fold_mi[bw][fi])
    summary["t3_strict_purity"]["nested_lofo"] = {
        "ALL8": round(float(np.mean(no)), 4),
        "d_vs_v71": round(float(np.mean(no)) - 25.434, 4),
        "ex_dSG": round(float(np.mean(nd)), 4),
        "MI": round(float(np.mean(nmi)), 4),
        "m1": round(float(np.mean(no[:4])), 3),
        "m2": round(float(np.mean(no[4:])), 3),
        "chosen_w": ch,
    }
    print(
        f"  [T3 STRICT NESTED-LOFO] Spec435={np.mean(no):6.3f} ({np.mean(no)-25.434:+6.3f}) "
        f"ex_dSG={np.mean(nd):+6.3f} MI={np.mean(nmi):.3f}b | m1={np.mean(no[:4]):5.2f} m2={np.mean(no[4:]):5.2f} | w={ch}",
        flush=True,
    )
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # =========================================================================
    # 2) TASK 2 DEEP AUDIT: WIDE w=0..0.40 + STRICT NESTED-LOFO + TRUE UNIT-PERM UC_SG + FIXED LOFO preGW + NO-SHIFT CHECK
    # =========================================================================
    print("\n" + "=" * 124)
    print("NEUROCLIP AUDIT 2: TASK 2 WIDE SWEEP (w=0..0.40) + STRICT NESTED-LOFO + TRUE UNIT-PERM UC_SG + FIXED LOFO preGW + NO-SHIFT")
    print("=" * 124, flush=True)
    v8_cdir = PROD_V8_DIR / "t2_v8_cv"
    t2_recs = []
    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B_bins = ev_a.shape[-1]
        D = U * B_bins
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        v8_lls, v8_sg_lls, v8_B_em, v8_B_em_sg = [], [], [], []
        for s in range(4):
            with np.load(v8_cdir / f"{mouse}_s{s+1}.npz", allow_pickle=False) as zc:
                v8_lls.append(zc["ll_in_gw"].astype(np.float32))
                v8_sg_lls.append(zc["ll_in_gw_sg"].astype(np.float32))
                v8_B_em.append(zc["B_all_em_gw"].astype(np.float32))
                v8_B_em_sg.append(zc["B_all_em_gw_sg"].astype(np.float32))
        ts_v8_raw = [fit_global_temp_nll(ll, all_chars, device=device) for ll in v8_lls]

        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            _, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            W_u = fit_unit_spatial_whitener(Y_tr_a, alpha=0.45)
            X_val = make_dual_channel_neural(Y_val_a, W_u)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])

            ms = []
            for sd in range(n_seeds):
                ck = torch.load(NC_DIR / f"neuroclip_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                mc = NeuroCLIPNet(U, B_bins, 3, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"])
                mc.eval()
                ms.append(mc)
            zv_l, zn_l, sc_l, ll_zs = extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val, aux_z[val_s], val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            # Shift-free (0, 0) ablation!
            _, _, _, ll_zs_noshift = extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val, aux_z[val_s], 0.0, 0.0, sess_idx=None, tta=True, device=device)

            # TRUE Unit-Permutation neural embeddings (permute U units BEFORE whitening & encode_neural!)
            pu = np.random.default_rng(9940 + val_s + (0 if mouse == "mice1" else 50)).permutation(U)
            X_val_up = make_dual_channel_neural(Y_val_a[:, :, pu, :], W_u)
            Aux_val_up = aux_z[val_s][:, :, pu, :]
            _, zn_l_up, _, ll_zs_up = extract_neuroclip_embs_tta(ms, raw_1ch, fe_dog, X_val_up, Aux_val_up, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            for mc in ms:
                del mc
            torch.cuda.empty_cache()

            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            Z_pairs = [(Z4_a, Zm_a, ww_a), (Z4_p, Zm_p, ww_p)]
            tc_u = float(np.mean([ts_v8_raw[j] for j in tr_ss]))
            B_em_t = torch.as_tensor(v8_B_em[val_s], dtype=torch.float32, device=device)
            ll_v81 = run_post_em_dual_gw(v8_lls[val_s], tc_u, Z_pairs, B_em_t, lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)

            P_em = sinkhorn_log(v8_lls[val_s], temp=tc_u * 0.65, n_iters=40, device=device)
            ll_proc = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l, sc_l, P_em, mode="procrustes", lam=150.0)

            perm_sg = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
            Z_pairs_sg = [(Z4_a[sp_t], Zm_a[sp_t], ww_a), (Z4_p[sp_t], Zm_p[sp_t], ww_p)]
            ll_v81_sg = run_post_em_dual_gw(v8_sg_lls[val_s], tc_u, Z_pairs_sg, torch.as_tensor(v8_B_em_sg[val_s], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
            P_em_sg = sinkhorn_log(v8_sg_lls[val_s], temp=tc_u * 0.65, n_iters=40, device=device)
            zn_l_sg = [z[perm_sg] for z in zn_l]
            ll_zs_sg = ll_zs[perm_sg]
            ll_proc_sg = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l_sg, sc_l, P_em_sg, mode="procrustes", lam=150.0)

            rng_c = np.random.default_rng(9910 + val_s + (0 if mouse == "mice1" else 50))
            perm_c = rng_c.permutation(N_CHARS_TRAIN)
            zv_l_cp = [z[perm_c] for z in zv_l]
            ll_zs_cp = ll_zs[:, perm_c]
            ll_proc_cp = adapt_contrastive_embeddings_from_posterior(zv_l_cp, zn_l, sc_l, P_em, mode="procrustes", lam=150.0)

            # TRUE Unit+Col null: TRUE unit-permuted neural embeddings + column-permuted visual embeddings!
            ll_zs_uc = ll_zs_up[:, perm_c]
            ll_proc_uc = adapt_contrastive_embeddings_from_posterior(zv_l_cp, zn_l_up, sc_l, P_em_sg, mode="procrustes", lam=150.0)
            # Also build true unit-permuted Z_pairs_uc for PostGW UC_SG!
            Ya_up = Y_val_a[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, D)
            Yp_up = Y_val_p[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, D)
            Z4_a_up, Zm_a_up, ww_a_up = build_unsupervised_signal_subspace_4rep(Ya_up, alpha=0.45, max_rank=160, device=device)
            Z4_p_up, Zm_p_up, ww_p_up = build_unsupervised_signal_subspace_4rep(Yp_up, alpha=0.45, max_rank=160, device=device)

            t2_recs.append({
                "mouse": mouse, "val_s": val_s, "tc_u": tc_u,
                "perm_sg": perm_sg, "perm_c": perm_c,
                "ll_v8_raw": v8_lls[val_s], "ll_v8_raw_sg": v8_sg_lls[val_s],
                "B_em": v8_B_em[val_s], "B_em_sg": v8_B_em_sg[val_s],
                "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                "Z4_a_up": Z4_a_up.cpu(), "Zm_a_up": Zm_a_up.cpu(), "ww_a_up": ww_a_up.cpu(),
                "Z4_p_up": Z4_p_up.cpu(), "Zm_p_up": Zm_p_up.cpu(), "ww_p_up": ww_p_up.cpu(),
                "ll_v81": ll_v81, "ll_v81_sg": ll_v81_sg,
                "ll_zs": ll_zs, "ll_zs_sg": ll_zs_sg, "ll_zs_cp": ll_zs_cp, "ll_zs_uc": ll_zs_uc, "ll_zs_up": ll_zs_up,
                "ll_zs_noshift": ll_zs_noshift,
                "ll_proc": ll_proc, "ll_proc_sg": ll_proc_sg, "ll_proc_cp": ll_proc_cp, "ll_proc_uc": ll_proc_uc,
            })
            del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, Z4_a_up, Zm_a_up, ww_a_up, Z4_p_up, Zm_p_up, ww_p_up, Z_pairs, Z_pairs_sg, B_em_t
            torch.cuda.empty_cache()

    # Check standalone Zero-Shot + Shift-Free (0,0) + TRUE Unit-Perm Null!
    for key in ("ll_zs", "ll_zs_noshift", "ll_zs_up"):
        ts_k = [fit_global_temp_nll(r["ll_zs"], all_chars, device=device) for r in t2_recs] if key == "ll_zs_up" else [fit_global_temp_nll(r[key], all_chars, device=device) for r in t2_recs]
        ocfs, dsgs, mis, t1s = [], [], [], []
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([ts_k[j] for j in range(bm, bm + 4) if j != fi]))
            ev = eval_ll_exact_analytical(rec[key], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"]); t1s.append(ev["Top1"])
        summary["t2_deep_audit"][f"standalone_{key}"] = {
            "ALL8": round(float(np.mean(ocfs)), 4), "ex_dSG": round(float(np.mean(dsgs)), 4), "MI": round(float(np.mean(mis)), 4),
            "Top1": round(float(np.mean(t1s)), 2), "m1": round(float(np.mean(ocfs[:4])), 3), "m2": round(float(np.mean(ocfs[4:])), 3),
            "folds": [round(x, 2) for x in ocfs],
        }
        print(
            f"  [T2 Standalone {key:14s}] ALL8={np.mean(ocfs):6.3f} ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% "
            f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
            flush=True,
        )

    # A) Wide Post-GW Fusion Sweep (w = 0.00..0.40) + 100% STRICT Nested-LOFO + 8/8 3-Way SG (TRUE Unit-Perm UC_SG!)
    ts_v81 = [fit_global_temp_nll(r["ll_v81"], all_chars, device=device) for r in t2_recs]
    w_grid_t2 = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40)
    for mode_nm, k_real, k_sg, k_cp, k_uc in (
        ("post_zs_zero_shot", "ll_zs", "ll_zs_sg", "ll_zs_cp", "ll_zs_uc"),
        ("post_zs_noshift",   "ll_zs_noshift", "ll_zs_sg", "ll_zs_cp", "ll_zs_uc"),
        ("post_proc_adapted", "ll_proc", "ll_proc_sg", "ll_proc_cp", "ll_proc_uc"),
    ):
        ts_nc = [fit_global_temp_nll(r[k_real], all_chars, device=device) for r in t2_recs]
        fixed_r, nested_r, chosen_ws = strict_nested_two_view_fuse_t2(
            t2_recs, "ll_v81", k_real, ts_v81, ts_nc, w_grid_t2, O_dir, all_chars, device=device
        )
        summary["t2_deep_audit"][mode_nm] = {}
        for w in w_grid_t2[1:]:
            r_w = {k: v for k, v in fixed_r[w].items() if k not in ("ll_f_all", "t_f_all")}
            summary["t2_deep_audit"][mode_nm][f"w{w:.2f}"] = r_w
            print(
                f"  [T2 {mode_nm:18s} w={w:4.2f}] ALL8={r_w['ALL8']:6.3f} ({r_w['d_vs_v81']:+6.3f}) "
                f"ex_dSG={r_w['ex_dSG']:+6.3f} MI={r_w['MI']:.3f}b | m1={r_w['m1']:5.2f} m2={r_w['m2']:5.2f}",
                flush=True,
            )

        # FULL 8/8 3-Way Strict SwapGuard at Nested-selected bw (with TRUE Unit-Perm UC_SG!)
        cp_o, e2e_o, e2e_t1, uc_o, uc_t1, up_o = [], [], [], [], [], []
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            bw = chosen_ws[fi]
            tc = nested_r["chosen_tcs"][fi]
            tb = float(np.mean([ts_v81[j] for j in cjs]))
            tn = float(np.mean([ts_nc[j] for j in cjs]))

            ll_cp = fuse_calibrated_lls([rec["ll_v81"], rec[k_cp]], [1.0 - bw, bw], [tb, tn]) if bw > 0 else rec["ll_v81"]
            cp_o.append(eval_ll_exact_analytical(ll_cp, all_chars, O_dir, sink_temp=tc * 0.65, device=device)["OCF"])
            if mode_nm == "post_zs_zero_shot":
                ll_up = fuse_calibrated_lls([rec["ll_v81"], rec["ll_zs_up"]], [1.0 - bw, bw], [tb, tn]) if bw > 0 else rec["ll_v81"]
                up_o.append(eval_ll_exact_analytical(ll_up, all_chars, O_dir, sink_temp=tc * 0.65, device=device)["OCF"])
            ll_e2e = fuse_calibrated_lls([rec["ll_v81_sg"], rec[k_sg]], [1.0 - bw, bw], [tb, tn]) if bw > 0 else rec["ll_v81_sg"]
            re = eval_ll_exact_analytical(ll_e2e, all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            e2e_o.append(re["OCF"]); e2e_t1.append(re["Top1"])
            ll_uc = fuse_calibrated_lls([rec["ll_v81_sg"], rec[k_uc]], [1.0 - bw, bw], [tb, tn]) if bw > 0 else rec["ll_v81_sg"]
            ru = eval_ll_exact_analytical(ll_uc, all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            uc_o.append(ru["OCF"]); uc_t1.append(ru["Top1"])

        nested_out = {k: v for k, v in nested_r.items() if k != "chosen_tcs"}
        nested_out.update({
            "ColPermAbl": round(float(np.mean(cp_o)), 3),
            "causal_colperm": round(nested_r["ALL8"] - float(np.mean(cp_o)), 3),
            "E2E_SG": round(float(np.mean(e2e_o)), 2),
            "E2E_SG_maxT1": round(float(np.max(e2e_t1)), 2),
            "TrueUnit_UC_SG": round(float(np.mean(uc_o)), 2),
            "TrueUnit_UC_SG_maxT1": round(float(np.max(uc_t1)), 2),
        })
        if up_o:
            nested_out["UnitPermAbl"] = round(float(np.mean(up_o)), 3)
            nested_out["causal_unitperm"] = round(nested_r["ALL8"] - float(np.mean(up_o)), 3)
        summary["t2_deep_audit"][f"{mode_nm}_STRICT_NESTED"] = nested_out
        print(
            f"  [T2 {mode_nm:18s} STRICT-NESTED] ALL8={nested_out['ALL8']:6.3f} (vs v8.1 50.697: {nested_out['d_vs_v81_nested']:+6.3f}) "
            f"ex_dSG={nested_out['ex_dSG']:+6.3f} MI={nested_out['MI']:.3f}b | m1={nested_out['m1']:5.2f} m2={nested_out['m2']:5.2f} w={chosen_ws} "
            f"| ColPerm={nested_out['ColPermAbl']:6.3f} (causal={nested_out['causal_colperm']:+5.3f}) "
            f"| E2E_SG={nested_out['E2E_SG']:5.2f}({nested_out['E2E_SG_maxT1']:.2f}%) TrueUC_SG={nested_out['TrueUnit_UC_SG']:5.2f}({nested_out['TrueUnit_UC_SG_maxT1']:.2f}%)",
            flush=True,
        )

    # B) BUGFIXED Pre-PostGW Fusion (`ll_v8_raw` + `ll_zs` -> STRICT LOFO `tc_u` -> `run_post_em_dual_gw`!) + FULL 8/8 3-WAY SG!
    print("\n  --- BUGFIXED STRICT-LOFO Pre-PostGW Fusion (`ll_v8_raw + ll_zs -> LOFO tc_u -> PostGW`) + FULL 8/8 3-WAY SG ---", flush=True)
    ts_raw_v8 = [fit_global_temp_nll(r["ll_v8_raw"], all_chars, device=device) for r in t2_recs]
    ts_zs_all = [fit_global_temp_nll(r["ll_zs"], all_chars, device=device) for r in t2_recs]
    w_grid_pre = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
    pre_gw_cache = {}
    summary["t2_deep_audit"]["preGW_zs_strict_lofo"] = {}

    for w_pre in w_grid_pre:
        # PASS 1: Fuse `ll_v8_raw` + `ll_zs` strictly LOFO across all 8 folds, then fit `ts_u` per fold!
        ll_u_all, ts_u_all = [], []
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tr8 = float(np.mean([ts_raw_v8[j] for j in cjs]))
            tnc = float(np.mean([ts_zs_all[j] for j in cjs]))
            ll_u = rec["ll_v8_raw"] if w_pre == 0.0 else fuse_calibrated_lls([rec["ll_v8_raw"], rec["ll_zs"]], [1.0 - w_pre, w_pre], [tr8, tnc])
            ll_u_all.append(ll_u)
            ts_u_all.append(fit_global_temp_nll(ll_u, all_chars, device=device))

        # PASS 2: Run PostGW using STRICTLY LOFO `tc_u` (NEVER outer fold `ts_u_all[fi]`!)
        ll_pg_all, t_pg_all = [], []
        for fi, rec in enumerate(t2_recs):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tc_u_lofo = float(np.mean([ts_u_all[j] for j in cjs]))
            Z_pairs = [(rec["Z4_a"].to(device), rec["Zm_a"].to(device), rec["ww_a"].to(device)), (rec["Z4_p"].to(device), rec["Zm_p"].to(device), rec["ww_p"].to(device))]
            ll_p = run_post_em_dual_gw(
                ll_u_all[fi], tc_u_lofo, Z_pairs,
                torch.as_tensor(rec["B_em"], dtype=torch.float32, device=device),
                lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device,
            )
            ll_pg_all.append(ll_p)
            t_pg_all.append(fit_global_temp_nll(ll_p, all_chars, device=device))
            del Z_pairs
        pre_gw_cache[w_pre] = (ll_pg_all, t_pg_all, ts_u_all)

        ocfs, dsgs, mis = [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tc = float(np.mean([t_pg_all[j] for j in cjs]))
            ev = eval_ll_exact_analytical(ll_pg_all[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"])
        if w_pre > 0.0:
            summary["t2_deep_audit"]["preGW_zs_strict_lofo"][f"w{w_pre:.2f}"] = {
                "ALL8": round(float(np.mean(ocfs)), 4),
                "d_vs_v81": round(float(np.mean(ocfs)) - 50.755, 4),
                "ex_dSG": round(float(np.mean(dsgs)), 4),
                "MI": round(float(np.mean(mis)), 4),
                "m1": round(float(np.mean(ocfs[:4])), 3),
                "m2": round(float(np.mean(ocfs[4:])), 3),
                "folds": [round(x, 2) for x in ocfs],
            }
            print(
                f"  [T2 preGW_zs_LOFO w={w_pre:4.2f}+PostGW] ALL8={np.mean(ocfs):6.3f} ({np.mean(ocfs)-50.755:+6.3f}) "
                f"ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
                flush=True,
            )

    # Strict Nested-LOFO for preGW_zs + FULL 8/8 3-Way Strict SwapGuard THROUGH PostGW!
    no_p, nd_p, nmi_p, ch_p = [], [], [], []
    cp_p, e2e_p, e2e_t1_p, uc_p, uc_t1_p = [], [], [], [], []
    for fi, rec in enumerate(t2_recs):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        bw, bsc = 0.0, -1e9
        for w_pre in w_grid_pre:
            # Build strictly inner-only preGW+PostGW over cjs (zero touch of outer fold fi!)
            in_u, in_tu = {}, {}
            for cj in cjs:
                in_cal = [k for k in cjs if k != cj]
                tr8_in = float(np.mean([ts_raw_v8[k] for k in in_cal]))
                tnc_in = float(np.mean([ts_zs_all[k] for k in in_cal]))
                lu = t2_recs[cj]["ll_v8_raw"] if w_pre == 0.0 else fuse_calibrated_lls([t2_recs[cj]["ll_v8_raw"], t2_recs[cj]["ll_zs"]], [1.0 - w_pre, w_pre], [tr8_in, tnc_in])
                in_u[cj] = lu
                in_tu[cj] = fit_global_temp_nll(lu, all_chars, device=device)
            in_pg, in_tpg = {}, {}
            for cj in cjs:
                in_cal = [k for k in cjs if k != cj]
                tc_u_in = float(np.mean([in_tu[k] for k in in_cal]))
                rc = t2_recs[cj]
                Zp_in = [(rc["Z4_a"].to(device), rc["Zm_a"].to(device), rc["ww_a"].to(device)), (rc["Z4_p"].to(device), rc["Zm_p"].to(device), rc["ww_p"].to(device))]
                lp = run_post_em_dual_gw(in_u[cj], tc_u_in, Zp_in, torch.as_tensor(rc["B_em"], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
                in_pg[cj] = lp
                in_tpg[cj] = fit_global_temp_nll(lp, all_chars, device=device)
                del Zp_in
            sc_w = [
                eval_ll_exact_analytical(in_pg[cj], all_chars, O_dir, sink_temp=float(np.mean([in_tpg[k] for k in cjs if k != cj])) * 0.65, device=device)["OCF"]
                for cj in cjs
            ]
            if float(np.mean(sc_w)) > bsc:
                bsc, bw = float(np.mean(sc_w)), w_pre
        ch_p.append(bw)

        ll_pg_all, t_pg_all, ts_u_all = pre_gw_cache[bw]
        tc_out = float(np.mean([t_pg_all[j] for j in cjs]))
        tc_u_lofo = float(np.mean([ts_u_all[j] for j in cjs]))
        tr8 = float(np.mean([ts_raw_v8[j] for j in cjs]))
        tnc = float(np.mean([ts_zs_all[j] for j in cjs]))
        ev = eval_ll_exact_analytical(ll_pg_all[fi], all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
        no_p.append(ev["OCF"]); nd_p.append(ev["ex_dSG"]); nmi_p.append(ev["MI"])

        # 1) ColPermAbl through PostGW (col-permuted NeuroCLIP + col-permuted B_em!)
        perm_c = rec["perm_c"]
        perm_sg = rec["perm_sg"]
        sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
        pc_t = torch.as_tensor(perm_c, dtype=torch.long, device=device)
        Z_real = [(rec["Z4_a"].to(device), rec["Zm_a"].to(device), rec["ww_a"].to(device)), (rec["Z4_p"].to(device), rec["Zm_p"].to(device), rec["ww_p"].to(device))]
        ll_u_cp = fuse_calibrated_lls([rec["ll_v8_raw"], rec["ll_zs_cp"]], [1.0 - bw, bw], [tr8, tnc]) if bw > 0 else rec["ll_v8_raw"]
        B_cp = torch.as_tensor(rec["B_em"], dtype=torch.float32, device=device)[pc_t]
        ll_pg_cp = run_post_em_dual_gw(ll_u_cp, tc_u_lofo, Z_real, B_cp, lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
        cp_p.append(eval_ll_exact_analytical(ll_pg_cp, all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)["OCF"])

        # 2) E2E_SG through PostGW (row-permuted v8_raw + row-permuted NeuroCLIP + row-permuted Z + B_em_sg)
        Z_rp = [(rec["Z4_a"].to(device)[sp_t], rec["Zm_a"].to(device)[sp_t], rec["ww_a"].to(device)), (rec["Z4_p"].to(device)[sp_t], rec["Zm_p"].to(device)[sp_t], rec["ww_p"].to(device))]
        ll_u_sg = fuse_calibrated_lls([rec["ll_v8_raw_sg"], rec["ll_zs_sg"]], [1.0 - bw, bw], [tr8, tnc]) if bw > 0 else rec["ll_v8_raw_sg"]
        ll_pg_sg = run_post_em_dual_gw(ll_u_sg, tc_u_lofo, Z_rp, torch.as_tensor(rec["B_em_sg"], dtype=torch.float32, device=device), lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
        re = eval_ll_exact_analytical(ll_pg_sg, all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
        e2e_p.append(re["OCF"]); e2e_t1_p.append(re["Top1"])

        # 3) TRUE Unit-Perm UC_SG through PostGW (unit-permuted Z_up + true unit-perm & col-perm NeuroCLIP + B_em_sg[perm_c])
        Z_up = [(rec["Z4_a_up"].to(device), rec["Zm_a_up"].to(device), rec["ww_a_up"].to(device)), (rec["Z4_p_up"].to(device), rec["Zm_p_up"].to(device), rec["ww_p_up"].to(device))]
        ll_u_uc = fuse_calibrated_lls([rec["ll_v8_raw_sg"], rec["ll_zs_uc"]], [1.0 - bw, bw], [tr8, tnc]) if bw > 0 else rec["ll_v8_raw_sg"]
        ll_pg_uc = run_post_em_dual_gw(ll_u_uc, tc_u_lofo, Z_up, torch.as_tensor(rec["B_em_sg"], dtype=torch.float32, device=device)[pc_t], lam_gw=1.5, ridge=20.0, n_steps=8, eta=0.45, use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device)
        ru = eval_ll_exact_analytical(ll_pg_uc, all_chars, O_dir, sink_temp=tc_out * 0.65, device=device)
        uc_p.append(ru["OCF"]); uc_t1_p.append(ru["Top1"])
        del Z_real, Z_rp, Z_up, B_cp
    torch.cuda.empty_cache()

    pre_nested = {
        "ALL8": round(float(np.mean(no_p)), 4),
        "d_vs_v81_nested": round(float(np.mean(no_p)) - 50.697, 4),
        "ex_dSG": round(float(np.mean(nd_p)), 4),
        "MI": round(float(np.mean(nmi_p)), 4),
        "m1": round(float(np.mean(no_p[:4])), 3),
        "m2": round(float(np.mean(no_p[4:])), 3),
        "folds": [round(x, 2) for x in no_p],
        "chosen_w": ch_p,
        "ColPermAbl": round(float(np.mean(cp_p)), 3),
        "causal_colperm": round(float(np.mean(no_p)) - float(np.mean(cp_p)), 3),
        "E2E_SG": round(float(np.mean(e2e_p)), 2),
        "E2E_SG_maxT1": round(float(np.max(e2e_t1_p)), 2),
        "TrueUnit_UC_SG": round(float(np.mean(uc_p)), 2),
        "TrueUnit_UC_SG_maxT1": round(float(np.max(uc_t1_p)), 2),
    }
    summary["t2_deep_audit"]["preGW_zs_STRICT_NESTED"] = pre_nested
    print(
        f"  [T2 preGW_zs STRICT-NESTED+PostGW] ALL8={pre_nested['ALL8']:6.3f} (vs v8.1 50.697: {pre_nested['d_vs_v81_nested']:+6.3f}) "
        f"ex_dSG={pre_nested['ex_dSG']:+6.3f} MI={pre_nested['MI']:.3f}b | m1={pre_nested['m1']:5.2f} m2={pre_nested['m2']:5.2f} w={ch_p} "
        f"| ColPerm={pre_nested['ColPermAbl']:6.3f} (causal={pre_nested['causal_colperm']:+5.3f}) "
        f"| E2E_SG={pre_nested['E2E_SG']:5.2f}({pre_nested['E2E_SG_maxT1']:.2f}%) TrueUC_SG={pre_nested['TrueUnit_UC_SG']:5.2f}({pre_nested['TrueUnit_UC_SG_maxT1']:.2f}%)",
        flush=True,
    )
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # =========================================================================
    # 3) TASK 1 STRICT CHAR-DISJOINT `unseen_340` ZERO-SHOT CHECK + ROW-SG & TRUE UNIT-SG
    # =========================================================================
    print("\n" + "=" * 124)
    print("NEUROCLIP AUDIT 3: TASK 1 STRICT CHAR-DISJOINT `unseen_340` ZERO-SHOT CHECK (3 seeds) + ROW-SG & TRUE UNIT-SG")
    print("=" * 124, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    gt_un = np.arange(len(unseen_idx))
    raw_seen = raw_1ch[seen_idx]
    raw_unseen = raw_1ch[unseen_idx]
    O_seen = O_dir[np.ix_(seen_idx, seen_idx)]

    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        sh_t1 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy")
        Y_tr_l, Y_un_l, Aux_tr, Aux_un = [], [], [], []
        for s in range(4):
            yt, ye = preprocess_train_and_test_same_session(ev_r[s, seen_idx], pre_r[s, seen_idx], ev_r[s, unseen_idx], pre_r[s, unseen_idx])
            Y_tr_l.append(yt)
            Y_un_l.append(ye)
            at, _, _ = zscore_session(aux_raw[s, seen_idx], ref=aux_raw[s, seen_idx])
            au, _, _ = zscore_session(aux_raw[s, unseen_idx], ref=aux_raw[s, seen_idx])
            Aux_tr.append(at)
            Aux_un.append(au)
        W_u = fit_unit_spatial_whitener(Y_tr_l, alpha=0.45)
        X_tr = [make_dual_channel_neural(y, W_u) for y in Y_tr_l]
        X_un = [make_dual_channel_neural(y, W_u) for y in Y_un_l]

        ms = []
        for sd in range(n_seeds):
            ck_p = AUD_DIR / f"nc_t1_unseen_{mouse}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mc = NeuroCLIPNet(U, ev_r.shape[-1], 4, in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"])
                mc.eval()
            else:
                wait_for_free_vram(2.0)
                mc = train_neuroclip(
                    raw_seen, fe_dog, X_tr, Aux_tr, sh_t1, O_seen,
                    epochs=100, batch_size=256, lr=2.0e-3,
                    seed=9600 + sd * 29 + (0 if mouse == "mice1" else 500), device=device,
                )
                torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}}, ck_p)
            ms.append(mc)

        lls_u, lls_u_up = [], []
        for s in range(4):
            lls_u.append(extract_neuroclip_embs_tta(ms, raw_unseen, fe_dog, X_un[s], Aux_un[s], float(sh_t1[s, 0]), float(sh_t1[s, 1]), sess_idx=s, tta=True, device=device)[3])
            pu = np.random.default_rng(9680 + s + (0 if mouse == "mice1" else 50)).permutation(U)
            X_un_up = make_dual_channel_neural(Y_un_l[s][:, :, pu, :], W_u)
            lls_u_up.append(extract_neuroclip_embs_tta(ms, raw_unseen, fe_dog, X_un_up, Aux_un[s][:, :, pu, :], float(sh_t1[s, 0]), float(sh_t1[s, 1]), sess_idx=s, tta=True, device=device)[3])
        for mc in ms:
            del mc
        torch.cuda.empty_cache()

        ts_u = [fit_global_temp_nll(ll, gt_un, device=device) for ll in lls_u]
        rs, sg_row, sg_up = [], [], []
        for vs in range(4):
            tc = float(np.mean([ts_u[cs] for cs in range(4) if cs != vs])) * 0.85
            rs.append(eval_ll_exact_analytical(lls_u[vs], gt_un, O_un, sink_temp=tc, device=device))
            perm = np.random.default_rng(9690 + vs + (0 if mouse == "mice1" else 50)).permutation(len(unseen_idx))
            sg_row.append(eval_ll_exact_analytical(lls_u[vs][perm], gt_un, O_un, sink_temp=tc, device=device)["OCF"])
            sg_up.append(eval_ll_exact_analytical(lls_u_up[vs], gt_un, O_un, sink_temp=tc, device=device)["OCF"])
        summary["t1_unseen340"][mouse] = {
            "OCF": round(float(np.mean([r["OCF"] for r in rs])), 3),
            "ex_dSG": round(float(np.mean([r["ex_dSG"] for r in rs])), 3),
            "MI": round(float(np.mean([r["MI"] for r in rs])), 4),
            "Top1": round(float(np.mean([r["Top1"] for r in rs])), 2),
            "folds": [round(r["OCF"], 2) for r in rs],
            "RowSG": round(float(np.mean(sg_row)), 2),
            "TrueUnitSG": round(float(np.mean(sg_up)), 2),
        }
        print(
            f"  [T1 unseen_340 {mouse}] NeuroCLIP={summary['t1_unseen340'][mouse]['OCF']:6.2f} "
            f"(ex_dSG={summary['t1_unseen340'][mouse]['ex_dSG']:+6.2f}, MI={summary['t1_unseen340'][mouse]['MI']:.3f}b, T1={summary['t1_unseen340'][mouse]['Top1']:5.2f}%) "
            f"folds={summary['t1_unseen340'][mouse]['folds']} | RowSG={summary['t1_unseen340'][mouse]['RowSG']:5.2f} TrueUnitSG={summary['t1_unseen340'][mouse]['TrueUnitSG']:5.2f}",
            flush=True,
        )

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> NEUROCLIP DEEP AUDIT COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {sum_p} <<<", flush=True)


if __name__ == "__main__":
    main()
