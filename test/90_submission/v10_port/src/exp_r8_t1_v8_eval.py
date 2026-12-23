"""Round 8 — Track 8.2 Task 1 `v8` Upgrade Check (`exp_r8_t1_v8_eval.py`):
Head-to-head comparison of live `v5` (7-view) vs `v8` (upgrading `A1_v5 -> A1_v6_eocf`, `A5_v5 -> A5_v6_eocf`,
and adding `V7_CrossMouse_HiRes4` `K=4` subunits!):
  Part 1: Zero-Leakage Synthetic-Drift `unseen_340` 1,700-Pool Discovery + 340-Way Decoding CV + SwapGuard NULL!
  Part 2: Blind `test/task1` 1,621-Pool `M1<->M2` Cross-Mouse Overlap & `#40->#41` Cliff (vs live `v5` `34/40`, cliff `+0.827`)!

All outputs saved strictly under `/data/siclink/work/prod_v8/t1_v8_eval/`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from gabor_krr import build_mixed_kernel, fit_predict_krr
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train
from prod_common import (
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task1 import run_subset_prior_em
from prod_task1_v5 import find_block_shift_t0_v5
from prod_train_v5 import V5_CNN_VIEWS
from prod_train_v8 import PROD_V8_DIR, V7CM_DIR, load_v7cm_ckpt, predict_v7cm_tta
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    score_contrastive_block_warped,
    wait_for_free_vram,
)
from v6_cross_mouse import DifferentiableGaborDoG

OUT_DIR = PROD_V8_DIR / "t1_v8_eval"


def part1_synthetic_drift_cv(raw_1ch: np.ndarray, bin_pics: np.ndarray, O_dir: np.ndarray, device: str = "cuda:0") -> dict:
    print("=" * 116)
    print("TASK 1 V8 CHECK PART 1: ZERO-LEAKAGE SYNTHETIC-DRIFT 1,700-POOL DISCOVERY + 340-WAY DECODE + SWAPGUARD (v5 vs v8)")
    print("=" * 116, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_idx))
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    bin_un = bin_pics[unseen_idx]
    rng_pool = np.random.default_rng(101)
    distractors = np.sort(rng_pool.choice(seen_idx, size=1360, replace=False))
    disc_idx = np.concatenate([unseen_idx[:300], unseen_idx[300:], distractors])
    true_ex = set(range(300, 340))
    raw_disc = raw_1ch[disc_idx]

    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    w_v5_disc = {"A1_v5": 0.21, "A2_v5": 0.21, "A3_v5": 0.13, "A4_v5": 0.08, "A5_v5": 0.20, "KRR": 0.05, "C_v5": 0.12}
    w_v5_dec  = {"A1_v5": 0.20, "A2_v5": 0.00, "A3_v5": 0.14, "A4_v5": 0.10, "A5_v5": 0.28, "KRR": 0.06, "C_v5": 0.22}
    w_v8_disc = {"A1_v6": 0.17, "A2_v5": 0.15, "A3_v5": 0.10, "A4_v5": 0.06, "A5_v6": 0.18, "V7CM": 0.19, "KRR": 0.05, "C_v5": 0.10}
    w_v8_dec  = {"A1_v6": 0.16, "A2_v5": 0.00, "A3_v5": 0.11, "A4_v5": 0.07, "A5_v6": 0.22, "V7CM": 0.22, "KRR": 0.05, "C_v5": 0.17}

    # Preload joint V7_CrossMouse_HiRes4 t1_cal checkpoints once
    v7_ms, v7_shs = [], []
    for sd in range(2):
        mj, shm = load_v7cm_ckpt(V7CM_DIR / f"t1_cal_joint_seed_{sd}.pt", in_ch=fe_dog.out_ch, device=device)
        v7_ms.append(mj); v7_shs.append(shm)

    out = {}
    for mouse in ("mice1", "mice2"):
        out[mouse] = {}
        rng_d = np.random.default_rng(2026 if mouse == "mice1" else 2027)
        s_lls = {s: {} for s in range(4)}
        s_ts = {}
        ev_a1, pre_a1, U_a1 = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D_a1 = U_a1 * ev_a1.shape[-1]
        t1_sh_a1 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t1_shifts.npy")
        g_u_s = [np.exp(rng_d.normal(0.0, 0.12, size=(1, 1, U_a1, 1))).astype(np.float32) for _ in range(4)]
        b_u_s = [rng_d.normal(0.03, 0.04, size=(1, 1, U_a1, 1)).astype(np.float32) for _ in range(4)]
        a1_tr_seen, a1_te_un = [], []

        # 1) All v5 CNN views
        name_map = {"A1_v1pro_rc12_ansc": "A1_v5", "A2_v1pro_rc12_raw": "A2_v5", "A3_v1pro_rc12ns_ansc": "A3_v5", "A4_v1pro_bin5_ansc": "A4_v5", A5_NAME: "A5_v5"}
        for vcfg in V5_CNN_VIEWS:
            vn_short = name_map[vcfg["name"]]; vd = PROD_V5_DIR / mouse / vcfg["name"]
            is_pyr = vcfg["is_pyramid"]; gmod = g_map[vcfg["gabor_scales"]]
            sc_t1, ex_t1 = load_scorer(vd / "calib_t1.npz"); s_ts[vn_short] = float(ex_t1["T_opt_sess"])
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_r.shape[-1]
            ms, shs = [], []
            for sd in range(vcfg["n_t1"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"t1_cal_seed_{sd}.pt", device=device)
                ms.append(m); shs.append(sh)
            for s in range(4):
                ev_dr = np.maximum(ev_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
                pre_dr = np.maximum(pre_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
                tr_c, te_c = preprocess_train_and_test_same_session(ev_r[s, seen_idx], pre_r[s, seen_idx], ev_dr, pre_dr, zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 4, D); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
                if vn_short == "A1_v5":
                    a1_tr_seen.append(tr_c); a1_te_un.append((Ym_c, Y_tr_s))
                mu = predict_stn_tta(ms, raw_disc, gmod, 0.0, 0.0, sess_idx=s, per_model_shifts=[(float(sh[s, 0]), float(sh[s, 1])) for sh in shs], tta=True, is_pyramid=is_pyr, device=device)
                s_lls[s][vn_short] = sc_t1.score_ll(Ym_c, mu - mu[:300].mean(0, keepdims=True), V_query=sc_t1.estimate_trial_var_from_block(Y_tr_s), n_trials=4.0, kappa=0.30, use_calibration=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()

        # 2) New v8 EOCF CNN views (A1_v6_eocf_t1cal, A5_v6_eocf_t1cal)
        for vn_short, sub, is_pyr, tf_nm in (("A1_v6", "A1_v6_eocf_t1cal", False, "anscombe"), ("A5_v6", "A5_v6_eocf_t1cal", True, "pow75")):
            vd = PROD_V8_DIR / mouse / sub
            sc_t1, ex_t1 = load_scorer(vd / "calib_t1.npz"); s_ts[vn_short] = float(ex_t1["T_opt_sess"])
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf_nm); D = U * ev_r.shape[-1]
            ms, shs = [], []
            for sd in range(2):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"t1_cal_seed_{sd}.pt", device=device)
                ms.append(m); shs.append(sh)
            for s in range(4):
                ev_dr = np.maximum(ev_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
                pre_dr = np.maximum(pre_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
                _, te_c = preprocess_train_and_test_same_session(ev_r[s, seen_idx], pre_r[s, seen_idx], ev_dr, pre_dr, zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 4, D); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
                mu = predict_stn_tta(ms, raw_disc, g_map[2], 0.0, 0.0, sess_idx=s, per_model_shifts=[(float(sh[s, 0]), float(sh[s, 1])) for sh in shs], tta=True, is_pyramid=is_pyr, device=device)
                s_lls[s][vn_short] = sc_t1.score_ll(Ym_c, mu - mu[:300].mean(0, keepdims=True), V_query=sc_t1.estimate_trial_var_from_block(Y_tr_s), n_trials=4.0, kappa=0.30, use_calibration=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()

        # 3) New V7_CrossMouse_HiRes4!
        sc_v7, ex_v7 = load_scorer(V7CM_DIR / mouse / "calib_t1.npz"); s_ts["V7CM"] = float(ex_v7["T_opt_sess"])
        ev_p, pre_p, U_p = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75"); D_p = U_p * ev_p.shape[-1]
        for s in range(4):
            ev_dr = np.maximum(ev_p[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
            pre_dr = np.maximum(pre_p[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0)
            _, te_c = preprocess_train_and_test_same_session(ev_p[s, seen_idx], pre_p[s, seen_idx], ev_dr, pre_dr, zscore_test_by_train=False)
            Y_tr_s = te_c.reshape(340, 4, D_p); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
            pms = [(float(sh[mouse][s, 0]), float(sh[mouse][s, 1])) for sh in v7_shs]
            mu = predict_v7cm_tta(v7_ms, mouse, raw_disc, fe_dog, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)
            s_lls[s]["V7CM"] = sc_v7.score_ll(Ym_c, mu - mu[:300].mean(0, keepdims=True), V_query=sc_v7.estimate_trial_var_from_block(Y_tr_s), n_trials=4.0, kappa=0.30, use_calibration=True)

        # 4) KRR_v5 & C_v5
        kdir = PROD_V5_DIR / mouse / "KRR_v5"
        sc_krr, ex_krr = load_scorer(kdir / "calib_t1.npz"); s_ts["KRR"] = float(ex_krr["T_opt_sess"])
        X_seen_s = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch[seen_idx], float(t1_sh_a1[os, 0]), float(t1_sh_a1[os, 1]), ref_stats=ref_stats, device=device)[0] for os in range(4)]
        K_ss_l = [build_mixed_kernel(X_seen_s[os], X_seen_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0] for os in range(4)]
        Y_seen_m = [a1_tr_seen[os].mean(1).reshape(len(seen_idx), D_a1) for os in range(4)]
        for s in range(4):
            X_ds, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_disc, float(t1_sh_a1[s, 0]), float(t1_sh_a1[s, 1]), ref_stats=ref_stats, device=device)
            ds = np.sqrt((t1_sh_a1[:, 0] - t1_sh_a1[s, 0]) ** 2 + (t1_sh_a1[:, 1] - t1_sh_a1[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            mu_k = sum(float(wp[os]) * fit_predict_krr(K_ss_l[os], build_mixed_kernel(X_ds, X_seen_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0], Y_seen_m[os], lam=0.35, loo=False) for os in range(4))
            Ym_c, Y_tr_s = a1_te_un[s]
            s_lls[s]["KRR"] = sc_krr.score_ll(Ym_c, mu_k - mu_k[:300].mean(0, keepdims=True), V_query=sc_krr.estimate_trial_var_from_block(Y_tr_s), n_trials=4.0, kappa=0.30, use_calibration=True)

        cdir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        s_ts["C_v5"] = float(json.loads((cdir / "done_v5.json").read_text())["T_opt_t1_sess"])
        b24_r, aux_r, _ = load_mouse_fine_train(mouse)
        ck1 = torch.load(cdir / "t1_cal_seed_0.pt", map_location="cpu", weights_only=False)
        cm = NeuralVisualContrastiveNet(n_units=ck1["n_units"], n_sessions=ck1["n_sessions"], emb_dim=ck1["emb_dim"], in_ch=ck1["in_ch"]).to(device)
        cm.load_state_dict(ck1["state_dict"]); cm.eval()
        for s in range(4):
            b_z, _, _ = zscore_session(np.maximum(b24_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0))
            a_z, _, _ = zscore_session(np.maximum(aux_r[s, unseen_idx] * g_u_s[s] + b_u_s[s], 0.0))
            s_lls[s]["C_v5"] = score_contrastive_block_warped([cm], raw_disc, g_map[2], b_z, a_z, dy=float(t1_sh_a1[s, 0]), dx=float(t1_sh_a1[s, 1]), sess_idx=s, device=device)
        del cm; torch.cuda.empty_cache()

        for lbl, wm_d, wm_c in (("v5_live", w_v5_disc, w_v5_dec), ("v8_eocf_v7cm", w_v8_disc, w_v8_dec)):
            kd = [k for k, v in wm_d.items() if v > 0]
            kc = [k for k, v in wm_c.items() if v > 0]
            f_disc = [fuse_calibrated_lls([s_lls[s][k] for k in kd], [wm_d[k] for k in kd], [s_ts[k] for k in kd]) for s in range(4)]
            f_dec  = [fuse_calibrated_lls([s_lls[s][k] for k in kc], [wm_c[k] for k in kc], [s_ts[k] for k in kc]) for s in range(4)]
            m0, _ = run_subset_prior_em(f_disc, n_t0=300, temp=0.80, n_rounds=1, eta=0.0, n_iters=500, device=device)
            m4, _ = run_subset_prior_em(f_disc, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
            h0 = len(set((300 + np.argsort(-m0[300:])[:40]).tolist()) & true_ex)
            h4 = len(set((300 + np.argsort(-m4[300:])[:40]).tolist()) & true_ex)
            s4 = np.sort(m4[300:])[::-1]
            rng_sw = np.random.default_rng(777)
            disc_sw = []
            for ll in f_disc:
                ls = ll.copy(); ls[:, 300:] = ll[:, 300 + rng_sw.permutation(ll.shape[1] - 300)]; disc_sw.append(ls)
            msw, _ = run_subset_prior_em(disc_sw, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
            hsw = len(set((300 + np.argsort(-msw[300:])[:40]).tolist()) & true_ex)

            ocfs, dsgs, t1s = [], [], []
            for s in range(4):
                r = eval_ll_with_swapguard(f_dec[s][:, :340], gt_340, bin_un, O_un, sink_temp=0.70, device=device)
                ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); t1s.append(r["Top1_sink"])
            out[mouse][lbl] = {
                "disc_r0": h0, "disc_em4": h4, "cliff": round(float(s4[39] - s4[40]), 3), "disc_sg_null": hsw,
                "dec_OCF": float(np.mean(ocfs)), "dec_dSG": float(np.mean(dsgs)), "dec_Top1": float(np.mean(t1s)),
            }
            print(
                f"  [{mouse} {lbl:13s}] Disc: R0={h0:2d}/40 -> EM4={h4:2d}/40 (cliff={s4[39]-s4[40]:+.3f}, NULL={hsw:2d}/40) "
                f"| 340-way Decode(4tr): OCF={np.mean(ocfs):6.2f} dSG={np.mean(dsgs):+6.2f} Top1={np.mean(t1s):5.1f}%",
                flush=True,
            )
    for mj in v7_ms:
        del mj
    torch.cuda.empty_cache()
    return out


def part2_blind_m1_m2_overlap(raw_1ch: np.ndarray, device: str = "cuda:0") -> dict:
    print("\n" + "=" * 116)
    print("TASK 1 V8 CHECK PART 2: BLIND `test/task1` 1,621-POOL `M1<->M2` CROSS-MOUSE OVERLAP & #40->#41 CLIFF (vs live v5 34/40)")
    print("=" * 116, flush=True)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
    pool_chars = [str(c) for c in pool["chars"]]; pool_tiers = pool["tiers"]; pool_imgs = pool["images"]
    t0_idx = np.where(pool_tiers == 0)[0]; t3_idx = np.where(pool_tiers == 3)[0]
    sub_chars = [pool_chars[i] for i in t0_idx] + [pool_chars[i] for i in t3_idx]
    sub_imgs = np.concatenate([pool_imgs[t0_idx], pool_imgs[t3_idx]], axis=0)
    raw_sub = (sub_imgs.astype(np.float32) / 255.0)[:, None, :, :]
    raw_t0 = raw_sub[:300]

    # Step 1: exact same block-shift search using A1_v6_eocf full_seed_0 (or reuse v5 block_shifts!)
    block_shifts = {}
    for mouse in ("mice1", "mice2"):
        vdir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc_a1, _ = load_scorer(vdir / "calib_t1.npz")
        ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe"); D = U * ev_tr.shape[-1]
        te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        m0, sh0 = load_v5_v1_checkpoint(vdir / "full_seed_0.pt", device=device)
        for s in range(4):
            _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
            Y_tr_s = Y_te.reshape(340, 20, D); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
            sh, _, _ = find_block_shift_t0_v5(m0, (float(sh0[s, 0]), float(sh0[s, 1])), raw_t0, g_map[2], Ym_c, sc_a1.estimate_trial_var_from_block(Y_tr_s), sc_a1, sess_idx=s, max_shift=5, device=device)
            block_shifts[(mouse, s)] = sh
        del m0; torch.cuda.empty_cache()

    v7_ms, v7_shs = [], []
    for sd in range(4):
        mj, shm = load_v7cm_ckpt(V7CM_DIR / f"full_joint_seed_{sd}.pt", in_ch=fe_dog.out_ch, device=device)
        v7_ms.append(mj); v7_shs.append(shm)

    w_v8_disc = {"A1_v6": 0.17, "A2_v5": 0.15, "A3_v5": 0.10, "A4_v5": 0.06, "A5_v6": 0.18, "V7CM": 0.19, "KRR": 0.05, "C_v5": 0.10}
    fused_by_m = {}
    for mouse in ("mice1", "mice2"):
        s_lls = {s: {} for s in range(4)}; s_ts = {}
        ev_a1, pre_a1, U_a1 = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe"); D_a1 = U_a1 * ev_a1.shape[-1]
        a1_tr_c, a1_te_c = [], []

        # A2_v5, A3_v5, A4_v5
        for vcfg in V5_CNN_VIEWS:
            if vcfg["name"] in ("A1_v1pro_rc12_ansc", A5_NAME):
                continue
            vn_s = {"A2_v1pro_rc12_raw": "A2_v5", "A3_v1pro_rc12ns_ansc": "A3_v5", "A4_v1pro_bin5_ansc": "A4_v5"}[vcfg["name"]]
            vd = PROD_V5_DIR / mouse / vcfg["name"]; gmod = g_map[vcfg["gabor_scales"]]
            sc_t1, ex_t1 = load_scorer(vd / "calib_t1.npz"); s_ts[vn_s] = float(ex_t1["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"]); D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=vcfg["rep"], transform=vcfg["tf"])
            ms, shs = [], []
            for sd in range(vcfg["n_full"]):
                m, sh = load_v5_v1_checkpoint(vd / f"full_seed_{sd}.pt", device=device); ms.append(m); shs.append(sh)
            for s in range(4):
                bsh = block_shifts[(mouse, s)]
                _, te_c = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 20, D); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
                mu = predict_stn_tta(ms, raw_sub, gmod, float(bsh[0]), float(bsh[1]), sess_idx=s, per_model_shifts=[(float(sh[s, 0]), float(sh[s, 1])) for sh in shs], tta=True, is_pyramid=False, device=device)
                s_lls[s][vn_s] = sc_t1.score_ll(Ym_c, mu - mu[:300].mean(0, keepdims=True), V_query=sc_t1.estimate_trial_var_from_block(Y_tr_s), n_trials=20.0, kappa=0.30, use_calibration=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()

        # A1_v6_eocf & A5_v6_eocf (full_seed_0..3 from prod_v6 + calib_t1 from prod_v8!)
        for vn_s, v6_sub, cal_sub, is_pyr, tf_nm in (("A1_v6", "A1_v6_eocf", "A1_v6_eocf_t1cal", False, "anscombe"), ("A5_v6", "A5_v6_eocf", "A5_v6_eocf_t1cal", True, "pow75")):
            v6d = PROD_V6_DIR / mouse / v6_sub; cald = PROD_V8_DIR / mouse / cal_sub
            sc_t1, ex_t1 = load_scorer(cald / "calib_t1.npz"); s_ts[vn_s] = float(ex_t1["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf_nm); D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform=tf_nm)
            ms, shs = [], []
            for sd in range(4):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(v6d / f"full_seed_{sd}.pt", device=device); ms.append(m); shs.append(sh)
            for s in range(4):
                bsh = block_shifts[(mouse, s)]
                tr_c, te_c = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 20, D); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
                if vn_s == "A1_v6":
                    a1_tr_c.append(tr_c); a1_te_c.append((Ym_c, Y_tr_s))
                mu = predict_stn_tta(ms, raw_sub, g_map[2], float(bsh[0]), float(bsh[1]), sess_idx=s, per_model_shifts=[(float(sh[s, 0]), float(sh[s, 1])) for sh in shs], tta=True, is_pyramid=is_pyr, device=device)
                s_lls[s][vn_s] = sc_t1.score_ll(Ym_c, mu - mu[:300].mean(0, keepdims=True), V_query=sc_t1.estimate_trial_var_from_block(Y_tr_s), n_trials=20.0, kappa=0.30, use_calibration=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()

        # V7_CrossMouse_HiRes4 (4 full seeds!)
        sc_v7, ex_v7 = load_scorer(V7CM_DIR / mouse / "calib_t1.npz"); s_ts["V7CM"] = float(ex_v7["T_opt_sess"])
        ev_p, pre_p, U_p = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75"); D_p = U_p * ev_p.shape[-1]
        te_blks_p = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="pow75")
        for s in range(4):
            bsh = block_shifts[(mouse, s)]
            _, te_c = preprocess_train_and_test_same_session(ev_p[s], pre_p[s], te_blks_p[s]["ev"], te_blks_p[s]["pre"], zscore_test_by_train=False)
            Y_tr_s = te_c.reshape(340, 20, D_p); Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
            pms = [(float(sh[mouse][s, 0]), float(sh[mouse][s, 1])) for sh in v7_shs]
            mu = predict_v7cm_tta(v7_ms, mouse, raw_sub, fe_dog, float(bsh[0]), float(bsh[1]), sess_idx=s, per_model_shifts=pms, tta=True, device=device)
            s_lls[s]["V7CM"] = sc_v7.score_ll(Ym_c, mu - mu[:300].mean(0, keepdims=True), V_query=sc_v7.estimate_trial_var_from_block(Y_tr_s), n_trials=20.0, kappa=0.30, use_calibration=True)

        # KRR_v5 & C_v5
        kdir = PROD_V5_DIR / mouse / "KRR_v5"
        sc_krr, ex_krr = load_scorer(kdir / "calib_t1.npz"); s_ts["KRR"] = float(ex_krr["T_opt_sess"])
        sh_f = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "full_shifts.npy")
        X_tr_s = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh_f[os, 0]), float(sh_f[os, 1]), ref_stats=ref_stats, device=device)[0] for os in range(4)]
        K_ss_l = [build_mixed_kernel(X_tr_s[os], X_tr_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0] for os in range(4)]
        Y_tr_m = [a1_tr_c[os].mean(1).reshape(N_CHARS_TRAIN, D_a1) for os in range(4)]
        for s in range(4):
            bsh = block_shifts[(mouse, s)]
            ty, tx = float(sh_f[s, 0] + bsh[0]), float(sh_f[s, 1] + bsh[1])
            X_qs, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_sub, ty, tx, ref_stats=ref_stats, device=device)
            ds = np.sqrt((sh_f[:, 0] - ty) ** 2 + (sh_f[:, 1] - tx) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            mu_k = sum(float(wp[os]) * fit_predict_krr(K_ss_l[os], build_mixed_kernel(X_qs, X_tr_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0], Y_tr_m[os], lam=0.35, loo=False) for os in range(4))
            Ym_c, Y_tr_s = a1_te_c[s]
            s_lls[s]["KRR"] = sc_krr.score_ll(Ym_c, mu_k - mu_k[:300].mean(0, keepdims=True), V_query=sc_krr.estimate_trial_var_from_block(Y_tr_s), n_trials=20.0, kappa=0.30, use_calibration=True)

        cdir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        cmeta = json.loads((cdir / "done_v5.json").read_text())
        s_ts["C_v5"] = float(cmeta["T_opt_t1_sess"])
        te_fine = load_test_fine_blocks(mouse, "task1")
        cm_l = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); cm_l.append(cm)
        for s in range(4):
            bsh = block_shifts[(mouse, s)]
            bz, _, _ = zscore_session(te_fine[s]["b24"]); az, _, _ = zscore_session(te_fine[s]["aux"])
            s_lls[s]["C_v5"] = score_contrastive_block_warped(cm_l, raw_sub, g_map[2], bz, az, dy=float(sh_f[s, 0] + bsh[0]), dx=float(sh_f[s, 1] + bsh[1]), sess_idx=s, device=device)
        for cm in cm_l:
            del cm
        torch.cuda.empty_cache()

        kd = list(w_v8_disc.keys())
        fused_by_m[mouse] = [fuse_calibrated_lls([s_lls[s][k] for k in kd], [w_v8_disc[k] for k in kd], [s_ts[k] for k in kd]) for s in range(4)]

    for mj in v7_ms:
        del mj
    torch.cuda.empty_cache()

    # Compare M1<->M2 independent discovery overlap & joint #40->#41 cliff!
    m1_r0, _ = run_subset_prior_em(fused_by_m["mice1"], n_t0=300, temp=0.80, n_rounds=1, eta=0.0, n_iters=500, device=device)
    m2_r0, _ = run_subset_prior_em(fused_by_m["mice2"], n_t0=300, temp=0.80, n_rounds=1, eta=0.0, n_iters=500, device=device)
    m1_r4, _ = run_subset_prior_em(fused_by_m["mice1"], n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
    m2_r4, _ = run_subset_prior_em(fused_by_m["mice2"], n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
    ov_r0 = len(set((300 + np.argsort(-m1_r0[300:])[:40]).tolist()) & set((300 + np.argsort(-m2_r0[300:])[:40]).tolist()))
    ov_r4 = len(set((300 + np.argsort(-m1_r4[300:])[:40]).tolist()) & set((300 + np.argsort(-m2_r4[300:])[:40]).tolist()))

    joint_lls = fused_by_m["mice1"] + fused_by_m["mice2"]
    mj_r4, _ = run_subset_prior_em(joint_lls, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
    top40_j = 300 + np.argsort(-mj_r4[300:])[:40]
    sj = np.sort(mj_r4[300:])[::-1]
    cliff_j = float(sj[39] - sj[40])
    ex40_v8 = {sub_chars[i] for i in top40_j}
    ex40_v5 = set(json.loads((PROD_V5_DIR / "task1_diagnostics_v5.json").read_text())["extra40_chars"])

    res = {
        "v8_M1_M2_overlap_r0": ov_r0, "v8_M1_M2_overlap_r4": ov_r4,
        "v8_joint_cliff_40_41": round(cliff_j, 4), "v8_s40": round(float(sj[39]), 4), "v8_s41": round(float(sj[40]), 4),
        "v5_vs_v8_shared_extra40": len(ex40_v8 & ex40_v5),
        "v5_ref_overlap": 34, "v5_ref_cliff": 0.827,
        "only_v8": "".join(sorted(ex40_v8 - ex40_v5)), "only_v5": "".join(sorted(ex40_v5 - ex40_v8)),
    }
    print(
        f"  [BLIND T1 V8] M1<->M2 overlap: Rd0={ov_r0}/40, Rd4={ov_r4}/40 (live v5=34/40) "
        f"| Joint cliff #40->{sj[39]:.3f} vs #41->{sj[40]:.3f} (cliff={cliff_j:+.4f}, live v5=+0.827) "
        f"| Shared with live v5={len(ex40_v8 & ex40_v5)}/40 (only_v8='{res['only_v8']}', only_v5='{res['only_v5']}')",
        flush=True,
    )
    return res


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.0)
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    r1 = part1_synthetic_drift_cv(raw_1ch, bin_pics, O_dir, device=device)
    r2 = part2_blind_m1_m2_overlap(raw_1ch, device=device)
    out = {"part1_synthetic_drift_cv": r1, "part2_blind_m1_m2": r2, "runtime_sec": round(time.time() - t0, 1)}
    (OUT_DIR / "t1_v8_eval_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 1 V8 EVAL COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
