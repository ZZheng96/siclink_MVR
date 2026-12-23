"""Stage 2 Production v5 Task 1 Pipeline (SessionSTN_v2 7-View + Shift-Aligned KRR_v5 & C_v5 + Total-Shift Step-4 Coupling + Exact Directed 340x340 OCF).

Writes strictly to `/data/siclink/work/prod_v5/` (leaving `prod_v1/` & v4 untouched!).
Key upgrades over v4 `prod_task1.py`:
  1. ALL 5 CNN views (A1..A4 V1_Pro + A5 V1PyramidSE) trained with 2-DOF SessionSTN_v2 (sharp canonical frame),
     predicting each seed at its OWN learned per-session shift `sh[s] + block_shift`.
  2. Step 1 macroscopic block-shift search uses sharp SessionSTN_v2 A1 via bicubic raw warp on T0(300) anchors.
  3. Family B (KRR_v5): aligned to all 4 training sessions' canonical shifts `full_shifts[0..3]` and queried at
     `full_shifts[s] + block_shift`, using KRR_v5's own zero-leakage `calib_t1.npz` (alpha=0.45, ref-std).
  4. Family C (C_v5): shift-aligned Contrastive Fine24 queried at `full_shifts[s] + block_shift` with exact OOS T1_s.
  5. Step 4 zero-leakage intra-mouse cross-session coupling uses TRUE total retinal coordinates
     `total_shift[s] = full_shifts[s] + block_shifts[s]` (fixing v4's missing 5.5-8.8px inter-session offset!),
     weighted by shift-proximity `sigma=2.5px` + rate-sim (`w_xday=0.10`, matched 4tr/k=1.0).
  6. Exact DIRECTED 340x340 official OCF matrix (`O_dir_340[pred, target]`) + crisp binary MBR!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
    zscore_session,
)
from session_adapt import compute_rate_sim_session_weights
from gabor_krr import build_mixed_kernel, fit_predict_krr
from neural_decoder import NeuralVisualContrastiveNet
from prod_common import (
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task1 import run_subset_prior_em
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
from prod_train_v5 import V5_CNN_VIEWS


def compute_exact_directed_ocf_matrix(bin_glyphs: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Exact directed M x M official OCF matrix O[pred, target] = score(bin_glyphs[pred], bin_glyphs[target])."""
    M = len(bin_glyphs)
    O = np.eye(M, dtype=np.float32) * 100.0
    ii, jj = np.where(~np.eye(M, dtype=bool))
    n_pairs = len(ii)
    scores = np.empty(n_pairs, dtype=np.float32)
    for s in range(0, n_pairs, 8192):
        e = min(n_pairs, s + 8192)
        scores[s:e] = official_ocf_score(bin_glyphs[ii[s:e]], bin_glyphs[jj[s:e]], device=device, batch_size=512)
    O[ii, jj] = scores
    return O


def find_block_shift_t0_v5(
    model,
    base_sh: Tuple[float, float],
    raw_t0_1ch: np.ndarray,
    g9: DifferentiableGabor,
    Ym_c: np.ndarray,
    V_blk: np.ndarray,
    sc,
    sess_idx: int,
    max_shift: int = 5,
    margin_gap: float = 0.30,
    device: str = "cuda:0",
) -> Tuple[Tuple[int, int], float, float]:
    """Scale-invariant macroscopic block-shift search on T0(300) anchors around SessionSTN_v2 learned shift."""
    best = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            mu = predict_stn_tta([model], raw_t0_1ch, g9, base_sh[0] + dy, base_sh[1] + dx, sess_idx=sess_idx, tta=False, is_pyramid=False, device=device)
            mu_c = mu - mu.mean(axis=0, keepdims=True)
            ll = sc.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
            s_ll = np.sort(ll, axis=1)
            gap = float((s_ll[:, -1] - s_ll[:, -2]).mean())
            best.append((gap, dy, dx))
    best.sort(reverse=True)
    g00 = [x for x in best if x[1] == 0 and x[2] == 0][0]
    if best[0][0] > g00[0] + margin_gap:
        return (best[0][1], best[0][2]), best[0][0], g00[0]
    return (0, 0), g00[0], g00[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(PROD_V5_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    device = "cuda:0"
    wait_for_free_vram(1.8)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}

    pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
    pool_chars = [str(c) for c in pool["chars"]]
    pool_tiers = pool["tiers"]
    pool_imgs = pool["images"]
    t0_idx = np.where(pool_tiers == 0)[0]
    t3_idx = np.where(pool_tiers == 3)[0]

    sub_chars = [pool_chars[i] for i in t0_idx] + [pool_chars[i] for i in t3_idx]
    sub_tiers = np.array([0] * len(t0_idx) + [3] * len(t3_idx), dtype=np.int8)
    sub_imgs = np.concatenate([pool_imgs[t0_idx], pool_imgs[t3_idx]], axis=0)
    M_sub = len(sub_chars)
    raw_sub_1ch = (sub_imgs.astype(np.float32) / 255.0)[:, None, :, :]
    raw_t0_1ch = raw_sub_1ch[:300]
    print(f"Loaded Task 1 clean pool: M={M_sub} (T0=300, T3={len(t3_idx)})", flush=True)

    pics_train_u8, _ = load_train_pictures()
    raw_tr_1ch = (pics_train_u8.astype(np.float32) / 255.0)[:, None, :, :]
    _, ref_stats = extract_v1_pyramid_features_warped(raw_tr_1ch, raw_tr_1ch, 0.0, 0.0, ref_stats=None, device=device)

    # CV-verified two-stage weights (audit_v5_part2_t2em_t1.py synthetic-drift 1,700-pool):
    # - w_disc preserves full 1,621-pool discovery recall (32/40 m1, 16/40 m2; blind 34/40 overlap, +0.827 cliff)
    # - w_dec (W_CLEAN: drops noisy raw A2, lifts A5 & C_v5) gains +0.50 m1 / +1.37 m2 OCF on 340-way decoding!
    w_disc = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24_v5": 0.12,
    }
    w_dec = {
        "A1_v1pro_rc12_ansc": 0.20, "A2_v1pro_rc12_raw": 0.00,
        "A3_v1pro_rc12ns_ansc": 0.14, "A4_v1pro_bin5_ansc": 0.10,
        A5_NAME: 0.28, "KRR": 0.06, "C_contrastive_fine24_v5": 0.22,
    }

    # ---- STEP 1: PER-BLOCK MACROSCOPIC SHIFT SEARCH ON SHARP SessionSTN_v2 A1 ----
    block_shifts = {}
    full_shifts_m = {}
    sample_ids_map = {}
    print(f"\n{'='*96}\nSTEP 1 (v5): PER-BLOCK SHIFT SEARCH AROUND CANONICAL SessionSTN_v2 SHIFTS\n{'='*96}", flush=True)
    for mouse in ["mice1", "mice2"]:
        vdir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc_a1, _ = load_scorer(vdir / "calib_t1.npz")
        full_shifts_m[mouse] = np.load(vdir / "full_shifts.npy")
        ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D = U * ev_tr.shape[-1]
        te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        m0, sh0 = load_v5_v1_checkpoint(vdir / "full_seed_0.pt", device=device)
        for s in range(4):
            sample_ids_map[(mouse, s)] = te_blks[s]["sample_ids"]
            _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
            Y_tr_s = Y_te.reshape(340, 20, D)
            Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
            V_blk = sc_a1.estimate_trial_var_from_block(Y_tr_s)
            sh, g_best, g_00 = find_block_shift_t0_v5(m0, (float(sh0[s, 0]), float(sh0[s, 1])), raw_t0_1ch, g_map[2], Ym_c, V_blk, sc_a1, sess_idx=s, max_shift=5, device=device)
            block_shifts[(mouse, s)] = sh
            tot_sh = (float(full_shifts_m[mouse][s, 0] + sh[0]), float(full_shifts_m[mouse][s, 1] + sh[1]))
            print(f"  [{mouse} s{s+1}] base_sh=({sh0[s,0]:+.2f},{sh0[s,1]:+.2f}) + blk_sh={str(sh):8s} -> total=({tot_sh[0]:+.2f},{tot_sh[1]:+.2f}) | gap: {g_00:.2f}->{g_best:.2f}", flush=True)
        del m0; torch.cuda.empty_cache()

    # ---- STEP 2: FULL 7-VIEW SessionSTN_v2 SCORING ----
    fused_ll_sub = {}
    fused_ll_dec = {}
    xday_ctx = {}
    for mouse in ["mice1", "mice2"]:
        print(f"\n{'='*96}\nSTEP 2 (v5.1): 7-VIEW SessionSTN_v2 SCORING ON {mouse.upper()}\n{'='*96}", flush=True)
        s_lls = {s: [] for s in range(4)}
        s_vns = {s: [] for s in range(4)}
        s_ts = {s: [] for s in range(4)}

        a1_tr_clean, a1_te_clean = [], []
        a1_ev_tr_raw, a1_ev_te_raw = None, None
        a1_U, a1_B = 0, 0

        # 1) All 5 CNN Views (A1..A4 V1_Pro + A5 V1PyramidSE)
        for vcfg in V5_CNN_VIEWS:
            vname = vcfg["name"]
            vdir = PROD_V5_DIR / mouse / vname
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            sc_t1, extra = load_scorer(vdir / "calib_t1.npz")
            t_sess = float(extra["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=vcfg["rep"], transform=vcfg["tf"])
            if vname == "A1_v1pro_rc12_ansc":
                a1_ev_tr_raw = ev_tr
                a1_ev_te_raw = [te_blks[s]["ev"] for s in range(4)]
                a1_U, a1_B = U, ev_tr.shape[-1]

            wait_for_free_vram(1.8)
            models, sh_list = [], []
            for sd in range(vcfg["n_full"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vdir / f"full_seed_{sd}.pt", device=device)
                models.append(m); sh_list.append(sh)

            for s in range(4):
                wait_for_free_vram(1.6)
                bsh = block_shifts[(mouse, s)]
                tr_c, te_c = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 20, D)
                Ym = Y_tr_s.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
                V_blk = sc_t1.estimate_trial_var_from_block(Y_tr_s)
                if vname == "A1_v1pro_rc12_ansc":
                    a1_tr_clean.append(tr_c)
                    a1_te_clean.append((Ym_c, V_blk, D, Y_tr_s))
                per_m_sh = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                mu = predict_stn_tta(models, raw_sub_1ch, gmod, float(bsh[0]), float(bsh[1]), sess_idx=s, per_model_shifts=per_m_sh, tta=True, is_pyramid=is_pyr, batch_size=256, device=device)
                mu_c = mu - mu[:300].mean(0, keepdims=True)
                ll_s = sc_t1.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
                s_lls[s].append(ll_s); s_vns[s].append(vname); s_ts[s].append(t_sess)
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vname} ({vcfg['n_full']} SessionSTN_v2 seeds, T1_s={t_sess:.3f})", flush=True)

        xday_ctx[mouse] = {
            "U": a1_U, "B": a1_B, "D": a1_U * a1_B,
            "tr_clean": a1_tr_clean, "te_clean": a1_te_clean,
            "ev_tr_raw": a1_ev_tr_raw, "ev_te_raw": a1_ev_te_raw,
        }

        # 2) Family B Shift-Aligned KRR_v5 (own zero-leakage calib_t1.npz, ref-std aligned to full_shifts!)
        kdir = PROD_V5_DIR / mouse / "KRR_v5"
        sc_krr, ex_krr = load_scorer(kdir / "calib_t1.npz")
        t_krr_t1 = float(ex_krr["T_opt_sess"])
        D_k = a1_te_clean[0][2]
        sh_f = full_shifts_m[mouse]
        X_tr_s = [extract_v1_pyramid_features_warped(raw_tr_1ch, raw_tr_1ch, float(sh_f[os, 0]), float(sh_f[os, 1]), ref_stats=ref_stats, device=device)[0] for os in range(4)]
        K_tr_ss = [build_mixed_kernel(X_tr_s[os], X_tr_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0] for os in range(4)]
        Y_tr_m_k = [a1_tr_clean[os].mean(1).reshape(N_CHARS_TRAIN, D_k) for os in range(4)]
        for s in range(4):
            bsh = block_shifts[(mouse, s)]
            ty, tx = float(sh_f[s, 0] + bsh[0]), float(sh_f[s, 1] + bsh[1])
            X_sub_s, _ = extract_v1_pyramid_features_warped(raw_tr_1ch, raw_sub_1ch, ty, tx, ref_stats=ref_stats, device=device)
            ds = np.sqrt((sh_f[:, 0] - ty) ** 2 + (sh_f[:, 1] - tx) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            mu_k = np.zeros((M_sub, D_k), dtype=np.float32)
            for os in range(4):
                K_sub_os, _, _ = build_mixed_kernel(X_sub_s, X_tr_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
                mu_k += float(wp[os]) * fit_predict_krr(K_tr_ss[os], K_sub_os, Y_tr_m_k[os], lam=0.35, loo=False)
            mu_kc = mu_k - mu_k[:300].mean(0, keepdims=True)
            Ym_c, _, _, Y_tr_s = a1_te_clean[s]
            V_blk_k = sc_krr.estimate_trial_var_from_block(Y_tr_s)
            ll_k = sc_krr.score_ll(Ym_c, mu_kc, V_query=V_blk_k, n_trials=20.0, kappa=0.30, use_calibration=True)
            s_lls[s].append(ll_k); s_vns[s].append("KRR"); s_ts[s].append(t_krr_t1)
        print(f"  [{mouse}] Scored Family B Shift-Aligned KRR_v5 (own calib alpha=0.45, T1_s={t_krr_t1:.3f})", flush=True)

        # 3) Family C Shift-Aligned C_v5 Contrastive Fine24
        cdir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        cmeta = json.loads((cdir / "done_v5.json").read_text())
        t_c = float(cmeta["T_opt_t1_sess"])
        te_fine = load_test_fine_blocks(mouse, "task1")
        wait_for_free_vram(1.8)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        for s in range(4):
            wait_for_free_vram(1.6)
            bsh = block_shifts[(mouse, s)]
            ty, tx = float(sh_f[s, 0] + bsh[0]), float(sh_f[s, 1] + bsh[1])
            b_te, _, _ = zscore_session(te_fine[s]["b24"])
            a_te, _, _ = zscore_session(te_fine[s]["aux"])
            ll_c = score_contrastive_block_warped(c_models, raw_sub_1ch, g_map[2], b_te, a_te, dy=ty, dx=tx, sess_idx=s, device=device)
            s_lls[s].append(ll_c); s_vns[s].append("C_contrastive_fine24_v5"); s_ts[s].append(t_c)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored Family C_v5 Shift-Aligned Contrastive Fine24 ({cmeta['n_full']} seeds, T1_s={t_c:.3f})", flush=True)

        for s in range(4):
            fused_ll_sub[(mouse, s)] = fuse_calibrated_lls(s_lls[s], [w_disc[vn] for vn in s_vns[s]], s_ts[s])
            dec_idx = [i for i, vn in enumerate(s_vns[s]) if w_dec[vn] > 0.0]
            fused_ll_dec[(mouse, s)] = fuse_calibrated_lls(
                [s_lls[s][i] for i in dec_idx], [w_dec[s_vns[s][i]] for i in dec_idx], [s_ts[s][i] for i in dec_idx],
            )

    # ---- STEP 3: INDEPENDENT BLIND CROSS-MOUSE AUDIT + JOINT 8-BLOCK SUBSET-PRIOR EM ----
    print(f"\n{'='*96}\nSTEP 3 (v5): BLIND MICE1<->MICE2 AUDIT + JOINT 8-BLOCK SUBSET-PRIOR EM\n{'='*96}", flush=True)
    m1_blocks = [fused_ll_sub[("mice1", s)] for s in range(4)]
    m2_blocks = [fused_ll_sub[("mice2", s)] for s in range(4)]

    blind_overlap_40 = 0
    m1_ind_4, m2_ind_4 = None, None
    for lbl, n_rd, eta in [("Round-0 (No Prior EM)", 1, 0.0), ("Round-4 (Subset-Prior EM eta=0.75)", 4, 0.75)]:
        m1_ind, _ = run_subset_prior_em(m1_blocks, n_t0=300, temp=0.80, n_rounds=n_rd, eta=eta, n_iters=500, device=device)
        m2_ind, _ = run_subset_prior_em(m2_blocks, n_t0=300, temp=0.80, n_rounds=n_rd, eta=eta, n_iters=500, device=device)
        t40_1 = 300 + np.argsort(-m1_ind[300:])[:40]
        t40_2 = 300 + np.argsort(-m2_ind[300:])[:40]
        ov = len(set(t40_1.tolist()) & set(t40_2.tolist()))
        comb_ind = m1_ind + m2_ind
        s_ex = np.sort(comb_ind[300:])[::-1]
        print(f"  [{lbl:35s}] BLIND MICE1<->MICE2 OVERLAP = {ov:2d}/40 (v4=29/40) | #40={s_ex[39]:.3f} -> #41={s_ex[40]:.3f}", flush=True)
        if n_rd == 4:
            blind_overlap_40 = ov
            m1_ind_4, m2_ind_4 = m1_ind, m2_ind

    mass_joint, _ = run_subset_prior_em(m1_blocks + m2_blocks, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
    top50_ex = 300 + np.argsort(-mass_joint[300:])[:50]
    cliff_gap = float(mass_joint[top50_ex[39]] - mass_joint[top50_ex[40]])
    print(f"\n  [Joint 8-Block Subset-Prior EM] #40={mass_joint[top50_ex[39]]:.3f} -> #41={mass_joint[top50_ex[40]]:.3f} (cliff={cliff_gap:+.3f}, v4=+0.248):", flush=True)
    for rk, idx in enumerate(top50_ex, 1):
        if rk == 41:
            print("  ==================== CLIFF (#40 -> #41) ====================", flush=True)
        ch = sub_chars[idx]
        print(f"    #{rk:2d}: {ch} (U+{ord(ch):05X}) T{sub_tiers[idx]} | joint={mass_joint[idx]:.3f}/8 (m1={m1_ind_4[idx]:.2f}, m2={m2_ind_4[idx]:.2f})", flush=True)

    sel_340_idx = np.concatenate([np.arange(300), top50_ex[:40]]).astype(np.int64)
    sel_340_chars = [sub_chars[i] for i in sel_340_idx]
    sel_340_tiers = sub_tiers[sel_340_idx]
    sel_340_imgs = sub_imgs[sel_340_idx]
    sel_340_bin = (sel_340_imgs >= 128).astype(np.float32)

    np.savez_compressed(out_dir / "task1_discovered_340_v5.npz", sub_idx=sel_340_idx, chars=np.array(sel_340_chars), tiers=sel_340_tiers, images=sel_340_imgs)

    # ---- STEP 4: EXACT DIRECTED 340x340 OCF + TOTAL-RETINAL-SHIFT CROSS-SESSION COUPLING ----
    print(f"\nComputing EXACT DIRECTED 340x340 official OCF matrix...", flush=True)
    O_dir_340 = compute_exact_directed_ocf_matrix(sel_340_bin, device=device)

    w_xday = 0.10
    sigma_shift_px = 2.5  # Matches physical retinotopic shift scale using TRUE total_shift = full_shifts + block_shifts!
    task1_preds_u8 = {}
    t1_diag = {}
    print(f"\n{'='*96}\nSTEP 4 (v5): 340x340 DECODING + TOTAL-SHIFT CROSS-SESSION COUPLING (w_xday={w_xday:.2f}, sig={sigma_shift_px:.1f}px)\n{'='*96}", flush=True)
    for mouse in ["mice1", "mice2"]:
        xc = xday_ctx[mouse]
        U, B, D = xc["U"], xc["B"], xc["D"]
        tr_clean, te_clean = xc["tr_clean"], xc["te_clean"]
        ev_tr_raw, ev_te_raw = xc["ev_tr_raw"], xc["ev_te_raw"]
        sh_f = full_shifts_m[mouse]

        res_seen = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in tr_clean], axis=0) * np.sqrt(4.0 / 3.0)
        Y_seen_means = [Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in tr_clean]
        Y_seen_means = [y - y.mean(0, keepdims=True) for y in Y_seen_means]
        sc_xday = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_seen, np.mean(Y_seen_means, axis=0))

        Y_xd_cal, Mu_xd_cal, V_xd_list = [], [], []
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            w_rs = compute_rate_sim_session_weights([ev_tr_raw[os] for os in oth], ev_tr_raw[s], tau=0.60)
            sh_w = np.array([math.exp(-((sh_f[s, 0] - sh_f[os, 0]) ** 2 + (sh_f[s, 1] - sh_f[os, 1]) ** 2) / (2.0 * sigma_shift_px ** 2)) for os in oth], dtype=np.float32)
            w_rs = (w_rs * sh_w[None, :]) / np.maximum((w_rs * sh_w[None, :]).sum(1, keepdims=True), 1e-8)
            E_oth = np.stack([Y_seen_means[os].reshape(N_CHARS_TRAIN, U, B) for os in oth], axis=-1)
            mu_oth = np.einsum("mubs,us->mub", E_oth, w_rs).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            Y_xd_cal.append(Y_seen_means[s]); Mu_xd_cal.append(mu_oth)
            V_xd_list.append(sc_xday.estimate_trial_var_from_block(tr_clean[s].reshape(N_CHARS_TRAIN, 4, D)))

        mid_h = N_CHARS_TRAIN // 2
        idx_a, idx_b = np.arange(0, mid_h), np.arange(mid_h, N_CHARS_TRAIN)
        t_xd_list = []
        for fit_ix, val_ix in [(idx_a, idx_b), (idx_b, idx_a)]:
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45); sc_tmp.W = sc_xday.W.copy(); sc_tmp.V_base = sc_xday.V_base.copy()
            sc_tmp.fit_calibration(np.concatenate([Y_xd_cal[s][fit_ix] for s in range(4)], axis=0), np.concatenate([Mu_xd_cal[s][fit_ix] for s in range(4)], axis=0), V_cal=np.mean(V_xd_list, axis=0), n_trials=4.0)
            sub340 = val_ix[np.linspace(0, len(val_ix) - 1, 340).astype(int)]
            for s in range(4):
                t_xd_list.append(fit_global_temp_nll(sc_tmp.score_ll(Y_xd_cal[s][sub340], Mu_xd_cal[s][sub340], V_query=V_xd_list[s], n_trials=4.0, kappa=1.0, use_calibration=True), np.arange(340), device=device))
        t_xday = float(np.mean(t_xd_list))
        sc_xday.fit_calibration(np.concatenate(Y_xd_cal, axis=0), np.concatenate(Mu_xd_cal, axis=0), V_cal=np.mean(V_xd_list, axis=0), n_trials=4.0)

        ll_vis_340 = [fused_ll_dec[(mouse, s)][:, sel_340_idx] for s in range(4)]
        P_r1 = [sinkhorn_log(ll_vis_340[s], temp=0.70, n_iters=80, device=device) for s in range(4)]
        Ym_te_list = [te_clean[s][0] for s in range(4)]
        V_te_xd = [sc_xday.estimate_trial_var_from_block(te_clean[s][3]) for s in range(4)]
        mu_aligned = [(P_r1[os].T.astype(np.float64) @ Ym_te_list[os].astype(np.float64)).astype(np.float32) for os in range(4)]

        tot_sh_te = [(float(sh_f[s, 0] + block_shifts[(mouse, s)][0]), float(sh_f[s, 1] + block_shifts[(mouse, s)][1])) for s in range(4)]
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            w_rs_te = compute_rate_sim_session_weights([ev_te_raw[os] for os in oth], ev_te_raw[s], tau=0.60)
            sh_w = np.array([math.exp(-((tot_sh_te[s][0] - tot_sh_te[os][0]) ** 2 + (tot_sh_te[s][1] - tot_sh_te[os][1]) ** 2) / (2.0 * sigma_shift_px ** 2)) for os in oth], dtype=np.float32)
            w_rs_te = (w_rs_te * sh_w[None, :]) / np.maximum((w_rs_te * sh_w[None, :]).sum(1, keepdims=True), 1e-8)

            E_oth = np.stack([mu_aligned[os].reshape(340, U, B) for os in oth], axis=-1)
            mu_oth = np.einsum("mubs,us->mub", E_oth, w_rs_te).reshape(340, D).astype(np.float32)
            ll_xd = sc_xday.score_ll(Ym_te_list[s], mu_oth, V_query=V_te_xd[s], n_trials=4.0, kappa=1.0, use_calibration=True)
            ll_340 = fuse_calibrated_lls([ll_vis_340[s], ll_xd], [1.0 - w_xday, w_xday], [1.0, t_xday])
            P_340 = sinkhorn_log(ll_340, temp=0.70, n_iters=80, device=device)
            mbr_idx = mbr_select(P_340, O_dir_340, device=device)
            mbr_r1 = mbr_select(P_r1[s], O_dir_340, device=device)
            n_changed = int((mbr_idx != mbr_r1).sum())
            asgn = P_340.argmax(axis=1)
            mp_all = float(P_340.max(axis=1).mean())
            mp_t0 = float(P_340[asgn < 300].max(axis=1).mean())
            mp_ex = float(P_340[asgn >= 300].max(axis=1).mean()) if (asgn >= 300).any() else 0.0
            n_gt09 = int((P_340.max(axis=1) > 0.9).sum())
            uniq = int(len(np.unique(mbr_idx)))
            print(f"  [{mouse} s{s+1}] tot_sh=({tot_sh_te[s][0]:+.1f},{tot_sh_te[s][1]:+.1f}) | maxP={mp_all:.4f} (T0={mp_t0:.4f}, ex={mp_ex:.4f}) | >0.9={n_gt09:3d}/340 | uniq={uniq}/340 | xday_chg={n_changed:2d}", flush=True)

            for r_i, sid in enumerate(sample_ids_map[(mouse, s)]):
                task1_preds_u8[sid] = (sel_340_bin[mbr_idx[r_i]] * 255.0).round().astype(np.uint8)
            t1_diag[f"{mouse}_s{s+1}"] = {
                "block_shift": list(block_shifts[(mouse, s)]), "total_shift": list(tot_sh_te[s]),
                "t_xday": t_xday, "xday_changed": n_changed, "mean_maxP": mp_all,
                "mean_maxP_t0": mp_t0, "mean_maxP_ex": mp_ex, "n_gt09": n_gt09, "unique_mbr": uniq,
            }

    assert len(task1_preds_u8) == 2720
    ordered_imgs = np.stack([task1_preds_u8[f"test_task1_pic{i}"] for i in range(2720)], axis=0)
    np.savez_compressed(out_dir / "preds_task1.npz", images=ordered_imgs)
    tot_gt09 = sum(v["n_gt09"] for v in t1_diag.values())
    (out_dir / "task1_diagnostics_v5.json").write_text(json.dumps({
        "pool_size": int(M_sub), "blind_overlap_40": int(blind_overlap_40),
        "cliff_40_to_41": [float(mass_joint[top50_ex[39]]), float(mass_joint[top50_ex[40]])],
        "cliff_gap": cliff_gap, "total_maxP_gt09": int(tot_gt09),
        "w_disc": w_disc, "w_dec": w_dec,
        "extra40_chars": "".join(sel_340_chars[300:]), "blocks": t1_diag, "elapsed_s": float(time.time() - t0),
    }, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 1 V5.1 COMPLETE ({time.time()-t0:.1f}s)! overlap={blind_overlap_40}/40, cliff={cliff_gap:+.3f}, maxP>0.9={tot_gt09}/2720 (v5=2632, v4=2529) <<<", flush=True)


if __name__ == "__main__":
    main()
