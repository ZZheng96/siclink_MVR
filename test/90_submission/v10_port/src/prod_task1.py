"""Stage 2 Production Pipeline (v5 — Zero-Drift zTr=False + Full-CMAP Clean Pool + Fixed Ref-Std Own-Scorer KRR + Exact Single-Sess C_v2 + Shift-Aware Step-4 Coupling).

Fixes EVERY Task 1 bug exposed by zero-leakage synthetic-drift CV (`test_t1_unseen340_cv.py`),
exhaustive 27,441-glyph font-cmap auditing (`audit_t1_full_cmap.py`), and post-v3 independent audit:
  1. `zscore_test_by_train=False` + `mu` centered on `T0(300)` anchors -> eliminates +/-15-30% per-unit
     block firing-rate drift (+17.3 OCF mice1, +14.1 OCF mice2 synthetic-drift CV).
  2. `use_calibration=True (kappa=0.30)` and removes corrupting `Block-EM` & naive raw `0.75/0.25` Round-2 EB.
  3. Exact `T0`-constrained Sinkhorn (`n_iters=500`, T0 column sum == 1.000, extra sum == 40.000) +
     SwapGuard-verified 4-round Variational Subset-Prior EM (`eta=0.75`, SwapGuard NULL = 0-2/40) over the
     full-cmap-verified clean pool `T0(300) + T3(1,321) = 1,621` candidates (39/40 blind hits in T3, 0/40 in ExtB+).
  4. Full 3-paradigm ensemble (30 neural models/mouse + Properly Calibrated Shift-Matched Analytical Gabor KRR):
     - Family A: 4 V1_Pro CNN views (20 seeds) + Family A5 V1PyramidSE 32x32+16x16 SE pow75 (6 seeds)
     - Family B: Shift-Matched Analytical Multi-Scale V1 Gabor KRR standardized strictly with training `pics_train_u8`
       reference (std, mean) (`extract_v1_pyramid_features_with_ref`) and scored with KRR's OWN zero-leakage unseen-340
       calibrated scorer (`alpha=0.45`, own OOS `t_krr_t1`) — fixes v3's `a1_sc`/`a1_t_sess` bug (6% Top-1, 19x noise!)
       and shifted-std distortion (`cos=0.388` at `(-3,1)`), raising blind cross-mouse overlap `25/40 -> 30/40`!
     - Family C_v2: 9-ch Gabor + anomalous-unit-masked + EMA Contrastive Fine24 (4 seeds, own-block z-score) with exact
       zero-leakage single-session `T_opt_t1_sess` (`0.767`/`0.555`, fixing v3's 2.4x-too-small `t_sum/4`).
  5. Step 4 zero-leakage intra-mouse cross-session neural coupling (`w_xday=0.10`, retinotopic shift-proximity donor
     weighting `sigma=1.5px`, `alpha=0.45`, matched `n_trials=4.0, kappa=1.0` eliminating v3's 5x `n_trials=20` scale bug!).
  6. Exact 340x340 official OCF matrix + crisp binarized MBR decoding -> all 2,720 Task 1 images.
"""
from __future__ import annotations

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
    get_unseen_340_split,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
    zscore_session,
)
from v1_encoder import build_image_inputs, predict_encoder_tta
from v1_pyramid_se import predict_pyramid_tta
from prod_train_a5 import load_pyramid_checkpoint
from session_adapt import compute_rate_sim_session_weights
from gabor_krr import (
    build_mixed_kernel,
    extract_v1_pyramid_features,
    extract_v1_pyramid_features_with_ref,
    fit_predict_krr,
)
from neural_decoder import (
    NeuralVisualContrastiveNet,
    score_contrastive_block,
)
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    load_v1_checkpoint,
    preprocess_train_and_test_same_session,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")


def shift_uint8_images(imgs_u8: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Zero-padded integer pixel shift of (N, H, W) uint8 glyphs matching shift_image_batch."""
    if dy == 0 and dx == 0:
        return imgs_u8
    N, H, W = imgs_u8.shape
    out = np.zeros_like(imgs_u8)
    y_src = slice(max(0, -dy), min(H, H - dy))
    y_dst = slice(max(0, dy), min(H, H + dy))
    x_src = slice(max(0, -dx), min(W, W - dx))
    x_dst = slice(max(0, dx), min(W, W + dx))
    out[:, y_dst, x_dst] = imgs_u8[:, y_src, x_src]
    return out


def sinkhorn_t0_constrained_prior(
    ll: np.ndarray,
    n_t0: int = 300,
    extra_log_prior: np.ndarray | None = None,
    temp: float = 1.0,
    n_iters: int = 500,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact float64 log-domain T0-constrained Sinkhorn (T0 column sum == 1.0, extra sum == N - n_t0)."""
    with torch.inference_mode():
        L = torch.as_tensor(ll, dtype=torch.float64, device=device) / max(float(temp), 1e-6)
        N, M = L.shape
        if extra_log_prior is not None:
            pr = torch.as_tensor(extra_log_prior, dtype=torch.float64, device=device)
            L[:, n_t0:] = L[:, n_t0:] + pr[None, :]
        L = L - L.max(dim=1, keepdim=True).values
        slack = torch.zeros((1, M), dtype=torch.float64, device=device)
        slack[0, :n_t0] = -1e9
        L_pad = torch.cat([L, slack], dim=0)
        log_r = torch.zeros(N + 1, dtype=torch.float64, device=device)
        log_r[-1] = float(np.log(float(M - N)))
        log_u = torch.zeros(N + 1, dtype=torch.float64, device=device)
        log_v = torch.zeros(M, dtype=torch.float64, device=device)
        for _ in range(n_iters):
            log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
            log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
        P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
        P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return P.cpu().numpy().astype(np.float32)


def run_subset_prior_em(
    ll_blocks: List[np.ndarray],
    n_t0: int = 300,
    temp: float = 1.0,
    n_rounds: int = 4,
    eta: float = 0.75,
    prior_clip: float = 2.5,
    n_iters: int = 500,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Variational Subset-Prior EM across blocks sharing the same 40 unknown extra characters."""
    M = ll_blocks[0].shape[1]
    M_ex = M - n_t0
    prior = np.zeros(M_ex, dtype=np.float64)
    Ps: List[np.ndarray] = []
    for rd in range(n_rounds):
        Ps = [
            sinkhorn_t0_constrained_prior(ll_b, n_t0=n_t0, extra_log_prior=(prior if rd > 0 else None), temp=temp, n_iters=n_iters, device=device)
            for ll_b in ll_blocks
        ]
        m_ex = np.mean([P[:, n_t0:].sum(axis=0) for P in Ps], axis=0)
        m_cl = np.clip(m_ex, 1e-3, 1.0 - 1e-3)
        base_lo = np.log((40.0 / M_ex) / (1.0 - 40.0 / M_ex))
        raw_lo = np.log(m_cl / (1.0 - m_cl)) - base_lo
        prior = np.clip(eta * raw_lo, -prior_clip, prior_clip)
    return sum(P.sum(axis=0) for P in Ps), Ps


def compute_exact_ocf_matrix(bin_glyphs: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    M = len(bin_glyphs)
    O = np.eye(M, dtype=np.float32) * 100.0
    i_idx, j_idx = np.triu_indices(M, k=1)
    n_pairs = len(i_idx)
    scores = np.empty(n_pairs, dtype=np.float32)
    for s in range(0, n_pairs, 8192):
        e = min(n_pairs, s + 8192)
        scores[s:e] = official_ocf_score(bin_glyphs[i_idx[s:e]], bin_glyphs[j_idx[s:e]], device=device, batch_size=512)
    O[i_idx, j_idx] = scores
    O[j_idx, i_idx] = scores
    return O


def find_block_shift_t0_clean(
    model,
    img_t0: np.ndarray,
    Ym_c: np.ndarray,
    V_blk: np.ndarray,
    sc,
    sess_idx: int,
    max_shift: int = 5,
    margin_gap: float = 0.30,
    device: str = "cuda:0",
) -> Tuple[Tuple[int, int], float, float]:
    """Scale-invariant macroscopic shift search on T0(300) anchors with zTr=False + centered mu + cal=True."""
    best = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            mu = predict_encoder_tta(model, img_t0, sess_idx=sess_idx, tta_shifts=False, global_shift=(dy, dx), device=device)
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
    t0 = time.time()
    device = "cuda:0"

    # ---- 0) LOAD CLEAN COMPOSITIONAL CANDIDATE POOL: T0(300) + T3(1,321) = 1,621 ----
    # Full 27,441-char font-cmap audit proved 39/40 blind hits (34/34 of #1..#34) in T3 and 0/40 in ExtB+!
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
    print(f"Loaded Task 1 clean pool (full-cmap verified): M={M_sub} (T0={len(t0_idx)}, T3={len(t3_idx)})", flush=True)

    img_sub_cache = {
        (False, 1): build_image_inputs(sub_imgs, use_gabor=False, gabor_scales=1),
        (True, 1): build_image_inputs(sub_imgs, use_gabor=True, gabor_scales=1),
        (True, 2): build_image_inputs(sub_imgs, use_gabor=True, gabor_scales=2),
    }

    # Precompute KRR training kernel once; shifted candidate kernels built per unique block shift after Step 1!
    pics_train_u8, _ = load_train_pictures()
    X_pyr_tr = extract_v1_pyramid_features(pics_train_u8, device=device)
    K_tr_tr, s_rbf, s_lap = build_mixed_kernel(X_pyr_tr, X_pyr_tr, device=device)

    # Exact OOF-proven weights (+A5 V1PyramidSE + upgraded C_v2 Gabor/Mask/EMA)!
    w_map = {
        "A1_v1pro_rc12_ansc": 0.21,
        "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13,
        "A4_v1pro_bin5_ansc": 0.08,
        "A5_v1pyramid_se_rc12_pow75": 0.20,
        "KRR": 0.05,
        "C_contrastive_fine24_v2": 0.12,
    }

    # ---- STEP 1: PER-BLOCK MACROSCOPIC SHIFT SEARCH (zTr=False, cal=True, mu centered on T0) ----
    block_shifts = {}
    sample_ids_map = {}
    print(f"\n{'='*92}\nSTEP 1: PER-BLOCK SHIFT SEARCH (zTr=False, cal=True, T0 anchors)\n{'='*92}", flush=True)
    for mouse in ["mice1", "mice2"]:
        vdir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc_a1, _ = load_scorer(vdir / "calib_t1.npz")
        ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D = U * ev_tr.shape[-1]
        te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        m0 = load_v1_checkpoint(vdir / "full_seed_0.pt", device=device)
        img_t0_9ch = img_sub_cache[(True, 2)][:300]
        for s in range(4):
            sample_ids_map[(mouse, s)] = te_blks[s]["sample_ids"]
            _, Y_te = preprocess_train_and_test_same_session(
                ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False
            )
            Y_tr_s = Y_te.reshape(340, 20, D)
            Ym = Y_tr_s.mean(axis=1)
            Ym_c = Ym - Ym.mean(axis=0, keepdims=True)
            V_blk = sc_a1.estimate_trial_var_from_block(Y_tr_s)
            sh, g_best, g_00 = find_block_shift_t0_clean(m0, img_t0_9ch, Ym_c, V_blk, sc_a1, sess_idx=s, max_shift=5, device=device)
            block_shifts[(mouse, s)] = sh
            print(f"  [{mouse} s{s+1}] shift={str(sh):8s} | top1-top2 gap: {g_00:.2f} -> {g_best:.2f}", flush=True)
        del m0
        torch.cuda.empty_cache()

    # Precompute shift-matched KRR kernels using STRICTLY training reference (std, mean) so shifted features stay aligned!
    K_sub_tr_by_shift = {}
    for sh in sorted(set(block_shifts.values())):
        shifted_sub_imgs = shift_uint8_images(sub_imgs, sh[0], sh[1])
        _, X_pyr_sub_sh = extract_v1_pyramid_features_with_ref(pics_train_u8, shifted_sub_imgs, device=device)
        K_sub_tr_by_shift[sh], _, _ = build_mixed_kernel(
            X_pyr_sub_sh, X_pyr_tr, sigma_rbf=s_rbf, sigma_lap=s_lap, device=device
        )
    print(f"  Built ref-standardized shift-matched KRR kernels for {len(K_sub_tr_by_shift)} unique shifts: {list(K_sub_tr_by_shift.keys())}", flush=True)

    # ---- STEP 2: FULL 30-MODEL + CALIBRATED SHIFT-MATCHED KRR + C_V2 SCORING (NO Block-EM!) ----
    seen_idx, unseen_idx = get_unseen_340_split()
    gt_340_un = np.arange(len(unseen_idx))
    K_seen_seen = K_tr_tr[np.ix_(seen_idx, seen_idx)]
    K_un_seen = K_tr_tr[np.ix_(unseen_idx, seen_idx)]

    fused_ll_sub = {}  # (mouse, s) -> (340, M_sub) calibrated fused LL
    xday_ctx = {}      # mouse -> data needed for zero-leakage Step 4 cross-session neural coupling!

    for mouse in ["mice1", "mice2"]:
        print(f"\n{'='*92}\nSTEP 2: 30-MODEL + OWN-SCORER REF-STD KRR + C_V2 SCORING (zTr=False, NO Block-EM) ON {mouse.upper()}\n{'='*92}", flush=True)
        s_lls = {s: [] for s in range(4)}
        s_ws = {s: [] for s in range(4)}
        s_ts = {s: [] for s in range(4)}

        # 1) Family A1..A4 (20 V1_Pro CNN seeds)
        a1_tr_clean, a1_te_clean = [], []
        a1_ev_tr_raw, a1_pre_tr_raw, a1_ev_te_raw = None, None, None
        a1_U, a1_B = 0, 0
        for vcfg in CNN_VIEWS:
            vname = vcfg["name"]
            vdir = PROD_DIR / mouse / vname
            sc_t1, extra = load_scorer(vdir / "calib_t1.npz")
            t_sess = float(extra["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=vcfg["rep"], transform=vcfg["tf"])
            if vname == "A1_v1pro_rc12_ansc":
                a1_ev_tr_raw = ev_tr
                a1_pre_tr_raw = pre_tr
                a1_ev_te_raw = [te_blks[s]["ev"] for s in range(4)]
                a1_U, a1_B = U, ev_tr.shape[-1]
            img_in = img_sub_cache[(vcfg["use_gabor"], vcfg["gabor_scales"])]
            models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(vcfg["n_full_seeds"])]

            for s in range(4):
                sh = block_shifts[(mouse, s)]
                tr_c, te_c = preprocess_train_and_test_same_session(
                    ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False
                )
                Y_tr_s = te_c.reshape(340, 20, D)
                Ym = Y_tr_s.mean(axis=1)
                Ym_c = Ym - Ym.mean(axis=0, keepdims=True)
                V_blk = sc_t1.estimate_trial_var_from_block(Y_tr_s)
                if vname == "A1_v1pro_rc12_ansc":
                    a1_tr_clean.append(tr_c)
                    a1_te_clean.append((Ym_c, V_blk, D, Y_tr_s))

                mu = sum(predict_encoder_tta(m, img_in, sess_idx=s, tta_shifts=True, global_shift=sh, device=device) for m in models) / len(models)
                mu_c = mu - mu[:300].mean(axis=0, keepdims=True)
                ll_s = sc_t1.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
                s_lls[s].append(ll_s); s_ws[s].append(w_map[vname]); s_ts[s].append(t_sess)
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vname} ({vcfg['n_full_seeds']} seeds)", flush=True)

        xday_ctx[mouse] = {
            "U": a1_U, "B": a1_B, "D": a1_U * a1_B,
            "tr_clean": a1_tr_clean, "te_clean": a1_te_clean,
            "ev_tr_raw": a1_ev_tr_raw, "ev_te_raw": a1_ev_te_raw,
        }

        # 2) Family A5 (V1PyramidSE 32x32+16x16 SE + rc12 pow75, 6 seeds)
        a5_name = "A5_v1pyramid_se_rc12_pow75"
        a5_dir = PROD_DIR / mouse / a5_name
        sc_a5, ex_a5 = load_scorer(a5_dir / "calib_t1.npz")
        t_a5 = float(ex_a5["T_opt_sess"])
        ev_tr5, pre_tr5, U5 = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        D5 = U5 * ev_tr5.shape[-1]
        te_blks5 = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="pow75")
        a5_models = [load_pyramid_checkpoint(a5_dir / f"full_seed_{sd}.pt", device=device) for sd in range(6)]
        for s in range(4):
            sh = block_shifts[(mouse, s)]
            _, te_c = preprocess_train_and_test_same_session(
                ev_tr5[s], pre_tr5[s], te_blks5[s]["ev"], te_blks5[s]["pre"], zscore_test_by_train=False
            )
            Y_tr_s = te_c.reshape(340, 20, D5)
            Ym = Y_tr_s.mean(axis=1)
            Ym_c = Ym - Ym.mean(axis=0, keepdims=True)
            V_blk = sc_a5.estimate_trial_var_from_block(Y_tr_s)
            mu = sum(predict_pyramid_tta(m, img_sub_cache[(True, 2)], sess_idx=s, tta_shifts=True, global_shift=sh, device=device) for m in a5_models) / len(a5_models)
            mu_c = mu - mu[:300].mean(axis=0, keepdims=True)
            ll_s = sc_a5.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
            s_lls[s].append(ll_s); s_ws[s].append(w_map[a5_name]); s_ts[s].append(t_a5)
        for m in a5_models:
            del m
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored {a5_name} (6 seeds)", flush=True)

        # 3) Family B Analytical Gabor KRR (OWN zero-leakage unseen-340 calibrated scorer alpha=0.45 + OOS t_krr_t1!)
        D_k = a1_te_clean[0][2]
        Y_k_tr_un, Y_k_ev_un = [], []
        for s in range(4):
            tr_k, ev_k = preprocess_train_and_test_same_session(
                a1_ev_tr_raw[s, seen_idx], a1_pre_tr_raw[s, seen_idx],
                a1_ev_tr_raw[s, unseen_idx], a1_pre_tr_raw[s, unseen_idx],
                zscore_test_by_train=False,
            )
            Y_k_tr_un.append(tr_k)
            Y_k_ev_un.append(ev_k.reshape(len(unseen_idx), 4, D_k))
        res_k_seen = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D_k) for Y in Y_k_tr_un], axis=0) * np.sqrt(4.0 / 3.0)
        y_all_k_un = np.mean([Y.mean(axis=1).reshape(len(seen_idx), D_k) for Y in Y_k_tr_un], axis=0)
        pk_un = []
        for s in range(4):
            ys_un = Y_k_tr_un[s].mean(axis=1).reshape(len(seen_idx), D_k)
            pk = fit_predict_krr(K_seen_seen, K_un_seen, 0.5 * ys_un + 0.5 * y_all_k_un, lam=0.35, loo=False)
            pk_un.append(pk - pk.mean(axis=0, keepdims=True))
        sc_krr = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_k_seen, np.mean(pk_un, axis=0))
        # Strictly out-of-sample single-session t_krr_t1 (fit calibration on s0,s1 -> evaluate temp on s2,s3)
        sc_krr_cv = CalibratedWhitenedScorer(alpha=0.45)
        sc_krr_cv.W = sc_krr.W.copy(); sc_krr_cv.V_base = sc_krr.V_base.copy()
        sc_krr_cv.fit_calibration(
            np.concatenate([Y_k_ev_un[s].mean(1) - Y_k_ev_un[s].mean(1).mean(0, keepdims=True) for s in (0, 1)], axis=0),
            np.concatenate([pk_un[0], pk_un[1]], axis=0),
            V_cal=0.5 * (sc_krr_cv.estimate_trial_var_from_block(Y_k_ev_un[0]) + sc_krr_cv.estimate_trial_var_from_block(Y_k_ev_un[1])),
            n_trials=4.0,
        )
        t_krr_t1 = float(np.mean([
            fit_global_temp_nll(
                sc_krr_cv.score_ll(
                    Y_k_ev_un[s].mean(1) - Y_k_ev_un[s].mean(1).mean(0, keepdims=True), pk_un[s],
                    V_query=sc_krr_cv.estimate_trial_var_from_block(Y_k_ev_un[s]),
                    n_trials=4.0, kappa=0.30, use_calibration=True,
                ),
                gt_340_un, device=device,
            )
            for s in (2, 3)
        ]))
        sc_krr.fit_calibration(
            np.concatenate([Y_k_ev_un[s].mean(1) - Y_k_ev_un[s].mean(1).mean(0, keepdims=True) for s in range(4)], axis=0),
            np.concatenate(pk_un, axis=0),
            V_cal=np.mean([sc_krr.estimate_trial_var_from_block(Y_k_ev_un[s]) for s in range(4)], axis=0),
            n_trials=4.0,
        )

        y_all_k = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D_k) for Y in a1_tr_clean], axis=0)
        for s in range(4):
            sh = block_shifts[(mouse, s)]
            ys = a1_tr_clean[s].mean(axis=1).reshape(N_CHARS_TRAIN, D_k)
            mu_k = fit_predict_krr(K_tr_tr, K_sub_tr_by_shift[sh], 0.5 * ys + 0.5 * y_all_k, lam=0.35, loo=False)
            mu_kc = mu_k - mu_k[:300].mean(axis=0, keepdims=True)
            Ym_c, _, _, Y_tr_s = a1_te_clean[s]
            V_blk_k = sc_krr.estimate_trial_var_from_block(Y_tr_s)
            ll_k = sc_krr.score_ll(Ym_c, mu_kc, V_query=V_blk_k, n_trials=20.0, kappa=0.30, use_calibration=True)
            s_lls[s].append(ll_k); s_ws[s].append(w_map["KRR"]); s_ts[s].append(t_krr_t1)
        print(f"  [{mouse}] Scored Family B Analytical Gabor KRR (ref-std shift-matched, own sc alpha=0.45, T1_s={t_krr_t1:.3f})", flush=True)

        # 4) Family C_v2 Nonlinear Contrastive Fine24 (9-ch Gabor + mask + EMA, own-block z-score, exact single-sess T1_s!)
        cdir = PROD_DIR / mouse / "C_contrastive_fine24_v2"
        cmeta = json.loads((cdir / "done.json").read_text())
        oof_c_dir = OOF_DIR / "F3_contrastive_fine24_v2"
        if (oof_c_dir / f"ll_T1_{mouse}_s1.npy").exists():
            t_c = float(np.mean([
                fit_global_temp_nll(np.load(oof_c_dir / f"ll_T1_{mouse}_s{s_i+1}.npy"), gt_340_un, device=device)
                for s_i in range(4)
            ]))
        else:
            t_c = float(cmeta["T_opt_t1_sess"])
        in_ch_c = int(cmeta.get("in_ch", 9))
        img_c_in = img_sub_cache[(True, 2)] if in_ch_c == 9 else img_sub_cache[(False, 1)]
        te_fine = load_test_fine_blocks(mouse, "task1")
        c_models = []
        for sd in range(cmeta["n_seeds"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(
                n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck.get("in_ch", in_ch_c)
            ).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        for s in range(4):
            b_te, _, _ = zscore_session(te_fine[s]["b24"])
            a_te, _, _ = zscore_session(te_fine[s]["aux"])
            ll_c = score_contrastive_block(c_models, img_c_in, b_te, a_te, sess_idx=s, global_shift=block_shifts[(mouse, s)], device=device)
            s_lls[s].append(ll_c); s_ws[s].append(w_map["C_contrastive_fine24_v2"]); s_ts[s].append(t_c)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored Family C_v2 Contrastive Fine24 ({cmeta['n_seeds']} seeds, in_ch={in_ch_c}, T1_s={t_c:.3f})", flush=True)

        for s in range(4):
            fused_ll_sub[(mouse, s)] = fuse_calibrated_lls(s_lls[s], s_ws[s], s_ts[s])

    # ---- STEP 3: INDEPENDENT BLIND CROSS-MOUSE AUDIT + JOINT 8-BLOCK SUBSET-PRIOR EM DISCOVERY ----
    print(f"\n{'='*92}\nSTEP 3: T0-CONSTRAINED (500-it) + SUBSET-PRIOR EM BLIND CROSS-MOUSE AUDIT\n{'='*92}", flush=True)
    m1_blocks = [fused_ll_sub[("mice1", s)] for s in range(4)]
    m2_blocks = [fused_ll_sub[("mice2", s)] for s in range(4)]

    # First check Round-0 (1 round, eta=0) AND Round-4 (eta=0.75) INDEPENDENTLY per mouse!
    for lbl, n_rd, eta in [("Round-0 (No Prior EM)", 1, 0.0), ("Round-4 (Subset-Prior EM eta=0.75)", 4, 0.75)]:
        m1_ind, _ = run_subset_prior_em(m1_blocks, n_t0=300, temp=0.80, n_rounds=n_rd, eta=eta, n_iters=500, device=device)
        m2_ind, _ = run_subset_prior_em(m2_blocks, n_t0=300, temp=0.80, n_rounds=n_rd, eta=eta, n_iters=500, device=device)
        t40_1 = 300 + np.argsort(-m1_ind[300:])[:40]
        t40_2 = 300 + np.argsort(-m2_ind[300:])[:40]
        ov = len(set(t40_1.tolist()) & set(t40_2.tolist()))
        comb_ind = m1_ind + m2_ind
        s_ex = np.sort(comb_ind[300:])[::-1]
        print(f"  [{lbl:35s}] BLIND MICE1<->MICE2 OVERLAP = {ov:2d}/40 | #40={s_ex[39]:.3f} -> #41={s_ex[40]:.3f}", flush=True)
        if n_rd == 4:
            blind_overlap_40 = ov
            m1_ind_4, m2_ind_4 = m1_ind, m2_ind

    # Joint 8-block Subset-Prior EM (160 trials/char across both mice!) for final 40-extra selection!
    mass_joint, _ = run_subset_prior_em(m1_blocks + m2_blocks, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
    top50_ex = 300 + np.argsort(-mass_joint[300:])[:50]
    print(f"\n  [Joint 8-Block Subset-Prior EM (160 trials/char)] Top-50 extra candidates:", flush=True)
    for rk, idx in enumerate(top50_ex, 1):
        if rk == 41:
            print("  ==================== CLIFF (#40 -> #41) ====================", flush=True)
        ch = sub_chars[idx]
        print(f"    #{rk:2d}: {ch} (U+{ord(ch):05X}) T{sub_tiers[idx]} | joint={mass_joint[idx]:.3f}/8 (ind m1={m1_ind_4[idx]:.2f}, m2={m2_ind_4[idx]:.2f})", flush=True)

    sel_340_idx = np.concatenate([np.arange(300), top50_ex[:40]]).astype(np.int64)
    sel_340_chars = [sub_chars[i] for i in sel_340_idx]
    sel_340_tiers = sub_tiers[sel_340_idx]
    sel_340_imgs = sub_imgs[sel_340_idx]
    sel_340_bin = (sel_340_imgs >= 128).astype(np.float32)

    np.savez_compressed(
        PROD_DIR / "task1_discovered_340_v4.npz",
        sub_idx=sel_340_idx,
        chars=np.array(sel_340_chars),
        tiers=sel_340_tiers,
        images=sel_340_imgs,
    )

    # ---- STEP 4: EXACT 340x340 OFFICIAL OCF + SHIFT-PROXIMITY ZERO-LEAKAGE CROSS-SESSION NEURAL COUPLING ----
    # Uses retinotopic shift-proximity donor weighting (sigma=1.5px), cross-day alpha=0.45, and matched (n_trials=4.0, kappa=1.0)
    # fixing v3's 5x n_trials=20 scale overconfidence and shift-mismatched donor corruption!
    print(f"\nComputing exact 340x340 official OCF matrix...", flush=True)
    O_340 = compute_exact_ocf_matrix(sel_340_bin, device=device)

    w_xday = 0.10
    sigma_shift_px = 1.5
    task1_preds_u8 = {}
    t1_diag = {}
    print(f"\n{'='*92}\nSTEP 4: FINAL 340x340 DECODING + SHIFT-AWARE CROSS-SESSION COUPLING (w_xday={w_xday:.2f}, sig_sh={sigma_shift_px:.1f}px)\n{'='*92}", flush=True)
    for mouse in ["mice1", "mice2"]:
        xc = xday_ctx[mouse]
        U, B, D = xc["U"], xc["B"], xc["D"]
        tr_clean = xc["tr_clean"]
        te_clean = xc["te_clean"]
        ev_tr_raw = xc["ev_tr_raw"]
        ev_te_raw = xc["ev_te_raw"]

        # Fit strictly zero-leakage cross-day neural-to-neural scorer (alpha=0.45) on ALL 2,748 SEEN training characters
        res_seen = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in tr_clean], axis=0) * np.sqrt(4.0 / 3.0)
        Y_seen_means = [Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in tr_clean]
        Y_seen_means = [y - y.mean(axis=0, keepdims=True) for y in Y_seen_means]
        sc_xday = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_seen, np.mean(Y_seen_means, axis=0))

        Y_xd_cal, Mu_xd_cal, V_xd_list = [], [], []
        for s in range(4):
            oth = [os for os in range(4) if os != s]
            w_rs = compute_rate_sim_session_weights([ev_tr_raw[os] for os in oth], ev_tr_raw[s], tau=0.60)
            E_oth = np.stack([Y_seen_means[os].reshape(N_CHARS_TRAIN, U, B) for os in oth], axis=-1)
            mu_oth = np.einsum("mubs,us->mub", E_oth, w_rs).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            Y_xd_cal.append(Y_seen_means[s])
            Mu_xd_cal.append(mu_oth)
            V_xd_list.append(sc_xday.estimate_trial_var_from_block(tr_clean[s].reshape(N_CHARS_TRAIN, 4, D)))

        # Strictly out-of-sample 2-half cross-fit temperature t_xday at matched (n_trials=4.0, kappa=1.0)!
        mid_h = N_CHARS_TRAIN // 2
        idx_a, idx_b = np.arange(0, mid_h), np.arange(mid_h, N_CHARS_TRAIN)
        t_xd_list = []
        for fit_ix, val_ix in [(idx_a, idx_b), (idx_b, idx_a)]:
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45)
            sc_tmp.W = sc_xday.W.copy(); sc_tmp.V_base = sc_xday.V_base.copy()
            sc_tmp.fit_calibration(
                np.concatenate([Y_xd_cal[s][fit_ix] for s in range(4)], axis=0),
                np.concatenate([Mu_xd_cal[s][fit_ix] for s in range(4)], axis=0),
                V_cal=np.mean(V_xd_list, axis=0), n_trials=4.0,
            )
            sub340 = val_ix[np.linspace(0, len(val_ix) - 1, 340).astype(int)]
            for s in range(4):
                ll_s_xd = sc_tmp.score_ll(Y_xd_cal[s][sub340], Mu_xd_cal[s][sub340], V_query=V_xd_list[s], n_trials=4.0, kappa=1.0, use_calibration=True)
                t_xd_list.append(fit_global_temp_nll(ll_s_xd, np.arange(340), device=device))
        t_xday = float(np.mean(t_xd_list))
        sc_xday.fit_calibration(
            np.concatenate(Y_xd_cal, axis=0),
            np.concatenate(Mu_xd_cal, axis=0),
            V_cal=np.mean(V_xd_list, axis=0), n_trials=4.0,
        )

        # Round-1 visual posteriors across all 4 sessions -> soft-aligned canonical 340-char neural templates!
        ll_vis_340 = [fused_ll_sub[(mouse, s)][:, sel_340_idx] for s in range(4)]
        P_r1 = [sinkhorn_log(ll_vis_340[s], temp=0.70, n_iters=80, device=device) for s in range(4)]
        Ym_te_list = [te_clean[s][0] for s in range(4)]
        V_te_xd = [sc_xday.estimate_trial_var_from_block(te_clean[s][3]) for s in range(4)]
        mu_aligned = [(P_r1[os].T.astype(np.float64) @ Ym_te_list[os].astype(np.float64)).astype(np.float32) for os in range(4)]
        print(f"  [{mouse}] Cross-session neural scorer fitted strictly on 2,748 seen chars (alpha=0.45, matched 4tr/k=1.0, OOS t_xday={t_xday:.3f})", flush=True)

        for s in range(4):
            oth = [os for os in range(4) if os != s]
            sh_s = block_shifts[(mouse, s)]
            w_rs_te = compute_rate_sim_session_weights([ev_te_raw[os] for os in oth], ev_te_raw[s], tau=0.60)
            sh_w = np.array([
                math.exp(-((sh_s[0] - block_shifts[(mouse, os)][0]) ** 2 + (sh_s[1] - block_shifts[(mouse, os)][1]) ** 2) / (2.0 * sigma_shift_px ** 2))
                for os in oth
            ], dtype=np.float32)
            w_rs_te = w_rs_te * sh_w[None, :]
            w_rs_te = w_rs_te / np.maximum(w_rs_te.sum(axis=1, keepdims=True), 1e-8)

            E_oth = np.stack([mu_aligned[os].reshape(340, U, B) for os in oth], axis=-1)
            mu_oth = np.einsum("mubs,us->mub", E_oth, w_rs_te).reshape(340, D).astype(np.float32)
            ll_xd = sc_xday.score_ll(Ym_te_list[s], mu_oth, V_query=V_te_xd[s], n_trials=4.0, kappa=1.0, use_calibration=True)
            ll_340 = fuse_calibrated_lls([ll_vis_340[s], ll_xd], [1.0 - w_xday, w_xday], [1.0, t_xday])
            P_340 = sinkhorn_log(ll_340, temp=0.70, n_iters=80, device=device)
            mbr_idx = mbr_select(P_340, O_340, device=device)
            mbr_r1 = mbr_select(P_r1[s], O_340, device=device)
            n_changed = int((mbr_idx != mbr_r1).sum())
            asgn = P_340.argmax(axis=1)
            mp_all = float(P_340.max(axis=1).mean())
            mp_t0 = float(P_340[asgn < 300].max(axis=1).mean())
            mp_ex = float(P_340[asgn >= 300].max(axis=1).mean()) if (asgn >= 300).any() else 0.0
            n_gt09 = int((P_340.max(axis=1) > 0.9).sum())
            uniq = int(len(np.unique(mbr_idx)))
            print(f"  [{mouse} s{s+1}] shift={str(block_shifts[(mouse, s)]):8s} | mean_maxP={mp_all:.4f} (T0={mp_t0:.4f}, ex={mp_ex:.4f}) | "
                  f"maxP>0.9={n_gt09:3d}/340 | uniq={uniq}/340 | xday_changed={n_changed:2d}/340", flush=True)

            sids = sample_ids_map[(mouse, s)]
            for r_i, sid in enumerate(sids):
                task1_preds_u8[sid] = (sel_340_bin[mbr_idx[r_i]] * 255.0).round().astype(np.uint8)
            t1_diag[f"{mouse}_s{s+1}"] = {
                "shift": list(block_shifts[(mouse, s)]),
                "t_xday": t_xday,
                "w_xday": w_xday,
                "sigma_shift_px": sigma_shift_px,
                "xday_changed": n_changed,
                "mean_maxP": mp_all,
                "mean_maxP_t0": mp_t0,
                "mean_maxP_ex": mp_ex,
                "n_gt09": n_gt09,
                "unique_mbr": uniq,
            }

    assert len(task1_preds_u8) == 2720
    ordered_imgs = np.stack([task1_preds_u8[f"test_task1_pic{i}"] for i in range(2720)], axis=0)
    np.savez_compressed(PROD_DIR / "preds_task1.npz", images=ordered_imgs)
    (PROD_DIR / "task1_diagnostics_v5.json").write_text(json.dumps({
        "pool_size": int(M_sub),
        "blind_overlap_40": int(blind_overlap_40),
        "cliff_40_to_41": [float(mass_joint[top50_ex[39]]), float(mass_joint[top50_ex[40]])],
        "extra40_tiers": {int(t): int((sel_340_tiers[300:] == t).sum()) for t in np.unique(sel_340_tiers[300:])},
        "extra40_chars": "".join(sel_340_chars[300:]),
        "blocks": t1_diag,
        "elapsed_s": float(time.time() - t0),
    }, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 1 V5 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved {PROD_DIR / 'preds_task1.npz'} <<<", flush=True)


if __name__ == "__main__":
    main()
