"""Phase 2A / 2B Fast Zero-Leakage POC (Strict ALL-4 / ALL-8 CV + SwapGuard):
  - Part 2A (`mice2 [0-48 ms]` pre-evoked window):
    Compares baseline `[0-35ms]` (2 bins) vs `[0-48ms]` (3 bins `[0,16,32,48]`, strictly pre-evoked
    since `probe2a` Part 2e proved `mice2` visual selectivity onset >= 50ms) and shifted evoked window
    `rc12_ev50 [50..248ms]` across ALL-4 `mice2` Task 3 blocks & ALL-4 `mice2` Task 2 LOSO folds
    (Shift-Aligned KRR + 1-seed SessionSTN_v2 A1) with mandatory SwapGuard!
  - Part 2B (Hybrid Whitened-MSE + OCF-Soft-Label / Expected-OCF Mahalanobis Loss on 1-seed A5):
    Tests `base_wmse` vs `hybrid_eocf` (direct differentiable expected-OCF risk) vs `hybrid_softce`
    (OCF-soft-label Mahalanobis KL) vs `hybrid_infonce` on 1-seed SessionSTN_v2 A5 (`V1PyramidSE`,
    ALL-8 Task 3 blocks `s1..s4 x 2m` + T2 `s4` LOSO on both mice) with strict zero-leakage SwapGuard!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1c_kronecker_and_nullspace import fast_eval_ll_exact_omat
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    preprocess_train_and_test_same_session,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    _bin_per_trial,
    _raised_cos_per_trial,
    load_catalog,
    load_mouse_train_tensors,
    load_npz,
    load_train_pictures,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    train_session_stn_v1pro,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from session_adapt import detect_train_sess_unit_mask
from v1_encoder import compute_whitener
from v1_pyramid_se import V1PyramidSEEncoder


# =============================================================================
# PART 2A: MICE2 [0-48 MS] PRE-EVOKED CONDITIONING WINDOW POC
# =============================================================================
def fit_apply_causal_pre_cond_gen(
    ev_tr_resid: np.ndarray,
    pre_tr: np.ndarray,
    ev_target: np.ndarray,
    pre_target: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> np.ndarray:
    """Generalized causal pre-evoked conditioning supporting arbitrary n_pre bins (2, 3, or 4)."""
    N_tr, U, B = ev_tr_resid.shape
    N_te = ev_target.shape[0]
    n_pre = pre_tr.shape[-1]
    P_tr = pre_tr.reshape(N_tr, U * n_pre).astype(np.float64)
    P_te = pre_target.reshape(N_te, U * n_pre).astype(np.float64)
    p_mu = P_tr.mean(axis=0, keepdims=True)
    P_tr_c = P_tr - p_mu
    P_te_c = P_te - p_mu
    cov_p = (P_tr_c.T @ P_tr_c) / max(N_tr, 1)
    _, evecs = np.linalg.eigh(cov_p)
    V_pop = evecs[:, -n_pop_pcs:]
    Z_pop_tr = P_tr_c @ V_pop
    Z_pop_te = P_te_c @ V_pop

    out = ev_target.astype(np.float64).copy()
    K_tot = n_pre + n_pop_pcs
    reg = ridge * np.eye(K_tot, dtype=np.float64)
    for u in range(U):
        Xu_tr = np.concatenate([pre_tr[:, u, :].astype(np.float64), Z_pop_tr], axis=1)
        Xu_te = np.concatenate([pre_target[:, u, :].astype(np.float64), Z_pop_te], axis=1)
        Yu_tr = ev_tr_resid[:, u, :].astype(np.float64)
        Wu = np.linalg.solve(Xu_tr.T @ Xu_tr + reg, Xu_tr.T @ Yu_tr)
        out[:, u, :] -= Xu_te @ Wu
    return out.astype(np.float32)


def preprocess_same_sess_gen(
    ev_tr_4d: np.ndarray,
    pre_tr_4d: np.ndarray,
    ev_te_4d: np.ndarray,
    pre_te_4d: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> Tuple[np.ndarray, np.ndarray]:
    U, B = ev_tr_4d.shape[-2], ev_tr_4d.shape[-1]
    n_pre = pre_tr_4d.shape[-1]
    tr_z, mu, sd = zscore_session(ev_tr_4d)
    p_tr_z, p_mu, p_sd = zscore_session(pre_tr_4d)
    te_z = ((ev_te_4d - mu) / sd).astype(np.float32)
    p_te_z = ((pre_te_4d - p_mu) / p_sd).astype(np.float32)
    res = (tr_z - tr_z.mean(axis=1, keepdims=True)).reshape(-1, U, B)
    p_tr_f = p_tr_z.reshape(-1, U, n_pre)
    tr_clean = fit_apply_causal_pre_cond_gen(res, p_tr_f, tr_z.reshape(-1, U, B), p_tr_f, n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(tr_z.shape)
    te_clean = fit_apply_causal_pre_cond_gen(res, p_tr_f, te_z.reshape(-1, U, B), p_te_z.reshape(-1, U, n_pre), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(te_z.shape)
    tr_out, mu_c, sd_c = zscore_session(tr_clean)
    te_out = ((te_clean - mu_c) / sd_c).astype(np.float32)
    return tr_out, te_out


def load_mice2_custom_windows() -> dict:
    """Extract mice2 evoked & pre-evoked raw anscombe tensors directly from read-only raw .npz files."""
    cat = load_catalog()
    blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == "mice2"], key=lambda x: x["session"])
    U = blocks[0]["n_units"]
    specs = {
        "base_pre35_ev38":  (np.linspace(38.0, 245.0, 12), [0.0, 18.0, 35.0]),
        "pre48_3b_ev38":    (np.linspace(38.0, 245.0, 12), [0.0, 16.0, 32.0, 48.0]),
        "pre48_3b_ev50":    (np.linspace(50.0, 248.0, 12), [0.0, 16.0, 32.0, 48.0]),
        "pre48_4b_ev38":    (np.linspace(38.0, 245.0, 12), [0.0, 12.0, 24.0, 36.0, 48.0]),
    }
    out = {k: ([], []) for k in specs}
    for b in blocks:
        d = load_npz(b["path"])
        targets = d["target"]
        for name, (ev_c, pre_edges) in specs.items():
            ev = np.sqrt(_raised_cos_per_trial(d, U, ev_c, 24.0) + 0.375).astype(np.float32)
            pre = np.sqrt(_bin_per_trial(d, U, pre_edges) + 0.375).astype(np.float32)
            B, n_pre = ev.shape[-1], pre.shape[-1]
            a_ev = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
            a_pre = np.zeros((N_CHARS_TRAIN, 4, U, n_pre), dtype=np.float32)
            cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
            for i, c in enumerate(targets):
                r = cnt[c]
                a_ev[c, r] = ev[i]
                a_pre[c, r] = pre[i]
                cnt[c] += 1
            out[name][0].append(a_ev)
            out[name][1].append(a_pre)
    return {k: (np.stack(v[0], axis=0), np.stack(v[1], axis=0), U) for k, v in out.items()}


def run_part_2a_mice2_pre48(device: str = "cuda:0") -> dict:
    print("=" * 116)
    print("PHASE 2A POC: MICE2 [0-48 MS] PRE-EVOKED WINDOW (ALL-4 T3 KRR + 1-SEED A1 SessionSTN_v2 + SWAPGUARD)")
    print("=" * 116, flush=True)
    t0 = time.time()
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    win_data = load_mice2_custom_windows()
    sh3 = np.load(PROD_V5_DIR / "mice2" / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
    init_sh3 = np.load(PROD_V5_DIR / "mice2" / "init_shifts" / "init_t3.npy")

    configs = [
        ("base_pre35_ev38_p8",  "base_pre35_ev38", 8),
        ("pre48_3b_ev38_p8",    "pre48_3b_ev38",   8),
        ("pre48_3b_ev38_p12",   "pre48_3b_ev38",   12),
        ("pre48_3b_ev50_p8",    "pre48_3b_ev50",   8),
        ("pre48_4b_ev38_p8",    "pre48_4b_ev38",   8),
    ]

    res = {}
    for cname, wkey, npcs in configs:
        ev_raw, pre_raw, U = win_data[wkey]
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_same_sess_gen(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4], n_pop_pcs=npcs, ridge=300.0)
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]

        # 1) Fast exact Shift-Aligned Woodbury-LOO KRR on ALL-4 mice2 T3 blocks
        preds_k3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
            preds_k3[s] = predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device)

        oth_k = []
        for si in range(4):
            oths = [os for os in range(4) if os != si]
            ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
            oth_k.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))

        sc3_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_k3.mean(0))
        W_inv_k = np.linalg.inv(sc3_k.W)
        V_s3_k = [sc3_k.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

        k_ocfs, k_dsgs, k_mis = [], [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.60); sc_cv.W = sc3_k.W.copy(); sc_cv.V_base = sc3_k.V_base.copy()
            srcs_c = [np.concatenate([preds_k3[cs] for cs in cal_ss], axis=0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], axis=0), np.concatenate([oth_k[cs] for cs in cal_ss], axis=0)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv_k), n_trials=1.0)
            t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv.W, Web, [preds_k3[cs], Y_s3_m[cs], oth_k[cs]], W_inv=W_inv_k), V_query=V_s3_k[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
            ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds_k3[val_s], Y_s3_m[val_s], oth_k[val_s]], W_inv=W_inv_k), V_query=V_s3_k[val_s], n_trials=1.0, kappa=0.5)
            r = fast_eval_ll_exact_omat(ll_v, all_chars, O_dir, sink_temp=t_c * 0.85, device=device)
            k_ocfs.append(r["OCF_mbr"]); k_dsgs.append(r["Delta_SwapGuard"]); k_mis.append(r["MI_bits"])

        # 2) 1-seed SessionSTN_v2 A1 on base vs pre48_3b_ev38_p8 vs pre48_3b_ev50_p8!
        a1_str = ""
        a1_res = None
        if cname in ("base_pre35_ev38_p8", "pre48_3b_ev38_p8", "pre48_3b_ev50_p8"):
            wait_for_free_vram(2.2)
            W_3 = compute_whitener(res_3, alpha=0.60)
            su_mask_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
            m1, sh_m = train_session_stn_v1pro(
                raw_1ch, Y_tr_3, all_chars, W_3, init_sh3, U, B, su_mask_3, g9,
                temp_rank=6, per_unit_temp=True, dilated_res=True, epochs=80, batch_size=64, lr=3e-3, seed=7100, device=device,
            )
            p_a1 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                p_a1[s] = predict_stn_tta([m1], raw_1ch, g9, float(sh_m[s, 0]), float(sh_m[s, 1]), sess_idx=s, tta=True, device=device)
            del m1; torch.cuda.empty_cache()

            sc3_a = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, p_a1.mean(0))
            W_inv_a = np.linalg.inv(sc3_a.W)
            V_s3_a = [sc3_a.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
            a_ocfs, a_dsgs, a_mis = [], [], []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3_a.W.copy(); sc_cv.V_base = sc3_a.V_base.copy()
                srcs_c = [np.concatenate([p_a1[cs] for cs in cal_ss], axis=0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], axis=0), np.concatenate([oth_k[cs] for cs in cal_ss], axis=0)]
                Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv_a), n_trials=1.0)
                t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv.W, Web, [p_a1[cs], Y_s3_m[cs], oth_k[cs]], W_inv=W_inv_a), V_query=V_s3_a[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [p_a1[val_s], Y_s3_m[val_s], oth_k[val_s]], W_inv=W_inv_a), V_query=V_s3_a[val_s], n_trials=1.0, kappa=0.5)
                r = fast_eval_ll_exact_omat(ll_v, all_chars, O_dir, sink_temp=t_c * 0.85, device=device)
                a_ocfs.append(r["OCF_mbr"]); a_dsgs.append(r["Delta_SwapGuard"]); a_mis.append(r["MI_bits"])
            a1_res = {"ocf": float(np.mean(a_ocfs)), "dSG": float(np.mean(a_dsgs)), "MI": float(np.mean(a_mis))}
            a1_str = f" | A1_1sd: OCF={a1_res['ocf']:5.2f} dSG={a1_res['dSG']:+5.2f} MI={a1_res['MI']:.3f}b"

        res[cname] = {"krr_ocf": float(np.mean(k_ocfs)), "krr_dSG": float(np.mean(k_dsgs)), "krr_MI": float(np.mean(k_mis)), "a1": a1_res}
        print(f"  [{cname:20s}] KRR: OCF={np.mean(k_ocfs):5.2f} dSG={np.mean(k_dsgs):+5.2f} MI={np.mean(k_mis):.3f}b{a1_str}", flush=True)

    print(f"  Part 2A elapsed: {(time.time()-t0)/60.0:.2f}m", flush=True)
    return res


# =============================================================================
# PART 2B: HYBRID WHITENED-MSE + OCF-SOFT-LABEL / EXPECTED-OCF MAHALANOBIS LOSS
# =============================================================================
def train_a5_hybrid_ocf_loss(
    raw_1ch: np.ndarray,
    Y_sess_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    init_shifts: np.ndarray,
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    gabor_mod: DifferentiableGabor,
    O_dir: np.ndarray,
    aux_mode: str = "none",
    lam_aux: float = 0.0,
    tau_m: float = 1.5,
    tau_ocf: float = 10.0,
    epochs: int = 85,
    batch_size: int = 64,
    lr: float = 2.8e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V1PyramidSEEncoder, np.ndarray]:
    """SessionSTN_v2 A5 V1PyramidSE with Hybrid Whitened-MSE + OCF-Aware Mahalanobis Auxiliary Loss."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_list)
    D = n_units * n_bins
    N_tr = len(train_char_idx)
    n_reps = Y_sess_list[0].shape[1]
    in_ch = 1 + 4 * gabor_mod.gabor_scales

    model = V1PyramidSEEncoder(
        n_units=n_units, n_bins=n_bins, n_sessions=S,
        in_ch=in_ch, fine_ch=48, core_ch=64, temp_rank=6, fine_rank=2,
    ).to(device)

    init_c = init_shifts[:, :2].astype(np.float32) - init_shifts[:, :2].mean(axis=0, keepdims=True)
    sess_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
    sess_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
    stn_params = [sess_dy, sess_dx]

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    Ys_t = torch.stack([
        torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device)
        for Y in Y_sess_list
    ], dim=0)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    O_tr_t = torch.as_tensor(O_dir[np.ix_(train_char_idx, train_char_idx)], dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(np.repeat(sess_unit_mask.astype(np.float32), n_bins, axis=1)[:, None, :], dtype=torch.float32, device=device)
    sess_ar = torch.arange(S, device=device)[:, None]

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched_m = torch.optim.lr_scheduler.OneCycleLR(
        opt_m, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos",
    )
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992
    logged_grad_ratio = False

    model.train()
    for ep in range(epochs):
        stn_active = (ep >= stn_warmup)
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]
            jy = torch.randint(-1, 2, (B_sz,), device=device).float()
            jx = torch.randint(-1, 2, (B_sz,), device=device).float()

            dy_c = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0)
            dx_c = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0)

            rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
            dy_all = (dy_c[:, None] + jy[None, :]).reshape(S * B_sz)
            dx_all = (dx_c[:, None] + jx[None, :]).reshape(S * B_sz)

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            xb_all = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32_all, f16_all = model.forward_pyramid(xb_all)
            f32_s = f32_all.float().reshape(S, B_sz, model.fine_ch, 1024)
            f16_s = f16_all.float().reshape(S, B_sz, model.core_ch, 256)

            sp32 = torch.einsum("uky,ukx->uyx", model.fine_row, model.fine_col).reshape(n_units, 1024)
            hf = torch.einsum("sncp,up->snuc", f32_s, sp32)
            sp = model.spatial[None] + model.sess_d_spatial
            fw = model.feat_w[None] + model.sess_d_feat
            fnw = model.fine_w[None] + model.sess_d_fine_w
            hc = torch.einsum("sncp,sup->snuc", f16_s, sp)
            z = torch.einsum("snuc,sucr->snur", hc, fw) + torch.einsum("snuc,sucr->snur", hf, fnw)
            T = model.temp_basis[None] + model.temp_delta
            y = torch.einsum("snur,urb->snub", z, T) + model.shared_bias[None, None]
            pred = (y * model.sess_gain[:, None] + model.sess_bias[:, None]).reshape(S, B_sz, D)

            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Ys_t[sess_ar, idx[None, :], reps]
            pred_w = torch.matmul(pred * mask_t, W_t)
            yb_w = torch.matmul(yb * mask_t, W_t)
            loss_wmse = (pred_w - yb_w).square().mean()
            loss = loss_wmse + model.reg_loss(l1_spatial=0.05, l2_delta=500.0)

            if aux_mode != "none" and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                # Pairwise squared Mahalanobis distance in whitened space: d2[s, r, c] = ||yb_w[s, r] - pred_w[s, c]||^2
                yn2 = yb_w.square().sum(dim=-1, keepdim=True)  # (S, B, 1)
                pn2 = pred_w.square().sum(dim=-1).unsqueeze(1)  # (S, 1, B)
                d2 = (yn2 + pn2 - 2.0 * torch.bmm(yb_w, pred_w.transpose(1, 2))).clamp_min(0.0)
                logits = -0.5 * d2 / float(tau_m)
                # O_b[r, c] = O_dir[pred=idx[c], target=idx[r]]
                O_b = O_tr_t[idx[None, :], idx[:, None]]  # (B, B) -> O_tr_t[c, r]
                if aux_mode == "eocf":
                    P_b = torch.softmax(logits, dim=-1)
                    loss_aux_raw = (100.0 - (P_b * O_b[None]).sum(dim=-1)).mean() / 100.0
                elif aux_mode == "softce":
                    Q_b = torch.softmax(O_b / float(tau_ocf), dim=-1)
                    logP = F.log_softmax(logits, dim=-1)
                    loss_aux_raw = -(Q_b[None] * logP).sum(dim=-1).mean()
                elif aux_mode == "infonce":
                    tgt = torch.arange(B_sz, device=device).repeat(S)
                    loss_aux_raw = F.cross_entropy(logits.reshape(S * B_sz, B_sz), tgt)
                else:
                    raise ValueError(aux_mode)
                # Normalize by D so aux gradient matches per-dimension Whitened-MSE scale (fixes 17x-58x blowup!)
                loss_aux = (float(lam_aux) / float(D)) * loss_aux_raw
                if not logged_grad_ratio:
                    gw = torch.autograd.grad(loss_wmse, pred_w, retain_graph=True)[0].norm().item()
                    ga = torch.autograd.grad(loss_aux, pred_w, retain_graph=True)[0].norm().item()
                    print(f"    [ep={ep} {aux_mode} tau={tau_m} lam={lam_aux}] ||grad_aux||/||grad_wmse|| = {ga / max(gw, 1e-12):.3f}x", flush=True)
                    logged_grad_ratio = True
                loss = loss + loss_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_m.step()
            sched_m.step()
            if stn_active:
                torch.nn.utils.clip_grad_norm_(stn_params, 2.0)
                opt_stn.step()

            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                        ema_stn = [p.detach().clone() for p in stn_params]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                        for es_p, p in zip(ema_stn, stn_params):
                            es_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, es_p in zip(stn_params, ema_stn):
                p.copy_(es_p)

    # Refresh BN stats cleanly (exact match to stn_v5.py)
    with torch.no_grad():
        dy_f = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0)
        dx_f = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0)
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None
        for start in range(0, N_tr, 128):
            rb = raw_t[start:start + 128]
            B_sz = len(rb)
            rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
            dy_all = dy_f[:, None].expand(S, B_sz).reshape(S * B_sz)
            dx_all = dx_f[:, None].expand(S, B_sz).reshape(S * B_sz)
            xb = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                model.forward_pyramid(xb)
        model.eval()
        shifts_np = torch.stack([dy_f, dx_f], dim=1).cpu().numpy().astype(np.float32)
    return model, shifts_np


def run_part_2b_hybrid_ocf_loss(device: str = "cuda:0") -> dict:
    print("\n" + "=" * 116)
    print("PHASE 2B POC: HYBRID WHITENED-MSE + OCF-SOFT-LABEL / EXPECTED-OCF MAHALANOBIS LOSS (1-SEED A5, ALL-8 T3)")
    print("=" * 116, flush=True)
    t0 = time.time()
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)

    variants = [
        ("base_wmse",         "none",    0.0,  6.0, 10.0),
        ("eocf_t6_l25",       "eocf",   25.0,  6.0, 10.0),
        ("eocf_t6_l50",       "eocf",   50.0,  6.0, 10.0),
        ("softce_t6_l2",      "softce",  2.0,  6.0, 10.0),
        ("infonce_t6_l2",     "infonce", 2.0,  6.0, 10.0),
    ]

    res = {v[0]: {"m1": [], "m2": [], "m1_dSG": [], "m2_dSG": [], "m1_MI": [], "m2_MI": []} for v in variants}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_mask_3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t3.npy")
        Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]

        for vname, amode, lam, tm, to in variants:
            t_v = time.time()
            wait_for_free_vram(2.2)
            m, sh = train_a5_hybrid_ocf_loss(
                raw_1ch, Y_tr_3, all_chars, W_3, init_sh3, U, B, su_mask_3, g9, O_dir,
                aux_mode=amode, lam_aux=lam, tau_m=tm, tau_ocf=to, epochs=85, batch_size=64, lr=2.8e-3, seed=7200, device=device,
            )
            preds = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                preds[s] = predict_stn_tta([m], raw_1ch, g9, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, is_pyramid=True, device=device)
            del m; torch.cuda.empty_cache()

            oth_l = []
            for si in range(4):
                oths = [os for os in range(4) if os != si]
                ds = np.sqrt((sh[oths, 0] - sh[si, 0]) ** 2 + (sh[oths, 1] - sh[si, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                oth_l.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))

            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds.mean(0))
            W_inv = np.linalg.inv(sc3.W)
            V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

            ocfs, dsgs, mis = [], [], []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
                srcs_c = [np.concatenate([preds[cs] for cs in cal_ss], axis=0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], axis=0), np.concatenate([oth_l[cs] for cs in cal_ss], axis=0)]
                Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv.W, Web, [preds[cs], Y_s3_m[cs], oth_l[cs]], W_inv=W_inv), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cal_ss]))
                ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds[val_s], Y_s3_m[val_s], oth_l[val_s]], W_inv=W_inv), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
                r = fast_eval_ll_exact_omat(ll_v, all_chars, O_dir, sink_temp=t_c * 0.85, device=device)
                ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"])
            mk = "m1" if mouse == "mice1" else "m2"
            res[vname][mk] = ocfs; res[vname][f"{mk}_dSG"] = dsgs; res[vname][f"{mk}_MI"] = mis
            print(f"  [{mouse} {vname:18s}] ({time.time()-t_v:4.0f}s) ALL-4={np.mean(ocfs):5.2f} dSG={np.mean(dsgs):+5.2f} MI={np.mean(mis):.3f}b | per_s={[round(x,2) for x in ocfs]}", flush=True)

    print("\n  --- PHASE 2B ALL-8 SUMMARY (1-seed A5 V1PyramidSE T3) ---", flush=True)
    base_o = None
    for vname, _, _, _, _ in variants:
        all8 = res[vname]["m1"] + res[vname]["m2"]
        dsg8 = res[vname]["m1_dSG"] + res[vname]["m2_dSG"]
        mi8 = res[vname]["m1_MI"] + res[vname]["m2_MI"]
        mo = float(np.mean(all8))
        if base_o is None:
            base_o = mo
        print(f"    [{vname:18s}] ALL-8={mo:6.3f} ({mo-base_o:+6.3f}) | dSG={np.mean(dsg8):+6.3f} | MI={np.mean(mi8):.3f}b | m1={np.mean(res[vname]['m1']):5.2f} m2={np.mean(res[vname]['m2']):5.2f}", flush=True)
    print(f"  Part 2B elapsed: {(time.time()-t0)/60.0:.2f}m", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "2a", "2b"], default="all")
    args = ap.parse_args()
    out = {}
    if args.part in ("all", "2a"):
        out["2a_mice2_pre48"] = run_part_2a_mice2_pre48("cuda:0")
    if args.part in ("all", "2b"):
        out["2b_hybrid_ocf_loss"] = run_part_2b_hybrid_ocf_loss("cuda:0")
    p = PROD_V5_DIR / f"phase2_poc_{args.part}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n>>> PHASE 2 POC ({args.part}) COMPLETE! Saved {p} <<<", flush=True)


if __name__ == "__main__":
    main()
