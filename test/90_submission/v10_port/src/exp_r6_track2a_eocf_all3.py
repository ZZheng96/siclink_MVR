"""Round 6 — Track 2A: Validate Hybrid Whitened-MSE + Expected-OCF Loss (`eocf_t6`, `/ D` norm) Across ALL 3 Tasks.

Evaluates cleanly (zero leakage + exact analytical E[OCF_null]) on BOTH `A5` (V1PyramidSE) and `A1` (V1_Pro):
  1. Task 3 ALL-8 (`s1..s4 x 2m`, `rep=0..2 -> rep=3`): dose-response `lam_aux in {0, 50, 75, 100}` (`tau_m=6.0`).
  2. Task 2 ALL-8 LOSO (`s1..s4 x 2m`, BOTH pre-EM AND post-EM `c1b` + `ptGain`): `lam_aux in {0, 50, 75}` (or best from T3).
  3. Task 1 `unseen_340` (`s1..s4 x 2m`, strictly `O_dir[seen_idx, seen_idx]`): `lam_aux in {0, 50, 75}`.

Saves reusable trainers (`train_stn_v1pro_eocf`, `train_stn_pyramid_eocf`) and JSON summary under `prod_v6/`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    find_day_shift_v5,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    predict_stn_tta,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_encoder import V1SpatiotemporalEncoder, compute_whitener
from v1_pyramid_se import V1PyramidSEEncoder


def _compute_eocf_aux_loss(
    pred_w: torch.Tensor,
    yb_w: torch.Tensor,
    O_tr_t: torch.Tensor,
    idx: torch.Tensor,
    tau_m: float,
    lam_aux: float,
    D: int,
) -> torch.Tensor:
    """Exact `/ D`-normalized Expected-OCF Mahalanobis auxiliary loss (S, B, D)."""
    yn2 = yb_w.square().sum(dim=-1, keepdim=True)
    pn2 = pred_w.square().sum(dim=-1).unsqueeze(1)
    d2 = (yn2 + pn2 - 2.0 * torch.bmm(yb_w, pred_w.transpose(1, 2))).clamp_min(0.0)
    logits = -0.5 * d2 / float(tau_m)
    # O_b[r, c] = O_dir[pred=idx[c], target=idx[r]]
    O_b = O_tr_t[idx[None, :], idx[:, None]]
    P_b = torch.softmax(logits, dim=-1)
    loss_raw = (100.0 - (P_b * O_b[None]).sum(dim=-1)).mean() / 100.0
    return (float(lam_aux) / float(D)) * loss_raw


def train_stn_encoder_eocf(
    arch: str,
    raw_1ch: np.ndarray,
    Y_sess_list: List[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    init_shifts: np.ndarray,
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    gabor_mod: DifferentiableGabor,
    O_dir: Optional[np.ndarray] = None,
    lam_aux: float = 0.0,
    tau_m: float = 6.0,
    temp_rank: int = 6,
    per_unit_temp: bool = True,
    dilated_res: bool = True,
    epochs: int = 85,
    batch_size: int = 64,
    lr: Optional[float] = None,
    seed: int = 42,
    device: str = "cuda:0",
    log_grad_ratio: bool = False,
):
    """Unified SessionSTN_v2 trainer for `v1pro` (A1..A4) and `pyramid` (A5) with optional `/ D`-norm `eocf_t6` loss."""
    assert arch in ("v1pro", "pyramid")
    is_pyr = (arch == "pyramid")
    if lr is None:
        lr = 2.8e-3 if is_pyr else 3.0e-3

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_list)
    D = n_units * n_bins
    N_tr = len(train_char_idx)
    n_reps = Y_sess_list[0].shape[1]
    in_ch = 1 + 4 * gabor_mod.gabor_scales

    if is_pyr:
        model = V1PyramidSEEncoder(
            n_units=n_units, n_bins=n_bins, n_sessions=S,
            in_ch=in_ch, fine_ch=48, core_ch=64, temp_rank=temp_rank, fine_rank=2,
        ).to(device)
    else:
        model = V1SpatiotemporalEncoder(
            n_units=n_units, n_bins=n_bins, n_sessions=S, in_ch=in_ch,
            core_ch=64, temp_rank=temp_rank, per_unit_temp=per_unit_temp, dilated_res=dilated_res,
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
    O_tr_t = (
        torch.as_tensor(O_dir[np.ix_(train_char_idx, train_char_idx)], dtype=torch.float32, device=device)
        if (O_dir is not None and lam_aux > 0.0) else None
    )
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
    did_log = False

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
            if is_pyr:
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
            else:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    feat_all = model.forward_core(xb_all)
                feat_s = feat_all.float().reshape(S, B_sz, model.core_ch, 256)
                sp = model.spatial[None] + model.sess_d_spatial
                fw = model.feat_w[None] + model.sess_d_feat
                h = torch.einsum("sncp,sup->snuc", feat_s, sp)
                z = torch.einsum("snuc,sucr->snur", h, fw)
                T = (model.temp_basis[None] + model.temp_delta) if model.temp_delta is not None else model.temp_basis[None].expand(n_units, temp_rank, n_bins)
                y = torch.einsum("snur,urb->snub", z, T) + model.shared_bias[None, None]
                pred = (y * model.sess_gain[:, None] + model.sess_bias[:, None]).reshape(S, B_sz, D)

            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Ys_t[sess_ar, idx[None, :], reps]
            pred_w = torch.matmul(pred * mask_t, W_t)
            yb_w = torch.matmul(yb * mask_t, W_t)
            loss_wmse = (pred_w - yb_w).square().mean()
            loss = loss_wmse + model.reg_loss(l1_spatial=0.05, l2_delta=500.0)

            if O_tr_t is not None and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                loss_aux = _compute_eocf_aux_loss(pred_w, yb_w, O_tr_t, idx, tau_m, lam_aux, D)
                if log_grad_ratio and not did_log:
                    gw = torch.autograd.grad(loss_wmse, pred_w, retain_graph=True)[0].norm().item()
                    ga = torch.autograd.grad(loss_aux, pred_w, retain_graph=True)[0].norm().item()
                    print(f"    [{arch} ep={ep} lam={lam_aux}] ||grad_aux||/||grad_wmse|| = {ga / max(gw, 1e-12):.3f}x", flush=True)
                    did_log = True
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

    # Exact BN stats refresh on clean canonical images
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
                if is_pyr:
                    model.forward_pyramid(xb)
                else:
                    model.forward_core(xb)
        model.eval()
        shifts_np = torch.stack([dy_f, dx_f], dim=1).cpu().numpy().astype(np.float32)

    del raw_t, Ys_t
    if O_tr_t is not None:
        del O_tr_t
    torch.cuda.empty_cache()
    return model, shifts_np


# =============================================================================
# TASK 3 ALL-8 BENCHMARK (A5 & A1, lam in {0, 50, 75, 100})
# =============================================================================
def run_t3_eocf_bench(raw_1ch: np.ndarray, O_dir: np.ndarray, archs: List[str], lams: List[float], device: str) -> dict:
    print("\n" + "=" * 120)
    print(f"TRACK 2A-T3: ALL-8 TASK 3 HYBRID `eocf_t6` BENCHMARK (archs={archs}, lams={lams}, EXACT ANALYTICAL E[null])")
    print("=" * 120, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)
    out = {}

    for arch in archs:
        is_pyr = (arch == "pyramid")
        tf = "pow75" if is_pyr else "anscombe"
        out[arch] = {}
        for lam in lams:
            m_ocfs, m_dsgs, m_mis, m_t1s = {}, {}, {}, {}
            for mouse in ("mice1", "mice2"):
                t_m = time.time()
                ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf)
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

                wait_for_free_vram(2.2)
                m, sh = train_stn_encoder_eocf(
                    arch, raw_1ch, Y_tr_3, all_chars, W_3, init_sh3, U, B, su_mask_3, g9,
                    O_dir=O_dir, lam_aux=lam, tau_m=6.0, epochs=85, batch_size=64, seed=7200, device=device, log_grad_ratio=(mouse == "mice1"),
                )
                preds = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
                for s in range(4):
                    preds[s] = predict_stn_tta([m], raw_1ch, g9, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, is_pyramid=is_pyr, device=device)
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

                ocfs, dsgs, mis, t1s = [], [], [], []
                for val_s in range(4):
                    cal_ss = [s for s in range(4) if s != val_s]
                    sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
                    srcs_c = [np.concatenate([preds[cs] for cs in cal_ss], 0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
                    Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
                    Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                    sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                    t_c = float(np.mean([
                        fit_sinkhorn_temp_nll(sc_cv.score_ll(Y_val_3[cs], apply_eb_weights(sc_cv.W, Web, [preds[cs], Y_s3_m[cs], oth_l[cs]], W_inv=W_inv), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, n_iters=40, device=device)
                        for cs in cal_ss
                    ]))
                    ll_v = sc_cv.score_ll(Y_val_3[val_s], apply_eb_weights(sc_cv.W, Web, [preds[val_s], Y_s3_m[val_s], oth_l[val_s]], W_inv=W_inv), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
                    r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t_c * 0.90, device=device)
                    ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
                m_ocfs[mouse] = ocfs; m_dsgs[mouse] = dsgs; m_mis[mouse] = mis; m_t1s[mouse] = t1s
                print(f"  [T3 {arch:7s} lam={lam:5.1f} {mouse}] ({time.time()-t_m:4.0f}s) OCF={np.mean(ocfs):6.3f} ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):4.2f}% | {[round(x,2) for x in ocfs]}", flush=True)
            all8 = m_ocfs["mice1"] + m_ocfs["mice2"]
            dsg8 = m_dsgs["mice1"] + m_dsgs["mice2"]
            mi8 = m_mis["mice1"] + m_mis["mice2"]
            t18 = m_t1s["mice1"] + m_t1s["mice2"]
            out[arch][str(lam)] = {
                "ALL8": float(np.mean(all8)), "ex_dSG": float(np.mean(dsg8)), "MI": float(np.mean(mi8)), "Top1": float(np.mean(t18)),
                "m1": float(np.mean(m_ocfs["mice1"])), "m2": float(np.mean(m_ocfs["mice2"])), "folds": [round(x, 3) for x in all8],
            }
        base_o = out[arch][str(lams[0])]["ALL8"]
        print(f"  --- T3 {arch} SUMMARY ---")
        for lam in lams:
            d = out[arch][str(lam)]
            print(f"    lam={lam:5.1f}: ALL8={d['ALL8']:6.3f} ({d['ALL8']-base_o:+6.3f}) ex_dSG={d['ex_dSG']:+6.3f} MI={d['MI']:.3f}b T1={d['Top1']:4.2f}% | m1={d['m1']:5.2f} m2={d['m2']:5.2f}", flush=True)
    return out


# =============================================================================
# TASK 1 UNSEEN-340 BENCHMARK (A5 & A1, STRICTLY O_dir[seen_idx, seen_idx])
# =============================================================================
def run_t1_eocf_bench(raw_1ch: np.ndarray, O_dir: np.ndarray, archs: List[str], lams: List[float], device: str) -> dict:
    print("\n" + "=" * 120)
    print(f"TRACK 2A-T1: UNSEEN-340 HYBRID `eocf_t6` BENCHMARK (archs={archs}, lams={lams}, ZERO UNSEEN LEAKAGE)")
    print("=" * 120, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    gt_un = np.arange(len(unseen_idx))
    g9 = DifferentiableGabor(2).to(device)
    out = {}

    for arch in archs:
        is_pyr = (arch == "pyramid")
        tf = "pow75" if is_pyr else "anscombe"
        out[arch] = {}
        for lam in lams:
            m_res = {}
            for mouse in ("mice1", "mice2"):
                t_m = time.time()
                ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf)
                B = ev_raw.shape[-1]; D = U * B
                Y_t1 = []
                for s in range(4):
                    tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
                    arr = ev_s.copy(); arr[seen_idx] = tr_s; Y_t1.append(arr)
                res_t1 = np.concatenate([(Y_t1[s][seen_idx] - Y_t1[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
                W_t1 = compute_whitener(res_t1, alpha=0.60)
                su_mask_t1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)
                init_sh1 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy")

                wait_for_free_vram(2.2)
                m, sh = train_stn_encoder_eocf(
                    arch, raw_1ch, Y_t1, seen_idx, W_t1, init_sh1, U, B, su_mask_t1, g9,
                    O_dir=O_dir, lam_aux=lam, tau_m=6.0, epochs=85, batch_size=64, seed=7300, device=device,
                )
                preds = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
                for s in range(4):
                    preds[s] = predict_stn_tta([m], raw_1ch, g9, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, is_pyramid=is_pyr, device=device)
                del m; torch.cuda.empty_cache()

                sc1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds[:, seen_idx].mean(0))
                # Cross-session leave-one-session-out calibration on unseen_340 (identical to prod_train_v5.py)
                Y_un_m = [Y_t1[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)]
                V_un = [sc1.estimate_trial_var_from_block(Y_t1[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)]
                ocfs, dsgs, mis, t1s = [], [], [], []
                for vs in range(4):
                    cs_l = [s for s in range(4) if s != vs]
                    sc_cv = CalibratedWhitenedScorer(alpha=0.30); sc_cv.W = sc1.W.copy(); sc_cv.V_base = sc1.V_base.copy()
                    sc_cv.fit_calibration(
                        np.concatenate([Y_un_m[cs] for cs in cs_l], 0),
                        np.concatenate([preds[cs, unseen_idx] for cs in cs_l], 0),
                        V_cal=np.mean([V_un[cs] for cs in cs_l], 0), n_trials=4.0,
                    )
                    t_c = float(np.mean([
                        fit_global_temp_nll(sc_cv.score_ll(Y_un_m[cs], preds[cs, unseen_idx], V_query=V_un[cs], n_trials=4.0, kappa=0.30), gt_un, device=device)
                        for cs in cs_l
                    ]))
                    ll_v = sc_cv.score_ll(Y_un_m[vs], preds[vs, unseen_idx], V_query=V_un[vs], n_trials=4.0, kappa=0.30)
                    r = eval_ll_exact_analytical(ll_v, gt_un, O_un, sink_temp=t_c * 0.85, device=device)
                    ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
                m_res[mouse] = {"OCF": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s))}
                print(f"  [T1 {arch:7s} lam={lam:5.1f} {mouse}] ({time.time()-t_m:4.0f}s) OCF={m_res[mouse]['OCF']:6.3f} ex_dSG={m_res[mouse]['ex_dSG']:+6.3f} MI={m_res[mouse]['MI']:.3f}b T1={m_res[mouse]['Top1']:5.2f}%", flush=True)
            out[arch][str(lam)] = {
                "ALL8": 0.5 * (m_res["mice1"]["OCF"] + m_res["mice2"]["OCF"]),
                "MI": 0.5 * (m_res["mice1"]["MI"] + m_res["mice2"]["MI"]),
                "Top1": 0.5 * (m_res["mice1"]["Top1"] + m_res["mice2"]["Top1"]),
                "m1": m_res["mice1"], "m2": m_res["mice2"],
            }
        base_mi = out[arch][str(lams[0])]["MI"]
        print(f"  --- T1 {arch} SUMMARY ---")
        for lam in lams:
            d = out[arch][str(lam)]
            print(f"    lam={lam:5.1f}: ALL8={d['ALL8']:6.3f} MI={d['MI']:.3f}b ({d['MI']-base_mi:+.3f}b) T1={d['Top1']:5.2f}% | m1={d['m1']['OCF']:5.2f}({d['m1']['MI']:.3f}b) m2={d['m2']['OCF']:5.2f}({d['m2']['MI']:.3f}b)", flush=True)
    return out


# =============================================================================
# TASK 2 ALL-8 LOSO BENCHMARK (PRE-EM AND POST-EM c1b + ptGain!)
# =============================================================================
def run_t2_eocf_bench(raw_1ch: np.ndarray, O_dir: np.ndarray, archs: List[str], lams: List[float], device: str) -> dict:
    print("\n" + "=" * 120)
    print(f"TRACK 2A-T2: ALL-8 TASK 2 LOSO HYBRID `eocf_t6` BENCHMARK (PRE-EM & POST-EM c1b + ptGain, archs={archs}, lams={lams})")
    print("=" * 120, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)
    out = {}

    for arch in archs:
        is_pyr = (arch == "pyramid")
        tf = "pow75" if is_pyr else "anscombe"
        vname_ref = "A5_v1pyramid_se_rc12_pow75" if is_pyr else "A1_v1pro_rc12_ansc"
        out[arch] = {}
        for lam in lams:
            pre_lls, em_lls = [], []
            for mouse in ("mice1", "mice2"):
                lam_u = 2500.0 if mouse == "mice1" else 3500.0
                ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf)
                B = ev_raw.shape[-1]; D = U * B

                # First train all 4 LOSO folds & compute aligned predictions + empirical templates
                fold_pack = []
                for val_s in range(4):
                    t_f = time.time()
                    tr_ss = [s for s in range(4) if s != val_s]
                    Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
                    res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
                    W_2 = compute_whitener(res_2, alpha=0.60)
                    su_mask_2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
                    init_sh2 = np.load(PROD_V5_DIR / mouse / "init_shifts" / f"init_t2_s{val_s+1}.npy")

                    wait_for_free_vram(2.2)
                    m, sh = train_stn_encoder_eocf(
                        arch, raw_1ch, Y_tr, all_chars, W_2, init_sh2, U, B, su_mask_2, g9,
                        O_dir=O_dir, lam_aux=lam, tau_m=6.0, epochs=85, batch_size=64, seed=7400 + val_s, device=device,
                    )
                    # Reuse verified shift from prod_v5 meta (identical physical eye, avoids shift-finder noise in paired loss A/B!)
                    with np.load(PROD_V5_DIR / mouse / vname_ref / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                        val_sh = tuple(float(x) for x in zm["val_shift"])
                    w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
                    w0_prox = compute_shift_prox_weights(w0_rate, sh, val_sh, sigma_px=2.5)
                    Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
                    Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)

                    if not is_pyr:
                        cf_cpu = extract_stn_core_features_tta(m, raw_1ch, g9, val_sh[0], val_sh[1], tta=True, device=device).cpu()
                        with torch.inference_mode():
                            pred0 = m.readout_from_feat(cf_cpu.to(device), sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy()
                        feat_pack = {"cf_cpu": cf_cpu}
                    else:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, g9, val_sh[0], val_sh[1], tta=True, device=device)
                        with torch.inference_mode():
                            hc = torch.einsum("ncp,up->nuc", f16g, m.spatial)
                            z = torch.einsum("nuc,ucr->nur", hc, m.feat_w) + torch.einsum("nuc,ucr->nur", hfg, m.fine_w)
                            y = torch.einsum("nur,urb->nub", z, m.temp_basis[None] + m.temp_delta) + m.shared_bias[None]
                            pred0 = y.reshape(N_CHARS_TRAIN, D).cpu().numpy()
                        feat_pack = {"hf_cpu": hfg.cpu(), "f16_cpu": f16g.cpu()}
                        del hfg, f16g

                    fold_pack.append({
                        "val_s": val_s, "m_cpu": m.cpu(), "W_2": W_2, "res_2": res_2, "w0_prox": w0_prox,
                        "Y_val_tr": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_val_m": Y_val.mean(1).reshape(N_CHARS_TRAIN, D),
                        "Y_emp_s": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, **feat_pack,
                    })
                    del m; torch.cuda.empty_cache()

                # Strict Leave-One-Fold-Out calibration -> Pre-EM + 3-rd c1b EM + ptGain!
                m_pre_o, m_em_o = [], []
                for val_s in range(4):
                    fp = fold_pack[val_s]
                    cal_ss = [s for s in range(4) if s != val_s]
                    sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred0"])
                    W_inv = np.linalg.inv(sc.W)
                    Yc = np.concatenate([fold_pack[cs]["Y_val_m"] for cs in cal_ss], 0)
                    Pc = np.concatenate([fold_pack[cs]["pred0"] for cs in cal_ss], 0)
                    Ec = np.concatenate([fold_pack[cs]["Y_emp0"] for cs in cal_ss], 0)
                    Vc = np.mean([sc.estimate_trial_var_from_block(fold_pack[cs]["Y_val_tr"]) for cs in cal_ss], 0)
                    W_eb = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
                    sc.fit_calibration(Yc, apply_eb_weights(sc.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)

                    t_cal = float(np.mean([
                        fit_global_temp_nll(sc.score_ll(fold_pack[cs]["Y_val_m"], apply_eb_weights(sc.W, W_eb, [fold_pack[cs]["pred0"], fold_pack[cs]["Y_emp0"]], W_inv=W_inv), V_query=sc.estimate_trial_var_from_block(fold_pack[cs]["Y_val_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device)
                        for cs in cal_ss
                    ]))
                    V_blk = sc.estimate_trial_var_from_block(fp["Y_val_tr"])
                    mu0 = apply_eb_weights(sc.W, W_eb, [fp["pred0"], fp["Y_emp0"]], W_inv=W_inv)
                    ll_pre = sc.score_ll(fp["Y_val_m"], mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    pre_lls.append(ll_pre)

                    # 3-round single-view c1b EM + ptGain (mirrors fix_probe2c_session_stn_v2.py!)
                    ll_cur = ll_pre
                    es = None
                    mg = fp["m_cpu"].to(device)
                    for mult in (2.2, 1.5, 1.0):
                        P_s = sinkhorn_log(ll_cur, temp=t_cal * mult, n_iters=35, device=device)
                        if not is_pyr:
                            cg = fp["cf_cpu"].to(device)
                            p_rd, es = fit_v1pro_slot_c1b_em(mg, cg, fp["Y_val_m"], P_s, fp["W_2"], l2_pull=5.0, steps=70, lr=2e-2, init_state=es, device=device)
                            del cg
                        else:
                            hfg, f16g = fp["hf_cpu"].to(device), fp["f16_cpu"].to(device)
                            p_rd, es = fit_pyramid_slot_c1b_em(mg, hfg, f16g, fp["Y_val_m"], P_s, fp["W_2"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=es, device=device)
                            del hfg, f16g
                        Y_emp_rd, _ = _fit_per_unit_session_weights(fp["Y_emp_s"], fp["Y_val_m"], P_s, U, B, ridge_w=500.0, prior_w=fp["w0_prox"])
                        mu_eb = apply_eb_weights(sc.W, W_eb, [p_rd, Y_emp_rd], W_inv=W_inv)
                        mw = mu_eb.astype(np.float64) @ sc.W
                        mu_cal0 = ((sc.a[None] + sc.b[None] * mw) @ W_inv).astype(np.float32)
                        mu_al = _fit_bilinear_drift_map(mu_cal0, fp["Y_val_m"], P_s, U, B, lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)
                        ll_cur = _score_calibrated_mu_direct(sc, fp["Y_val_m"], mu_al, V_blk, n_trials=4.0, kappa=0.30)
                    mg.cpu(); torch.cuda.empty_cache()
                    ll_em_g = score_calibrated_mu_ptgain(sc, fp["Y_val_tr"], mu_al, V_blk, kappa=0.30, gain_sigma=0.20)
                    em_lls.append(ll_em_g)
                del fold_pack; torch.cuda.empty_cache()

            # Strict LOFO temperature evaluation across all 8 folds (pre-EM and post-EM)
            res_pair = {}
            for stage_name, ll_list in (("pre_em", pre_lls), ("post_em_g", em_lls)):
                t_l = [fit_global_temp_nll(ll, all_chars, device=device) for ll in ll_list]
                ocfs, dsgs, mis, t1s = [], [], [], []
                for fi in range(8):
                    bm = 0 if fi < 4 else 4
                    tc = float(np.mean([t_l[j] for j in range(bm, bm + 4) if j != fi]))
                    r = eval_ll_exact_analytical(ll_list[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                    ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
                res_pair[stage_name] = {
                    "ALL8": float(np.mean(ocfs)), "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
                    "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 3) for x in ocfs],
                }
            out[arch][str(lam)] = res_pair
            rp, re = res_pair["pre_em"], res_pair["post_em_g"]
            print(
                f"  [T2 {arch:7s} lam={lam:5.1f}] PreEM: ALL8={rp['ALL8']:6.3f} (ex_dSG={rp['ex_dSG']:+6.3f}, MI={rp['MI']:.3f}b, m1={rp['m1']:5.2f} m2={rp['m2']:5.2f}) | "
                f"PostEM+G: ALL8={re['ALL8']:6.3f} (ex_dSG={re['ex_dSG']:+6.3f}, MI={re['MI']:.3f}b, T1={re['Top1']:5.2f}%, m1={re['m1']:5.2f} m2={re['m2']:5.2f})",
                flush=True,
            )
        b_pre = out[arch][str(lams[0])]["pre_em"]["ALL8"]
        b_em = out[arch][str(lams[0])]["post_em_g"]["ALL8"]
        print(f"  --- T2 {arch} SUMMARY ---")
        for lam in lams:
            rp, re = out[arch][str(lam)]["pre_em"], out[arch][str(lam)]["post_em_g"]
            print(f"    lam={lam:5.1f}: PreEM={rp['ALL8']:6.3f} ({rp['ALL8']-b_pre:+6.3f}) | PostEM+G={re['ALL8']:6.3f} ({re['ALL8']-b_em:+6.3f}, m1={re['m1']:5.2f} m2={re['m2']:5.2f})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default="t3,t1,t2")
    ap.add_argument("--archs", type=str, default="pyramid,v1pro")
    ap.add_argument("--lams-t3", type=str, default="0,50,75,100")
    ap.add_argument("--lams-t12", type=str, default="0,50,75")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    PROD_V6_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    tasks = [x.strip() for x in args.tasks.split(",")]
    archs = [x.strip() for x in args.archs.split(",")]
    lams_t3 = [float(x) for x in args.lams_t3.split(",")]
    lams_t12 = [float(x) for x in args.lams_t12.split(",")]

    out_path = PROD_V6_DIR / "track2a_eocf_all3.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}

    if "t3" in tasks:
        out["t3"] = run_t3_eocf_bench(raw_1ch, O_dir, archs, lams_t3, device)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "t1" in tasks:
        out["t1"] = run_t1_eocf_bench(raw_1ch, O_dir, archs, lams_t12, device)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "t2" in tasks:
        out["t2"] = run_t2_eocf_bench(raw_1ch, O_dir, archs, lams_t12, device)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n>>> TRACK 2A ({args.tasks}) COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_path} <<<", flush=True)


if __name__ == "__main__":
    main()
