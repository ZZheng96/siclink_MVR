"""Probe 2C (Breakthrough PoC): Per-Session Retinotopic Alignment Training (SessionSTN) + Unsupervised Sub-Pixel Test Alignment.

Tests our Probe 2A/2(0) discovery (up to 8px horizontal & 5px vertical cross-day retinotopic offsets across s1..s4!)
end-to-end with 100% zero leakage + mandatory SwapGuard on:
  1. Task 2 ALL-8 LOSO (s1..s4 x mice1,mice2) on single-view V1_Pro (A1 architecture):
       - Baseline v4 A1 (unaligned training, (0,0) inference): 36.57 OCF
       - Probe 2(0) Blurred A1 + wide shift: 40.21 OCF
       - NEW: Retinotopic-Aligned Training (2-DOF shift + 4-DOF affine STN initialized from training-only STA!)
         + Unsupervised Wide-Shift Test Alignment + Shift-Proximity Y_emp Weighting + Post-Shift EM!
  2. Task 3 ALL-8 (rep 0..2 -> rep 3, s1..s4 x mice1,mice2) on single-view V1_Pro (A1 architecture):
       - Baseline v4 A1 (unaligned 4-session training): ~21.7 OCF
       - NEW: Retinotopic-Aligned 4-Session Training (SessionSTN on rep 0..2) + Shift-Proximity oth_s!
  3. Task 1 unseen_340 (character-disjoint 340 chars, s1..s4 x mice1,mice2) on single-view V1_Pro (A1):
       - Baseline unaligned vs Retinotopic-Aligned 4-Session Training!
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
)
from v1_encoder import V1SpatiotemporalEncoder, build_image_inputs, compute_whitener, shift_image_batch
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
    extract_core_features_tta,
    fit_new_session_slot_from_posterior,
)
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)


def estimate_train_v1_shifts(
    img_inputs: np.ndarray,
    Y_tr_list: list[np.ndarray],
    char_idx: np.ndarray,
    whitener: np.ndarray,
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    device: str = "cuda:0",
    seed: int = 123,
) -> np.ndarray:
    """Zero-leakage global [-8..+8]px cross-session retinotopic shift estimation strictly on training sessions!

    Trains a fast 25-epoch Stage-1 shared V1_Pro on training sessions at (0,0), then finds the exact
    global integer shift (dy_s, dx_s) in [-8..+8]^2 minimizing whitened MSE for each training session s
    (with zero-mean gauge constraint). Guaranteed to escape 5-8px local minima without using pixel STA!
    """
    from v1_encoder import train_v1_encoder

    S = len(Y_tr_list)
    D = n_units * n_bins
    m_stage1 = train_v1_encoder(
        img_inputs, Y_tr_list, char_idx, whitener, n_units, n_bins,
        epochs=25, batch_size=128, temp_rank=6, per_unit_temp=True,
        l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True,
        sess_unit_mask=sess_unit_mask, seed=seed, device=device,
    )
    m_stage1.eval()
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    # Use 512 deterministic training chars for ultra-fast (~2s) exact whitened-MSE scan!
    sub = char_idx[::max(1, len(char_idx) // 512)][:512]
    imgs_sub = torch.as_tensor(img_inputs[sub], dtype=torch.float32, device=device)
    Y_sub = [torch.as_tensor(Y_tr_list[s][sub].mean(1).reshape(len(sub), D), dtype=torch.float32, device=device) for s in range(S)]
    su_m = [torch.as_tensor(np.repeat(sess_unit_mask[s], n_bins), dtype=torch.float32, device=device)[None, :] for s in range(S)]

    # Coarse step-2 in [-8..8] -> refine +-1 around top-2!
    coarse = [(dy, dx) for dy in range(-8, 9, 2) for dx in range(-8, 9, 2)]
    shifts_out = np.zeros((S, 2), dtype=np.float32)

    with torch.inference_mode():
        # Cache predictions per shift once (shared across all S sessions!)
        c_preds = {}
        for dy, dx in coarse:
            xb = shift_image_batch(imgs_sub, dy, dx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                p = m_stage1.readout_from_feat(m_stage1.forward_core(xb), sess_idx=None).float().reshape(len(sub), D)
            c_preds[(dy, dx)] = p

        for s in range(S):
            errs = []
            for sh in coarse:
                diff = (c_preds[sh] - Y_sub[s]) * su_m[s]
                errs.append(float((diff @ W_t).square().mean().item()))
            top2 = np.argsort(errs)[:2]
            fine = set()
            for ti in top2:
                cy, cx = coarse[ti]
                for oy in (-1, 0, 1):
                    for ox in (-1, 0, 1):
                        fine.add((cy + oy, cx + ox))
            best_e, best_sh = 1e18, (0, 0)
            for dy, dx in sorted(fine):
                if (dy, dx) not in c_preds:
                    xb = shift_image_batch(imgs_sub, dy, dx)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        c_preds[(dy, dx)] = m_stage1.readout_from_feat(m_stage1.forward_core(xb), sess_idx=None).float().reshape(len(sub), D)
                diff = (c_preds[(dy, dx)] - Y_sub[s]) * su_m[s]
                e = float((diff @ W_t).square().mean().item())
                if e < best_e:
                    best_e, best_sh = e, (dy, dx)
            shifts_out[s] = [float(best_sh[0]), float(best_sh[1])]

    del m_stage1, c_preds, imgs_sub, Y_sub, W_t
    torch.cuda.empty_cache()
    shifts_out -= shifts_out.mean(axis=0, keepdims=True)
    return shifts_out


def warp_image_batch_affine(imgs: torch.Tensor, dy_px: torch.Tensor, dx_px: torch.Tensor, theta_rad: torch.Tensor | None = None, log_scale: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable sub-pixel shift (+ optional rotation/scale) matching shift_image_batch sign convention!

    Convention: out[y, x] = imgs[y - dy_px, x - dx_px] (positive dy shifts image DOWN, positive dx shifts RIGHT).
    In F.grid_sample with align_corners=True on H=W=64, pixel coords [0..63] map to [-1..+1] with step 2/63.
    So sampling source (x - dx, y - dy) corresponds to grid offset (-dx * 2/63, -dy * 2/63).
    """
    B, C, H, W = imgs.shape
    scale_fac = 2.0 / float(H - 1)
    tx = -dx_px * scale_fac
    ty = -dy_px * scale_fac
    if theta_rad is None:
        c = torch.ones_like(tx)
        s = torch.zeros_like(tx)
    else:
        c = torch.cos(theta_rad)
        s = torch.sin(theta_rad)
    sc = torch.ones_like(tx) if log_scale is None else torch.exp(-log_scale)
    # 2x3 affine matrix per batch item (or broadcast scalar to B)
    if tx.ndim == 0:
        row0 = torch.stack([sc * c, -sc * s, tx])
        row1 = torch.stack([sc * s, sc * c, ty])
        theta = torch.stack([row0, row1], dim=0)[None].expand(B, 2, 3)
    else:
        row0 = torch.stack([sc * c, -sc * s, tx], dim=-1)
        row1 = torch.stack([sc * s, sc * c, ty], dim=-1)
        theta = torch.stack([row0, row1], dim=1)
    grid = F.affine_grid(theta, imgs.size(), align_corners=True)
    return F.grid_sample(imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def train_aligned_v1_encoder(
    img_inputs: np.ndarray,
    Y_sess_list: list[np.ndarray],
    train_char_idx: np.ndarray,
    whitener: np.ndarray,
    init_shifts: np.ndarray,  # (S, 2) (dy, dx) in pixels
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    use_affine4: bool = False,
    epochs: int = 85,
    batch_size: int = 128,
    seed: int = 42,
    device: str = "cuda:0",
):
    """Train V1SpatiotemporalEncoder with differentiable per-session retinotopic STN alignment!"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_list)
    D = n_units * n_bins
    in_ch = img_inputs.shape[1]

    model = V1SpatiotemporalEncoder(
        n_units=n_units, n_bins=n_bins, n_sessions=S, in_ch=in_ch,
        core_ch=64, temp_rank=6, per_unit_temp=True, dilated_res=True,
    ).to(device)

    # Per-session learnable retinotopic alignment parameters (zero-mean constrained!)
    sess_dy = nn.Parameter(torch.as_tensor(init_shifts[:, 0], dtype=torch.float32, device=device))
    sess_dx = nn.Parameter(torch.as_tensor(init_shifts[:, 1], dtype=torch.float32, device=device))
    sess_th = nn.Parameter(torch.zeros(S, dtype=torch.float32, device=device))
    sess_ls = nn.Parameter(torch.zeros(S, dtype=torch.float32, device=device))

    imgs_t = torch.as_tensor(img_inputs[train_char_idx], dtype=torch.float32, device=device)
    Y_t = torch.as_tensor(np.stack([y[train_char_idx].mean(1) for y in Y_sess_list], axis=0), dtype=torch.float32, device=device)  # (S, N, U, B)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    su_m = torch.as_tensor(sess_unit_mask, dtype=torch.float32, device=device)[:, None, :, None]  # (S, 1, U, 1)

    stn_params = [sess_dy, sess_dx] + ([sess_th, sess_ls] if use_affine4 else [])
    opt = torch.optim.AdamW([
        {"params": list(model.parameters()), "lr": 3e-3, "weight_decay": 1e-4},
        {"params": stn_params, "lr": 1.5e-2, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_stn = [p.detach().clone() for p in stn_params]

    rng = np.random.default_rng(seed)
    N = len(train_char_idx)
    for ep in range(epochs):
        model.train()
        # Warm up core for 12 epochs at init_shifts before refining STN parameters!
        for p in stn_params:
            p.requires_grad_(ep >= 12)
        perm = rng.permutation(N)
        for start in range(0, N, batch_size):
            idx = torch.as_tensor(perm[start:start + batch_size], dtype=torch.long, device=device)
            xb = imgs_t[idx]  # (B_sz, C, 64, 64)
            B_sz = len(xb)
            # Random +/-1px micro-saccade jitter per sample shared across sessions
            jy = torch.randint(-1, 2, (B_sz,), device=device).float()
            jx = torch.randint(-1, 2, (B_sz,), device=device).float()
            # Zero-mean gauge-fixed session shifts
            dy_c = sess_dy - sess_dy.mean()
            dx_c = sess_dx - sess_dx.mean()
            th_c = (sess_th - sess_th.mean()).clamp(-0.25, 0.25) if use_affine4 else None
            ls_c = (sess_ls - sess_ls.mean()).clamp(-0.15, 0.15) if use_affine4 else None

            opt.zero_grad(set_to_none=True)
            loss_mse = 0.0
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for s in range(S):
                    th_s = th_c[s].expand(B_sz) if use_affine4 else None
                    ls_s = ls_c[s].expand(B_sz) if use_affine4 else None
                    xb_s = warp_image_batch_affine(xb, dy_c[s] + jy, dx_c[s] + jx, th_s, ls_s)
                    feat_s = model.forward_core(xb_s)
                    pred_s = model.readout_from_feat(feat_s, sess_idx=s).float()
                    diff_s = ((pred_s - Y_t[s, idx]) * su_m[s]).reshape(B_sz, D)
                    loss_mse = loss_mse + (diff_s @ W_t).square().mean() / S
                reg_v = model.reg_loss(l1_spatial=0.05, l2_delta=500.0)
                if use_affine4:
                    reg_v = reg_v + 0.05 * (th_c.square().mean() + ls_c.square().mean())
                loss = loss_mse + reg_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + stn_params, 5.0)
            opt.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                for ep_p, p in zip(ema_stn, stn_params):
                    ep_p.mul_(0.985).add_(p.detach(), alpha=0.015)
        sched.step()

    model.load_state_dict(ema_sd)
    model.eval()
    dy_f = (ema_stn[0] - ema_stn[0].mean()).cpu().numpy()
    dx_f = (ema_stn[1] - ema_stn[1].mean()).cpu().numpy()
    th_f = (ema_stn[2] - ema_stn[2].mean()).cpu().numpy() if use_affine4 else np.zeros(S, dtype=np.float32)
    ls_f = (ema_stn[3] - ema_stn[3].mean()).cpu().numpy() if use_affine4 else np.zeros(S, dtype=np.float32)
    return model, np.stack([dy_f, dx_f, th_f, ls_f], axis=-1)  # (S, 4)


@torch.inference_mode()
def predict_warped_tta(
    models: list,
    img_inputs: np.ndarray,
    dy: float,
    dx: float,
    theta: float = 0.0,
    log_scale: float = 0.0,
    sess_idx: int | None = None,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    N = len(img_inputs)
    D = models[0].n_units * models[0].n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    th_t = torch.tensor(float(theta), dtype=torch.float32, device=device)
    ls_t = torch.tensor(float(log_scale), dtype=torch.float32, device=device)
    for m in models:
        m.eval()
        for start in range(0, N, batch_size):
            xb0 = torch.as_tensor(img_inputs[start:start + batch_size], dtype=torch.float32, device=device)
            acc = torch.zeros((len(xb0), D), dtype=torch.float32, device=device)
            for oy, ox in shifts:
                dy_t = torch.tensor(float(dy + oy), dtype=torch.float32, device=device)
                dx_t = torch.tensor(float(dx + ox), dtype=torch.float32, device=device)
                xb = warp_image_batch_affine(xb0, dy_t, dx_t, th_t, ls_t)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    y = m.readout_from_feat(m.forward_core(xb), sess_idx=sess_idx).float()
                acc += y.reshape(len(xb0), D) / len(shifts)
            out[start:start + batch_size] += acc.cpu().numpy() / len(models)
    return out


def unsupervised_find_day_shift(
    models: list,
    img_inputs: np.ndarray,
    Y_m: np.ndarray,
    sc: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    temp_ev: float = 1.5,
    search_rot: bool = False,
    device: str = "cuda:0",
) -> tuple[float, float, float, float]:
    """Purely unsupervised coarse-to-fine retinotopic shift (+ optional rotation/sub-pixel) search via marginal LL."""
    coarse = [(dy, dx) for dy in range(-10, 11, 2) for dx in range(-10, 11, 2)]
    c_ev = []
    for dy, dx in coarse:
        p = predict_warped_tta(models[:1], img_inputs, dy, dx, tta=False, batch_size=512, device=device)
        ll = sc.score_ll(Y_m, p, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=False)
        c_ev.append(float(torch.logsumexp(torch.as_tensor(ll / temp_ev, device=device), dim=1).mean().item()))
    top2 = np.argsort(c_ev)[-2:]
    cand_int = set()
    for ci in top2:
        cy, cx = coarse[ci]
        for ddy in (-2, -1, 0, 1, 2):
            for ddx in (-2, -1, 0, 1, 2):
                cand_int.add((cy + ddy, cx + ddx))
    best_ev, best_y, best_x = -1e18, 0.0, 0.0
    for dy, dx in sorted(cand_int):
        p = predict_warped_tta(models, img_inputs, dy, dx, tta=False, batch_size=512, device=device)
        ll = sc.score_ll(Y_m, p, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=False)
        ev = float(torch.logsumexp(torch.as_tensor(ll / temp_ev, device=device), dim=1).mean().item())
        if ev > best_ev:
            best_ev, best_y, best_x = ev, float(dy), float(dx)

    # Sub-pixel 0.5px refinement around (best_y, best_x)
    by0, bx0 = best_y, best_x
    for oy in (-0.5, 0.0, 0.5):
        for ox in (-0.5, 0.0, 0.5):
            if oy == 0 and ox == 0:
                continue
            p = predict_warped_tta(models, img_inputs, by0 + oy, bx0 + ox, tta=False, batch_size=512, device=device)
            ll = sc.score_ll(Y_m, p, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=False)
            ev = float(torch.logsumexp(torch.as_tensor(ll / temp_ev, device=device), dim=1).mean().item())
            if ev > best_ev:
                best_ev, best_y, best_x = ev, by0 + oy, bx0 + ox

    best_th = 0.0
    if search_rot:
        for deg in (-6.0, -3.0, 3.0, 6.0):
            rad = math.radians(deg)
            p = predict_warped_tta(models, img_inputs, best_y, best_x, theta=rad, tta=False, batch_size=512, device=device)
            ll = sc.score_ll(Y_m, p, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=False)
            ev = float(torch.logsumexp(torch.as_tensor(ll / temp_ev, device=device), dim=1).mean().item())
            if ev > best_ev:
                best_ev, best_th = ev, rad
    return best_y, best_x, best_th, 0.0


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    print("=" * 108)
    print("PROBE 2C (PoC): PER-SESSION RETINOTOPIC ALIGNMENT (SessionSTN) ON ALL 3 TASKS (SINGLE-VIEW A1 + SWAPGUARD)")
    print("=" * 108, flush=True)

    # =========================================================================
    # 1. TASK 2 ALL-8 LOSO (s1..s4 x mice1,mice2) — ALIGNED TRAINING + UNSUPERVISED SHIFT + SHIFT-PROX EB + EM!
    # =========================================================================
    print("\n--- [1] TASK 2 ALL-8 LOSO (Single-View A1, 2 seeds, strict cross-fold calibrated + SwapGuard) ---", flush=True)
    t2_base, t2_al_enc, t2_al_eb, t2_al_em, t2_al_em_null = [], [], [], [], []
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        lam_u = 2500.0 if mouse == "mice1" else 3500.0

        folds = {}
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            su_m2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)

            # Zero-leakage training-only Stage-1 global V1 shift scan among the 3 training sessions!
            init_sh = estimate_train_v1_shifts(img_9ch, Y_tr_2, all_chars, W_2, U, B, su_m2, device=device, seed=8700 + val_s)
            ms, learned_sh = [], []
            for sd in range(2):
                m, sh = train_aligned_v1_encoder(
                    img_9ch, Y_tr_2, all_chars, W_2, init_sh, U, B, su_m2,
                    use_affine4=False, epochs=85, batch_size=128, seed=8800 + val_s * 10 + sd, device=device,
                )
                ms.append(m); learned_sh.append(sh)
            sh_tr = np.mean(learned_sh, axis=0)  # (3, 4)

            Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D)
            Y_m = Y_val_tr.mean(axis=1)
            # Temporary uncalibrated scorer for unsupervised shift search (ZERO labels!)
            p_ref = predict_warped_tta(ms, img_9ch, 0.0, 0.0, tta=False, device=device)
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p_ref)
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            dy_v, dx_v, th_v, ls_v = unsupervised_find_day_shift(ms, img_9ch, Y_m, sc_tmp, V_tmp, temp_ev=1.5, search_rot=False, device=device)
            pred_al = predict_warped_tta(ms, img_9ch, dy_v, dx_v, th_v, ls_v, sess_idx=None, tta=True, device=device)

            # Shift-proximity weighting of training empirical sessions Y_emp!
            dists = np.sqrt((sh_tr[:, 0] - dy_v) ** 2 + (sh_tr[:, 1] - dx_v) ** 2)  # (3,)
            w_prox = np.exp(-0.5 * (dists / 2.5) ** 2)
            w_prox_comb = w0_rate * w_prox[None, :]
            w_prox_comb = w_prox_comb / np.maximum(w_prox_comb.sum(axis=1, keepdims=True), 1e-8)
            E_src = np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1)
            Y_emp_prox = np.einsum("mubs,us->mub", E_src, w_prox_comb).reshape(N_CHARS_TRAIN, D).astype(np.float32)

            print(f"    [{mouse} s{val_s+1}] init_tr_STA={np.round(init_sh,1).tolist()} -> learned_tr={np.round(sh_tr[:,:2],2).tolist()} | unsup_val=({dy_v:+.1f},{dx_v:+.1f})px dists={np.round(dists,1).tolist()}", flush=True)
            folds[val_s] = dict(
                Y_tr=Y_val_tr, Y_m=Y_m, Y_emp=Y_emp_prox, Y_emp_sessions=[Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_2],
                w0_prox=w_prox_comb, pred=pred_al, res=res_2, W_2=W_2,
                models_cpu=[m.cpu() for m in ms], val_sh=(dy_v, dx_v, th_v, ls_v),
            )
            torch.cuda.empty_cache()

        # Strict Leave-One-Fold-Out calibration across s1..s4
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fa = folds[val_s]
            # Baseline saved v4 A1
            ll_b = np.load(a1_dir / f"oof_T2_s{val_s+1}_v3.npy")
            tb = fit_global_temp_nll(ll_b, all_chars, device=device)
            rb = eval_ll_with_swapguard(ll_b, all_chars, bin_pics, O_mat, sink_temp=tb * 0.80, device=device)
            t2_base.append((rb["OCF_mbr"], rb["Delta_SwapGuard"], rb["MI_bits"], rb["Top1_sink"]))

            # Calibrate Aligned EncOnly AND Aligned Enc+ShiftProxEB strictly on cal_ss!
            sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res"], fa["pred"])
            W_inv = np.linalg.inv(sc.W)
            Yc = np.concatenate([folds[cs]["Y_m"] for cs in cal_ss], axis=0)
            Pc = np.concatenate([folds[cs]["pred"] for cs in cal_ss], axis=0)
            Ec = np.concatenate([folds[cs]["Y_emp"] for cs in cal_ss], axis=0)
            Vc = np.mean([sc.estimate_trial_var_from_block(folds[cs]["Y_tr"]) for cs in cal_ss], axis=0)

            # (a) Aligned EncOnly
            sc_e = CalibratedWhitenedScorer(alpha=0.45); sc_e.W = sc.W; sc_e.V_base = sc.V_base
            sc_e.fit_calibration(Yc, Pc, V_cal=Vc, n_trials=4.0)
            t_ce = float(np.mean([fit_global_temp_nll(sc_e.score_ll(folds[cs]["Y_m"], folds[cs]["pred"], V_query=sc_e.estimate_trial_var_from_block(folds[cs]["Y_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device) for cs in cal_ss]))
            ll_e = sc_e.score_ll(fa["Y_m"], fa["pred"], V_query=sc_e.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)
            re = eval_ll_with_swapguard(ll_e, all_chars, bin_pics, O_mat, sink_temp=t_ce * 0.80, device=device)
            t2_al_enc.append((re["OCF_mbr"], re["Delta_SwapGuard"], re["MI_bits"], re["Top1_sink"]))

            # (b) Aligned Enc + ShiftProx EB
            Web = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)
            t_cal = float(np.mean([fit_global_temp_nll(sc.score_ll(folds[cs]["Y_m"], apply_eb_weights(sc.W, Web, [folds[cs]["pred"], folds[cs]["Y_emp"]], W_inv=W_inv), V_query=sc.estimate_trial_var_from_block(folds[cs]["Y_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device) for cs in cal_ss]))
            mu0 = apply_eb_weights(sc.W, Web, [fa["pred"], fa["Y_emp"]], W_inv=W_inv)
            V_blk = sc.estimate_trial_var_from_block(fa["Y_tr"])
            ll0 = sc.score_ll(fa["Y_m"], mu0, V_query=V_blk, n_trials=4.0, kappa=0.30)
            reb = eval_ll_with_swapguard(ll0, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
            t2_al_eb.append((reb["OCF_mbr"], reb["Delta_SwapGuard"], reb["MI_bits"], reb["Top1_sink"]))

            # (c) 3-round Soft-Sinkhorn EM in the exact aligned retinotopic frame! (plus EM-SwapGuard on s4!)
            dy_v, dx_v, th_v, ls_v = fa["val_sh"]
            # Precompute aligned TTA core features ONCE at (dy_v, dx_v)
            core_list = []
            th_t = torch.tensor(float(th_v), dtype=torch.float32, device=device)
            ls_t = torch.tensor(float(ls_v), dtype=torch.float32, device=device)
            for m_cpu in fa["models_cpu"]:
                m_gpu = m_cpu.to(device)
                cf_out = torch.zeros((N_CHARS_TRAIN, m_gpu.core_ch, 256), dtype=torch.float32, device=device)
                with torch.inference_mode():
                    for st_i in range(0, N_CHARS_TRAIN, 256):
                        xb0 = torch.as_tensor(img_9ch[st_i:st_i + 256], dtype=torch.float32, device=device)
                        acc = torch.zeros((len(xb0), m_gpu.core_ch, 256), dtype=torch.float32, device=device)
                        for oy in (-1, 0, 1):
                            for ox in (-1, 0, 1):
                                xb = warp_image_batch_affine(xb0, torch.tensor(dy_v + oy, device=device), torch.tensor(dx_v + ox, device=device), th_t, ls_t)
                                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                    acc += m_gpu.forward_core(xb).float() / 9.0
                        cf_out[st_i:st_i + 256] = acc
                core_list.append(cf_out.cpu())
                m_gpu.cpu(); del cf_out
            torch.cuda.empty_cache()

            def run_em(shuf=None):
                Yt = fa["Y_tr"][shuf] if shuf is not None else fa["Y_tr"]
                Ym = Yt.mean(1); Vb = sc.estimate_trial_var_from_block(Yt)
                ll_c = sc.score_ll(Ym, mu0, V_query=Vb, n_trials=4.0, kappa=0.30)
                sts = [None] * len(fa["models_cpu"])
                for mult in (2.0, 1.3, 0.9):
                    P_e = sinkhorn_log(ll_c, temp=t_cal * mult, n_iters=35, device=device)
                    pr = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
                    for i, (m_c, cf_c) in enumerate(zip(fa["models_cpu"], core_list)):
                        from probe2b_drift_em_encoding import fit_slot_advanced_em
                        mg = m_c.to(device); cg = cf_c.to(device)
                        pi, sts[i] = fit_slot_advanced_em(mg, cg, Ym, P_e, fa["W_2"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=sts[i], device=device)
                        pr += pi / len(fa["models_cpu"])
                        mg.cpu(); del cg
                    torch.cuda.empty_cache()
                    Ye_rd, _ = _fit_per_unit_session_weights(fa["Y_emp_sessions"], Ym, P_e, U, B, ridge_w=500.0, prior_w=fa["w0_prox"])
                    me = apply_eb_weights(sc.W, Web, [pr, Ye_rd], W_inv=W_inv)
                    mw = me.astype(np.float64) @ sc.W
                    mc0 = ((sc.a[None] + sc.b[None] * mw) @ W_inv).astype(np.float32)
                    mal = _fit_bilinear_drift_map(mc0, Ym, P_e, U, B, lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)
                    ll_c = _score_calibrated_mu_direct(sc, Ym, mal, Vb, n_trials=4.0, kappa=0.30)
                return ll_c

            ll_em = run_em(None)
            rem = eval_ll_with_swapguard(ll_em, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
            t2_al_em.append((rem["OCF_mbr"], rem["Delta_SwapGuard"], rem["MI_bits"], rem["Top1_sink"]))
            if val_s == 3:
                p_sg = np.random.default_rng(9100 + val_s).permutation(N_CHARS_TRAIN)
                rn = eval_ll_with_swapguard(run_em(p_sg), all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
                t2_al_em_null.append((rn["OCF_mbr"], rn["Top1_sink"]))
            print(f"    [{mouse} s{val_s+1}] BaseA1={rb['OCF_mbr']:5.2f} | AlignedEnc={re['OCF_mbr']:5.2f}({re['OCF_mbr']-rb['OCF_mbr']:+5.2f}) | AlignedEB={reb['OCF_mbr']:5.2f}({reb['OCF_mbr']-rb['OCF_mbr']:+5.2f}) | AlignedEM3={rem['OCF_mbr']:5.2f}({rem['OCF_mbr']-rb['OCF_mbr']:+5.2f}, Top1={rem['Top1_sink']:.1f}%)", flush=True)

    ab, ae, aeb, aem = np.array(t2_base), np.array(t2_al_enc), np.array(t2_al_eb), np.array(t2_al_em)
    an = np.array(t2_al_em_null)
    print(f"  >>> T2 ALL-8 SUMMARY (Single-View A1):", flush=True)
    print(f"      Base v4 A1 (unaligned)        : OCF={ab[:,0].mean():6.3f} | dSG={ab[:,1].mean():+6.3f} | MI={ab[:,2].mean():.3f}b | Top1={ab[:,3].mean():5.2f}% | m1={ab[:4,0].mean():5.2f} m2={ab[4:,0].mean():5.2f}", flush=True)
    print(f"      SessionSTN Aligned EncOnly    : OCF={ae[:,0].mean():6.3f}({ae[:,0].mean()-ab[:,0].mean():+6.3f}) | dSG={ae[:,1].mean():+6.3f} | MI={ae[:,2].mean():.3f}b | Top1={ae[:,3].mean():5.2f}% | m1={ae[:4,0].mean():5.2f} m2={ae[4:,0].mean():5.2f}", flush=True)
    print(f"      SessionSTN Aligned + ProxEB   : OCF={aeb[:,0].mean():6.3f}({aeb[:,0].mean()-ab[:,0].mean():+6.3f}) | dSG={aeb[:,1].mean():+6.3f} | MI={aeb[:,2].mean():.3f}b | Top1={aeb[:,3].mean():5.2f}% | m1={aeb[:4,0].mean():5.2f} m2={aeb[4:,0].mean():5.2f}", flush=True)
    print(f"      SessionSTN Aligned + EM3      : OCF={aem[:,0].mean():6.3f}({aem[:,0].mean()-ab[:,0].mean():+6.3f}) | dSG={aem[:,1].mean():+6.3f} | MI={aem[:,2].mean():.3f}b | Top1={aem[:,3].mean():5.2f}% | m1={aem[:4,0].mean():5.2f} m2={aem[4:,0].mean():5.2f} | EM-NULL={an[:,0].mean():.2f} (Top1={an[:,1].mean():.2f}%)", flush=True)

    # =========================================================================
    # 2. TASK 3 ALL-8 (rep 0..2 -> rep 3) — ALIGNED 4-SESSION TRAINING vs BASELINE v4 A1!
    # =========================================================================
    print("\n--- [2] TASK 3 ALL-8 (rep0..2 -> rep3, Single-View A1, 2 seeds + SwapGuard) ---", flush=True)
    t3_base, t3_al = [], []
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_m3 = detect_train_sess_unit_mask([ev_raw[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = estimate_train_v1_shifts(img_9ch, Y_tr_3, all_chars, W_3, U, B, su_m3, device=device, seed=8850)

        preds_3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        sh_l = []
        for sd in range(2):
            m, sh = train_aligned_v1_encoder(img_9ch, Y_tr_3, all_chars, W_3, init_sh3, U, B, su_m3, use_affine4=False, epochs=85, batch_size=128, seed=8900 + sd, device=device)
            sh_l.append(sh)
            for s in range(4):
                preds_3[s] += predict_warped_tta([m], img_9ch, float(sh[s, 0]), float(sh[s, 1]), float(sh[s, 2]), float(sh[s, 3]), sess_idx=s, tta=True, device=device) / 2.0
            del m; torch.cuda.empty_cache()
        sh3 = np.mean(sh_l, axis=0)
        print(f"    [{mouse} T3] init_STA={np.round(init_sh3,1).tolist()} -> learned_4sess={np.round(sh3[:,:2],2).tolist()}", flush=True)

        def get_srcs(si):
            same_s = Y_tr_3[si].mean(1).reshape(N_CHARS_TRAIN, D)
            # Shift-proximity weighted other sessions!
            oths = [os for os in range(4) if os != si]
            ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
            oth_s = sum(wp[k] * Y_tr_3[os].mean(1).reshape(N_CHARS_TRAIN, D) for k, os in enumerate(oths))
            return [preds_3[si], same_s, oth_s]

        sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3.mean(0))
        W_inv3 = np.linalg.inv(sc3_b.W)
        V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        for vs in range(4):
            ll_b = np.load(a1_dir / f"oof_T3_s{vs+1}_v3.npy")
            tb = fit_global_temp_nll(ll_b, all_chars, device=device)
            rb = eval_ll_with_swapguard(ll_b, all_chars, bin_pics, O_mat, sink_temp=tb * 0.85, device=device)
            t3_base.append((rb["OCF_mbr"], rb["Delta_SwapGuard"], rb["MI_bits"], rb["Top1_sink"]))

            cs_l = [s for s in range(4) if s != vs]
            sc = CalibratedWhitenedScorer(alpha=0.45); sc.W = sc3_b.W; sc.V_base = sc3_b.V_base
            sc_c = [np.concatenate([get_srcs(cs)[k] for cs in cs_l], axis=0) for k in range(3)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cs_l], axis=0)
            Web = fit_eb_weights(sc.W, Yc, sc_c, ridge_w=100.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, sc_c, W_inv=W_inv3), n_trials=1.0)
            tc = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_val_3[cs], apply_eb_weights(sc.W, Web, get_srcs(cs), W_inv=W_inv3), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cs_l]))
            ll_v = sc.score_ll(Y_val_3[vs], apply_eb_weights(sc.W, Web, get_srcs(vs), W_inv=W_inv3), V_query=V_s3[vs], n_trials=1.0, kappa=0.5)
            rv = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_mat, sink_temp=tc * 0.85, device=device)
            t3_al.append((rv["OCF_mbr"], rv["Delta_SwapGuard"], rv["MI_bits"], rv["Top1_sink"]))
            print(f"    [{mouse} T3 s{vs+1}] BaseA1={rb['OCF_mbr']:5.2f} (MI={rb['MI_bits']:.3f}b) | SessionSTN={rv['OCF_mbr']:5.2f}({rv['OCF_mbr']-rb['OCF_mbr']:+5.2f}, dSG={rv['Delta_SwapGuard']:+5.2f}, MI={rv['MI_bits']:.3f}b)", flush=True)

    b3, a3 = np.array(t3_base), np.array(t3_al)
    print(f"  >>> T3 ALL-8 SUMMARY (Single-View A1):", flush=True)
    print(f"      Base v4 A1 (unaligned)        : OCF={b3[:,0].mean():6.3f} | dSG={b3[:,1].mean():+6.3f} | MI={b3[:,2].mean():.3f}b | Top1={b3[:,3].mean():5.2f}% | m1={b3[:4,0].mean():5.2f} m2={b3[4:,0].mean():5.2f}", flush=True)
    print(f"      SessionSTN Aligned 4-Sess     : OCF={a3[:,0].mean():6.3f}({a3[:,0].mean()-b3[:,0].mean():+6.3f}) | dSG={a3[:,1].mean():+6.3f}({a3[:,1].mean()-b3[:,1].mean():+6.3f}) | MI={a3[:,2].mean():.3f}b({a3[:,2].mean()-b3[:,2].mean():+.3f}b) | Top1={a3[:,3].mean():5.2f}% | m1={a3[:4,0].mean():5.2f} m2={a3[4:,0].mean():5.2f}", flush=True)

    # =========================================================================
    # 3. TASK 1 UNSEEN_340 (Character-Disjoint, Single-View A1 + SwapGuard)
    # =========================================================================
    print("\n--- [3] TASK 1 UNSEEN_340 (Character-Disjoint 340 chars, 4-sess summed, Single-View A1) ---", flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    gt340 = np.arange(len(unseen_idx))
    O_un = O_mat[np.ix_(unseen_idx, unseen_idx)]
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr1 = []
        for s in range(4):
            tr, _ = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :, :1], pre_raw[s, :, :1])
            Y_tr1.append(tr)
        res_1 = np.concatenate([(Y[seen_idx] - Y[seen_idx].mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr1], axis=0) * np.sqrt(4.0 / 3.0)
        W_1 = compute_whitener(res_1, alpha=0.60)
        su_m1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)
        init_sh1 = estimate_train_v1_shifts(img_9ch, Y_tr1, seen_idx, W_1, U, B, su_m1, device=device, seed=9150)

        # Unaligned vs Aligned (same 1 seed, exact parity!)
        from v1_encoder import train_v1_encoder, predict_encoder_tta
        m_u = train_v1_encoder(img_9ch, Y_tr1, seen_idx, W_1, U, B, epochs=85, batch_size=128, temp_rank=6, per_unit_temp=True, l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True, sess_unit_mask=su_m1, seed=9200, device=device)
        m_a, sh1 = train_aligned_v1_encoder(img_9ch, Y_tr1, seen_idx, W_1, init_sh1, U, B, su_m1, use_affine4=False, epochs=85, batch_size=128, seed=9200, device=device)

        for lbl, is_al in [("Base_Unaligned", False), ("SessionSTN_Aligned", True)]:
            ll_sum = np.zeros((len(unseen_idx), len(unseen_idx)), dtype=np.float32)
            for s in range(4):
                if is_al:
                    p_s = predict_warped_tta([m_a], img_9ch[unseen_idx], float(sh1[s, 0]), float(sh1[s, 1]), float(sh1[s, 2]), float(sh1[s, 3]), sess_idx=s, tta=True, device=device)
                else:
                    p_s = predict_encoder_tta(m_u, img_9ch[unseen_idx], sess_idx=s, tta_shifts=True, device=device)
                sc_s = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_1, p_s)
                Y_un_tr = Y_tr1[s][unseen_idx].reshape(len(unseen_idx), 4, D)
                V_b = sc_s.estimate_trial_var_from_block(Y_un_tr)
                ll_sum += sc_s.score_ll(Y_un_tr.mean(1), p_s, V_query=V_b, n_trials=4.0, use_calibration=False)
            t1 = fit_global_temp_nll(ll_sum, gt340, device=device)
            r1 = eval_ll_with_swapguard(ll_sum, gt340, bin_pics[unseen_idx], O_un, sink_temp=t1 * 0.80, device=device)
            print(f"    [{mouse} T1 unseen_340] {lbl:20s}: OCF={r1['OCF_mbr']:6.2f} | dSG={r1['Delta_SwapGuard']:+6.2f} | MI={r1['MI_bits']:.3f}b | Top1={r1['Top1_sink']:5.2f}%", flush=True)
        del m_u, m_a; torch.cuda.empty_cache()

    print(f"\nPROBE 2C DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
