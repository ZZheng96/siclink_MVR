"""Probe 1: Crisp Binary {0, 255} Non-Dictionary Expected-OCF Ceiling & Directed OCF Audit.

Tests on RTX 5090 (<=2.5 GB VRAM, OMP_NUM_THREADS=8) using 100% exact official `src.ocf.score.score`:
  Part 1A — Exact Directed Asymmetry & Uniform-Prior Crisp Binary {0, 255} Ceiling:
    - Disjoint 512-char train / 512-char held-out eval split (zero overfitting to eval chars).
    - Compares: random real char, best O_sym real char, best directed real char, broader CJK/low-stroke
      radicals, morphological thin/erode/dilate/skeleton variants, parametric crisp binary patterns
      (grids, crosshatch, starburst, frames, lattices, checkerboards), Binary STE optimizer,
      direct greedy exact-OCF block/stroke flip search, AND continuous grayscale controls (c*bin & Adam).
  Part 1B — Posterior-Conditioned Crisp Binary Synthesis on 512 Task 3 v4 OOF rows (256 m1 s4 + 256 m2 s4)
    + Mandatory SwapGuard (OCF_real, OCF_null, Delta_SwapGuard) broken down by maxP buckets
      (<0.05, 0.05-0.15, 0.15-0.40, >0.40):
    - (i)   Baseline 2,748-bank discrete binary MBR (O_sym)
    - (ii)  Exact directed O_dir top-K MBR re-ranking
    - (iii) Expanded crisp binary bank (Part-1A winners + low-stroke radicals + eroded/thinned/dilated top-K)
    - (iv)  Posterior-thresholded & skeletonized crisp binary consensus (E_P[I] & E_P[contour])
    - (v)   Direct crisp binary {0, 255} STE optimization (MBR / pmean / universal init) + greedy flips
    - (vi)  Continuous grayscale control (c*bin & continuous Adam)
    + Quick Task 2 uncertain-row verification (mice2 s4, N=256).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
import torch
import torch.nn.functional as F

from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    build_t3_fano_qp_rates_and_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
)
from session_adapt import compute_rate_sim_session_weights
from src.ocf.ocf_cuda import kernel_spectrum, rigid_candidates
from ocf_optimizer import exact_align_targets, fast_directional_fields
from test_fast_aligned_ocf import diff_ocf_cached_aligned, precompute_aligned_target_contours

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"
ALL_CNN = [v["name"] for v in CNN_VIEWS] + [A5_NAME]


def zhang_suen_thin(img_bin: np.ndarray, max_iter: int = 20) -> np.ndarray:
    """Pure-NumPy Zhang-Suen morphological binary thinning (skeletonization) for (64,64) binary image."""
    img = (img_bin > 0.5).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            c0 = (img[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1)
            if step == 0:
                c1 = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c1 = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            m = c0 & c1
            if m.any():
                img[1:-1, 1:-1][m] = 0
                changed = True
        if not changed:
            break
    return img.astype(np.float32)


def make_parametric_patterns() -> dict[str, np.ndarray]:
    """Build diverse crisp binary {0, 1} 64x64 geometric patterns inside the glyph box [8:56, 8:56]."""
    pats = {}

    def grid(n_lines: int, width: int = 2, lo: int = 8, hi: int = 56, diag: bool = False):
        im = np.zeros((64, 64), dtype=np.float32)
        pos = np.round(np.linspace(lo, hi - width, n_lines)).astype(int)
        for p in pos:
            im[p:p + width, lo:hi] = 1.0
            im[lo:hi, p:p + width] = 1.0
        if diag:
            for k in range(lo, hi):
                for d in range(width):
                    if k + d < hi:
                        im[k, k + d] = 1.0
                        im[k, hi - 1 - (k - lo) - d] = 1.0
        return im

    for k in (2, 3, 4, 5, 6, 7):
        for w in (1, 2, 3):
            if k >= 6 and w == 3:
                continue
            pats[f"grid_{k}x{k}_w{w}"] = grid(k, w)
    for k in (3, 4, 5):
        pats[f"grid_diag_{k}x{k}_w2"] = grid(k, 2, diag=True)
        pats[f"grid_diag_{k}x{k}_w1"] = grid(k, 1, diag=True)

    # Concentric boxes / frames
    for n_box, w in [(2, 2), (3, 2), (4, 1), (4, 2)]:
        im = np.zeros((64, 64), dtype=np.float32)
        margins = np.round(np.linspace(8, 26, n_box)).astype(int)
        for m in margins:
            im[m:m + w, m:64 - m] = 1.0
            im[64 - m - w:64 - m, m:64 - m] = 1.0
            im[m:64 - m, m:m + w] = 1.0
            im[m:64 - m, 64 - m - w:64 - m] = 1.0
        pats[f"boxes_{n_box}_w{w}"] = im

    # Horizontal / vertical bars only
    for k, w in [(4, 2), (5, 2), (6, 2)]:
        im = np.zeros((64, 64), dtype=np.float32)
        for p in np.round(np.linspace(8, 56 - w, k)).astype(int):
            im[p:p + w, 8:56] = 1.0
        pats[f"hbars_{k}_w{w}"] = im
        pats[f"vbars_{k}_w{w}"] = im.T.copy()

    # Crosshatch (45/-45 deg lines)
    for step, w in [(8, 1), (10, 2), (12, 2), (14, 2)]:
        yy, xx = np.mgrid[0:64, 0:64]
        box = (yy >= 8) & (yy < 56) & (xx >= 8) & (xx < 56)
        m1 = ((yy + xx) % step) < w
        m2 = ((yy - xx + 64) % step) < w
        pats[f"xhatch_s{step}_w{w}"] = (box & (m1 | m2)).astype(np.float32)

    # 8-orientation starburst + inner/outer box
    for w in (1, 2):
        yy, xx = np.mgrid[0:64, 0:64]
        cy, cx = 31.5, 31.5
        box = (yy >= 8) & (yy < 56) & (xx >= 8) & (xx < 56)
        im = np.zeros((64, 64), dtype=np.float32)
        for deg in (0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5):
            th = np.deg2rad(deg)
            dist = np.abs((yy - cy) * np.cos(th) - (xx - cx) * np.sin(th))
            im[box & (dist <= 0.55 * w)] = 1.0
        pats[f"star8_w{w}"] = im

    # Checkerboards / dot lattices
    for cell in (2, 3, 4, 6):
        yy, xx = np.mgrid[0:64, 0:64]
        box = (yy >= 8) & (yy < 56) & (xx >= 8) & (xx < 56)
        im = (box & (((yy // cell) + (xx // cell)) % 2 == 0)).astype(np.float32)
        pats[f"checker_c{cell}"] = im

    # Multi-orientation tiled stroke texture (H, V, +45, -45 micro-strokes)
    for sp in (8, 10, 12):
        im = np.zeros((64, 64), dtype=np.float32)
        for r, y0 in enumerate(range(10, 54, sp)):
            for c, x0 in enumerate(range(10, 54, sp)):
                ori = (r + c) % 4
                L = sp - 3
                if ori == 0:
                    im[y0:y0 + 2, x0:min(56, x0 + L)] = 1.0
                elif ori == 1:
                    im[y0:min(56, y0 + L), x0:x0 + 2] = 1.0
                elif ori == 2:
                    for k in range(L):
                        if y0 + k < 56 and x0 + k < 56:
                            im[y0 + k, x0 + k] = 1.0
                            if x0 + k + 1 < 56:
                                im[y0 + k, x0 + k + 1] = 1.0
                else:
                    for k in range(L):
                        if y0 + k < 56 and x0 + L - 1 - k >= 8:
                            im[y0 + k, x0 + L - 1 - k] = 1.0
                            if x0 + L - k < 56:
                                im[y0 + k, x0 + L - k] = 1.0
        pats[f"tile4ori_s{sp}"] = im

    return pats


def score_single_against_set(pred_img: np.ndarray, targets_bin: np.ndarray, device: str = "cuda:0", bs: int = 256) -> float:
    preds = np.broadcast_to(pred_img.astype(np.float32)[None, :, :], targets_bin.shape).copy()
    return float(official_ocf_score(preds, targets_bin, device=device, batch_size=bs).mean())


def optimize_uniform_proto(
    targets_opt: np.ndarray,
    init_img: np.ndarray,
    binary_ste: bool = True,
    n_steps: int = 100,
    batch_k: int = 48,
    align_every: int = 10,
    lr: float = 0.20,
    device: str = "cuda:0",
    seed: int = 1,
) -> np.ndarray:
    """Optimize a single 64x64 prototype (crisp binary via STE or continuous [0,1]) on targets_opt."""
    kernel_spectrum.cache_clear()
    rng = np.random.default_rng(seed)
    T_all = torch.as_tensor(targets_opt, dtype=torch.float32, device=device)
    M = len(targets_opt)
    pad_extra = 16
    pad_total = 24

    if binary_ste:
        # Initialize logits so sign matches init_img cleanly
        init_l = np.where(init_img > 0.5, 1.2, -1.2).astype(np.float32)
        logits = torch.tensor(init_l[None], dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=lr)
    else:
        P_var = torch.tensor(np.clip(init_img, 0.0, 1.0)[None], dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([P_var], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)

    t_feats = None
    best_img = init_img.copy()
    best_sc = -1.0
    for st in range(n_steps):
        tau = 1.2 * (0.25 / 1.2) ** (st / max(n_steps - 1, 1))
        if st % align_every == 0:
            with torch.no_grad():
                idx = rng.choice(M, size=batch_k, replace=False)
                cur = (logits > 0).float() if binary_ste else P_var.detach().clamp(0, 1)
                if cur.sum() < 5:
                    cur = torch.ones_like(cur)
                P_rep = cur.expand(batch_k, 64, 64)
                T_rep = T_all[idx]
                al = exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                t_feats = precompute_aligned_target_contours(al)
                del al, P_rep, T_rep
        opt.zero_grad(set_to_none=True)
        if binary_ste:
            soft = torch.sigmoid(logits / tau)
            hard = (logits > 0).float()
            x = hard + soft - soft.detach()
        else:
            x = P_var.clamp(0.0, 1.0)
        ocf = diff_ocf_cached_aligned(x, t_feats, batch_k, pad_total=pad_total)
        loss = -ocf.mean()
        loss.backward()
        opt.step()
        if not binary_ste:
            with torch.no_grad():
                P_var.clamp_(0.0, 1.0)
        sched.step()
        if (st + 1) % 25 == 0 or st == n_steps - 1:
            with torch.no_grad():
                cand = ((logits[0] > 0).float() if binary_ste else P_var[0].clamp(0, 1)).cpu().numpy()
                if not binary_ste:
                    cand = np.round(cand * 255.0) / 255.0
                sc = score_single_against_set(cand, targets_opt[:128], device=device, bs=128)
                if sc > best_sc:
                    best_sc = sc
                    best_img = cand.copy()
    del t_feats
    kernel_spectrum.cache_clear()
    return best_img.astype(np.float32)


def greedy_exact_ocf_flip_uniform(
    init_bin: np.ndarray,
    targets_opt: np.ndarray,
    device: str = "cuda:0",
    seed: int = 7,
) -> np.ndarray:
    """Direct black-box greedy multi-scale block/line flips maximizing exact official OCF on targets_opt."""
    rng = np.random.default_rng(seed)
    cur = (init_bin > 0.5).astype(np.float32).copy()
    T_sub = targets_opt[:128]
    best_sc = score_single_against_set(cur, T_sub, device=device, bs=128)
    print(f"    [Greedy-Uniform] init OCF(opt128)={best_sc:.3f}, ink={cur.mean():.3f}", flush=True)

    # Stage 1: 4x4 block flips inside [6:58, 6:58] (random sweep, 2 passes)
    blocks = [(y, x) for y in range(6, 58, 4) for x in range(6, 58, 4)]
    for p_idx in range(2):
        order = rng.permutation(len(blocks))
        n_acc = 0
        for bi in order:
            y, x = blocks[bi]
            # Evaluate both setting block to 1 and setting block to 0 (if different from cur)
            for val in (0.0, 1.0):
                if np.all(cur[y:y + 4, x:x + 4] == val):
                    continue
                cand = cur.copy()
                cand[y:y + 4, x:x + 4] = val
                sc = score_single_against_set(cand, T_sub, device=device, bs=128)
                if sc > best_sc + 0.01:
                    best_sc = sc
                    cur = cand
                    n_acc += 1
        print(f"    [Greedy-Uniform] 4x4 pass {p_idx+1}: OCF(opt128)={best_sc:.3f}, accepted={n_acc}, ink={cur.mean():.3f}", flush=True)

    # Stage 2: 2px horizontal & vertical stroke flips (1 pass)
    n_acc2 = 0
    for axis in (0, 1):
        for pos in range(8, 56, 2):
            for val in (0.0, 1.0):
                cand = cur.copy()
                if axis == 0:
                    cand[pos:pos + 2, 8:56] = val
                else:
                    cand[8:56, pos:pos + 2] = val
                if np.array_equal(cand, cur):
                    continue
                sc = score_single_against_set(cand, T_sub, device=device, bs=128)
                if sc > best_sc + 0.01:
                    best_sc = sc
                    cur = cand
                    n_acc2 += 1
    print(f"    [Greedy-Uniform] 2px-bar pass: OCF(opt128)={best_sc:.3f}, accepted={n_acc2}, ink={cur.mean():.3f}", flush=True)
    return cur


def build_v4_t3_oof(mouse: str, val_s: str, K_full: np.ndarray, device: str = "cuda:0"):
    """Exact zero-leakage v4 Task 3 OOF LL and calibrated Sinkhorn temperatures (cal_ss = other 3 sessions)."""
    all_chars = np.arange(N_CHARS_TRAIN)
    sess_list = ["s1", "s2", "s3", "s4"]
    cal_ss = [s for s in sess_list if s != val_s]

    # Build FanoQP OOF for this mouse
    ev_raw, _, U_r = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
    D_r = U_r * ev_raw.shape[-1]
    tr3 = ev_raw[:, :, :3]
    y_all = np.mean([tr3[os].mean(1).reshape(N_CHARS_TRAIN, D_r) for os in range(4)], axis=0)
    oof_fqp = {}
    for s in range(4):
        y_s = tr3[s].mean(1).reshape(N_CHARS_TRAIN, D_r)
        mu_k = fit_predict_krr(K_full, K_full, 0.4 * y_s + 0.6 * y_all, lam=0.35, loo=True)
        mu_r = tr3[s].mean(axis=(0, 1)).reshape(1, D_r)
        sd_r = np.maximum(tr3[s].std(axis=(0, 1)).reshape(1, D_r), 1e-6)
        rates, w_use = build_t3_fano_qp_rates_and_weights(tr3, (mu_k - mu_r) / sd_r, s, use_fano=True)
        oof_fqp[f"s{s+1}"] = gain_invariant_poisson_ll(ev_raw[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates, w_use)

    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    w_qp = 0.08
    sc_main = 1.0 - w_qp

    cal_by_s = {cs: ([], [], []) for cs in cal_ss}
    vl, vw, vt = [], [], []
    for vn in ALL_CNN:
        vd = PROD_DIR / mouse / vn
        lcs = [np.load(vd / f"oof_T3_{cs}_v3.npy") for cs in cal_ss]
        lv = np.load(vd / f"oof_T3_{val_s}_v3.npy")
        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
        for cs, lc in zip(cal_ss, lcs):
            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[vn] * sc_main); cal_by_s[cs][2].append(tc)
        vl.append(lv); vw.append(w_base[vn] * sc_main); vt.append(tc)
    for nm, odir in [("KRR", OOF_DIR / "F2_gabor_krr_rc12_loo_v3"), ("C", OOF_DIR / "F3_contrastive_fine24_v2")]:
        lcs = [np.load(odir / f"ll_T3_{mouse}_{cs}.npy") for cs in cal_ss]
        lv = np.load(odir / f"ll_T3_{mouse}_{val_s}.npy")
        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
        for cs, lc in zip(cal_ss, lcs):
            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[nm] * sc_main); cal_by_s[cs][2].append(tc)
        vl.append(lv); vw.append(w_base[nm] * sc_main); vt.append(tc)
    lcs = [oof_fqp[cs] for cs in cal_ss]
    lv = oof_fqp[val_s]
    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
    for cs, lc in zip(cal_ss, lcs):
        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_qp); cal_by_s[cs][2].append(tc)
    vl.append(lv); vw.append(w_qp); vt.append(tc)

    t_sink = float(np.mean([
        fit_sinkhorn_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, n_iters=40, device=device) for cs in cal_ss
    ]))
    ll_vf = fuse_calibrated_lls(vl, vw, vt)
    return ll_vf, t_sink


def build_v4_t2_oof(mouse: str, val_s: str, device: str = "cuda:0"):
    """Exact zero-leakage v4 Task 2 pre-EM OOF LL and calibrated temp (cal_ss = other 3 sessions)."""
    all_chars = np.arange(N_CHARS_TRAIN)
    sess_list = ["s1", "s2", "s3", "s4"]
    cal_ss = [s for s in sess_list if s != val_s]
    ev_raw, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
    oof_fqp = {}
    for s in range(4):
        tr_ss = [os for os in range(4) if os != s]
        w0 = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[s], tau=0.60)
        oof_fqp[f"s{s+1}"] = compute_t2_fano_qp_ll([ev_raw[os] for os in tr_ss], ev_raw[s], w0, pred_a2_raw_z=None)

    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    w_qp = 0.08
    sc_main = 1.0 - w_qp
    cal_by_s = {cs: ([], [], []) for cs in cal_ss}
    vl, vw, vt = [], [], []
    for vn in ALL_CNN:
        vd = PROD_DIR / mouse / vn
        lcs = [np.load(vd / f"oof_T2_{cs}_v3.npy") for cs in cal_ss]
        lv = np.load(vd / f"oof_T2_{val_s}_v3.npy")
        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
        for cs, lc in zip(cal_ss, lcs):
            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[vn] * sc_main); cal_by_s[cs][2].append(tc)
        vl.append(lv); vw.append(w_base[vn] * sc_main); vt.append(tc)
    for nm, odir in [("KRR", OOF_DIR / "F2_gabor_krr_rc12_loo_v3"), ("C", OOF_DIR / "F3_contrastive_fine24_v2")]:
        lcs = [np.load(odir / f"ll_T2_{mouse}_{cs}.npy") for cs in cal_ss]
        lv = np.load(odir / f"ll_T2_{mouse}_{val_s}.npy")
        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
        for cs, lc in zip(cal_ss, lcs):
            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[nm] * sc_main); cal_by_s[cs][2].append(tc)
        vl.append(lv); vw.append(w_base[nm] * sc_main); vt.append(tc)
    lcs = [oof_fqp[cs] for cs in cal_ss]
    lv = oof_fqp[val_s]
    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
    for cs, lc in zip(cal_ss, lcs):
        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_qp); cal_by_s[cs][2].append(tc)
    vl.append(lv); vw.append(w_qp); vt.append(tc)

    t_post = float(np.mean([
        fit_global_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, device=device) for cs in cal_ss
    ]))
    ll_vf = fuse_calibrated_lls(vl, vw, vt)
    return ll_vf, t_post


def run_batch_ste_binary_opt(
    P_sub: np.ndarray,
    init_imgs: np.ndarray,
    bin_pics: np.ndarray,
    binary_ste: bool = True,
    top_k: int = 12,
    tail_k: int = 8,
    n_steps: int = 30,
    align_every: int = 10,
    lr: float = 0.25,
    batch_rows: int = 32,
    device: str = "cuda:0",
    seed: int = 42,
) -> np.ndarray:
    """Posterior-conditioned Binary STE (or continuous) expected-OCF optimizer using exact rigid+smooth alignment."""
    N, M = P_sub.shape
    pad_extra = 16
    pad_total = 24
    K_tot = top_k + tail_k
    kernel_spectrum.cache_clear()
    bin_t = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)
    P_t = torch.as_tensor(P_sub, dtype=torch.float32, device=device).clamp_min(1e-12)
    P_t = P_t / P_t.sum(dim=1, keepdim=True)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = np.zeros((N, 64, 64), dtype=np.float32)

    for s in range(0, N, batch_rows):
        e = min(N, s + batch_rows)
        B_r = e - s
        Pb = P_t[s:e]
        with torch.no_grad():
            top_w, top_idx = torch.topk(Pb, k=top_k, dim=1)
            Pt = Pb.clone()
            Pt.scatter_(1, top_idx, 0.0)
            tm = Pt.sum(dim=1, keepdim=True)
            st_p = torch.where(tm > 1e-6, Pt / tm.clamp_min(1e-6), Pb)
            tail_idx = torch.multinomial(st_p, num_samples=tail_k, replacement=True, generator=gen)
            tail_w = tm.expand(B_r, tail_k) / float(tail_k)
            cand_idx = torch.cat([top_idx, tail_idx], dim=1)
            cand_w = torch.cat([top_w, tail_w], dim=1)
            cand_w = cand_w / cand_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

        init_b = init_imgs[s:e]
        if binary_ste:
            init_l = np.where(init_b > 0.5, 1.2, -1.2).astype(np.float32)
            var = torch.tensor(init_l, dtype=torch.float32, device=device, requires_grad=True)
        else:
            var = torch.tensor(np.clip(init_b, 0.0, 1.0), dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([var], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)

        t_feats = None
        for st in range(n_steps):
            tau = 1.0 * (0.25 / 1.0) ** (st / max(n_steps - 1, 1))
            if st % align_every == 0:
                with torch.no_grad():
                    if st > 0:
                        tail_idx = torch.multinomial(st_p, num_samples=tail_k, replacement=True, generator=gen)
                        cand_idx = torch.cat([top_idx, tail_idx], dim=1)
                    cur = (var > 0).float() if binary_ste else var.detach().clamp(0, 1)
                    # Guard empty binary image
                    empty = cur.sum(dim=(1, 2)) < 5
                    if empty.any():
                        cur = cur.clone()
                        cur[empty] = torch.as_tensor(init_b[empty.cpu().numpy()], device=device)
                    P_rep = cur[:, None].expand(B_r, K_tot, 64, 64).reshape(B_r * K_tot, 64, 64)
                    T_rep = bin_t[cand_idx.reshape(-1)]
                    al = exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                    t_feats = precompute_aligned_target_contours(al)
                    del al, P_rep, T_rep
            opt.zero_grad(set_to_none=True)
            if binary_ste:
                soft = torch.sigmoid(var / tau)
                hard = (var > 0).float()
                x = hard + soft - soft.detach()
            else:
                x = var.clamp(0.0, 1.0)
            ocf_rk = diff_ocf_cached_aligned(x, t_feats, K_tot, pad_total=pad_total)
            loss = -(ocf_rk * cand_w).sum(dim=1).sum()
            loss.backward()
            opt.step()
            if not binary_ste:
                with torch.no_grad():
                    var.clamp_(0.0, 1.0)
            sched.step()
        del t_feats
        if binary_ste:
            res = (var.detach() > 0).float().cpu().numpy()
        else:
            res = np.round(var.detach().clamp(0, 1).cpu().numpy() * 255.0) / 255.0
        out[s:e] = res
    kernel_spectrum.cache_clear()
    return out


def eval_with_buckets(
    name: str,
    preds_r: np.ndarray,
    preds_s: np.ndarray,
    gt: np.ndarray,
    mp_r: np.ndarray,
    mp_s: np.ndarray,
    base_r: np.ndarray,
    base_s: np.ndarray,
    device: str = "cuda:0",
):
    sr = official_ocf_score(preds_r.astype(np.float32), gt, device=device, batch_size=256)
    ss = official_ocf_score(preds_s.astype(np.float32), gt, device=device, batch_size=256)
    r_m, s_m = float(sr.mean()), float(ss.mean())
    b_r, b_s = float(base_r.mean()), float(base_s.mean())
    d_all = r_m - b_r
    d_sg = (r_m - s_m) - (b_r - b_s)
    ink = float((preds_r > 0.5).mean())

    buckets = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.40), (0.40, 1.01)]
    b_strs = []
    for lo, hi in buckets:
        mr = (mp_r >= lo) & (mp_r < hi)
        ms = (mp_s >= lo) & (mp_s < hi)
        if mr.sum() == 0:
            continue
        dr = float(sr[mr].mean() - base_r[mr].mean())
        ds = float((sr[mr].mean() - ss[ms].mean()) - (base_r[mr].mean() - base_s[ms].mean())) if ms.sum() else 0.0
        b_strs.append(f"[{lo:.2f},{hi:.2f}) n={mr.sum():3d}: {sr[mr].mean():5.2f}({dr:+5.2f},dSG{ds:+5.2f})")

    # Also maxP-gated oracle: use method only when maxP < th
    best_g = (-1e9, 0.0, 0.0, 0.0)
    for th in (0.05, 0.10, 0.15, 0.25, 0.40, 1.01):
        gr = np.where(mp_r < th, sr, base_r).mean()
        gs = np.where(mp_s < th, ss, base_s).mean()
        if gr > best_g[0]:
            best_g = (float(gr), float(gr - b_r), float((gr - gs) - (b_r - b_s)), th)

    print(
        f"  {name:34s} | ALL: real={r_m:6.3f}({d_all:+6.3f}) null={s_m:6.3f} dSG={r_m-s_m:+6.3f}({d_sg:+6.3f}) ink={ink:.3f}"
        f" | bestGate(th<{best_g[3]:.2f}): {best_g[0]:6.3f}({best_g[1]:+6.3f}, dSG{best_g[2]:+6.3f})",
        flush=True,
    )
    print("      " + " | ".join(b_strs), flush=True)
    return sr, ss


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_sym = load_ocf_matrix(prefer_exact=True)
    inks = bin_pics.mean(axis=(1, 2))
    print(f"Loaded train pics {bin_pics.shape}, ink mean={inks.mean():.4f} [p10={np.percentile(inks,10):.4f}, p50={np.percentile(inks,50):.4f}, p90={np.percentile(inks,90):.4f}]", flush=True)
    print(f"O_sym mean={O_sym.mean():.4f}, row_mean range=[{O_sym.mean(1).min():.3f}, {O_sym.mean(1).max():.3f}]", flush=True)

    rng = np.random.default_rng(101)
    perm_all = rng.permutation(N_CHARS_TRAIN)
    opt_idx = np.sort(perm_all[:512])
    eval_idx = np.sort(perm_all[512:1024])
    T_opt = bin_pics[opt_idx]
    T_eval = bin_pics[eval_idx]

    # =========================================================================
    # PART 1A: EXACT DIRECTED ASYMMETRY & UNIFORM-PRIOR CRISP BINARY CEILING
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 1A: EXACT DIRECTED OCF AUDIT & UNIFORM-PRIOR CRISP BINARY {0,255} CEILING (DISJOINT eval_512)")
    print("=" * 108, flush=True)

    # 1. Exact directed asymmetry audit on 128 x 128 pairs (16,384 pairs x 2 = 32,768 pairs ~18s)
    A_idx = opt_idx[:128]
    B_idx = eval_idx[:128]
    A_rep = np.repeat(bin_pics[A_idx], 128, axis=0)
    B_til = np.tile(bin_pics[B_idx], (128, 1, 1))
    M_ab = official_ocf_score(A_rep, B_til, device=device, batch_size=512).reshape(128, 128)
    M_ba = official_ocf_score(B_til, A_rep, device=device, batch_size=512).reshape(128, 128)
    diff = M_ab - M_ba
    d_ink = inks[A_idx][:, None] - inks[B_idx][None, :]
    r_ink = float(np.corrcoef(diff.ravel(), d_ink.ravel())[0, 1])
    # Compare exact directed row mean vs O_sym row mean on A_idx against B_idx
    O_sub_sym = O_sym[np.ix_(A_idx, B_idx)]
    r_dir_sym = float(np.corrcoef(M_ab.mean(1), O_sub_sym.mean(1))[0, 1])
    print(f"[Asymmetry 128x128] mean(OCF(A,B))={M_ab.mean():.3f} | mean(|diff|)={np.abs(diff).mean():.3f} | std(diff)={diff.std():.3f} | max(|diff|)={np.abs(diff).max():.2f}", flush=True)
    print(f"  corr(OCF(A,B)-OCF(B,A), ink(A)-ink(B)) = {r_ink:+.4f} | corr(dir_rowmean, O_sym_rowmean) = {r_dir_sym:.4f}", flush=True)
    print(f"  top1 dir rowmean={M_ab.mean(1).max():.3f} (ink={inks[A_idx[M_ab.mean(1).argmax()]]:.3f}) vs O_sym rowmean={O_sub_sym.mean(1).max():.3f} (ink={inks[A_idx[O_sub_sym.mean(1).argmax()]]:.3f})", flush=True)

    # 2. Random real char baseline on eval_512
    s_rand = float(official_ocf_score(bin_pics[rng.permutation(eval_idx)], T_eval, device=device, batch_size=256).mean())
    print(f"\n[Uniform-Prior Ceiling on DISJOINT eval_512 (exact official OCF)]", flush=True)
    print(f"  Random real char                  : eval_512 = {s_rand:6.3f}", flush=True)

    # 3. Best real char in 2,748 train bank (O_sym best vs directed best across top-20 O_sym + 20 ink quantiles)
    row_means_sym = O_sym.mean(axis=1)
    best_sym_idx = int(row_means_sym.argmax())
    sc_best_sym_eval = score_single_against_set(bin_pics[best_sym_idx], T_eval, device=device)
    print(f"  Best O_sym real char (idx={best_sym_idx:4d}) : eval_512 = {sc_best_sym_eval:6.3f} (O_sym_mean={row_means_sym[best_sym_idx]:.3f}, ink={inks[best_sym_idx]:.3f})", flush=True)

    top20_sym = np.argsort(row_means_sym)[-20:][::-1]
    ink_ord = np.argsort(inks)
    ink_probes = ink_ord[np.linspace(5, N_CHARS_TRAIN - 6, 20).astype(int)]
    cand_train = np.unique(np.concatenate([top20_sym, ink_probes]))
    cand_opt_sc = [score_single_against_set(bin_pics[i], T_opt[:256], device=device) for i in cand_train]
    best_dir_train_idx = int(cand_train[int(np.argmax(cand_opt_sc))])
    sc_best_dir_train = score_single_against_set(bin_pics[best_dir_train_idx], T_eval, device=device)
    # Also save top-5 real train chars by directed score
    top5_real_idx = cand_train[np.argsort(cand_opt_sc)[-5:][::-1]]
    print(f"  Best O_dir real char (idx={best_dir_train_idx:4d}) : eval_512 = {sc_best_dir_train:6.3f} (opt256={max(cand_opt_sc):.3f}, ink={inks[best_dir_train_idx]:.3f})", flush=True)

    # 4. Expanded real CJK pool (level1_3500 + cjk_broad_unseen_pool low/mid-ink screen)
    best_ext_img, best_ext_meta = None, ("none", -1.0, 0.0)
    p_l1 = CACHE_DIR / "level1_3500_rendered.npz"
    if p_l1.exists():
        with np.load(p_l1, allow_pickle=False) as z:
            ext_imgs = (z["images"] >= 128).astype(np.float32)
            ext_chars = z["chars"] if "chars" in z else np.arange(len(ext_imgs))
        e_inks = ext_imgs.mean(axis=(1, 2))
        # Screen 60 lowest-ink + 60 around p10..p60 ink + 40 highest-ink on opt_128
        e_ord = np.argsort(e_inks)
        scr = np.unique(np.concatenate([e_ord[:40], e_ord[np.linspace(40, len(e_ord) - 1, 100).astype(int)]]))
        scr_sc = [score_single_against_set(ext_imgs[i], T_opt[:128], device=device, bs=128) for i in scr]
        top5_ext = scr[np.argsort(scr_sc)[-5:][::-1]]
        top5_ext_sc = [score_single_against_set(ext_imgs[i], T_opt[:256], device=device) for i in top5_ext]
        bi = int(top5_ext[int(np.argmax(top5_ext_sc))])
        sc_ext_eval = score_single_against_set(ext_imgs[bi], T_eval, device=device)
        best_ext_img = ext_imgs[bi]
        best_ext_meta = (str(ext_chars[bi]), sc_ext_eval, float(e_inks[bi]))
        # Also print low-ink (ink < 0.14) best
        low_m = e_inks[scr] < 0.14
        low_str = ""
        if low_m.any():
            li = int(scr[low_m][int(np.argmax(np.array(scr_sc)[low_m]))])
            sc_low = score_single_against_set(ext_imgs[li], T_eval, device=device)
            low_str = f" | best low-ink(<0.14) '{ext_chars[li]}': {sc_low:.3f} (ink={e_inks[li]:.3f})"
        print(f"  Best Level1-3500 CJK ('{best_ext_meta[0]}')     : eval_512 = {sc_ext_eval:6.3f} (ink={best_ext_meta[2]:.3f}){low_str}", flush=True)

    # 5. Morphological variants (erode, thin/skeleton, dilate) of best_dir_train & best_sym
    base_real = bin_pics[best_dir_train_idx]
    morph_cands = {
        "morph_erode1": binary_erosion(base_real > 0.5).astype(np.float32),
        "morph_skel": zhang_suen_thin(base_real),
        "morph_skel_dil1": binary_dilation(zhang_suen_thin(base_real) > 0.5).astype(np.float32),
        "morph_dilate1": binary_dilation(base_real > 0.5).astype(np.float32),
    }
    best_morph_name, best_morph_sc, best_morph_img = "", -1.0, base_real
    for mn, mi in morph_cands.items():
        if mi.sum() < 5:
            continue
        sc_m = score_single_against_set(mi, T_eval, device=device)
        print(f"  {mn:33s} : eval_512 = {sc_m:6.3f} (ink={mi.mean():.3f})", flush=True)
        if sc_m > best_morph_sc:
            best_morph_name, best_morph_sc, best_morph_img = mn, sc_m, mi

    # 6. Parametric crisp binary geometric patterns
    pats = make_parametric_patterns()
    pat_opt = [(nm, score_single_against_set(im, T_opt[:128], device=device, bs=128), im) for nm, im in pats.items()]
    pat_opt.sort(key=lambda x: x[1], reverse=True)
    print(f"  Top-5 parametric crisp binary patterns (screened on opt128 -> evaluated on DISJOINT eval_512):", flush=True)
    best_pat_name, best_pat_sc, best_pat_img = "", -1.0, None
    for nm, sc128, im in pat_opt[:6]:
        sc_ev = score_single_against_set(im, T_eval, device=device)
        print(f"    {nm:31s} : eval_512 = {sc_ev:6.3f} (opt128={sc128:6.3f}, ink={im.mean():.3f})", flush=True)
        if sc_ev > best_pat_sc:
            best_pat_name, best_pat_sc, best_pat_img = nm, sc_ev, im

    # 7. Direct Crisp Binary {0, 255} STE optimization on opt_512 -> eval on DISJOINT eval_512
    pmean_unif = T_opt.mean(axis=0)
    pmean_unif_bin = (pmean_unif >= np.quantile(pmean_unif, 0.78)).astype(np.float32)
    rand_bin = (rng.random((64, 64)) < 0.25).astype(np.float32)
    rand_bin[:8, :] = 0; rand_bin[56:, :] = 0; rand_bin[:, :8] = 0; rand_bin[:, 56:] = 0

    ste_inits = [
        ("STE_bin(init=best_real)", base_real),
        ("STE_bin(init=best_grid)", best_pat_img),
        ("STE_bin(init=pmean_q22)", pmean_unif_bin),
        ("STE_bin(init=rand_box)", rand_bin),
    ]
    best_ste_img, best_ste_sc, best_ste_name = base_real, sc_best_dir_train, "best_real"
    for nm, init_im in ste_inits:
        opt_im = optimize_uniform_proto(T_opt, init_im, binary_ste=True, n_steps=100, batch_k=48, align_every=10, lr=0.25, device=device, seed=11)
        sc_ev = score_single_against_set(opt_im, T_eval, device=device)
        print(f"  {nm:33s} : eval_512 = {sc_ev:6.3f} (ink={opt_im.mean():.3f})", flush=True)
        if sc_ev > best_ste_sc:
            best_ste_img, best_ste_sc, best_ste_name = opt_im, sc_ev, nm

    # 8. Direct Black-Box Greedy Exact-OCF Flips starting from overall best crisp binary so far
    best_so_far_img = best_ste_img if best_ste_sc >= best_pat_sc else best_pat_img
    greedy_img = greedy_exact_ocf_flip_uniform(best_so_far_img, T_opt, device=device, seed=7)
    sc_greedy_eval = score_single_against_set(greedy_img, T_eval, device=device)
    print(f"  Greedy_exact_OCF_flips (crisp bin): eval_512 = {sc_greedy_eval:6.3f} (ink={greedy_img.mean():.3f})", flush=True)

    # Pick overall best crisp binary universal prototype (selected strictly on opt_512!)
    univ_cands = [
        ("best_dir_real", base_real),
        ("best_pat_" + best_pat_name, best_pat_img),
        (best_ste_name, best_ste_img),
        ("greedy_bin", greedy_img),
    ]
    univ_opt_sc = [score_single_against_set(im, T_opt[:256], device=device) for _, im in univ_cands]
    u_best_i = int(np.argmax(univ_opt_sc))
    univ_best_name, univ_best_img = univ_cands[u_best_i]
    sc_univ_best = score_single_against_set(univ_best_img, T_eval, device=device)
    print(f"  >>> UNIFORM-PRIOR CRISP BINARY WINNER: {univ_best_name} | eval_512 = {sc_univ_best:6.3f} (vs best_real {sc_best_dir_train:6.3f}, delta={sc_univ_best-sc_best_dir_train:+6.3f})", flush=True)

    # 9. Continuous Grayscale Control (amplitude scaling c*bin & continuous Adam)
    print("\n  [Continuous Grayscale Controls on DISJOINT eval_512]", flush=True)
    for c in (0.25, 0.40, 0.55, 0.70, 0.85, 1.00):
        sc_c = score_single_against_set(c * univ_best_img, T_eval, device=device)
        sc_cr = score_single_against_set(c * base_real, T_eval, device=device)
        print(f"    scale c={c:.2f} | c*univ_best={sc_c:6.3f} | c*best_real={sc_cr:6.3f}", flush=True)
    for nm, init_im in [("Cont_Adam(init=univ_best)", univ_best_img), ("Cont_Adam(init=pmean)", pmean_unif / max(pmean_unif.max(), 1e-4))]:
        c_im = optimize_uniform_proto(T_opt, init_im, binary_ste=False, n_steps=100, batch_k=48, align_every=10, lr=0.10, device=device, seed=21)
        sc_ev = score_single_against_set(c_im, T_eval, device=device)
        frac_mid = float(((c_im > 0.05) & (c_im < 0.95)).mean())
        print(f"    {nm:31s} : eval_512 = {sc_ev:6.3f} (mean={c_im.mean():.3f}, frac_gray={frac_mid:.3f})", flush=True)

    # =========================================================================
    # PART 1B: POSTERIOR-CONDITIONED CRISP BINARY SYNTHESIS ON 512 TASK 3 v4 OOF ROWS
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 1B: POSTERIOR-CONDITIONED CRISP BINARY SYNTHESIS ON 512 TASK 3 v4 OOF ROWS (256 m1 s4 + 256 m2 s4)")
    print("=" * 108, flush=True)

    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    rng_sub = np.random.default_rng(2026)
    all_P_mbr_r, all_P_mbr_s = [], []
    all_P_cal_r, all_P_cal_s = [], []
    all_mbr_r, all_mbr_s = [], []
    all_gt = []

    for mouse in ("mice1", "mice2"):
        ll_vf, t_sink = build_v4_t3_oof(mouse, "s4", K_full, device=device)
        P_mbr = sinkhorn_log(ll_vf, temp=t_sink * 0.90, n_iters=40, device=device)
        P_cal = sinkhorn_log(ll_vf, temp=t_sink * 1.00, n_iters=40, device=device)
        mbr = mbr_select(P_mbr, O_sym, device=device)

        # Verify full-2748 baseline matches v4 eval_prod_v3_cv.py!
        full_r = official_ocf_score(bin_pics[mbr], bin_pics, device=device, batch_size=256).mean()
        p_full = np.random.default_rng(12345).permutation(N_CHARS_TRAIN)
        full_s = official_ocf_score(bin_pics[mbr[p_full]], bin_pics, device=device, batch_size=256).mean()
        print(f"  [Verify v4 T3 OOF {mouse} s4 full 2,748]: T_sink={t_sink:.3f} | OCF_mbr={full_r:.3f} | null={full_s:.3f} | dSG={full_r-full_s:+.3f} | Top1={(P_mbr.argmax(1)==np.arange(N_CHARS_TRAIN)).mean()*100:.2f}%", flush=True)

        sl = np.sort(rng_sub.choice(N_CHARS_TRAIN, size=256, replace=False))
        perm = rng_sub.permutation(N_CHARS_TRAIN)[sl]
        all_P_mbr_r.append(P_mbr[sl]); all_P_mbr_s.append(P_mbr[perm])
        all_P_cal_r.append(P_cal[sl]); all_P_cal_s.append(P_cal[perm])
        all_mbr_r.append(mbr[sl]); all_mbr_s.append(mbr[perm])
        all_gt.append(bin_pics[sl])

    P_mbr_r = np.concatenate(all_P_mbr_r, axis=0)
    P_mbr_s = np.concatenate(all_P_mbr_s, axis=0)
    P_cal_r = np.concatenate(all_P_cal_r, axis=0)
    P_cal_s = np.concatenate(all_P_cal_s, axis=0)
    mbr_r = np.concatenate(all_mbr_r, axis=0)
    mbr_s = np.concatenate(all_mbr_s, axis=0)
    gt_512 = np.concatenate(all_gt, axis=0)
    mp_r = P_mbr_r.max(axis=1)
    mp_s = P_mbr_s.max(axis=1)

    print(f"\n  512-row Task 3 v4 subset maxP buckets: <0.05:{(mp_r<0.05).sum()}, 0.05-0.15:{((mp_r>=0.05)&(mp_r<0.15)).sum()}, 0.15-0.40:{((mp_r>=0.15)&(mp_r<0.40)).sum()}, >0.40:{(mp_r>=0.40).sum()}", flush=True)

    # (i) Baseline: 2,748-bank discrete binary MBR (O_sym)
    preds_m0_r = bin_pics[mbr_r]
    preds_m0_s = bin_pics[mbr_s]
    base_r = official_ocf_score(preds_m0_r, gt_512, device=device, batch_size=256)
    base_s = official_ocf_score(preds_m0_s, gt_512, device=device, batch_size=256)
    eval_with_buckets("(i) Baseline O_sym 2748 MBR", preds_m0_r, preds_m0_s, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # Quick universal constant fallback test (zero posterior signal on low-maxP rows)
    univ_r = np.broadcast_to(univ_best_img[None], gt_512.shape).copy()
    eval_with_buckets(f"(i-b) Const {univ_best_name[:20]}", univ_r, univ_r, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # (ii) Exact Directed O_dir Top-K MBR Re-ranking & (iii) Expanded Crisp Binary Bank
    # Build shared exact target samples per row (top-8 exact + 8 stratified tail = 16 targets/row)
    def run_directed_and_expanded(P_eval: np.ndarray, P_sel: np.ndarray, mbr_idx: np.ndarray, seed: int):
        N = len(P_eval)
        r_g = np.random.default_rng(seed)
        # Expected O_sym score for candidate proposal
        with torch.inference_mode():
            exp_sym = (torch.as_tensor(P_sel, device=device) @ torch.as_tensor(O_sym, device=device).T).cpu().numpy()

        # Pre-select top-8 targets + 8 tail targets per row
        top_t_k, tail_t_k = 8, 8
        T_tot = top_t_k + tail_t_k
        tgt_idx = np.zeros((N, T_tot), dtype=np.int32)
        tgt_w = np.zeros((N, T_tot), dtype=np.float32)
        for i in range(N):
            p = P_eval[i].astype(np.float64)
            p = p / max(p.sum(), 1e-12)
            ti = np.argpartition(p, -top_t_k)[-top_t_k:]
            ti = ti[np.argsort(p[ti])[::-1]]
            tw = p[ti]
            p_tail = p.copy()
            p_tail[ti] = 0.0
            tm = p_tail.sum()
            if tm > 1e-6:
                tai = r_g.choice(N_CHARS_TRAIN, size=tail_t_k, replace=True, p=p_tail / tm)
                taw = np.full(tail_t_k, tm / tail_t_k)
            else:
                tai = ti[:tail_t_k]
                taw = np.zeros(tail_t_k)
            tgt_idx[i] = np.concatenate([ti, tai])
            w = np.concatenate([tw, taw])
            tgt_w[i] = (w / max(w.sum(), 1e-12)).astype(np.float32)

        # Build candidate pools per row:
        # Pool_dir: top-6 by O_sym + top-4 by P_sel + top-2 best real dir chars (dedup, <=12)
        # Pool_exp: Pool_dir + [univ_best_img, best_pat_img, eroded(mbr0), skel(mbr0), dilated(mbr0), best_ext_img]
        extra_global = [univ_best_img, best_pat_img]
        if best_ext_img is not None:
            extra_global.append(best_ext_img)

        all_p_list, all_t_list, meta = [], [], []
        for i in range(N):
            c_sym = np.argpartition(exp_sym[i], -6)[-6:]
            c_p = np.argpartition(P_sel[i], -4)[-4:]
            c_ids = []
            for x in np.concatenate([c_sym, c_p, top5_real_idx[:2]]):
                xi = int(x)
                if xi not in c_ids:
                    c_ids.append(xi)
            n_dir = len(c_ids)
            c_imgs = [bin_pics[xi] for xi in c_ids]
            # Add morphological variants of top-1 MBR + universal patterns
            m0 = bin_pics[mbr_idx[i]]
            m_er = binary_erosion(m0 > 0.5).astype(np.float32)
            m_sk = zhang_suen_thin(m0)
            m_dl = binary_dilation(m0 > 0.5).astype(np.float32)
            for ex in [m_er, m_sk, m_dl] + extra_global:
                if ex.sum() >= 5:
                    c_imgs.append(ex)
            n_exp = len(c_imgs)
            meta.append((i, n_dir, n_exp, c_imgs))
            # Stack (n_exp * T_tot) pairs
            t_imgs = bin_pics[tgt_idx[i]]  # (T_tot, 64, 64)
            c_arr = np.stack(c_imgs, axis=0)  # (n_exp, 64, 64)
            all_p_list.append(np.repeat(c_arr, T_tot, axis=0))
            all_t_list.append(np.tile(t_imgs, (n_exp, 1, 1)))

        # Score in clean chunks so peak RAM/VRAM stays tiny
        out_dir = np.zeros((N, 64, 64), dtype=np.float32)
        out_exp = np.zeros((N, 64, 64), dtype=np.float32)
        chunk_rows = 32
        for s in range(0, N, chunk_rows):
            e = min(N, s + chunk_rows)
            P_ch = np.concatenate(all_p_list[s:e], axis=0)
            T_ch = np.concatenate(all_t_list[s:e], axis=0)
            sc_ch = official_ocf_score(P_ch, T_ch, device=device, batch_size=512)
            off = 0
            for i in range(s, e):
                _, n_dir, n_exp, c_imgs = meta[i]
                mat = sc_ch[off:off + n_exp * T_tot].reshape(n_exp, T_tot)
                off += n_exp * T_tot
                exp_vals = mat @ tgt_w[i]
                out_dir[i] = c_imgs[int(np.argmax(exp_vals[:n_dir]))]
                out_exp[i] = c_imgs[int(np.argmax(exp_vals))]
        return out_dir, out_exp

    t_dir = time.time()
    m1_r, m2_r = run_directed_and_expanded(P_cal_r, P_mbr_r, mbr_r, seed=501)
    m1_s, m2_s = run_directed_and_expanded(P_cal_s, P_mbr_s, mbr_s, seed=502)
    print(f"  [Directed & Expanded exact OCF search finished in {time.time()-t_dir:.1f}s]", flush=True)
    eval_with_buckets("(ii) Exact Directed O_dir MBR", m1_r, m1_s, gt_512, mp_r, mp_s, base_r, base_s, device=device)
    eval_with_buckets("(iii) Expanded Crisp Binary Bank", m2_r, m2_s, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # (iv) Posterior-Thresholded & Skeletonized Crisp Binary Consensus (E_P[I] & E_P[contour])
    pm_r = np.einsum("nm,mhw->nhw", P_cal_r, bin_pics)
    pm_s = np.einsum("nm,mhw->nhw", P_cal_s, bin_pics)
    pm_r_norm = pm_r / np.maximum(pm_r.max(axis=(1, 2), keepdims=True), 1e-6)
    pm_s_norm = pm_s / np.maximum(pm_s.max(axis=(1, 2), keepdims=True), 1e-6)

    for th in (0.30, 0.40, 0.50):
        eval_with_buckets(f"(iv-a) pmean_rel >= {th:.2f}", (pm_r_norm >= th).astype(np.float32), (pm_s_norm >= th).astype(np.float32), gt_512, mp_r, mp_s, base_r, base_s, device=device)

    pmean_q22_r = np.zeros_like(pm_r)
    pmean_q22_s = np.zeros_like(pm_s)
    for q in (0.16, 0.22, 0.28):
        qr = (pm_r >= np.quantile(pm_r.reshape(len(pm_r), -1), 1.0 - q, axis=1)[:, None, None]).astype(np.float32)
        qs = (pm_s >= np.quantile(pm_s.reshape(len(pm_s), -1), 1.0 - q, axis=1)[:, None, None]).astype(np.float32)
        if q == 0.22:
            pmean_q22_r, pmean_q22_s = qr, qs
        eval_with_buckets(f"(iv-b) pmean_top_q={q:.2f}", qr, qs, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # Skeletonized crisp binary consensus
    skel_r = np.stack([zhang_suen_thin(x) for x in pmean_q22_r], axis=0)
    skel_s = np.stack([zhang_suen_thin(x) for x in pmean_q22_s], axis=0)
    eval_with_buckets("(iv-c) pmean_q22 skeletonized", skel_r, skel_s, gt_512, mp_r, mp_s, base_r, base_s, device=device)
    skel_d_r = np.stack([binary_dilation(x > 0.5).astype(np.float32) for x in skel_r], axis=0)
    skel_d_s = np.stack([binary_dilation(x > 0.5).astype(np.float32) for x in skel_s], axis=0)
    eval_with_buckets("(iv-d) pmean_q22 skel+dilate1", skel_d_r, skel_d_s, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # Posterior-weighted oriented-contour consensus -> crisp binary
    with torch.no_grad():
        bt = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)
        ce = fast_directional_fields(bt, 1.5).square().sum(dim=1).sqrt().cpu().numpy()  # (2748, 64, 64)
    pc_r = np.einsum("nm,mhw->nhw", P_cal_r, ce)
    pc_s = np.einsum("nm,mhw->nhw", P_cal_s, ce)
    for q in (0.18, 0.24):
        cr = (pc_r >= np.quantile(pc_r.reshape(len(pc_r), -1), 1.0 - q, axis=1)[:, None, None]).astype(np.float32)
        cs = (pc_s >= np.quantile(pc_s.reshape(len(pc_s), -1), 1.0 - q, axis=1)[:, None, None]).astype(np.float32)
        eval_with_buckets(f"(iv-e) pcontour_top_q={q:.2f}", cr, cs, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # (v) Direct Crisp Binary {0, 255} STE Optimization
    for lbl, ir, is_ in [
        ("(v-a) BinarySTE (init=MBR)", preds_m0_r, preds_m0_s),
        ("(v-b) BinarySTE (init=pmean_q22)", pmean_q22_r, pmean_q22_s),
        ("(v-c) BinarySTE (init=univ_best)", univ_r, univ_r),
    ]:
        t_o = time.time()
        or_ = run_batch_ste_binary_opt(P_cal_r, ir, bin_pics, binary_ste=True, top_k=12, tail_k=8, n_steps=30, align_every=10, lr=0.25, batch_rows=16, device=device, seed=601)
        os_ = run_batch_ste_binary_opt(P_cal_s, is_, bin_pics, binary_ste=True, top_k=12, tail_k=8, n_steps=30, align_every=10, lr=0.25, batch_rows=16, device=device, seed=602)
        print(f"    [{lbl} ran in {time.time()-t_o:.1f}s]", flush=True)
        eval_with_buckets(lbl, or_, os_, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # (vi) Continuous Grayscale Controls (amplitude scaling & continuous Adam)
    for c in (0.60, 0.75, 0.85):
        eval_with_buckets(f"(vi-a) Scale {c:.2f} * MBR", c * preds_m0_r, c * preds_m0_s, gt_512, mp_r, mp_s, base_r, base_s, device=device)
    t_c = time.time()
    cr_adam = run_batch_ste_binary_opt(P_cal_r, pm_r_norm, bin_pics, binary_ste=False, top_k=12, tail_k=8, n_steps=30, align_every=10, lr=0.14, batch_rows=16, device=device, seed=701)
    cs_adam = run_batch_ste_binary_opt(P_cal_s, pm_s_norm, bin_pics, binary_ste=False, top_k=12, tail_k=8, n_steps=30, align_every=10, lr=0.14, batch_rows=16, device=device, seed=702)
    print(f"    [(vi-b) ContAdam ran in {time.time()-t_c:.1f}s]", flush=True)
    eval_with_buckets("(vi-b) ContAdam (init=pmean)", cr_adam, cs_adam, gt_512, mp_r, mp_s, base_r, base_s, device=device)

    # =========================================================================
    # PART 1C: QUICK TASK 2 UNCERTAIN-ROW VERIFICATION (mice2 s4, N=256)
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 1C: TASK 2 PRE-EM UNCERTAIN-ROW CHECK (mice2 s4, N=256)")
    print("=" * 108, flush=True)
    ll_t2, t_t2 = build_v4_t2_oof("mice2", "s4", device=device)
    P_t2_mbr = sinkhorn_log(ll_t2, temp=t_t2 * 0.65, n_iters=40, device=device)
    P_t2_cal = sinkhorn_log(ll_t2, temp=t_t2 * 1.00, n_iters=40, device=device)
    mbr_t2 = mbr_select(P_t2_mbr, O_sym, device=device)
    sl2 = np.sort(rng_sub.choice(N_CHARS_TRAIN, size=256, replace=False))
    perm2 = rng_sub.permutation(N_CHARS_TRAIN)[sl2]
    gt2 = bin_pics[sl2]
    mp2_r = P_t2_mbr[sl2].max(axis=1)
    mp2_s = P_t2_mbr[perm2].max(axis=1)
    b2_r = official_ocf_score(bin_pics[mbr_t2[sl2]], gt2, device=device, batch_size=256)
    b2_s = official_ocf_score(bin_pics[mbr_t2[perm2]], gt2, device=device, batch_size=256)
    eval_with_buckets("T2 Baseline O_sym 2748 MBR", bin_pics[mbr_t2[sl2]], bin_pics[mbr_t2[perm2]], gt2, mp2_r, mp2_s, b2_r, b2_s, device=device)
    t2_d_r, t2_e_r = run_directed_and_expanded(P_t2_cal[sl2], P_t2_mbr[sl2], mbr_t2[sl2], seed=801)
    t2_d_s, t2_e_s = run_directed_and_expanded(P_t2_cal[perm2], P_t2_mbr[perm2], mbr_t2[perm2], seed=802)
    eval_with_buckets("T2 Exact Directed O_dir MBR", t2_d_r, t2_d_s, gt2, mp2_r, mp2_s, b2_r, b2_s, device=device)
    eval_with_buckets("T2 Expanded Crisp Binary Bank", t2_e_r, t2_e_s, gt2, mp2_r, mp2_s, b2_r, b2_s, device=device)
    t2_ste_r = run_batch_ste_binary_opt(P_t2_cal[sl2], bin_pics[mbr_t2[sl2]], bin_pics, binary_ste=True, top_k=12, tail_k=8, n_steps=30, align_every=10, lr=0.25, batch_rows=16, device=device, seed=803)
    t2_ste_s = run_batch_ste_binary_opt(P_t2_cal[perm2], bin_pics[mbr_t2[perm2]], bin_pics, binary_ste=True, top_k=12, tail_k=8, n_steps=30, align_every=10, lr=0.25, batch_rows=16, device=device, seed=804)
    eval_with_buckets("T2 BinarySTE (init=MBR)", t2_ste_r, t2_ste_s, gt2, mp2_r, mp2_s, b2_r, b2_s, device=device)

    print(f"\nPROBE 1 DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
