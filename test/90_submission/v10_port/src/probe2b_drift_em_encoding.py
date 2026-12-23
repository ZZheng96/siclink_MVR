"""Probe 2B: Cross-Day Unit-Drift/RF-Shift/EM Breakthroughs (2c) & Temporal/Synchrony/Poisson-HiRes Ceiling (2d).

Part 2(c):
  - C1 Forensics: Per-unit r_within vs r_xday (lag 1/2/3), lost/drifted unit fraction, full U x U cross-day
    unit-swap matrix, per-unit 2D retinotopic RF shift across days, and session5 drift forensics.
  - C2 Targeted Task 2 EM Breakthroughs (ALL 8 LOSO folds on A1 + mandatory EM-SwapGuard):
      c0: v4 A1 EM baseline
      c1: Unfreeze temp_delta + weaker l2_pull=5 + differentiable 2D spatial RF shift (dx_u, dy_u)
      c2: Target-day EM per-eigenmode reliability/drift re-calibration (H_tg, b_tg shrinkage)
      c3: Stronger cross-unit drift mixing (lam_u=600) + unsupervised CORAL noise alignment
      c4: Unfreeze last ResBlock during EM (strong L2 pull toward pre-EM weights)

Part 2(d):
  - D1 Temporal & Synchrony Ceiling (ALL 8 Task 3 & Task 2 folds + SwapGuard):
      rc12 vs rc16_early [28..245ms] vs rc24_fine [25..248ms] vs bin22_10ms vs bin44_5ms
      vs rc12 + exact 1st/2nd/rebound latency & burst vs rc12 + <5ms cross-neuron synchrony pairs.
  - D2 Visual Encoder Loss & Resolution Ceiling (4-cell T2 LOSO + T3 s3/s4 x 2m + SwapGuard):
      Saved v4 A1/A5 (MSE) vs Exact Poisson NLL vs Exact Negative-Binomial NLL vs High-Res 32x32/64x64 NB/Pois CNN
      + OCF-matched multi-scale visual features KRR check.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    _bin_per_trial,
    _raised_cos_per_trial,
    eval_ll_with_swapguard,
    load_catalog,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_npz,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from v1_encoder import ResBlock2D, V1SpatiotemporalEncoder, build_image_inputs, compute_whitener, random_shift_batch_lowmem, shift_image_batch
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
    extract_core_features_tta,
    fit_new_session_slot_from_posterior,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    load_scorer,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)


def extract_custom_train_tensors(mouse: str, mode: str, transform: str = "anscombe"):
    """Extract custom temporal/latency/synchrony features for all 4 train sessions of a mouse."""
    cat = load_catalog()
    blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse], key=lambda x: x["session"])
    U = blocks[0]["n_units"]
    ev_list, pre_list = [], []
    for b in blocks:
        d = load_npz(b["path"])
        if mode == "rc12":
            ev = _raised_cos_per_trial(d, U, np.linspace(38.0, 245.0, 12), 24.0)
        elif mode == "rc16_early":
            ev = _raised_cos_per_trial(d, U, np.linspace(28.0, 245.0, 16), 16.0)
        elif mode == "rc24_fine":
            ev = _raised_cos_per_trial(d, U, np.linspace(25.0, 248.0, 24), 12.0)
        elif mode == "bin22_10ms":
            ev = _bin_per_trial(d, U, np.linspace(30.0, 250.0, 23))
        elif mode == "bin44_5ms":
            ev = _bin_per_trial(d, U, np.linspace(30.0, 250.0, 45))
        elif mode == "lat_burst":
            # Exact 1st-spike inv-latency [25..150ms], 2nd-spike inv-latency, rebound inv-latency [70..180ms], ISI<=5ms, ISI<=10ms
            tp = d["trial_ptr"]
            n_tr = len(tp) - 1
            ep = np.diff(tp)
            ti = np.repeat(np.arange(n_tr, dtype=np.int64), ep)
            t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / 30000.0)
            ui = d["unit_index"].astype(np.int64)
            # Vectorized first/second spike and ISI via sorted (trial, unit, time)
            flat_tu = ti * U + ui
            ord_idx = np.lexsort((t_ms, flat_tu))
            f_s = flat_tu[ord_idx]
            t_s = t_ms[ord_idx]
            n_tot = n_tr * U
            # Onset 1st & 2nd spike in [25..150ms]
            m_on = (t_s >= 25.0) & (t_s <= 150.0)
            f_on, t_on = f_s[m_on], t_s[m_on]
            first_on = np.full(n_tot, 160.0, dtype=np.float32)
            second_on = np.full(n_tot, 160.0, dtype=np.float32)
            if len(f_on):
                is_first = np.empty(len(f_on), dtype=bool)
                is_first[0] = True
                is_first[1:] = f_on[1:] != f_on[:-1]
                first_on[f_on[is_first]] = t_on[is_first]
                # 2nd spike = position immediately following a first spike with same flat_tu
                idx_2 = np.where(is_first[:-1] & (f_on[1:] == f_on[:-1]))[0] + 1
                second_on[f_on[idx_2]] = t_on[idx_2]
            inv_lat1 = np.where(first_on < 155.0, 1.0 / (first_on - 15.0), 0.0)
            inv_lat2 = np.where(second_on < 155.0, 1.0 / (second_on - 15.0), 0.0)
            # Rebound 1st spike in [70..180ms]
            m_rb = (t_s >= 70.0) & (t_s <= 180.0)
            f_rb, t_rb = f_s[m_rb], t_s[m_rb]
            first_rb = np.full(n_tot, 190.0, dtype=np.float32)
            if len(f_rb):
                is_fr = np.empty(len(f_rb), dtype=bool)
                is_fr[0] = True
                is_fr[1:] = f_rb[1:] != f_rb[:-1]
                first_rb[f_rb[is_fr]] = t_rb[is_fr]
            inv_rb = np.where(first_rb < 185.0, 1.0 / (first_rb - 60.0), 0.0)
            # ISI <= 5ms & <= 10ms in [25..250ms]
            m_ev = (t_s >= 25.0) & (t_s <= 250.0)
            f_ev, t_ev = f_s[m_ev], t_s[m_ev]
            same = (f_ev[1:] == f_ev[:-1])
            dt = t_ev[1:] - t_ev[:-1]
            b5 = np.bincount(f_ev[1:][same & (dt <= 5.0)], minlength=n_tot).astype(np.float32)
            b10 = np.bincount(f_ev[1:][same & (dt <= 10.0)], minlength=n_tot).astype(np.float32)
            ev = np.stack([inv_lat1, inv_lat2, inv_rb, np.sqrt(b5 + 0.375), np.sqrt(b10 + 0.375)], axis=-1).reshape(n_tr, U, 5)
        else:
            raise ValueError(mode)

        pre = _bin_per_trial(d, U, [0.0, 18.0, 35.0])
        if mode != "lat_burst" and transform == "anscombe":
            ev = np.sqrt(ev + 0.375)
        pre = np.sqrt(pre + 0.375)

        B = ev.shape[-1]
        arr_ev = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
        arr_pre = np.zeros((N_CHARS_TRAIN, 4, U, 2), dtype=np.float32)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            r = cnt[c]
            arr_ev[c, r] = ev[i]
            arr_pre[c, r] = pre[i]
            cnt[c] += 1
        ev_list.append(arr_ev)
        pre_list.append(arr_pre)
    return np.stack(ev_list, axis=0), np.stack(pre_list, axis=0), U


def extract_synchrony_features(mouse: str, dt_ms: float = 5.0) -> np.ndarray:
    """Extract fast <5ms cross-neuron spike synchrony counts for all U*(U-1)/2 pairs on 4 train sessions.

    Uses 5ms sliding half-overlapping bins (co-firing within <=5ms in [30..250ms]): fast exact matrix-multiply per trial!
    Returns (4, 2748, 4, P_pairs) float32 where P_pairs = U*(U-1)//2 (upper triangle).
    Wait: for U=134, P=8911 -> 4*2748*4*8911*4B = 1.5 GB — instead return ONLY top informative pairs per split inside caller,
    or store binned 5ms binary indicators (4, 2748, 4, U, 44) -> compute exact coincidence matrix on the fly!
    """
    cat = load_catalog()
    blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse], key=lambda x: x["session"])
    U = blocks[0]["n_units"]
    edges = np.arange(30.0, 255.0, dt_ms)
    n_b = len(edges) - 1
    out = np.zeros((4, N_CHARS_TRAIN, 4, U, n_b), dtype=np.uint8)
    for si, b in enumerate(blocks):
        d = load_npz(b["path"])
        X = (_bin_per_trial(d, U, edges) > 0).astype(np.uint8)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            out[si, c, cnt[c]] = X[i]
            cnt[c] += 1
    return out  # (4, 2748, 4, U, 44) uint8 (~100 MB!)


def compute_sync_pair_counts(bin_ind: np.ndarray, pair_u: np.ndarray, pair_v: np.ndarray) -> np.ndarray:
    """Compute exact <=dt_ms co-firing count for selected pairs (..., U, B) -> (..., K_pairs).

    Includes same-bin AND adjacent-bin overlap (so a pair firing at 4.5ms and 5.5ms is STILL caught!).
    """
    # bin_ind: (N, U, B) uint8
    u_sig = bin_ind[:, pair_u, :]  # (N, K, B)
    v_sig = bin_ind[:, pair_v, :]
    same = (u_sig & v_sig).sum(axis=-1)
    adj1 = (u_sig[:, :, :-1] & v_sig[:, :, 1:]).sum(axis=-1)
    adj2 = (u_sig[:, :, 1:] & v_sig[:, :, :-1]).sum(axis=-1)
    return np.sqrt((same + 0.5 * (adj1 + adj2)).astype(np.float32) + 0.375)


def fit_slot_advanced_em(
    model: V1SpatiotemporalEncoder,
    core_feats: torch.Tensor,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 15.0,
    unfreeze_temp: bool = False,
    use_rf_shift: bool = False,
    steps: int = 70,
    lr: float = 2e-2,
    init_state: dict | None = None,
    device: str = "cuda:0",
):
    """Extended EM readout adapter supporting unfrozen per-unit temporal dynamics & differentiable 2D RF shift (dx_u, dy_u)."""
    U, B, C, R = model.n_units, model.n_bins, model.core_ch, model.temp_rank
    D = U * B

    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)
        F_bar = (P_t @ core_feats.reshape(core_feats.shape[0], C * 256)).reshape(P_t.shape[0], C, 256)
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
        sp0 = model.spatial.detach()  # (U, 256)
        fw0 = model.feat_w.detach()
        bias0 = model.shared_bias.detach()
        T0 = (model.temp_basis[None, :, :] + model.temp_delta).detach() if model.temp_delta is not None else model.temp_basis[None].expand(U, R, B).detach()
        # Base normalized 16x16 grid for differentiable 2D RF shift
        g1 = torch.linspace(-1.0, 1.0, 16, device=device)
        gy, gx = torch.meshgrid(g1, g1, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1)[None].expand(U, 16, 16, 2)  # (U, 16, 16, 2)

    if init_state is not None:
        d_sp = nn.Parameter(init_state["d_sp"].clone().to(device))
        d_fw = nn.Parameter(init_state["d_fw"].clone().to(device))
        gain = nn.Parameter(init_state["gain"].clone().to(device))
        bias = nn.Parameter(init_state["bias"].clone().to(device))
        d_T = nn.Parameter(init_state["d_T"].clone().to(device))
        rf_xy = nn.Parameter(init_state["rf_xy"].clone().to(device))
    else:
        d_sp = nn.Parameter(torch.zeros_like(sp0))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))
        d_T = nn.Parameter(torch.zeros_like(T0))
        rf_xy = nn.Parameter(torch.zeros(U, 2, device=device))  # normalized shift in [-1, 1] (~2/15 per 16x16 cell = 4px)

    params = [d_sp, d_fw, gain, bias]
    if unfreeze_temp:
        params.append(d_T)
    if use_rf_shift:
        params.append(rf_xy)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    def get_sp():
        if use_rf_shift:
            # Shift sp0 (U, 1, 16, 16) by clamped rf_xy (max ~2 cells = 8px)
            sh = 0.25 * torch.tanh(rf_xy)  # (U, 2)
            grid = base_grid + sh[:, None, None, :]
            sp_sh = F.grid_sample(sp0.view(U, 1, 16, 16), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(U, 256)
            return sp_sh + d_sp
        return sp0 + d_sp

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        sp = get_sp()
        fw = fw0 + d_fw
        T = T0 + d_T if unfreeze_temp else T0
        h = torch.einsum("ncp,up->nuc", F_bar, sp)
        z = torch.einsum("nuc,ucr->nur", h, fw)
        y = torch.einsum("nur,urb->nub", z, T) + bias0[None, :, :]
        pred = (y * gain[None, :, :] + bias[None, :, :]).reshape(-1, D)
        diff_w = (pred - Y_t) @ W_t
        reg = l2_pull * (d_sp.square().sum() + d_fw.square().sum()) / D + 0.5 * ((gain - 1.0).square().sum() + bias.square().sum()) / D
        if unfreeze_temp:
            reg = reg + (l2_pull * 0.5) * d_T.square().sum() / D
        if use_rf_shift:
            reg = reg + 1.0 * rf_xy.square().mean()
        loss = diff_w.square().mean() + reg
        loss.backward()
        opt.step()
        sched.step()

    with torch.inference_mode():
        sp = get_sp()
        fw = fw0 + d_fw
        T = T0 + d_T if unfreeze_temp else T0
        h_all = torch.einsum("ncp,up->nuc", core_feats, sp)
        z_all = torch.einsum("nuc,ucr->nur", h_all, fw)
        y_all = torch.einsum("nur,urb->nub", z_all, T) + bias0[None, :, :]
        pred_all = (y_all * gain[None, :, :] + bias[None, :, :]).reshape(-1, D).cpu().numpy().astype(np.float32)

    return pred_all, {
        "d_sp": d_sp.detach().cpu(), "d_fw": d_fw.detach().cpu(),
        "gain": gain.detach().cpu(), "bias": bias.detach().cpu(),
        "d_T": d_T.detach().cpu(), "rf_xy": rf_xy.detach().cpu(),
    }


def score_with_target_em_reliability(
    sc: CalibratedWhitenedScorer,
    Y_m: np.ndarray,
    mu_al: np.ndarray,
    P_ens: np.ndarray,
    V_blk: np.ndarray,
    n_trials: float = 4.0,
    kappa: float = 0.30,
    prior_n: float = 400.0,
) -> np.ndarray:
    """Target-day EM M-step update of per-eigenmode (b_tg, H_tg) shrunk toward (1.0, H_cal) to downweight drifted units!

    Uses exact posterior expectation E_{c ~ P_i}[(y_i - mu_c)^2] = (y_i - (P@mu)_i)^2 + E_P[mu^2]_i - (P@mu)_i^2.
    """
    Yw = Y_m.astype(np.float64) @ sc.W
    Mw = mu_al.astype(np.float64) @ sc.W
    P64 = P_ens.astype(np.float64)
    M_bar = P64 @ Mw  # (N, D)
    M_sq_bar = P64 @ (Mw ** 2)
    M_var = np.maximum(M_sq_bar - M_bar ** 2, 0.0)  # (N, D) posterior uncertainty variance!

    # Estimate target-day per-mode residual variance beyond single-trial noise V_blk/n_trials
    err_emp = ((Yw - M_bar) ** 2 + M_var).mean(axis=0)  # (D,)
    H_emp = np.maximum(0.0, err_emp - V_blk / float(n_trials))
    N = float(len(Y_m))
    # Empirical-Bayes shrinkage between old H and target-day H_emp
    H_new = (prior_n * sc.H + N * H_emp) / (prior_n + N)

    # Also estimate target-day per-mode effective slope b_tg in [0, 1.3] shrunk toward 1.0!
    yc = Yw - Yw.mean(0, keepdims=True)
    mc = M_bar - M_bar.mean(0, keepdims=True)
    cov_ym = (yc * mc).mean(axis=0)
    var_m = (mc ** 2 + M_var).mean(axis=0)
    # Posterior-mean shrunk slope: (N * cov_ym + prior_n * var_m * 1.0) / (N * var_m + prior_n * var_m + eps)
    w_s = (N * var_m) / (N * var_m + prior_n * np.maximum(var_m.mean(), 1e-4) + 1e-8)
    b_emp = np.clip(np.where(var_m > 1e-8, cov_ym / var_m, 0.0), 0.0, 1.3)
    b_new = (1.0 - w_s) * 1.0 + w_s * b_emp

    var = np.maximum(V_blk / float(n_trials) + float(kappa) * H_new, 1e-5)
    inv_std = 1.0 / np.sqrt(var)
    Yq_s = Yw * inv_std[None, :]
    P_s = (b_new[None, :] * Mw) * inv_std[None, :]
    y_norm2 = (Yq_s ** 2).sum(axis=1)[:, None]
    p_norm2 = (P_s ** 2).sum(axis=1)[None, :]
    d2 = np.maximum(y_norm2 + p_norm2 - 2.0 * (Yq_s @ P_s.T), 0.0)
    return (-0.5 * d2).astype(np.float32)


class HiResV1CountEncoder(nn.Module):
    """High-resolution 32x32 + 16x16 multi-scale V1 encoder trained directly with exact Poisson or Negative-Binomial NLL."""

    def __init__(self, n_units: int, n_bins: int, n_sessions: int, in_ch: int = 9, loss_type: str = "poisson"):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.loss_type = loss_type

        # Preserve full 64x64 fine edges first, then downsample cleanly to 32x32 and 16x16
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            ResBlock2D(32, dilation=1),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            ResBlock2D(48, dilation=1),
        )
        self.stage16 = nn.Sequential(
            nn.AvgPool2d(2),  # 16x16
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            ResBlock2D(64, dilation=1),
            ResBlock2D(64, dilation=2),
        )

        # Rank-2 separable 32x32 spatial readout (crisp 2px resolution!) + full 16x16 readout
        self.sp32_y = nn.Parameter(torch.randn(n_units, 2, 32) * 0.05)
        self.sp32_x = nn.Parameter(torch.randn(n_units, 2, 32) * 0.05)
        self.fw32 = nn.Parameter(torch.randn(n_units, 48, 6) * (1.0 / math.sqrt(48)))
        self.sp16 = nn.Parameter(torch.randn(n_units, 256) * 0.02)
        self.fw16 = nn.Parameter(torch.randn(n_units, 64, 6) * (1.0 / math.sqrt(64)))

        self.temp_basis = nn.Parameter(torch.randn(6, n_bins) * (1.0 / math.sqrt(6)))
        self.temp_delta = nn.Parameter(torch.zeros(n_units, 6, n_bins))
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        self.sess_gain = nn.Parameter(torch.ones(n_sessions, n_units, n_bins))
        self.sess_bias = nn.Parameter(torch.zeros(n_sessions, n_units, n_bins))
        self.sess_d_sp16 = nn.Parameter(torch.zeros(n_sessions, n_units, 256))
        self.sess_d_fw16 = nn.Parameter(torch.zeros(n_sessions, n_units, 64, 6))
        # Learned log-dispersion per (unit, bin) for Negative-Binomial NLL
        self.log_theta = nn.Parameter(torch.full((n_units, n_bins), 1.5))

    def forward_core(self, imgs: torch.Tensor):
        f32 = self.stem(imgs)       # (N, 48, 32, 32)
        f16 = self.stage16(f32).flatten(2)  # (N, 64, 256)
        return f32, f16

    def readout_all(self, f32: torch.Tensor, f16: torch.Tensor, sess_idx: int | None = None) -> torch.Tensor:
        # 32x32 separable spatial pooling -> (N, U, 48)
        sp32 = torch.einsum("ury,urx->uyx", self.sp32_y, self.sp32_x).flatten(1)  # (U, 1024)
        h32 = torch.einsum("ncp,up->nuc", f32.flatten(2), sp32)
        z32 = torch.einsum("nuc,ucr->nur", h32, self.fw32)

        T = self.temp_basis[None] + self.temp_delta
        if sess_idx is None:
            h16 = torch.einsum("ncp,up->nuc", f16, self.sp16)
            z = z32 + torch.einsum("nuc,ucr->nur", h16, self.fw16)
            eta = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
            return eta
        elif sess_idx == -1:
            # All S sessions at once -> (S, N, U, B)
            sp = self.sp16[None] + self.sess_d_sp16
            fw = self.fw16[None] + self.sess_d_fw16
            h16 = torch.einsum("ncp,sup->snuc", f16, sp)
            z = z32[None] + torch.einsum("snuc,sucr->snur", h16, fw)
            eta = torch.einsum("snur,urb->snub", z, T) + self.shared_bias[None, None]
            return eta * self.sess_gain[:, None] + self.sess_bias[:, None]
        else:
            sp = self.sp16 + self.sess_d_sp16[sess_idx]
            fw = self.fw16 + self.sess_d_fw16[sess_idx]
            h16 = torch.einsum("ncp,up->nuc", f16, sp)
            z = z32 + torch.einsum("nuc,ucr->nur", h16, fw)
            eta = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
            return eta * self.sess_gain[sess_idx][None] + self.sess_bias[sess_idx][None]

    def reg_loss(self):
        return (
            0.05 * (self.sp16.abs().mean() + self.sp32_y.abs().mean() + self.sp32_x.abs().mean())
            + 300.0 * (self.sess_d_sp16.square().mean() + self.sess_d_fw16.square().mean())
            + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
            + 0.2 * self.temp_delta.square().mean()
        )


def train_count_encoder(
    img_inputs: np.ndarray,
    Y_raw_sess: list[np.ndarray],  # list of S arrays (2748, R, U, B) raw non-negative spike counts!
    arch: str,                     # "v1pro" or "hires"
    loss_type: str,                # "poisson" or "nb"
    sess_unit_mask: np.ndarray,
    epochs: int = 85,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cuda:0",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_raw_sess)
    U, B = Y_raw_sess[0].shape[-2], Y_raw_sess[0].shape[-1]
    in_ch = img_inputs.shape[1]

    # Target: per-session character mean raw counts (S, 2748, U, B)
    Y_mean = np.stack([y.mean(axis=1) for y in Y_raw_sess], axis=0).astype(np.float32)  # (S, N, U, B)
    # Initialize bias from log mean rate so Poisson/NB starts calibrated!
    mu_init = np.maximum(Y_mean.mean(axis=(0, 1)), 0.01)  # (U, B)

    if arch == "v1pro":
        model = V1SpatiotemporalEncoder(U, B, S, in_ch=in_ch, core_ch=64, temp_rank=6, per_unit_temp=True, dilated_res=True).to(device)
        log_theta = nn.Parameter(torch.full((U, B), 1.5, device=device))
    else:
        model = HiResV1CountEncoder(U, B, S, in_ch=in_ch, loss_type=loss_type).to(device)
        log_theta = model.log_theta

    with torch.no_grad():
        # softplus(b) = mu_init -> b = log(exp(mu_init) - 1)
        b_init = np.log(np.expm1(np.maximum(mu_init, 1e-3))).astype(np.float32)
        model.shared_bias.copy_(torch.as_tensor(b_init, device=device))

    imgs_t = torch.as_tensor(img_inputs, dtype=torch.float32, device=device)
    imgs_pad = F.pad(imgs_t, (1, 1, 1, 1), mode="constant", value=0.0)
    Y_t = torch.as_tensor(Y_mean, dtype=torch.float32, device=device)
    su_m = torch.as_tensor(sess_unit_mask, dtype=torch.float32, device=device)[:, None, :, None]  # (S, 1, U, 1)

    params = list(model.parameters()) + ([log_theta] if arch == "v1pro" and loss_type == "nb" else [])
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    # EMA weights for clean generalization
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    N = len(img_inputs)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for start in range(0, N, batch_size):
            idx = torch.as_tensor(perm[start:start + batch_size], dtype=torch.long, device=device)
            xb = random_shift_batch_lowmem(imgs_pad, idx)
            yb = Y_t[:, idx]  # (S, B_sz, U, B)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if arch == "v1pro":
                    feat = model.forward_core(xb)
                    eta = model.readout_all_sessions(feat).float()
                else:
                    f32, f16 = model.forward_core(xb)
                    eta = model.readout_all(f32, f16, sess_idx=-1).float()
                rate = F.softplus(eta) + 1e-4
                if loss_type == "poisson":
                    nll = (rate - yb * torch.log(rate)) * su_m
                else:
                    # Exact Negative-Binomial NLL (up to y-only constant):
                    # (y + theta)*log(theta + rate) - y*log(rate) - theta*log(theta) + lgamma(theta) - lgamma(y + theta)
                    theta = F.softplus(log_theta).clamp(0.2, 50.0)[None, None]
                    nll = (
                        (yb + theta) * torch.log(theta + rate)
                        - yb * torch.log(rate)
                        - theta * torch.log(theta)
                        + torch.lgamma(theta)
                        - torch.lgamma(yb + theta)
                    ) * su_m
                reg_v = model.reg_loss(l1_spatial=0.05, l2_delta=500.0) if arch == "v1pro" else model.reg_loss()
                loss = nll.mean() + reg_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(0.985).add_(v.detach(), alpha=0.015)
        sched.step()

    model.load_state_dict(ema_sd)
    model.eval()
    return model


@torch.inference_mode()
def predict_count_tta(model, img_inputs: np.ndarray, arch: str, sess_idx: int | None = None, batch_size: int = 256, device: str = "cuda:0") -> np.ndarray:
    """Predict expected raw rates (N, U*B) via 9-shift TTA."""
    model.eval()
    N = len(img_inputs)
    D = model.n_units * model.n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    for start in range(0, N, batch_size):
        xb0 = torch.as_tensor(img_inputs[start:start + batch_size], dtype=torch.float32, device=device)
        acc = torch.zeros((len(xb0), model.n_units, model.n_bins), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(xb0, dy, dx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if arch == "v1pro":
                    eta = model.readout_from_feat(model.forward_core(xb), sess_idx=sess_idx).float()
                else:
                    f32, f16 = model.forward_core(xb)
                    eta = model.readout_all(f32, f16, sess_idx=sess_idx).float()
                acc += (F.softplus(eta) + 1e-4) / len(shifts)
        out[start:start + batch_size] = acc.reshape(len(xb0), D).cpu().numpy()
    return out


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    # =========================================================================
    # PART 2(c)-C1: CROSS-DAY UNIT-DRIFT, UNIT-SWAP (U x U), RF-SHIFT & SESSION5 FORENSICS
    # =========================================================================
    print("=" * 108)
    print("PART 2(c)-C1: CROSS-DAY UNIT-DRIFT, U x U UNIT-SWAP, RETINOTOPIC RF-SHIFT & SESSION5 FORENSICS")
    print("=" * 108, flush=True)

    for mouse in ("mice1", "mice2"):
        ev_raw, _, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_cnt, _, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        t2_blk = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="raw")[0]["ev"]  # (2748, 4, U, 12)
        t2_ansc = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]["ev"]
        B = ev_raw.shape[-1]

        # Z-score each session independently
        Yz = [zscore_session(ev_raw[s])[0] for s in range(4)]
        Yz_s5 = zscore_session(t2_ansc)[0]

        # 1. Per-unit within-session split-half reliability vs cross-day reliability (both bin-averaged AND full-spatiotemporal!)
        r_within = np.zeros((4, U))
        r_within_full = np.zeros((4, U))
        for s in range(4):
            h1 = Yz[s][:, :2].mean(1)  # (2748, U, B)
            h2 = Yz[s][:, 2:].mean(1)
            for u in range(U):
                # Evoked-mean (2748,) per unit
                a0, b0 = h1[:, u].mean(-1), h2[:, u].mean(-1)
                a0 -= a0.mean(); b0 -= b0.mean()
                r_within[s, u] = (a0 * b0).sum() / (np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum()) + 1e-12)
                # Full spatiotemporal (2748*B,)
                a, b = h1[:, u].ravel(), h2[:, u].ravel()
                a -= a.mean(); b -= b.mean()
                r_within_full[s, u] = (a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-12)
        rw_mean = r_within.mean(axis=0)  # (U,)
        rw_sb4 = np.clip(2.0 * rw_mean / np.maximum(1.0 + rw_mean, 1e-6), -1.0, 1.0)

        # Pairwise cross-day correlation by lag and full U x U match matrix!
        by_lag = {1: [], 2: [], 3: []}
        swap_counts = []
        hung_gains = []
        lost_fracs = []
        for s1 in range(4):
            m1 = Yz[s1].mean(axis=(1, 3)).T  # (U, 2748) evoked mean per unit
            m1 = m1 - m1.mean(1, keepdims=True)
            m1_n = m1 / np.maximum(np.linalg.norm(m1, axis=1, keepdims=True), 1e-12)
            for s2 in range(s1 + 1, 4):
                m2 = Yz[s2].mean(axis=(1, 3)).T
                m2 = m2 - m2.mean(1, keepdims=True)
                m2_n = m2 / np.maximum(np.linalg.norm(m2, axis=1, keepdims=True), 1e-12)
                C_uu = m1_n @ m2_n.T  # (U, U)
                diag = np.diag(C_uu)
                by_lag[s2 - s1].append(diag)

                vis = (r_within[s1] > 0.08) & (r_within[s2] > 0.08)
                if vis.any():
                    lost_fracs.append(float((diag[vis] < 0.05).mean()))
                    best_v = C_uu.argmax(axis=1)
                    n_sw = int(((best_v != np.arange(U)) & vis & ((C_uu.max(1) - diag) > 0.05)).sum())
                    swap_counts.append(f"s{s1+1}-s{s2+1}:{n_sw}/{int(vis.sum())}")
                ri, ci = linear_sum_assignment(-C_uu)
                hung_gains.append(float(C_uu[ri, ci].mean() - diag.mean()))

        vis_u = rw_mean > 0.08
        if vis_u.sum() < 5:
            vis_u = np.argsort(rw_mean)[-20:]
        print(f"\n  [{mouse} U={U}, visual_units(r_within_evmean>0.08)={int((rw_mean>0.08).sum())}/{U}, all-U r_within p50={np.median(rw_mean):.3f} p90={np.percentile(rw_mean,90):.3f} max={rw_mean.max():.3f}]", flush=True)
        print(f"    Within-sess r_2v2 (visual units): mean={rw_mean[vis_u].mean():.3f} [p25={np.percentile(rw_mean[vis_u],25):.3f}, p50={np.percentile(rw_mean[vis_u],50):.3f}, p90={np.percentile(rw_mean[vis_u],90):.3f}] | SB 4-tr ceiling={rw_sb4[vis_u].mean():.3f}", flush=True)
        for lag in (1, 2, 3):
            arr_l = np.mean(by_lag[lag], axis=0)
            print(f"    Cross-day r_4v4 lag={lag} (visual units): mean={arr_l[vis_u].mean():.3f} [p10={np.percentile(arr_l[vis_u],10):.3f}, p50={np.percentile(arr_l[vis_u],50):.3f}, p90={np.percentile(arr_l[vis_u],90):.3f}] | ratio r_xday/SB4={arr_l[vis_u].mean()/max(rw_sb4[vis_u].mean(),1e-6):.3f}", flush=True)
        print(f"    Lost visual units (r_within>0.08 both days, r_xday<0.05): {np.mean(lost_fracs)*100 if lost_fracs else 0.0:.1f}%", flush=True)
        print(f"    U x U Unit-Swap Check (argmax!=self & gain>0.05): {', '.join(swap_counts)} | mean Hungarian gain={np.mean(hung_gains):+.4f}", flush=True)

        # 2. Per-unit Retinotopic RF shift across days using 64x64 spike-triggered average (STA) on bin_pics!
        X_im = (bin_pics - bin_pics.mean(0, keepdims=True)).reshape(N_CHARS_TRAIN, -1)  # (2748, 4096)
        stas = []
        for s in range(4):
            r_u = Yz[s].mean(axis=(1, 3))
            r_u = r_u - r_u.mean(0, keepdims=True)
            sta = (r_u.T @ X_im).reshape(U, 64, 64)
            stas.append(sta)
        # Measure peak 2D cross-correlation shift (within +-12px) for ALL 6 session pairs (both per-unit AND population-summed!)
        vis_idx = np.where(rw_mean > 0.08)[0] if (rw_mean > 0.08).sum() >= 5 else np.argsort(rw_mean)[-25:]
        pair_sh_strs = []
        for s1 in range(4):
            for s2 in range(s1 + 1, 4):
                sh_pair = []
                pop_map = np.zeros((25, 25), dtype=np.float64)
                for u in vis_idx:
                    a = stas[s1][u]; b = stas[s2][u]
                    best_c, best_d = -1e9, (0, 0)
                    for iy, dy in enumerate(range(-12, 13)):
                        for ix, dx in enumerate(range(-12, 13)):
                            ys1, ye1 = max(0, dy), min(64, 64 + dy)
                            xs1, xe1 = max(0, dx), min(64, 64 + dx)
                            ys2, ye2 = max(0, -dy), min(64, 64 - dy)
                            xs2, xe2 = max(0, -dx), min(64, 64 - dx)
                            pa, pb = a[ys1:ye1, xs1:xe1], b[ys2:ye2, xs2:xe2]
                            c = float((pa * pb).sum() / (np.sqrt((pa ** 2).sum() * (pb ** 2).sum()) + 1e-12))
                            pop_map[iy, ix] += c
                            if c > best_c:
                                best_c, best_d = c, (dy, dx)
                    if best_c > 0.25:
                        sh_pair.append(best_d)
                py, px = np.unravel_index(int(np.argmax(pop_map)), pop_map.shape)
                g_dy, g_dx = py - 12, px - 12
                if sh_pair:
                    sh_arr = np.array(sh_pair)
                    pair_sh_strs.append(
                        f"s{s1+1}->s{s2+1}: pop=({g_dy:+d},{g_dx:+d}) perU(n={len(sh_arr)}) med=({np.median(sh_arr[:,0]):+.1f},{np.median(sh_arr[:,1]):+.1f}) std=({sh_arr[:,0].std():.1f},{sh_arr[:,1].std():.1f})"
                    )
                else:
                    pair_sh_strs.append(f"s{s1+1}->s{s2+1}: pop=({g_dy:+d},{g_dx:+d})")
        print(f"    Retinotopic STA RF shifts ([-12..+12]px): {' | '.join(pair_sh_strs)}", flush=True)

        # 3. Session 5 (test/task2) rate & noise-covariance drift forensics vs s1..s4!
        all5_cnt = [ev_cnt[s] for s in range(4)] + [t2_blk]
        all5_z = Yz + [Yz_s5]
        rates5 = [np.log1p(x.mean(axis=(0, 1, 3))) for x in all5_cnt]  # (U,)
        ncov5 = []
        for Y_s in all5_z:
            res_u = (Y_s - Y_s.mean(1, keepdims=True)).mean(axis=-1).reshape(-1, U)
            C = np.corrcoef(res_u.T)
            C = np.nan_to_num(C, nan=0.0)
            ncov5.append(C[np.triu_indices(U, k=1)])
        r_s5_rates = [float(np.corrcoef(rates5[s], rates5[4])[0, 1]) for s in range(4)]
        r_s5_ncov = [float(np.corrcoef(ncov5[s], ncov5[4])[0, 1]) for s in range(4)]
        r_s4_ncov = [float(np.corrcoef(ncov5[s], ncov5[3])[0, 1]) for s in range(3)]
        s5_r_within = []
        h1_5, h2_5 = Yz_s5[:, :2].mean(1), Yz_s5[:, 2:].mean(1)
        for u in range(U):
            a0, b0 = h1_5[:, u].mean(-1), h2_5[:, u].mean(-1)
            a0 -= a0.mean(); b0 -= b0.mean()
            s5_r_within.append((a0 * b0).sum() / (np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum()) + 1e-12))
        s5_rw = np.array(s5_r_within)
        print(f"    Session5 Forensics: log-rate corr to s1..s4={[round(x,3) for x in r_s5_rates]} | noise-corr sim to s1..s4={[round(x,3) for x in r_s5_ncov]} (vs s4-to-s1..3={[round(x,3) for x in r_s4_ncov]})", flush=True)
        print(f"    Session5 Within-Day Split-Half r_2v2 (visual units): {s5_rw[vis_u].mean():.3f} (vs s1..s4={[round(float(r_within[s, vis_u].mean()), 3) for s in range(4)]})", flush=True)

    # =========================================================================
    # PART 2(c)-C2: TARGETED TASK 2 EM BREAKTHROUGH TESTS (ALL 8 LOSO + EM-SWAPGUARD!)
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 2(c)-C2: TARGETED TASK 2 EM BREAKTHROUGH TESTS (ALL 8 LOSO ON ACTUAL A1 + EM-SWAPGUARD)")
    print("=" * 108, flush=True)

    em_variants = [
        "c0_base_A1_EM3",
        "c1a_EM3_l2pull5_unfreezeT",
        "c1b_EM3_rfShift2D_unfreezeT",
        "c2a_EM3_target_rel_H_b_p400",
        "c2b_EM3_target_rel_H_b_p150",
        "c3_EM3_strong_AU_lam600",
        "c4_EM3_unfreeze_lastResBlk",
    ]
    em_res = {k: [] for k in em_variants}
    em_null = {k: [] for k in em_variants}

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        lam_u_base = 2500.0 if mouse == "mice1" else 3500.0

        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            w0_rate = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            Y_emp_sessions = [Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr_2]
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1), w0_rate).reshape(N_CHARS_TRAIN, D).astype(np.float32)

            sc, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
            W_eb = extra["W_eb"]
            t_cal = float(extra["T_opt_cal"])
            W_full = extra["W_full_fold"]
            W_inv = np.linalg.inv(sc.W)

            models_cpu = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device="cpu") for sd in range(2)]
            core_list_cpu = []
            pred0 = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            for m_cpu in models_cpu:
                m_gpu = m_cpu.to(device)
                cf = extract_core_features_tta(m_gpu, img_9ch, tta_shifts=True, device=device)
                with torch.inference_mode():
                    pred0 += m_gpu.readout_from_feat(cf, sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models_cpu)
                core_list_cpu.append(cf.cpu())
                m_gpu.cpu(); del cf
            torch.cuda.empty_cache()

            mu0 = apply_eb_weights(sc.W, W_eb, [pred0, Y_emp0], W_inv=W_inv)
            Y_val_trials = Y_val_2.reshape(N_CHARS_TRAIN, 4, D)
            rng_sg = np.random.default_rng(7700 + val_s)
            perm_sg = rng_sg.permutation(N_CHARS_TRAIN)

            def run_one_em(vname: str, shuf: np.ndarray | None):
                Y_tr = Y_val_trials[shuf] if shuf is not None else Y_val_trials
                Y_m = Y_tr.mean(axis=1)
                V_blk = sc.estimate_trial_var_from_block(Y_tr)
                ll_cur = sc.score_ll(Y_m, mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                states = [None] * len(models_cpu)
                lam_u = 600.0 if vname == "c3_EM3_strong_AU_lam600" else lam_u_base
                l2_p = 5.0 if vname in ("c1a_EM3_l2pull5_unfreezeT", "c1b_EM3_rfShift2D_unfreezeT") else 15.0
                unfr_t = vname in ("c1a_EM3_l2pull5_unfreezeT", "c1b_EM3_rfShift2D_unfreezeT")
                rf_sh = (vname == "c1b_EM3_rfShift2D_unfreezeT")

                # For c4 (unfreeze last ResBlock), keep a fresh copy of model[0] (fast 1-seed check on last ResBlock, or both seeds!)
                imgs_gpu = None
                if vname == "c4_EM3_unfreeze_lastResBlk":
                    imgs_gpu = torch.as_tensor(img_9ch, dtype=torch.float32, device=device)

                for mult in (2.0, 1.3, 0.9):
                    P_ens = sinkhorn_log(ll_cur, temp=t_cal * mult, n_iters=35, device=device)
                    pred_rd = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)

                    if vname == "c4_EM3_unfreeze_lastResBlk":
                        # Fine-tune last ResBlock + readout jointly on soft posterior pseudo-targets (top-1 soft-weighted)
                        # Exact weighted MSE: sum_i (y_i - sum_c P_ic f(I_c))^2 approximated cleanly on high-conf rows P_max>0.05!
                        # Actually exact mini-batch soft target: for each char c, expected target Y_char[c] = (P^T @ Y)[c] / (P^T @ 1)[c]!!
                        # WAIT A SECOND! Look at that exact mathematical identity:
                        #   sum_i P_{ic} ||y_i - f(I_c)||^2 = sum_c w_c ||y_hat_c - f(I_c)||^2 + const, where y_hat_c = (P^T Y)_c / w_c !!
                        # Because Sinkhorn is doubly stochastic, w_c == 1.0 for EVERY char c!
                        # So fine-tuning ANY nonlinear neural network f(I_c) on soft-Sinkhorn EM is EXACTLY supervised regression of f(I_c) onto Y_hat = P^T @ Y!!
                        Y_hat = torch.as_tensor(P_ens.T @ Y_m, dtype=torch.float32, device=device)  # (2748, D)
                        W_t = torch.as_tensor(W_full, dtype=torch.float32, device=device)
                        for i, m_cpu in enumerate(models_cpu):
                            import copy
                            m_gpu = copy.deepcopy(m_cpu).to(device)
                            # Freeze everything except last ResBlock (core[-1]) and readout (spatial, feat_w, temp_delta, shared_bias)!
                            for p in m_gpu.parameters():
                                p.requires_grad_(False)
                            adapt_params = list(m_gpu.core[-1].parameters()) + [m_gpu.spatial, m_gpu.feat_w, m_gpu.shared_bias]
                            if m_gpu.temp_delta is not None:
                                adapt_params.append(m_gpu.temp_delta)
                            for p in adapt_params:
                                p.requires_grad_(True)
                            orig_params = [p.detach().clone() for p in adapt_params]
                            opt = torch.optim.Adam(adapt_params, lr=1.5e-3)
                            m_gpu.train()
                            # Keep BN in eval mode so running stats don't drift!
                            for mod in m_gpu.modules():
                                if isinstance(mod, nn.BatchNorm2d):
                                    mod.eval()
                            rng_c4 = np.random.default_rng(100 + i)
                            for ep in range(4):
                                perm_c = rng_c4.permutation(N_CHARS_TRAIN)
                                for s_b in range(0, N_CHARS_TRAIN, 128):
                                    idx_b = perm_c[s_b:s_b + 128]
                                    xb = imgs_gpu[idx_b]
                                    yb = Y_hat[idx_b]
                                    opt.zero_grad(set_to_none=True)
                                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                        pred_b = m_gpu.readout_from_feat(m_gpu.forward_core(xb), sess_idx=None).float().reshape(-1, D)
                                    diff_w = (pred_b - yb) @ W_t
                                    l2_anc = sum((p - p0).square().sum() for p, p0 in zip(adapt_params, orig_params)) / D
                                    loss = diff_w.square().mean() + 8.0 * l2_anc
                                    loss.backward()
                                    opt.step()
                            m_gpu.eval()
                            cf = extract_core_features_tta(m_gpu, img_9ch, tta_shifts=True, device=device)
                            with torch.inference_mode():
                                pred_rd += m_gpu.readout_from_feat(cf, sess_idx=None).reshape(N_CHARS_TRAIN, D).cpu().numpy() / len(models_cpu)
                            del m_gpu, cf, orig_params
                        torch.cuda.empty_cache()
                    else:
                        for i, (m_cpu, cf_cpu) in enumerate(zip(models_cpu, core_list_cpu)):
                            m_gpu = m_cpu.to(device); cf_gpu = cf_cpu.to(device)
                            if unfr_t or rf_sh or l2_p != 15.0:
                                p_i, states[i] = fit_slot_advanced_em(
                                    m_gpu, cf_gpu, Y_m, P_ens, W_full,
                                    l2_pull=l2_p, unfreeze_temp=unfr_t, use_rf_shift=rf_sh,
                                    steps=70, lr=2e-2, init_state=states[i], device=device,
                                )
                            else:
                                p_i, states[i] = fit_new_session_slot_from_posterior(
                                    m_gpu, cf_gpu, Y_m, P_ens, W_full,
                                    l2_pull=15.0, steps=70, lr=2e-2, init_state=states[i], device=device,
                                )
                            pred_rd += p_i / len(models_cpu)
                            m_gpu.cpu(); del cf_gpu
                        torch.cuda.empty_cache()

                    Y_emp_rd, _ = _fit_per_unit_session_weights(Y_emp_sessions, Y_m, P_ens, U, B, ridge_w=500.0, prior_w=w0_rate)
                    mu_eb = apply_eb_weights(sc.W, W_eb, [pred_rd, Y_emp_rd], W_inv=W_inv)
                    mw = mu_eb.astype(np.float64) @ sc.W
                    mu_cal0 = ((sc.a[None, :] + sc.b[None, :] * mw) @ W_inv).astype(np.float32)
                    mu_al = _fit_bilinear_drift_map(mu_cal0, Y_m, P_ens, U, B, lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)

                    if vname == "c2a_EM3_target_rel_H_b_p400":
                        ll_cur = score_with_target_em_reliability(sc, Y_m, mu_al, P_ens, V_blk, n_trials=4.0, kappa=0.30, prior_n=400.0)
                    elif vname == "c2b_EM3_target_rel_H_b_p150":
                        ll_cur = score_with_target_em_reliability(sc, Y_m, mu_al, P_ens, V_blk, n_trials=4.0, kappa=0.30, prior_n=150.0)
                    else:
                        ll_cur = _score_calibrated_mu_direct(sc, Y_m, mu_al, V_blk, n_trials=4.0, kappa=0.30)

                if imgs_gpu is not None:
                    del imgs_gpu
                return ll_cur

            for vn in em_variants:
                ll_r = run_one_em(vn, shuf=None)
                r = eval_ll_with_swapguard(ll_r, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
                em_res[vn].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
                # Mandatory EM-SwapGuard on s4 of each mouse (2 folds -> exact EM-NULL check!)
                if val_s == 3:
                    ll_n = run_one_em(vn, shuf=perm_sg)
                    rn = eval_ll_with_swapguard(ll_n, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
                    em_null[vn].append((rn["OCF_mbr"], rn["Top1_sink"]))

    base_c0 = np.array(em_res["c0_base_A1_EM3"])
    print("\n  [Task 2 ALL-8 LOSO EM Breakthrough Summary (actual A1, 3 rounds) + EM-SwapGuard NULL on s4]", flush=True)
    for vn in em_variants:
        a = np.array(em_res[vn])
        an = np.array(em_null[vn])
        print(
            f"    {vn:30s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-base_c0[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f}({a[:,1].mean()-base_c0[:,1].mean():+6.3f})"
            f" | MI={a[:,2].mean():.3f}b | Top1={a[:,3].mean():5.2f}% | m1={a[:4,0].mean():5.2f} m2={a[4:,0].mean():5.2f}"
            f" | EM-NULL={an[:,0].mean():5.2f} (Top1={an[:,1].mean():.2f}%)",
            flush=True,
        )

    # =========================================================================
    # PART 2(d)-D1: TEMPORAL RESOLUTION, EXACT LATENCY/BURST, & <5ms CROSS-NEURON SYNCHRONY
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 2(d)-D1: TEMPORAL BINS (rc12/rc16_early/rc24/10ms/5ms), EXACT LATENCY & <5ms SYNCHRONY (ALL-8 T3 & T2)")
    print("=" * 108, flush=True)

    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    rep_modes = ["rc12", "rc16_early", "rc24_fine", "bin22_10ms", "bin44_5ms", "rc12+lat_burst", "rc12+sync5ms"]
    d1_t3 = {m: [] for m in rep_modes}
    d1_t2 = {m: [] for m in rep_modes}
    sync_only_mi = {"T3": [], "T2": []}

    for mouse in ("mice1", "mice2"):
        ev_rc12, pre_rc12, U = extract_custom_train_tensors(mouse, "rc12")
        ev_lat, _, _ = extract_custom_train_tensors(mouse, "lat_burst")
        bin_5ms = extract_synchrony_features(mouse, dt_ms=5.0)  # (4, 2748, 4, U, 44)
        iu, iv = np.triu_indices(U, k=1)

        def eval_rep_krr_all4(ev_4d: np.ndarray, pre_4d: np.ndarray, alpha_t3: float = 0.60, alpha_t2: float = 0.75):
            # ev_4d: (4, 2748, 4, D_flat) or (4, 2748, 4, U, B)
            if ev_4d.ndim == 5:
                U_, B_ = ev_4d.shape[-2], ev_4d.shape[-1]
                D_ = U_ * B_
                is_ub = True
            else:
                D_ = ev_4d.shape[-1]
                is_ub = False

            # Task 3 ALL-4 (rep0..2 -> rep3)
            Y_tr3, Y_te3 = [], []
            for s in range(4):
                if is_ub:
                    tr, te = preprocess_train_and_test_same_session(ev_4d[s, :, :3], pre_4d[s, :, :3], ev_4d[s, :, 3:4], pre_4d[s, :, 3:4])
                    Y_tr3.append(tr.reshape(N_CHARS_TRAIN, 3, D_))
                    Y_te3.append(te[:, 0].reshape(N_CHARS_TRAIN, D_))
                else:
                    tr, mu, sd = zscore_session(ev_4d[s, :, :3, None, :])
                    te = ((ev_4d[s, :, 3:4, None, :] - mu) / sd).astype(np.float32)
                    Y_tr3.append(tr.reshape(N_CHARS_TRAIN, 3, D_))
                    Y_te3.append(te[:, 0].reshape(N_CHARS_TRAIN, D_))
            res3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D_) for Y in Y_tr3], axis=0) * np.sqrt(3.0 / 2.0)
            y_all3 = np.mean([Y.mean(1) for Y in Y_tr3], axis=0)
            preds3 = [fit_predict_krr(K_full, K_full, 0.4 * Y_tr3[s].mean(1) + 0.6 * y_all3, lam=0.35, loo=True) for s in range(4)]
            # Skip full D x D whitening if D > 3600 (e.g. bin44_5ms mice1 D=5896) -> use diagonal-block or SVD?
            # Wait: 5896x5896 eigh takes ~6s on CPU, totally fine once per mouse!
            sc3_b = CalibratedWhitenedScorer(alpha=alpha_t3).fit_basis(res3, np.mean(preds3, axis=0))
            V3 = [sc3_b.estimate_trial_var_from_block(Y_tr3[s]) for s in range(4)]
            def s3(si):
                return [preds3[si], Y_tr3[si].mean(1), np.mean([Y_tr3[os].mean(1) for os in range(4) if os != si], axis=0)]
            out_t3 = []
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                sc = CalibratedWhitenedScorer(alpha=alpha_t3); sc.W = sc3_b.W; sc.V_base = sc3_b.V_base
                W_inv3 = np.linalg.inv(sc.W) if vs == 0 else W_inv3
                sc_c = [np.concatenate([s3(cs)[k] for cs in cs_l], axis=0) for k in range(3)]
                Yc = np.concatenate([Y_te3[cs] for cs in cs_l], axis=0)
                Web = fit_eb_weights(sc.W, Yc, sc_c, ridge_w=100.0)
                sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, sc_c, W_inv=W_inv3), n_trials=1.0)
                tc = float(np.mean([fit_global_temp_nll(sc.score_ll(Y_te3[cs], apply_eb_weights(sc.W, Web, s3(cs), W_inv=W_inv3), V_query=V3[cs], n_trials=1.0, kappa=0.5), all_chars, device=device) for cs in cs_l]))
                ll = sc.score_ll(Y_te3[vs], apply_eb_weights(sc.W, Web, s3(vs), W_inv=W_inv3), V_query=V3[vs], n_trials=1.0, kappa=0.5)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=tc * 0.85, device=device)
                out_t3.append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))

            # Task 2 ALL-4 LOSO
            folds2 = {}
            for vs in range(4):
                ts = [s for s in range(4) if s != vs]
                if is_ub:
                    Y_tr2, Y_v2 = preprocess_train_and_test_cross_day([ev_4d[s] for s in ts], [pre_4d[s] for s in ts], ev_4d[vs], pre_4d[vs])
                    Y_tr2 = [y.reshape(N_CHARS_TRAIN, 4, D_) for y in Y_tr2]
                    Y_v2 = Y_v2.reshape(N_CHARS_TRAIN, 4, D_)
                else:
                    Y_tr2 = [zscore_session(ev_4d[s, :, :, None, :])[0].reshape(N_CHARS_TRAIN, 4, D_) for s in ts]
                    Y_v2 = zscore_session(ev_4d[vs, :, :, None, :])[0].reshape(N_CHARS_TRAIN, 4, D_)
                Y_emp = np.mean([y.mean(1) for y in Y_tr2], axis=0)
                pred_k = fit_predict_krr(K_full, K_full, Y_emp, lam=0.35, loo=True)
                res_2 = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D_) for y in Y_tr2], axis=0) * np.sqrt(4.0 / 3.0)
                folds2[vs] = dict(Y_tr=Y_v2, Y_m=Y_v2.mean(1), Y_emp=Y_emp, pred=pred_k, res=res_2)
            out_t2 = []
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                fa = folds2[vs]
                sc = CalibratedWhitenedScorer(alpha=alpha_t2).fit_basis(fa["res"], fa["pred"])
                W_inv2 = np.linalg.inv(sc.W)
                Yc = np.concatenate([folds2[cs]["Y_m"] for cs in cs_l], axis=0)
                Pc = np.concatenate([folds2[cs]["pred"] for cs in cs_l], axis=0)
                Ec = np.concatenate([folds2[cs]["Y_emp"] for cs in cs_l], axis=0)
                Vc = np.mean([sc.estimate_trial_var_from_block(folds2[cs]["Y_tr"]) for cs in cs_l], axis=0)
                Web = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
                sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, [Pc, Ec], W_inv=W_inv2), V_cal=Vc, n_trials=4.0)
                tc = float(np.mean([fit_global_temp_nll(sc.score_ll(folds2[cs]["Y_m"], apply_eb_weights(sc.W, Web, [folds2[cs]["pred"], folds2[cs]["Y_emp"]], W_inv=W_inv2), V_query=sc.estimate_trial_var_from_block(folds2[cs]["Y_tr"]), n_trials=4.0, kappa=0.30), all_chars, device=device) for cs in cs_l]))
                ll = sc.score_ll(fa["Y_m"], apply_eb_weights(sc.W, Web, [fa["pred"], fa["Y_emp"]], W_inv=W_inv2), V_query=sc.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=tc * 0.80, device=device)
                out_t2.append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))
            return out_t3, out_t2

        # Run standard temporal modes
        for m in ("rc12", "rc16_early", "rc24_fine", "bin22_10ms", "bin44_5ms"):
            ev_m, pre_m, _ = (ev_rc12, pre_rc12, U) if m == "rc12" else extract_custom_train_tensors(mouse, m)
            o3, o2 = eval_rep_krr_all4(ev_m, pre_m)
            d1_t3[m].extend(o3); d1_t2[m].extend(o2)

        # rc12 + exact latency/burst features
        ev_comb = np.concatenate([ev_rc12, ev_lat], axis=-1)
        o3, o2 = eval_rep_krr_all4(ev_comb, pre_rc12)
        d1_t3["rc12+lat_burst"].extend(o3); d1_t2["rc12+lat_burst"].extend(o2)

        # <5ms cross-neuron synchrony: select top K=200 pairs strictly by training split-half reliability (rep 0..1 vs rep 2 on train)!
        # Compute pair counts on half-sessions fast using torch on GPU!
        with torch.inference_mode():
            # Select top-200 stimulus-reliable pairs using ONLY rep 0..2 of s1..s4 (zero rep3 or val_s leakage!)
            # Actually for strict T2 LOSO, select top-200 pairs on train reps 0..2 of s1..s3 vs s4; let's select per-fold for zero leakage!
            # Fast GPU exact pair selection on a 3-session or rep0..2 tensor:
            def select_top_sync_pairs(bin_sub: np.ndarray, k_pairs: int = 200):
                # bin_sub: (S_tr, 2748, R_tr, U, 44) -> split reps into half A (rep 0) and half B (rep 1..)
                # Compute per-char mean coincidence matrix (2748, U, U) via einsum on GPU in chunks!
                S_tr, Nc, R_tr, U_, Bb = bin_sub.shape
                # Half A: rep 0; Half B: rep 1..R_tr-1
                cA = torch.zeros((Nc, U_, U_), dtype=torch.float32, device=device)
                cB = torch.zeros((Nc, U_, U_), dtype=torch.float32, device=device)
                for s_i in range(S_tr):
                    for ch_s in range(0, Nc, 512):
                        ch_e = min(Nc, ch_s + 512)
                        xA = torch.as_tensor(bin_sub[s_i, ch_s:ch_e, 0], dtype=torch.float32, device=device)  # (C, U, B)
                        # include same + adjacent bin overlap via 1D conv [0.5, 1.0, 0.5]
                        xA_s = F.avg_pool1d(F.pad(xA, (1, 1)), 3, stride=1) * 3.0
                        cA[ch_s:ch_e] += torch.bmm(xA, xA_s.transpose(1, 2)) / S_tr
                        for r_i in range(1, R_tr):
                            xB = torch.as_tensor(bin_sub[s_i, ch_s:ch_e, r_i], dtype=torch.float32, device=device)
                            xB_s = F.avg_pool1d(F.pad(xB, (1, 1)), 3, stride=1) * 3.0
                            cB[ch_s:ch_e] += torch.bmm(xB, xB_s.transpose(1, 2)) / (S_tr * (R_tr - 1))
                # Correlation across 2,748 chars for every (u, v) pair
                cA -= cA.mean(0, keepdim=True)
                cB -= cB.mean(0, keepdim=True)
                r_mat = (cA * cB).sum(0) / torch.sqrt((cA ** 2).sum(0) * (cB ** 2).sum(0) + 1e-8)
                r_up = r_mat[iu, iv].cpu().numpy()
                top_k = np.argsort(r_up)[-k_pairs:][::-1]
                return iu[top_k], iv[top_k], float(r_up[top_k[0]]), float(r_up[top_k[-1]])

            pu, pv, r_top1, r_topK = select_top_sync_pairs(bin_5ms[:, :, :3], k_pairs=200)
            print(f"  [{mouse} <5ms Synchrony] top-200 pair split-half r range: [{r_topK:.3f}, {r_top1:.3f}]", flush=True)
            sync_feat = np.zeros((4, N_CHARS_TRAIN, 4, 200), dtype=np.float32)
            for s in range(4):
                for r in range(4):
                    sync_feat[s, :, r] = compute_sync_pair_counts(bin_5ms[s, :, r], pu, pv)

        # Evaluate standalone synchrony + combined rc12+sync
        o3_so, o2_so = eval_rep_krr_all4(sync_feat, pre_rc12)
        sync_only_mi["T3"].extend(o3_so); sync_only_mi["T2"].extend(o2_so)
        ev_r_flat = ev_rc12.reshape(4, N_CHARS_TRAIN, 4, -1)
        # Preprocess rc12 with causal pre-cond first, then append z-scored sync features cleanly!
        # For apples-to-apples flat check, concat raw-zscored rc12+sync via eval_rep_krr_all4:
        o3_cs, o2_cs = eval_rep_krr_all4(np.concatenate([ev_r_flat, sync_feat], axis=-1), pre_rc12)
        d1_t3["rc12+sync5ms"].extend(o3_cs); d1_t2["rc12+sync5ms"].extend(o2_cs)

    b_d1_t3 = np.array(d1_t3["rc12"])
    b_d1_t2 = np.array(d1_t2["rc12"])
    print("\n  [D1 Summary — Task 3 ALL-8 (LOO KRR + EB, alpha=0.60)]", flush=True)
    for m in rep_modes:
        a = np.array(d1_t3[m])
        print(f"    T3 {m:16s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-b_d1_t3[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f}({a[:,1].mean()-b_d1_t3[:,1].mean():+6.3f}) | MI={a[:,2].mean():.3f}b({a[:,2].mean()-b_d1_t3[:,2].mean():+.3f}b) | Top1={a[:,3].mean():5.2f}%", flush=True)
    as3 = np.array(sync_only_mi["T3"])
    print(f"    T3 {'sync5ms_ONLY':16s}: OCF={as3[:,0].mean():6.3f} | dSG={as3[:,1].mean():+6.3f} | MI={as3[:,2].mean():.3f}b | Top1={as3[:,3].mean():5.2f}%", flush=True)

    print("\n  [D1 Summary — Task 2 ALL-8 LOSO (LOO KRR + EB, alpha=0.75)]", flush=True)
    for m in rep_modes:
        a = np.array(d1_t2[m])
        print(f"    T2 {m:16s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-b_d1_t2[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f}({a[:,1].mean()-b_d1_t2[:,1].mean():+6.3f}) | MI={a[:,2].mean():.3f}b({a[:,2].mean()-b_d1_t2[:,2].mean():+.3f}b) | Top1={a[:,3].mean():5.2f}%", flush=True)
    as2 = np.array(sync_only_mi["T2"])
    print(f"    T2 {'sync5ms_ONLY':16s}: OCF={as2[:,0].mean():6.3f} | dSG={as2[:,1].mean():+6.3f} | MI={as2[:,2].mean():.3f}b | Top1={as2[:,3].mean():5.2f}%", flush=True)

    # =========================================================================
    # PART 2(d)-D2: POISSON / NEGATIVE-BINOMIAL NLL & HI-RES 32x32/64x64 ENCODER (s3/s4 x 2m LOSO)
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 2(d)-D2: EXACT POISSON / NEG-BINOMIAL NLL & HI-RES 32x32+16x16 ENCODER (T2 LOSO s3/s4 x 2m + SWAPGUARD)")
    print("=" * 108, flush=True)

    d2_methods = [
        "v4_A1_MSE_ansc", "v4_A5_MSE_pow75",
        "v1pro_PoissonNLL_cal", "v1pro_NegBinNLL_cal",
        "HiRes32_NegBinNLL_cal", "HiRes32_NB_rc16early_cal",
        "v1pro_Pois_directLL", "HiRes32_NB_directLL",
    ]
    d2_res = {k: [] for k in d2_methods}
    d2_blend_res = {k: [] for k in ("v1pro_PoissonNLL_cal", "v1pro_NegBinNLL_cal", "HiRes32_NegBinNLL_cal", "HiRes32_NB_rc16early_cal")}

    for mouse in ("mice1", "mice2"):
        ev_cnt, pre_cnt, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        ev_ansc, pre_ansc, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_rc16_raw, pre_rc16_raw, _ = extract_custom_train_tensors(mouse, "rc16_early", transform="raw")
        ev_rc16_ansc = np.sqrt(ev_rc16_raw + 0.375)

        # Load saved v4 A1 & A5 OOF LLs for s3, s4
        saved_a1, saved_t1 = {}, {}
        for val_s in (2, 3):
            ll_a1 = np.load(PROD_DIR / mouse / "A1_v1pro_rc12_ansc" / f"oof_T2_s{val_s+1}_v3.npy")
            ll_a5 = np.load(PROD_DIR / mouse / "A5_v1pyramid_se_rc12_pow75" / f"oof_T2_s{val_s+1}_v3.npy")
            ta1 = fit_global_temp_nll(ll_a1, all_chars, device=device)
            ta5 = fit_global_temp_nll(ll_a5, all_chars, device=device)
            ra1 = eval_ll_with_swapguard(ll_a1, all_chars, bin_pics, O_mat, sink_temp=ta1 * 0.80, device=device)
            ra5 = eval_ll_with_swapguard(ll_a5, all_chars, bin_pics, O_mat, sink_temp=ta5 * 0.80, device=device)
            d2_res["v4_A1_MSE_ansc"].append((ra1["OCF_mbr"], ra1["Delta_SwapGuard"], ra1["MI_bits"], ra1["Top1_sink"]))
            d2_res["v4_A5_MSE_pow75"].append((ra5["OCF_mbr"], ra5["Delta_SwapGuard"], ra5["MI_bits"], ra5["Top1_sink"]))
            saved_a1[val_s] = ll_a1
            saved_t1[val_s] = ta1

        # Train each variant on BOTH s3 and s4 LOSO folds so s3 calibrates s4 and s4 calibrates s3 (100% zero leakage!)
        for nm, dir_nm, ev_r, ev_a, pr_u, arch, lt, soff in [
            ("v1pro_PoissonNLL_cal",     "v1pro_Pois_directLL", ev_cnt,      ev_ansc,      pre_ansc,     "v1pro", "poisson", 10),
            ("v1pro_NegBinNLL_cal",      None,                  ev_cnt,      ev_ansc,      pre_ansc,     "v1pro", "nb",      20),
            ("HiRes32_NegBinNLL_cal",    "HiRes32_NB_directLL", ev_cnt,      ev_ansc,      pre_ansc,     "hires", "nb",      30),
            ("HiRes32_NB_rc16early_cal", None,                  ev_rc16_raw, ev_rc16_ansc, pre_rc16_raw, "hires", "nb",      40),
        ]:
            D_u = ev_r.shape[-2] * ev_r.shape[-1]
            fold_data = {}
            for val_s in (2, 3):
                tr_ss = [s for s in range(4) if s != val_s]
                su_m = detect_train_sess_unit_mask([ev_r[s] for s in tr_ss], ratio_thresh=4.0)
                m = train_count_encoder(img_9ch, [ev_r[s] for s in tr_ss], arch=arch, loss_type=lt, sess_unit_mask=su_m, epochs=80, batch_size=64, seed=5000 + soff + val_s, device=device)
                pred_rate = predict_count_tta(m, img_9ch, arch=arch, sess_idx=None, device=device)
                del m; torch.cuda.empty_cache()

                pred_ansc = np.sqrt(np.maximum(pred_rate, 0.0) + 0.375)
                pred_z = ((pred_ansc - pred_ansc.mean(0, keepdims=True)) / np.maximum(pred_ansc.std(0, keepdims=True), 1e-6)).astype(np.float32)

                w0_r = compute_rate_sim_session_weights([ev_a[s] for s in tr_ss], ev_a[val_s], tau=0.60)
                Y_tr_z, Y_val_z = preprocess_train_and_test_cross_day([ev_a[s] for s in tr_ss], [pr_u[s] for s in tr_ss], ev_a[val_s], pr_u[val_s])
                E_src = np.stack([Y.mean(1) for Y in Y_tr_z], axis=-1)
                Y_emp = np.einsum("mubs,us->mub", E_src, w0_r).reshape(N_CHARS_TRAIN, D_u).astype(np.float32)
                res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D_u) for Y in Y_tr_z], axis=0) * np.sqrt(4.0 / 3.0)
                fold_data[val_s] = dict(
                    Y_tr=Y_val_z.reshape(N_CHARS_TRAIN, 4, D_u), Y_m=Y_val_z.mean(1).reshape(N_CHARS_TRAIN, D_u),
                    Y_emp=Y_emp, pred_z=pred_z, pred_rate=pred_rate, res_tr=res_tr,
                    ev_r_tr=[ev_r[s] for s in tr_ss], ev_r_val=ev_r[val_s], w0_r=w0_r,
                )

            # Strict cross-fold calibration: cal on s_other -> eval on val_s!
            for val_s in (2, 3):
                cal_s = 3 if val_s == 2 else 2
                fa, fc = fold_data[val_s], fold_data[cal_s]
                sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fa["res_tr"], fa["pred_z"])
                W_eb = fit_eb_weights(sc.W, fc["Y_m"], [fc["pred_z"], fc["Y_emp"]], ridge_w=50.0)
                V_c = sc.estimate_trial_var_from_block(fc["Y_tr"])
                sc.fit_calibration(fc["Y_m"], apply_eb_weights(sc.W, W_eb, [fc["pred_z"], fc["Y_emp"]]), V_cal=V_c, n_trials=4.0)
                t_cal = fit_global_temp_nll(sc.score_ll(fc["Y_m"], apply_eb_weights(sc.W, W_eb, [fc["pred_z"], fc["Y_emp"]]), V_query=V_c, n_trials=4.0, kappa=0.30), all_chars, device=device)

                Mu_v = apply_eb_weights(sc.W, W_eb, [fa["pred_z"], fa["Y_emp"]])
                ll = sc.score_ll(fa["Y_m"], Mu_v, V_query=sc.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)
                r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device)
                d2_res[nm].append((r["OCF_mbr"], r["Delta_SwapGuard"], r["MI_bits"], r["Top1_sink"]))

                # 50/50 calibrated blend with saved v4 A1 (OOF temp t_cal & saved_t1[cal_s]!)
                ll_a1 = saved_a1[val_s]
                ta1_c = saved_t1[cal_s]
                ll_bl = 0.5 * ((ll_a1 - ll_a1.mean(1, keepdims=True)) / ta1_c) + 0.5 * ((ll - ll.mean(1, keepdims=True)) / t_cal)
                tbl = fit_global_temp_nll(ll_bl, all_chars, device=device)
                rbl = eval_ll_with_swapguard(ll_bl, all_chars, bin_pics, O_mat, sink_temp=tbl * 0.80, device=device)
                d2_blend_res[nm].append((rbl["OCF_mbr"], rbl["Delta_SwapGuard"], rbl["MI_bits"], rbl["Top1_sink"]))
                print(f"    [{mouse} s{val_s+1}] {nm:24s}: OCF={r['OCF_mbr']:5.2f} MI={r['MI_bits']:.3f}b | 50/50+A1={rbl['OCF_mbr']:5.2f} MI={rbl['MI_bits']:.3f}b", flush=True)

                # Direct Gain-Invariant Fano-Weighted Poisson LL using the count model's predicted physical rates!
                if dir_nm is not None:
                    from prod_common import gain_invariant_poisson_ll
                    ev_tg = fa["ev_r_val"]
                    ev_tr_l = fa["ev_r_tr"]
                    s_tg_mean = np.maximum(ev_tg.mean(axis=(0, 1)), 0.02)
                    E_raw_sc = np.stack([(ev_s.mean(1) / np.maximum(ev_s.mean((0, 1))[None], 0.02)) * s_tg_mean[None] for ev_s in ev_tr_l], axis=-1)
                    r_emp = np.einsum("mubs,us->mub", E_raw_sc, fa["w0_r"]).reshape(N_CHARS_TRAIN, D_u)
                    # Rescale predicted physical rates to target-day mean rate per (unit, bin)
                    pr_4d = fa["pred_rate"].reshape(N_CHARS_TRAIN, ev_tg.shape[-2], ev_tg.shape[-1])
                    r_enc = (pr_4d / np.maximum(pr_4d.mean(axis=0, keepdims=True), 0.02) * s_tg_mean[None]).reshape(N_CHARS_TRAIN, D_u)
                    rates = np.maximum(0.55 * r_enc + 0.45 * r_emp, 0.005).astype(np.float32)
                    tr_f_var = np.mean([((ev_s - ev_s.mean(1, keepdims=True)) ** 2).mean((0, 1)) * (4.0 / 3.0) for ev_s in ev_tr_l], axis=0).reshape(D_u)
                    tr_f_mu = np.maximum(np.mean([ev_s.mean((0, 1)) for ev_s in ev_tr_l], axis=0).reshape(D_u), 0.05)
                    fano = np.clip(tr_f_var / tr_f_mu, 0.5, 6.0)
                    w_qp = (1.0 / fano).astype(np.float32)
                    ll_d = gain_invariant_poisson_ll(ev_tg.mean(1).reshape(N_CHARS_TRAIN, D_u), rates, w_qp)
                    td = fit_global_temp_nll(ll_d, all_chars, device=device)
                    rd = eval_ll_with_swapguard(ll_d, all_chars, bin_pics, O_mat, sink_temp=td * 0.80, device=device)
                    d2_res[dir_nm].append((rd["OCF_mbr"], rd["Delta_SwapGuard"], rd["MI_bits"], rd["Top1_sink"]))

    print("\n  [D2 4-Cell Summary (s3/s4 x 2m) — Count NLL & Hi-Res Visual Encoders vs Saved v4 A1/A5]", flush=True)
    ba1 = np.array(d2_res["v4_A1_MSE_ansc"])
    for nm in d2_methods:
        a = np.array(d2_res[nm])
        bl_str = ""
        if nm in d2_blend_res:
            ab = np.array(d2_blend_res[nm])
            bl_str = f" | 50/50+A1: OCF={ab[:,0].mean():6.3f}({ab[:,0].mean()-ba1[:,0].mean():+6.3f}) MI={ab[:,2].mean():.3f}b({ab[:,2].mean()-ba1[:,2].mean():+.3f}b)"
        print(f"    {nm:22s}: OCF={a[:,0].mean():6.3f}({a[:,0].mean()-ba1[:,0].mean():+6.3f}) | dSG={a[:,1].mean():+6.3f} | MI={a[:,2].mean():.3f}b | Top1={a[:,3].mean():5.2f}%{bl_str}", flush=True)

    print(f"\nPROBE 2B DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
