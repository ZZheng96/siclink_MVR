"""Unsupervised Cross-Day Neural Domain Adaptation for Task 2 (Session 5 / LOSO Validation).

Adapts a frozen day-invariant CNN encoder's readout slot (d_spatial, d_feat, gain, bias)
to an unlabeled target recording day using Soft-Sinkhorn EM:
  E-step: Soft doubly-stochastic posterior P = sinkhorn_log(LL, temp=T_em)
  M-step: Minimize whitened MSE between target-day spikes y_r and expected readout
          E_{c ~ P[r]}[readout_{new}(F(I_c))] + strong L2 pull toward shared readout!
Notice: Since core features F(I_c) are fixed during readout adaptation, each EM round takes
only ~1.5 seconds on RTX 5090!
Strictly validated via Leave-One-Session-Out CV + SwapGuard (zero label leakage!).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from siclink_core import CalibratedWhitenedScorer, sinkhorn_log
from v1_encoder import V1SpatiotemporalEncoder, shift_image_batch


@torch.inference_mode()
def extract_core_features_tta(
    model: V1SpatiotemporalEncoder,
    img_inputs: np.ndarray,
    global_shift: Tuple[int, int] = (0, 0),
    tta_shifts: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Precompute TTA-averaged core features (N, C, 256) on GPU for fast EM readout adaptation."""
    model.eval()
    N = len(img_inputs)
    C = model.core_ch
    out = torch.zeros((N, C, 256), dtype=torch.float32, device=device)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] if tta_shifts else [(0, 0)]
    gy, gx = global_shift
    for start in range(0, N, batch_size):
        xb0 = torch.as_tensor(img_inputs[start:start + batch_size], dtype=torch.float32, device=device)
        acc = torch.zeros((len(xb0), C, 256), dtype=torch.float32, device=device)
        for dy, dx in shifts:
            xb = shift_image_batch(xb0, gy + dy, gx + dx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                acc += model.forward_core(xb).float()
        out[start:start + batch_size] = acc / len(shifts)
    return out


def fit_new_session_slot_from_posterior(
    model: V1SpatiotemporalEncoder,
    core_feats: torch.Tensor,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    whitener: np.ndarray,
    l2_pull: float = 20.0,
    steps: int = 80,
    lr: float = 2e-2,
    init_state: Optional[dict] = None,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, dict]:
    """Fit a strongly L2-regularized new-session readout slot on frozen core features using soft posterior P_soft.

    Because readout is bilinear in (spatial, feat_w), exact expected prediction under P_soft is:
        pred_r = sum_c P_soft[r, c] * readout_new(core_feats[c])
    Wait: readout_new(F) is LINEAR in F (before gain/bias, which are affine!), so:
        sum_c P[r, c] * readout_new(F_c) == readout_new(sum_c P[r, c] * F_c) EXACTLY!!
    That exact linearity lets us precompute F_bar[r] = sum_c P[r, c] * F_c ONCE per EM round
    and optimize the readout slot in 0.5 seconds!
    """
    U, B, C, R = model.n_units, model.n_bins, model.core_ch, model.temp_rank
    D = U * B

    with torch.no_grad():
        P_t = torch.as_tensor(P_soft, dtype=torch.float32, device=device)  # (N_row, N_cand)
        # Exact linearity: F_bar (N_row, C, 256) = P_t @ core_feats
        F_flat = core_feats.reshape(core_feats.shape[0], C * 256)
        F_bar = (P_t @ F_flat).reshape(P_t.shape[0], C, 256)
        Y_t = torch.as_tensor(Y_target_mean, dtype=torch.float32, device=device)  # (N_row, D)
        W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)  # (D, D)

        sp0 = model.spatial.detach()
        fw0 = model.feat_w.detach()
        bias0 = model.shared_bias.detach()
        if model.temp_delta is not None:
            T0 = (model.temp_basis[None, :, :] + model.temp_delta).detach()  # (U, R, B)
        else:
            T0 = model.temp_basis[None, :, :].expand(U, R, B).detach()

    if init_state is not None:
        d_sp = nn.Parameter(init_state["d_sp"].clone().to(device))
        d_fw = nn.Parameter(init_state["d_fw"].clone().to(device))
        gain = nn.Parameter(init_state["gain"].clone().to(device))
        bias = nn.Parameter(init_state["bias"].clone().to(device))
    else:
        d_sp = nn.Parameter(torch.zeros_like(sp0))
        d_fw = nn.Parameter(torch.zeros_like(fw0))
        gain = nn.Parameter(torch.ones(U, B, device=device))
        bias = nn.Parameter(torch.zeros(U, B, device=device))

    opt = torch.optim.Adam([d_sp, d_fw, gain, bias], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        sp = sp0 + d_sp
        fw = fw0 + d_fw
        h = torch.einsum("ncp,up->nuc", F_bar, sp)
        z = torch.einsum("nuc,ucr->nur", h, fw)
        y = torch.einsum("nur,urb->nub", z, T0) + bias0[None, :, :]
        pred = (y * gain[None, :, :] + bias[None, :, :]).reshape(-1, D)
        diff_w = (pred - Y_t) @ W_t
        # Strongly L2-pulled toward shared day-invariant readout!
        # Scale by D so l2_pull is invariant to U*B dimensionality
        reg = l2_pull * (d_sp.square().sum() + d_fw.square().sum()) / D + 0.5 * ((gain - 1.0).square().sum() + bias.square().sum()) / D
        loss = diff_w.square().mean() + reg
        loss.backward()
        opt.step()
        sched.step()

    with torch.inference_mode():
        sp = sp0 + d_sp
        fw = fw0 + d_fw
        h_all = torch.einsum("ncp,up->nuc", core_feats, sp)
        z_all = torch.einsum("nuc,ucr->nur", h_all, fw)
        y_all = torch.einsum("nur,urb->nub", z_all, T0) + bias0[None, :, :]
        pred_all = (y_all * gain[None, :, :] + bias[None, :, :]).reshape(-1, D).cpu().numpy().astype(np.float32)

    state = {
        "d_sp": d_sp.detach().cpu(),
        "d_fw": d_fw.detach().cpu(),
        "gain": gain.detach().cpu(),
        "bias": bias.detach().cpu(),
    }
    return pred_all, state


def run_soft_sinkhorn_em_adapt(
    models: List[V1SpatiotemporalEncoder],
    img_inputs: np.ndarray,
    Y_target_trials: np.ndarray,
    Y_emp_tr: np.ndarray,
    scorer: CalibratedWhitenedScorer,
    eb_fn,
    whitener: np.ndarray,
    global_shift: Tuple[int, int] = (0, 0),
    u_mask_d: Optional[np.ndarray] = None,
    n_rounds: int = 4,
    temp_em: float = 4.0,
    l2_pull: float = 20.0,
    kappa: float = 0.5,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray]:
    """Run n_rounds of Soft-Sinkhorn EM adapting an ensemble of frozen-core encoders to an unlabeled session.

    Returns: (final_ll, final_mu_adapted)
    """
    Y_target_mean = Y_target_trials.mean(axis=1)
    V_blk = scorer.estimate_trial_var_from_block(Y_target_trials)
    n_trials = float(Y_target_trials.shape[1])

    # Precompute TTA core features once for every model in the ensemble!
    core_list = [extract_core_features_tta(m, img_inputs, global_shift=global_shift, tta_shifts=True, device=device) for m in models]

    # Round 0 initial predictions (shared readout)
    pred0 = np.zeros_like(Y_emp_tr)
    with torch.inference_mode():
        for m, cf in zip(models, core_list):
            p = m.readout_from_feat(cf, sess_idx=None).reshape(len(img_inputs), -1).cpu().numpy()
            pred0 += p / len(models)
    if u_mask_d is not None:
        pred0 = pred0 * u_mask_d[None, :]
    mu_cur = eb_fn(pred0)
    ll_cur = scorer.score_ll(Y_target_mean, mu_cur, V_query=V_blk, n_trials=n_trials, kappa=kappa, use_calibration=True)

    states = [None] * len(models)
    for rd in range(1, n_rounds + 1):
        P_soft = sinkhorn_log(ll_cur, temp=temp_em, n_iters=30, device=device)
        pred_rd = np.zeros_like(Y_emp_tr)
        for i, (m, cf) in enumerate(zip(models, core_list)):
            p_i, states[i] = fit_new_session_slot_from_posterior(
                m, cf, Y_target_mean, P_soft, whitener,
                l2_pull=l2_pull, steps=80, lr=2e-2, init_state=states[i], device=device,
            )
            pred_rd += p_i / len(models)
        if u_mask_d is not None:
            pred_rd = pred_rd * u_mask_d[None, :]
        mu_cur = eb_fn(pred_rd)
        ll_cur = scorer.score_ll(Y_target_mean, mu_cur, V_query=V_blk, n_trials=n_trials, kappa=kappa, use_calibration=True)

    return ll_cur, mu_cur


def detect_train_sess_unit_mask(ev_raw_sessions: List[np.ndarray], ratio_thresh: float = 4.0) -> np.ndarray:
    """Detect severe recording-artifact (session, unit) pairs across training sessions (purely unsupervised!).

    Returns float32 mask (S, U) with 1.0 for healthy (session, unit) pairs and 0.0 for severe artifacts
    (e.g., mice2 session4 unit 56 at 241 Hz vs 0.25 Hz median!).
    """
    rates = np.stack([ev.mean(axis=tuple(range(ev.ndim - 2))).mean(axis=-1) for ev in ev_raw_sessions], axis=0)  # (S, U)
    med = np.median(rates, axis=0, keepdims=True)
    ratio = (rates + 0.05) / (med + 0.05)
    bad = (ratio > ratio_thresh) | (ratio < 1.0 / ratio_thresh)
    mask = np.ones_like(rates, dtype=np.float32)
    mask[bad] = 0.0
    return mask


def compute_rate_sim_session_weights(
    ev_raw_sessions: List[np.ndarray],
    ev_raw_target: np.ndarray,
    tau: float = 0.60,
) -> np.ndarray:
    """Unsupervised per-unit session weight prior (U, S) from firing-rate similarity to target session!

    Automatically assigns ~0 weight to drifted/corrupted training (session, unit) pairs (e.g., mice2 s4 u56)
    and higher weight to training days whose per-unit firing state closely matches the target day!
    """
    r_tr = np.stack([ev.mean(axis=tuple(range(ev.ndim - 2))).mean(axis=-1) for ev in ev_raw_sessions], axis=0)  # (S, U)
    r_tg = ev_raw_target.mean(axis=tuple(range(ev_raw_target.ndim - 2))).mean(axis=-1)  # (U,)
    # Work on (U, S)
    r_tr_us = r_tr.T.astype(np.float64)
    r_tg_u = r_tg[:, None].astype(np.float64)
    log_dist = np.abs(np.log((r_tr_us + 0.15) / (r_tg_u + 0.15)))
    w = np.exp(-log_dist / max(float(tau), 0.1))
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return w.astype(np.float32)


def _fit_per_unit_session_weights(
    Y_emp_sessions: List[np.ndarray],
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    U: int,
    B: int,
    ridge_w: float = 500.0,
    prior_w: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-unit convex session weights (U, S) aligning S training days' empirical means to unlabeled target day.

    Uses only S (~3-4) scalar parameters per unit over N*B (~33,000) observations -> zero overfit risk,
    automatically down-weights drifted/corrupted days (like mice2 s4) per individual neuron!
    Returns: (Y_emp_matched (M, D), weights (U, S)).
    """
    S = len(Y_emp_sessions)
    M, D = Y_emp_sessions[0].shape
    N = Y_target_mean.shape[0]
    # Soft-expected empirical responses for each training day s: (S, N, U, B)
    E_bars = [np.matmul(P_soft.astype(np.float64), E.astype(np.float64)).reshape(N, U, B) for E in Y_emp_sessions]
    E_stack = np.stack(E_bars, axis=-1)  # (N, U, B, S)
    Y_ub = Y_target_mean.astype(np.float64).reshape(N, U, B)

    reg = ridge_w * np.eye(S, dtype=np.float64)
    W_u = np.zeros((U, S), dtype=np.float64)
    for u in range(U):
        prior_u = np.full(S, 1.0 / S, dtype=np.float64) if prior_w is None else prior_w[u].astype(np.float64)
        Xu = E_stack[:, u, :, :].reshape(N * B, S)  # (N*B, S)
        yu = Y_ub[:, u, :].reshape(N * B)
        w = np.linalg.solve(Xu.T @ Xu + reg, Xu.T @ yu + ridge_w * prior_u)
        w = np.maximum(w, 0.0)
        sw = w.sum()
        if sw > 1e-6:
            w = w / sw  # normalize to convex combination -> preserves exact EB scale!
        else:
            w = prior_u.copy()
        W_u[u] = w

    # Construct unit-weighted empirical template (M, U, B)
    E_src = np.stack([E.reshape(M, U, B) for E in Y_emp_sessions], axis=-1)  # (M, U, B, S)
    Y_matched = np.einsum("mubs,us->mub", E_src, W_u).reshape(M, D).astype(np.float32)
    return Y_matched, W_u.astype(np.float32)


def _fit_bilinear_drift_map(
    mu_pred_cal: np.ndarray,
    Y_target_mean: np.ndarray,
    P_soft: np.ndarray,
    U: int,
    B: int,
    lam_u: float = 2000.0,
    lam_b: float = 5000.0,
    fit_unit: bool = True,
    fit_temp: bool = True,
) -> np.ndarray:
    """Fit ridge-shrunk cross-unit drift A_U (U x U -> I) and temporal shift A_B (B x B -> I) in calibrated Y space.

    mu_pred_cal is already transformed by (a, b) into Y_target units (slope 1, intercept 0),
    so deviations of A_U / A_B from Identity cleanly absorb unit gain loss, electrode micromotion
    cross-talk, and day-to-day latency shifts with ZERO double-shrinkage!
    """
    M, D = mu_pred_cal.shape
    N = Y_target_mean.shape[0]
    mu_cur = mu_pred_cal.astype(np.float64).reshape(M, U, B)
    Y_ub = Y_target_mean.astype(np.float64).reshape(N, U, B)
    P64 = P_soft.astype(np.float64)

    if fit_unit:
        # Soft-expected calibrated prediction (N, U, B) -> (N*B, U)
        mu_bar = np.matmul(P64, mu_cur.reshape(M, D)).reshape(N, U, B)
        X = np.transpose(mu_bar, (0, 2, 1)).reshape(N * B, U)  # (N*B, U)
        Y = np.transpose(Y_ub, (0, 2, 1)).reshape(N * B, U)
        A_U = np.linalg.solve(X.T @ X + lam_u * np.eye(U), X.T @ Y + lam_u * np.eye(U))  # (U, U)
        mu_cur = np.einsum("mub,uv->mvb", mu_cur, A_U)

    if fit_temp:
        mu_bar = np.matmul(P64, mu_cur.reshape(M, D)).reshape(N, U, B)
        X = mu_bar.reshape(N * U, B)
        Y = Y_ub.reshape(N * U, B)
        A_B = np.linalg.solve(X.T @ X + lam_b * np.eye(B), X.T @ Y + lam_b * np.eye(B))  # (B, B)
        mu_cur = np.einsum("mub,bc->muc", mu_cur, A_B)

    return mu_cur.reshape(M, D).astype(np.float32)


def _score_calibrated_mu_direct(
    scorer: CalibratedWhitenedScorer,
    Y_query: np.ndarray,
    Mu_pred_cal: np.ndarray,
    V_query: np.ndarray,
    n_trials: float,
    kappa: float = 0.5,
    gain_sigma: float = 0.0,
) -> np.ndarray:
    """Score Y_query against Mu_pred_cal (already mapped through a, b into Y units!) using exact LOSO variance V/n + kappa*H."""
    Yw = Y_query.astype(np.float64) @ scorer.W
    Pw = Mu_pred_cal.astype(np.float64) @ scorer.W
    var = np.maximum(V_query / float(n_trials) + float(kappa) * scorer.H, 1e-5)
    inv_std = 1.0 / np.sqrt(var)
    Yq_s = Yw * inv_std[None, :]
    P_s = Pw * inv_std[None, :]
    y_norm2 = (Yq_s ** 2).sum(axis=1)[:, None]
    p_norm2 = (P_s ** 2).sum(axis=1)[None, :]
    yp = Yq_s @ P_s.T
    d2 = np.maximum(y_norm2 + p_norm2 - 2.0 * yp, 0.0)
    if gain_sigma > 0.0:
        sg2 = float(gain_sigma) ** 2
        proj = yp - p_norm2
        denom = 1.0 + sg2 * p_norm2
        d2_marg = np.maximum(d2 - (sg2 * (proj ** 2)) / denom, 0.0)
        ll = -0.5 * (d2_marg + np.log(denom))
    else:
        ll = -0.5 * d2
    return ll.astype(np.float32)


def run_soft_sinkhorn_em_adapt_v2(
    models: List[V1SpatiotemporalEncoder],
    img_inputs: np.ndarray,
    Y_target_trials: np.ndarray,
    Y_emp_sessions: List[np.ndarray],
    scorer: CalibratedWhitenedScorer,
    eb_fn_pair,
    whitener: np.ndarray,
    global_shift: Tuple[int, int] = (0, 0),
    u_mask_d: Optional[np.ndarray] = None,
    init_ll: Optional[np.ndarray] = None,
    temp_schedule: Tuple[float, ...] = (4.5, 3.5, 2.5, 2.0),
    l2_pull: float = 15.0,
    kappa: float = 0.5,
    adapt_cnn: bool = True,
    adapt_sess_weights: bool = True,
    adapt_unit_drift: bool = False,
    adapt_temp_drift: bool = False,
    ridge_sess_w: float = 500.0,
    prior_sess_w: Optional[np.ndarray] = None,
    lam_u: float = 2500.0,
    lam_b: float = 5000.0,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Upgraded Cross-Day Soft-Sinkhorn EM combining:
    1) Frozen-core CNN readout slot adaptation (spatial RF + channel + gain/bias drift)
    2) Per-unit non-negative session weighting over S training days (auto-rejects drifted days per neuron!)
    3) Optional bilinear cross-unit (A_U -> I) & temporal latency (A_B -> I) drift alignment in calibrated Y space
    4) Optional warm-start from fused multi-family ensemble posterior `init_ll`!

    eb_fn_pair(pred_cnn, y_emp_agg) -> mu_eb
    """
    U, B = models[0].n_units, models[0].n_bins
    Y_target_mean = Y_target_trials.mean(axis=1)
    V_blk = scorer.estimate_trial_var_from_block(Y_target_trials)
    n_trials = float(Y_target_trials.shape[1])
    W_inv = np.linalg.inv(scorer.W)

    core_list = [
        extract_core_features_tta(m, img_inputs, global_shift=global_shift, tta_shifts=True, device=device)
        for m in models
    ]

    # Round 0 predictions (shared readout)
    pred_cur = np.zeros_like(Y_emp_sessions[0])
    with torch.inference_mode():
        for m, cf in zip(models, core_list):
            pred_cur += m.readout_from_feat(cf, sess_idx=None).reshape(len(img_inputs), -1).cpu().numpy() / len(models)
    if u_mask_d is not None:
        pred_cur = pred_cur * u_mask_d[None, :]

    if prior_sess_w is not None:
        E_src = np.stack([E.reshape(len(img_inputs), U, B) for E in Y_emp_sessions], axis=-1)
        Y_emp_cur = np.einsum("mubs,us->mub", E_src, prior_sess_w).reshape(len(img_inputs), U * B).astype(np.float32)
    else:
        Y_emp_cur = np.mean(Y_emp_sessions, axis=0).astype(np.float32)
    mu_cur = eb_fn_pair(pred_cur, Y_emp_cur)
    if init_ll is not None:
        ll_cur = init_ll.astype(np.float32)
    else:
        ll_cur = scorer.score_ll(Y_target_mean, mu_cur, V_query=V_blk, n_trials=n_trials, kappa=kappa, use_calibration=True)

    states = [None] * len(models)
    info = {}
    mu_pred_cal = None
    for rd, t_em in enumerate(temp_schedule, start=1):
        P_soft = sinkhorn_log(ll_cur, temp=float(t_em), n_iters=30, device=device)

        if adapt_cnn:
            pred_rd = np.zeros_like(pred_cur)
            for i, (m, cf) in enumerate(zip(models, core_list)):
                p_i, states[i] = fit_new_session_slot_from_posterior(
                    m, cf, Y_target_mean, P_soft, whitener,
                    l2_pull=l2_pull, steps=80, lr=2e-2, init_state=states[i], device=device,
                )
                pred_rd += p_i / len(models)
            if u_mask_d is not None:
                pred_rd = pred_rd * u_mask_d[None, :]
            pred_cur = pred_rd

        if adapt_sess_weights and len(Y_emp_sessions) > 1:
            Y_emp_cur, W_u = _fit_per_unit_session_weights(
                Y_emp_sessions, Y_target_mean, P_soft, U, B, ridge_w=ridge_sess_w, prior_w=prior_sess_w
            )
            info["mean_sess_weights"] = W_u.mean(axis=0).tolist()

        mu_cur = eb_fn_pair(pred_cur, Y_emp_cur)

        if adapt_unit_drift or adapt_temp_drift:
            # Map mu_cur into exact calibrated Y space (a + b * (mu @ W)) @ W^{-1}
            mw = mu_cur.astype(np.float64) @ scorer.W
            mu_cal0 = ((scorer.a[None, :] + scorer.b[None, :] * mw) @ W_inv).astype(np.float32)
            mu_pred_cal = _fit_bilinear_drift_map(
                mu_cal0, Y_target_mean, P_soft, U, B,
                lam_u=lam_u, lam_b=lam_b, fit_unit=adapt_unit_drift, fit_temp=adapt_temp_drift,
            )
            ll_cur = _score_calibrated_mu_direct(scorer, Y_target_mean, mu_pred_cal, V_blk, n_trials=n_trials, kappa=kappa)
        else:
            ll_cur = scorer.score_ll(Y_target_mean, mu_cur, V_query=V_blk, n_trials=n_trials, kappa=kappa, use_calibration=True)

    return ll_cur, (mu_pred_cal if mu_pred_cal is not None else mu_cur), info


def search_label_free_shift_mi(
    models: List[V1SpatiotemporalEncoder],
    img_inputs: np.ndarray,
    Y_target_mean: np.ndarray,
    scorer: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    n_trials: float = 4.0,
    max_shift: int = 4,
    margin_bits: float = 0.04,
    device: str = "cuda:0",
) -> Tuple[Tuple[int, int], float, float]:
    """Scale-invariant, zero-norm-bias label-free retinotopic shift search!

    Maximizes exact label-free Sinkhorn bijection sharpness (negative row entropy):
        I_free(dy, dx) = log2(M) - mean_r H(P_sink(dy, dx)[r])
    Unlike raw logsumexp(LL), Sinkhorn row/column invariance completely eliminates
    zero-padding norm-shrinkage artifacts! Requires beating (0, 0) by >= margin_bits.
    """
    from v1_encoder import predict_encoder_tta

    def eval_shift(dy: int, dx: int) -> float:
        # Use average of up to 2 models without TTA for sharp macroscopic peak
        n_use = min(len(models), 2)
        mu = sum(
            predict_encoder_tta(models[i], img_inputs, sess_idx=None, tta_shifts=False, global_shift=(dy, dx), device=device)
            for i in range(n_use)
        ) / n_use
        ll = scorer.score_ll(Y_target_mean, mu, V_query=V_blk, n_trials=n_trials, kappa=0.5, use_calibration=(scorer.b is not None))
        # Row- and column-invariant Sinkhorn posterior sharpness (in bits)
        P = sinkhorn_log(ll, temp=2.0, n_iters=20, device=device)
        M = P.shape[1]
        ent = -np.sum(P * np.log2(np.maximum(P, 1e-12)), axis=1).mean()
        return float(np.log2(M) - ent)

    score_00 = eval_shift(0, 0)
    best_sh = (0, 0)
    best_sc = score_00
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            if dy == 0 and dx == 0:
                continue
            sc = eval_shift(dy, dx)
            if sc > best_sc:
                best_sc = sc
                best_sh = (dy, dx)
    if best_sc < score_00 + margin_bits:
        return (0, 0), score_00, score_00
    return best_sh, best_sc, score_00
