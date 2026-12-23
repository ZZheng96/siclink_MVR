"""Round 6 — Track 3A (`exp_r6_track3a_dwhite_gated.py`):
`D_white_gated` — Whitened-Subspace Nonlinear Gated (SwiGLU) Discriminative Decoder!

Breaks the 94% linear-in-y Gaussian ceiling by:
  1. Projecting causally pre-conditioned `rc12` (+ optional whitened latency/burst aux features) onto the
     top-K (K in {192, 320}) training-fold whitened signal-subspace coordinates `y_w = (y @ W[:, :K]) / sqrt(V[:K])`
     FIRST — stripping out the 35x correlated cortical noise wave before layer 1!
  2. Training a compact Residual SwiGLU / Gated-MLP with:
       - Trial Mixup (Beta(0.4, 0.4) on both neural inputs and OCF-soft-label targets)
       - Structured Coordinate-Group Dropout (cross-day robustness)
       - Physically Exact Additive N(0, sigma^2 I) White-Noise Augmentation
       - OCF-Soft-Label Cross-Entropy (`(1-beta)*one_hot + beta*softmax(O_dir/tau_ocf)`)
  3. Comparing BOTH head paradigms cleanly:
       - `visual_aligned`: Shift-covariant SwiGLU matching shift-warped V1 Gabor pyramid features (native T3 + T2 + Procrustes EM!)
       - `direct_2748`: Direct session-conditioned 2,748-class SwiGLU classifier!
  4. Evaluating STANDALONE and FUSED on top of `prod_v5 W_CLEAN` (ALL-8 T3 & ALL-8 T2 LOSO) + `v5.1` T2 Post-EM cache,
     with exact analytical SwapGuard E[OCF_null]!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from neural_decoder import adapt_contrastive_embeddings_from_posterior, load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_train_v5 import V5_CNN_VIEWS
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    extract_v1_pyramid_features_warped,
    wait_for_free_vram,
)

VIEWS7 = [v["name"] for v in V5_CNN_VIEWS] + ["KRR_v5", "C_contrastive_fine24_v5"]
W_CLEAN_7 = [0.20, 0.00, 0.14, 0.10, 0.28, 0.06, 0.22]


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.w3(self.drop(F.silu(a) * b))


class WhitenedSwiGLUDecoder(nn.Module):
    """Compact Residual SwiGLU Decoder operating directly in top-K whitened signal coordinates."""

    def __init__(
        self,
        in_dim: int,
        n_sessions: int,
        head_mode: str = "visual_aligned",
        vis_in_dim: int = 0,
        hidden_dim: int = 512,
        n_blocks: int = 3,
        emb_dim: int = 256,
        n_classes: int = N_CHARS_TRAIN,
        group_drop: float = 0.15,
        noise_std: float = 0.25,
    ):
        super().__init__()
        assert head_mode in ("visual_aligned", "direct_2748")
        self.in_dim = in_dim
        self.n_sessions = n_sessions
        self.head_mode = head_mode
        self.emb_dim = emb_dim
        self.group_drop = group_drop
        self.noise_std = noise_std

        self.in_norm = nn.LayerNorm(in_dim)
        self.sess_gamma = nn.Parameter(torch.ones(n_sessions, in_dim))
        self.sess_beta = nn.Parameter(torch.zeros(n_sessions, in_dim))

        self.stem = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([SwiGLUBlock(hidden_dim, hidden_dim, dropout=0.25) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)

        if head_mode == "visual_aligned":
            assert vis_in_dim > 0
            self.n_proj = nn.Linear(hidden_dim, emb_dim)
            # Compact visual SwiGLU projector mapping shift-warped V1 Gabor pyramid -> R^emb_dim
            self.v_proj = nn.Sequential(
                nn.Linear(vis_in_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(512, emb_dim),
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        else:
            self.cls_head = nn.Linear(hidden_dim, n_classes)

    def _apply_input_aug(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        if self.noise_std > 0.0:
            x = x + self.noise_std * torch.randn_like(x)
        if self.group_drop > 0.0:
            # Structured 8-coord group dropout + element scaling
            B, D = x.shape
            n_grp = max(1, D // 8)
            keep_g = (torch.rand(B, n_grp, device=x.device) >= self.group_drop).float() / (1.0 - self.group_drop)
            keep = keep_g.repeat_interleave(8, dim=1)[:, :D]
            if keep.shape[1] < D:
                keep = F.pad(keep, (0, D - keep.shape[1]), value=1.0)
            x = x * keep
        return x

    def encode_neural(self, x: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        x = self._apply_input_aug(x)
        x = self.in_norm(x)
        if sess_idx is not None:
            x = x * self.sess_gamma[sess_idx][None] + self.sess_beta[sess_idx][None]
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        if self.head_mode == "visual_aligned":
            return F.normalize(self.n_proj(h), dim=-1)
        return h

    def encode_visual(self, v_feats: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.v_proj(v_feats), dim=-1)

    def forward_logits(self, x: torch.Tensor, sess_idx: Optional[int] = None, Z_vis: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.encode_neural(x, sess_idx=sess_idx)
        if self.head_mode == "visual_aligned":
            assert Z_vis is not None
            scale = self.logit_scale.exp().clamp(max=50.0)
            return scale * (h @ Z_vis.T)
        return self.cls_head(h)

    def reg_loss(self) -> torch.Tensor:
        return 1.5 * ((self.sess_gamma - 1.0).square().mean() + self.sess_beta.square().mean())


def build_whitened_subspace_features(
    Y_tr_list: List[np.ndarray],        # S arrays (N, R, U, B)
    Y_val_list: List[np.ndarray],       # S_val arrays (N, R_v, U, B)
    K_sub: int,
    aux_tr_list: Optional[List[np.ndarray]] = None,   # S arrays (N, R, U, 2)
    aux_val_list: Optional[List[np.ndarray]] = None,  # S_val arrays (N, R_v, U, 2)
    alpha: float = 0.45,
    k_aux: int = 48,
) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
    """Zero-leakage top-K whitened signal-subspace projection (+ optional whitened aux latency/burst modes)."""
    N, R, U, B = Y_tr_list[0].shape
    D = U * B
    bessel = float(R) / max(float(R) - 1.0, 1.0)
    res = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_list], axis=0) * math.sqrt(bessel)
    tmpl = np.mean([Y.mean(1).reshape(N, D) for Y in Y_tr_list], axis=0)
    sc = CalibratedWhitenedScorer(alpha=alpha).fit_basis(res, tmpl)
    K_eff = min(int(K_sub), D)
    W_K = sc.W[:, :K_eff]
    inv_sd = 1.0 / np.sqrt(np.maximum(sc.V_base[:K_eff], 1e-4))
    P_mat = (W_K * inv_sd[None, :]).astype(np.float32)

    tr_out = [np.matmul(Y.reshape(N, R, D), P_mat).astype(np.float32) for Y in Y_tr_list]
    val_out = [np.matmul(Y.reshape(Y.shape[0], Y.shape[1], D), P_mat).astype(np.float32) for Y in Y_val_list]
    tot_dim = K_eff

    if aux_tr_list is not None and aux_val_list is not None:
        Da = U * 2
        res_a = np.concatenate([(A - A.mean(1, keepdims=True)).reshape(-1, Da) for A in aux_tr_list], axis=0) * math.sqrt(bessel)
        tmpl_a = np.mean([A.mean(1).reshape(N, Da) for A in aux_tr_list], axis=0)
        sc_a = CalibratedWhitenedScorer(alpha=0.50).fit_basis(res_a, tmpl_a)
        Ka_eff = min(int(k_aux), Da)
        Pa = (sc_a.W[:, :Ka_eff] / np.sqrt(np.maximum(sc_a.V_base[:Ka_eff], 1e-4))[None, :]).astype(np.float32)
        tr_out = [np.concatenate([t, np.matmul(A.reshape(N, R, Da), Pa)], axis=-1).astype(np.float32) for t, A in zip(tr_out, aux_tr_list)]
        val_out = [np.concatenate([v, np.matmul(A.reshape(A.shape[0], A.shape[1], Da), Pa)], axis=-1).astype(np.float32) for v, A in zip(val_out, aux_val_list)]
        tot_dim += Ka_eff

    return tr_out, val_out, tot_dim


def train_dwhite_gated(
    X_tr_list: List[np.ndarray],        # S arrays (N, R, D_in)
    O_dir: np.ndarray,
    head_mode: str = "visual_aligned",
    V_sess_list: Optional[List[np.ndarray]] = None,  # S arrays (N, D_vis) for visual_aligned
    ocf_beta: float = 0.35,
    tau_ocf: float = 8.0,
    mixup_prob: float = 0.50,
    sess_drop_prob: float = 0.30,
    epochs: int = 90,
    batch_size: int = 192,
    lr: float = 2.0e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> WhitenedSwiGLUDecoder:
    """Fast GPU trainer for `WhitenedSwiGLUDecoder` (~30-45s per model, <1.0 GB VRAM!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X_tr_list)
    N, R, D_in = X_tr_list[0].shape
    vis_dim = V_sess_list[0].shape[1] if (head_mode == "visual_aligned" and V_sess_list is not None) else 0

    model = WhitenedSwiGLUDecoder(
        in_dim=D_in, n_sessions=S, head_mode=head_mode, vis_in_dim=vis_dim,
        hidden_dim=512, n_blocks=3, emb_dim=256, n_classes=N, group_drop=0.15, noise_std=0.25,
    ).to(device)

    Xs_t = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=device) for x in X_tr_list], dim=0)  # (S, N, R, D_in)
    Vs_t = (
        [torch.as_tensor(v, dtype=torch.float32, device=device) for v in V_sess_list]
        if (head_mode == "visual_aligned" and V_sess_list is not None) else None
    )

    # Precompute OCF-soft-label target matrix Q[gt, c] = (1-beta)*I + beta*softmax(O_dir[c, gt] / tau_ocf)
    with torch.no_grad():
        Ot = torch.as_tensor(O_dir.T, dtype=torch.float32, device=device)  # Ot[gt, pred] = O_dir[pred, gt]
        Q_ocf = torch.softmax(Ot / float(tau_ocf), dim=-1)
        eye = torch.eye(N, dtype=torch.float32, device=device)
        Q_tgt = (1.0 - float(ocf_beta)) * eye + float(ocf_beta) * Q_ocf
        del Ot, Q_ocf, eye

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15)

    ema_params = None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st:st + batch_size]
            B_sz = len(idx)
            opt.zero_grad(set_to_none=True)
            loss_tot = 0.0
            for s in range(S):
                # Sample single trial (55%) or random 2-trial / full-rep average (45%) for both T3 & T2 SNR calibration!
                u_draw = torch.rand(1).item()
                if u_draw < 0.55:
                    r1 = torch.randint(0, R, (B_sz,), device=device)
                    xb = Xs_t[s, idx, r1]
                elif u_draw < 0.85:
                    r1 = torch.randint(0, R, (B_sz,), device=device)
                    r2 = torch.randint(0, R, (B_sz,), device=device)
                    xb = 0.5 * (Xs_t[s, idx, r1] + Xs_t[s, idx, r2])
                else:
                    xb = Xs_t[s, idx].mean(dim=1)
                qt = Q_tgt[idx]

                # Trial Mixup (cross-character convex mixing with exact soft-label interpolation!)
                if mixup_prob > 0.0 and torch.rand(1).item() < mixup_prob:
                    mp = torch.randperm(B_sz, device=device)
                    lam_m = float(np.random.beta(0.4, 0.4))
                    xb = lam_m * xb + (1.0 - lam_m) * xb[mp]
                    qt = lam_m * qt + (1.0 - lam_m) * qt[mp]

                si = None if torch.rand(1).item() < sess_drop_prob else s
                Z_v = model.encode_visual(Vs_t[s]) if Vs_t is not None else None
                logits = model.forward_logits(xb, sess_idx=si, Z_vis=Z_v)
                log_p = F.log_softmax(logits, dim=-1)
                loss_s = -(qt * log_p).sum(dim=-1).mean() / float(S)
                loss_s.backward()
                loss_tot += float(loss_s.item())
            model.reg_loss().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
    model.eval()
    del Xs_t, Q_tgt
    if Vs_t is not None:
        del Vs_t
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def score_dwhite_models(
    models: List[WhitenedSwiGLUDecoder],
    X_query: np.ndarray,           # (N, K_tr, D_in)
    sess_idx: Optional[int] = None,
    V_query: Optional[np.ndarray] = None,  # (M, D_vis) if visual_aligned
    return_embs: bool = False,
    device: str = "cuda:0",
):
    N, K_tr, D_in = X_query.shape
    head_mode = models[0].head_mode
    if head_mode == "visual_aligned":
        Vt = torch.as_tensor(V_query, dtype=torch.float32, device=device)
        zv_l, zn_l, sc_l = [], [], []
        ll = np.zeros((N, len(V_query)), dtype=np.float64)
        for m in models:
            m.eval()
            zv = m.encode_visual(Vt)
            zn_tr = torch.zeros((N, m.emb_dim), dtype=torch.float32, device=device)
            for k in range(K_tr):
                xt = torch.as_tensor(X_query[:, k], dtype=torch.float32, device=device)
                zn_tr += m.encode_neural(xt, sess_idx=sess_idx)
            zn_tr = F.normalize(zn_tr, dim=-1)
            if K_tr > 1:
                xm = torch.as_tensor(X_query.mean(1), dtype=torch.float32, device=device)
                zn_m = m.encode_neural(xm, sess_idx=sess_idx)
                zn = F.normalize(0.5 * zn_tr + 0.5 * zn_m, dim=-1)
            else:
                zn = zn_tr
            sc = float(m.logit_scale.exp().clamp(max=50.0).item())
            ll += (sc * (zn @ zv.T).cpu().numpy().astype(np.float64)) / len(models)
            zv_l.append(zv.cpu().numpy().astype(np.float32))
            zn_l.append(zn.cpu().numpy().astype(np.float32))
            sc_l.append(sc)
        if return_embs:
            return ll.astype(np.float32), zv_l, zn_l, sc_l
        return ll.astype(np.float32)
    else:
        ll = np.zeros((N, N_CHARS_TRAIN), dtype=np.float64)
        for m in models:
            m.eval()
            acc = torch.zeros((N, N_CHARS_TRAIN), dtype=torch.float32, device=device)
            for k in range(K_tr):
                xt = torch.as_tensor(X_query[:, k], dtype=torch.float32, device=device)
                acc += m.forward_logits(xt, sess_idx=sess_idx) / float(K_tr)
            if K_tr > 1:
                xm = torch.as_tensor(X_query.mean(1), dtype=torch.float32, device=device)
                acc = 0.5 * acc + 0.5 * m.forward_logits(xm, sess_idx=sess_idx)
            ll += acc.cpu().numpy().astype(np.float64) / len(models)
        return ll.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default="t3,t2")
    ap.add_argument("--n-seeds", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    out_dir = PROD_V6_DIR / "track3a_dwhite"
    out_dir.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    tasks = [x.strip() for x in args.tasks.split(",")]
    out_json = {}

    # =========================================================================
    # PART 1: TASK 3 ALL-8 BENCHMARK (STANDALONE + FUSED WITH W_CLEAN!)
    # =========================================================================
    if "t3" in tasks:
        print("\n" + "=" * 124)
        print(f"TRACK 3A-T3: `D_white_gated` ALL-8 TASK 3 BENCHMARK (K in {{192, 320}}, visual_aligned vs direct_2748, n_seeds={args.n_seeds})")
        print("=" * 124, flush=True)
        configs = [
            ("vis_K192_aux",    192, True,  "visual_aligned"),
            ("vis_K320_aux",    320, True,  "visual_aligned"),
            ("vis_K320_noaux",  320, False, "visual_aligned"),
            ("dir_K320_aux",    320, True,  "direct_2748"),
        ]
        oof_t3: Dict[str, Dict[Tuple[str, int], np.ndarray]] = {c[0]: {} for c in configs}

        for mouse in ("mice1", "mice2"):
            ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
            _, aux_raw, _ = load_mouse_fine_train(mouse)
            sh3 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
            Y_tr_3, Y_val_3, A_tr_3, A_val_3 = [], [], [], []
            for s in range(4):
                tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
                Y_tr_3.append(tr3); Y_val_3.append(te1)
                atr, mu_a, sd_a = zscore_session(aux_raw[s, :, :3])
                ate = ((aux_raw[s, :, 3:4] - mu_a) / sd_a).astype(np.float32)
                A_tr_3.append(atr); A_val_3.append(ate)

            # Shift-warped V1 Gabor pyramid banks for visual_aligned head (strictly label-free!)
            V_s3 = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh3[s, 0]), float(sh3[s, 1]), ref_stats=ref_stats, device=device)[0] for s in range(4)]

            for cname, K_sub, use_aux, hmode in configs:
                t_c = time.time()
                X_tr, X_val, D_in = build_whitened_subspace_features(
                    Y_tr_3, Y_val_3, K_sub=K_sub,
                    aux_tr_list=(A_tr_3 if use_aux else None),
                    aux_val_list=(A_val_3 if use_aux else None),
                )
                wait_for_free_vram(1.5)
                ms = [
                    train_dwhite_gated(
                        X_tr, O_dir, head_mode=hmode, V_sess_list=(V_s3 if hmode == "visual_aligned" else None),
                        sess_drop_prob=0.15, epochs=90, batch_size=192, lr=2.0e-3, seed=9100 + sd * 19, device=device,
                    )
                    for sd in range(args.n_seeds)
                ]
                for s in range(4):
                    ll_s = score_dwhite_models(ms, X_val[s], sess_idx=s, V_query=(V_s3[s] if hmode == "visual_aligned" else None), device=device)
                    oof_t3[cname][(mouse, s)] = ll_s
                    np.save(out_dir / f"oof_T3_{cname}_{mouse}_s{s+1}.npy", ll_s)
                del ms; torch.cuda.empty_cache()
                print(f"  [T3 {mouse} {cname:16s} D_in={D_in:3d}] trained {args.n_seeds} seeds in {time.time()-t_c:4.1f}s", flush=True)

        # Evaluate standalone + fused onto prod_v5 W_CLEAN ALL-8 T3!
        v5_lls = {(m, s): [np.load(PROD_V5_DIR / m / vn / f"oof_T3_s{s+1}.npy") for vn in VIEWS7] for m in ("mice1", "mice2") for s in range(4)}
        t_v5 = {(m, vi, s): fit_global_temp_nll(v5_lls[(m, s)][vi], all_chars, device=device) for m in ("mice1", "mice2") for vi in range(len(VIEWS7)) for s in range(4)}

        # Compute exact W_CLEAN baseline
        base_ocfs, base_dsgs, base_mis = [], [], []
        for m in ("mice1", "mice2"):
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                ts_v5 = [float(np.mean([t_v5[(m, vi, cs)] for cs in cs_l])) for vi in range(len(VIEWS7))]
                cal_f = [fuse_calibrated_lls(v5_lls[(m, cs)], W_CLEAN_7, ts_v5) for cs in cs_l]
                t_post = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_f]))
                ll_v = fuse_calibrated_lls(v5_lls[(m, vs)], W_CLEAN_7, ts_v5)
                r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t_post * 0.90, device=device)
                base_ocfs.append(r["OCF"]); base_dsgs.append(r["ex_dSG"]); base_mis.append(r["MI"])
        b_all8 = float(np.mean(base_ocfs))
        print(f"\n  [BASELINE prod_v5 W_CLEAN T3] ALL8={b_all8:6.3f} ex_dSG={np.mean(base_dsgs):+6.3f} MI={np.mean(base_mis):.3f}b | m1={np.mean(base_ocfs[:4]):5.2f} m2={np.mean(base_ocfs[4:]):5.2f}", flush=True)

        t3_sum = {"base_wclean": {"ALL8": b_all8, "ex_dSG": float(np.mean(base_dsgs)), "MI": float(np.mean(base_mis))}}
        for cname, _, _, _ in configs:
            # Standalone
            t_dw = {(m, s): fit_global_temp_nll(oof_t3[cname][(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}
            ts_dw = {(m, s): fit_sinkhorn_temp_nll(oof_t3[cname][(m, s)], all_chars, n_iters=40, device=device) for m in ("mice1", "mice2") for s in range(4)}
            st_o, st_d, st_mi, st_t1 = [], [], [], []
            for m in ("mice1", "mice2"):
                for vs in range(4):
                    cs_l = [s for s in range(4) if s != vs]
                    tc = float(np.mean([ts_dw[(m, cs)] for cs in cs_l]))
                    r = eval_ll_exact_analytical(oof_t3[cname][(m, vs)], all_chars, O_dir, sink_temp=tc * 0.90, device=device)
                    st_o.append(r["OCF"]); st_d.append(r["ex_dSG"]); st_mi.append(r["MI"]); st_t1.append(r["Top1"])
            print(f"  [{cname:16s} STANDALONE] ALL8={np.mean(st_o):6.3f} ex_dSG={np.mean(st_d):+6.3f} MI={np.mean(st_mi):.3f}b T1={np.mean(st_t1):4.2f}% | m1={np.mean(st_o[:4]):5.2f} m2={np.mean(st_o[4:]):5.2f}", flush=True)
            fus = {}
            for w_dw in (0.05, 0.10, 0.15, 0.20):
                fo, fd, fmi, ft1 = [], [], [], []
                for m in ("mice1", "mice2"):
                    for vs in range(4):
                        cs_l = [s for s in range(4) if s != vs]
                        ts_v5 = [float(np.mean([t_v5[(m, vi, cs)] for cs in cs_l])) for vi in range(len(VIEWS7))]
                        td_c = float(np.mean([t_dw[(m, cs)] for cs in cs_l]))
                        ws = [w * (1.0 - w_dw) for w in W_CLEAN_7] + [w_dw]
                        cal_f = [fuse_calibrated_lls(v5_lls[(m, cs)] + [oof_t3[cname][(m, cs)]], ws, ts_v5 + [td_c]) for cs in cs_l]
                        t_post = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_f]))
                        ll_v = fuse_calibrated_lls(v5_lls[(m, vs)] + [oof_t3[cname][(m, vs)]], ws, ts_v5 + [td_c])
                        r = eval_ll_exact_analytical(ll_v, all_chars, O_dir, sink_temp=t_post * 0.90, device=device)
                        fo.append(r["OCF"]); fd.append(r["ex_dSG"]); fmi.append(r["MI"]); ft1.append(r["Top1"])
                mo = float(np.mean(fo))
                fus[f"{w_dw:.2f}"] = {"ALL8": mo, "delta": mo - b_all8, "ex_dSG": float(np.mean(fd)), "MI": float(np.mean(fmi)), "m1": float(np.mean(fo[:4])), "m2": float(np.mean(fo[4:]))}
                print(f"    +Fused w={w_dw:.2f}: ALL8={mo:6.3f} ({mo-b_all8:+6.3f}) ex_dSG={np.mean(fd):+6.3f} MI={np.mean(fmi):.3f}b | m1={np.mean(fo[:4]):5.2f} m2={np.mean(fo[4:]):5.2f}", flush=True)
            t3_sum[cname] = {"standalone": {"ALL8": float(np.mean(st_o)), "ex_dSG": float(np.mean(st_d)), "MI": float(np.mean(st_mi)), "m1": float(np.mean(st_o[:4])), "m2": float(np.mean(st_o[4:]))}, "fused": fus}
        out_json["t3"] = t3_sum

    # =========================================================================
    # PART 2: TASK 2 ALL-8 LOSO BENCHMARK (PRE-EM + PROCRUSTES EM + FUSED WITH v5.1!)
    # =========================================================================
    if "t2" in tasks:
        print("\n" + "=" * 124)
        print(f"TRACK 3A-T2: `D_white_gated` ALL-8 TASK 2 LOSO (visual_aligned K=192/320 + Procrustes EM + v5.1 Fusion)")
        print("=" * 124, flush=True)
        t2_cfgs = [("vis_K192_aux", 192, True), ("vis_K320_aux", 320, True)]
        oof_t2_pre = {c[0]: {} for c in t2_cfgs}
        oof_t2_proc = {c[0]: {} for c in t2_cfgs}
        t2_sg_nulls = []

        for mouse in ("mice1", "mice2"):
            ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
            _, aux_raw, _ = load_mouse_fine_train(mouse)
            aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

            # Preload v5.1 Post-EM OOF cache for strictly LOFO temperature calibration of P_v51
            v51_m = [np.load(PROD_V5_DIR / "t2_v5_1_cv_cache" / f"{mouse}_s{s+1}.npz", allow_pickle=False)["em5_mg_qp08"] for s in range(4)]
            t_51_m = [fit_global_temp_nll(v51_m[s], all_chars, device=device) for s in range(4)]

            for val_s in range(4):
                tr_ss = [s for s in range(4) if s != val_s]
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
                a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
                with np.load(a1_dir / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    val_sh = tuple(float(x) for x in zm["val_shift"])
                sh_tr = np.mean([torch.load(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)["sess_shifts"] for sd in range(2)], axis=0)
                V_tr = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh_tr[k, 0]), float(sh_tr[k, 1]), ref_stats=ref_stats, device=device)[0] for k in range(3)]
                V_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, val_sh[0], val_sh[1], ref_stats=ref_stats, device=device)

                # Load v5.1 Post-EM posterior P_v51 with strictly LOFO temperature (zero label leakage!)
                ll_v51 = v51_m[val_s]
                t_51_cal = float(np.mean([t_51_m[cs] for cs in tr_ss]))
                P_v51 = sinkhorn_log(ll_v51, temp=t_51_cal * 0.90, n_iters=35, device=device)

                for cname, K_sub, use_aux in t2_cfgs:
                    X_tr, X_val_l, D_in = build_whitened_subspace_features(
                        Y_tr, [Y_val], K_sub=K_sub,
                        aux_tr_list=([aux_z[s] for s in tr_ss] if use_aux else None),
                        aux_val_list=([aux_z[val_s]] if use_aux else None),
                    )
                    wait_for_free_vram(1.5)
                    ms = [
                        train_dwhite_gated(
                            X_tr, O_dir, head_mode="visual_aligned", V_sess_list=V_tr,
                            sess_drop_prob=0.40, epochs=90, batch_size=192, lr=2.0e-3, seed=9200 + val_s * 30 + sd * 13, device=device,
                        )
                        for sd in range(args.n_seeds)
                    ]
                    ll_pre, zv_l, zn_l, sc_l = score_dwhite_models(ms, X_val_l[0], sess_idx=None, V_query=V_val, return_embs=True, device=device)
                    ll_proc = adapt_contrastive_embeddings_from_posterior(zv_l, zn_l, sc_l, P_v51, mode="procrustes", lam=150.0)
                    oof_t2_pre[cname][(mouse, val_s)] = ll_pre
                    oof_t2_proc[cname][(mouse, val_s)] = ll_proc
                    np.save(out_dir / f"oof_T2_pre_{cname}_{mouse}_s{val_s+1}.npy", ll_pre)
                    np.save(out_dir / f"oof_T2_proc_{cname}_{mouse}_s{val_s+1}.npy", ll_proc)

                    # Mandatory SwapGuard check on 4 folds (permuted neural rows into Procrustes!)
                    if cname == "vis_K320_aux" and ((mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3))):
                        perm = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                        P_null = sinkhorn_log(ll_v51[perm], temp=t_51_cal * 0.90, n_iters=35, device=device)
                        ll_null = adapt_contrastive_embeddings_from_posterior(zv_l, [z[perm] for z in zn_l], sc_l, P_null, mode="procrustes", lam=150.0)
                        rn = eval_ll_exact_analytical(ll_null, all_chars, O_dir, sink_temp=1.0, device=device)
                        t2_sg_nulls.append((f"{mouse}_s{val_s+1}", round(rn["OCF"], 2), round(rn["Top1"], 2)))
                    del ms; torch.cuda.empty_cache()
                print(f"  [T2 {mouse} s{val_s+1}] done", flush=True)

        # Evaluate standalone + fused onto v5.1 AND Track 1A mg49_au_t065_p15 Post-EM ALL-8 caches!
        au_dir = PROD_V6_DIR / "track1a_au_cache_au"
        use_au_base = (au_dir / "mice2_s4.npz").exists()
        base_tag = "t1a_mg49_au" if use_au_base else "v51"
        v51_em = {
            (m, s): (
                np.load(au_dir / f"{m}_s{s+1}.npz", allow_pickle=False)["mg49_au_t065_p15"]
                if use_au_base else
                np.load(PROD_V5_DIR / "t2_v5_1_cv_cache" / f"{m}_s{s+1}.npz", allow_pickle=False)["em5_mg_qp08"]
            )
            for m in ("mice1", "mice2") for s in range(4)
        }
        t_51 = {(m, s): fit_global_temp_nll(v51_em[(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}

        # Baseline exact analytical
        b_o, b_d, b_mi = [], [], []
        for m in ("mice1", "mice2"):
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                tc = float(np.mean([t_51[(m, cs)] for cs in cs_l]))
                r = eval_ll_exact_analytical(v51_em[(m, vs)], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                b_o.append(r["OCF"]); b_d.append(r["ex_dSG"]); b_mi.append(r["MI"])
        b2_all8 = float(np.mean(b_o))
        print(f"\n  [BASELINE {base_tag} T2 Post-EM] ALL8={b2_all8:6.3f} ex_dSG={np.mean(b_d):+6.3f} MI={np.mean(b_mi):.3f}b | m1={np.mean(b_o[:4]):5.2f} m2={np.mean(b_o[4:]):5.2f}", flush=True)

        t2_sum = {"base_v51": {"ALL8": b2_all8, "ex_dSG": float(np.mean(b_d)), "MI": float(np.mean(b_mi))}, "sg_nulls": t2_sg_nulls}
        for cname, _, _ in t2_cfgs:
            for stage_k, lld in (("pre", oof_t2_pre[cname]), ("proc", oof_t2_proc[cname])):
                t_dw = {(m, s): fit_global_temp_nll(lld[(m, s)], all_chars, device=device) for m in ("mice1", "mice2") for s in range(4)}
                so, sd, smi = [], [], []
                for m in ("mice1", "mice2"):
                    for vs in range(4):
                        cs_l = [s for s in range(4) if s != vs]
                        tc = float(np.mean([t_dw[(m, cs)] for cs in cs_l]))
                        r = eval_ll_exact_analytical(lld[(m, vs)], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                        so.append(r["OCF"]); sd.append(r["ex_dSG"]); smi.append(r["MI"])
                print(f"  [T2 {cname:14s} {stage_k:4s} STANDALONE] ALL8={np.mean(so):6.3f} ex_dSG={np.mean(sd):+6.3f} MI={np.mean(smi):.3f}b | m1={np.mean(so[:4]):5.2f} m2={np.mean(so[4:]):5.2f}", flush=True)
                fus = {}
                if stage_k == "proc":
                    for w_dw in (0.04, 0.08, 0.12, 0.16):
                        fused8 = []
                        for m in ("mice1", "mice2"):
                            for vs in range(4):
                                cs_l = [s for s in range(4) if s != vs]
                                t51_c = float(np.mean([t_51[(m, cs)] for cs in cs_l]))
                                td_c = float(np.mean([t_dw[(m, cs)] for cs in cs_l]))
                                fused8.append(fuse_calibrated_lls([v51_em[(m, vs)], lld[(m, vs)]], [1.0 - w_dw, w_dw], [t51_c, td_c]))
                        tl = [fit_global_temp_nll(ll, all_chars, device=device) for ll in fused8]
                        fo, fd, fmi = [], [], []
                        for fi in range(8):
                            bm = 0 if fi < 4 else 4
                            tc = float(np.mean([tl[j] for j in range(bm, bm + 4) if j != fi]))
                            r = eval_ll_exact_analytical(fused8[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
                            fo.append(r["OCF"]); fd.append(r["ex_dSG"]); fmi.append(r["MI"])
                        mo = float(np.mean(fo))
                        fus[f"{w_dw:.2f}"] = {"ALL8": mo, "delta": mo - b2_all8, "ex_dSG": float(np.mean(fd)), "MI": float(np.mean(fmi)), "m1": float(np.mean(fo[:4])), "m2": float(np.mean(fo[4:]))}
                        print(f"    +Fused w={w_dw:.2f}: ALL8={mo:6.3f} ({mo-b2_all8:+6.3f}) ex_dSG={np.mean(fd):+6.3f} MI={np.mean(fmi):.3f}b | m1={np.mean(fo[:4]):5.2f} m2={np.mean(fo[4:]):5.2f}", flush=True)
                t2_sum[f"{cname}_{stage_k}"] = {"standalone": {"ALL8": float(np.mean(so)), "ex_dSG": float(np.mean(sd)), "MI": float(np.mean(smi))}, "fused": fus}
        print(f"  4-Fold Procrustes SwapGuard NULL: {t2_sg_nulls}", flush=True)
        out_json["t2"] = t2_sum

    p_out = PROD_V6_DIR / "track3a_dwhite_gated.json"
    p_out.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 3A COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {p_out} <<<", flush=True)


if __name__ == "__main__":
    main()
