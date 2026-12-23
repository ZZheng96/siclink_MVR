"""Round 6 — Track 3B (`exp_r6_track3b_rf_rerank.py`):
`R_rf_rerank` — RF-Aligned Top-64 Local Cross-Attention Pairwise Reranker!

Strictly OOF (trains on 3 OOF sessions `cal_ss`, evaluates on held-out `val_s`) across ALL-8 Task 3 & ALL-8 Task 2:
  1. For each query `i` and its Top-64 base ensemble candidates `c in C_i`:
     - Extracts each unit's local RF visual energy `||hc_{c,u}||` at its learned spatial RF `(y_u, x_u)` (from `A1`),
     - Computes 9 nonlinear local neural-visual residual features per unit (early/late SE, dot, ReLU burst excess,
       ReLU silence deficit, peak amplitude mismatch, RF-energy interaction — capturing asymmetric threshold
       nonlinearities that symmetric Gaussian MSE cannot!),
     - Combines with per-view standardized scores (`A1, A3, A4, A5, KRR, C`) & base Sinkhorn posterior margins.
  2. Applies 2-layer Cross-Candidate Self-Attention over Top-64 with pairwise `O_dir[c, c']` visual-similarity
     attention bias so confusors (`土/士`, `日/曰`) directly compare local RF residuals!
  3. Trains with **SwapGuard-centered Expected-OCF (`O_dir - u_row`) + Top-64 CE** — mathematically preventing
     generic-hub shortcuts while optimizing exact `Delta_SwapGuard`!
  4. Verified with BOTH exact analytical `E[OCF_null]` AND full neural-row-permutation SwapGuard!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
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
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_stn_core_features_tta,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
)

VIEWS7 = [v["name"] for v in V5_CNN_VIEWS] + ["KRR_v5", "C_contrastive_fine24_v5"]
ACTIVE_IDX = [0, 2, 3, 4, 5, 6]  # A1, A3, A4, A5, KRR, C (dropping A2)
W_CLEAN_7 = [0.20, 0.00, 0.14, 0.10, 0.28, 0.06, 0.22]


class PairwiseVisualAttnBlock(nn.Module):
    """Cross-candidate Multi-Head Self-Attention with exact O_dir[c, c'] pairwise visual-similarity attention bias."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.vis_bias_w = nn.Parameter(torch.linspace(0.5, 2.5, n_heads))  # per-head visual similarity attention gain
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, vis_sim: torch.Tensor) -> torch.Tensor:
        # x: (B, M, D), vis_sim: (B, M, M) in [0, 1]
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, M, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = attn + self.vis_bias_w[None, :, None, None] * vis_sim[:, None, :, :]
        w = self.drop(torch.softmax(attn, dim=-1))
        out = (w @ v).transpose(1, 2).reshape(B, M, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x


class RFRerankerNet(nn.Module):
    """Compact RF-Aligned Local Neural-Visual + Cross-Candidate Pairwise Reranker (zero-init residual delta!)."""

    def __init__(self, n_units: int, n_view_feats: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, max_delta: float = 3.0):
        super().__init__()
        self.n_units = n_units
        self.max_delta = float(max_delta)

        # Compact per-unit nonlinear neural-visual residual encoder (9 local features -> 16 -> attention pooled to 32)
        self.unit_mlp = nn.Sequential(
            nn.Linear(9, 16),
            nn.GELU(),
            nn.Linear(16, 16),
        )
        self.unit_emb = nn.Parameter(torch.randn(n_units, 16) * 0.05)
        self.unit_attn = nn.Linear(16, 2)  # 2 unit-pooling heads (e.g., match vs mismatch focus!)

        self.in_proj = nn.Sequential(
            nn.Linear(n_view_feats + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.layers = nn.ModuleList([PairwiseVisualAttnBlock(d_model, n_heads, dropout=0.20) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, 1)
        # Zero-initialize output head so epoch 0 == exact base ensemble!
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, view_feats: torch.Tensor, unit_feats: torch.Tensor, vis_sim: torch.Tensor) -> torch.Tensor:
        """
        view_feats: (B, M, F_v)
        unit_feats: (B, M, U, 9)
        vis_sim:    (B, M, M) in [0, 1]
        Returns bounded logit correction delta (B, M).
        """
        uh = self.unit_mlp(unit_feats) + self.unit_emb[None, None, :, :]  # (B, M, U, 16)
        uw = torch.softmax(self.unit_attn(uh), dim=2)  # (B, M, U, 2)
        u_pool = torch.einsum("bmud,bmuh->bmhd", uh, uw).reshape(view_feats.shape[0], view_feats.shape[1], 32)
        h = self.in_proj(torch.cat([view_feats, u_pool], dim=-1))
        for layer in self.layers:
            h = layer(h, vis_sim)
        delta = self.out_head(self.out_norm(h)).squeeze(-1)
        return self.max_delta * torch.tanh(delta)


@torch.no_grad()
def compute_batch_unit_rf_feats(
    Y_b: torch.Tensor,         # (B, U, 12) observed neural response (noise-normalized per unit-bin)
    Mu_cand: torch.Tensor,     # (B, M, U, 12) predicted templates for Top-M candidates
    RF_e_cand: torch.Tensor,   # (B, M, U) local RF visual energy ||hc_{c,u}|| (standardized)
) -> torch.Tensor:
    """Compute 9 nonlinear local neural-visual match features per unit on the fly (<1ms, <30MB VRAM!)."""
    y = Y_b[:, None, :, :]  # (B, 1, U, 12)
    r = y - Mu_cand         # (B, M, U, 12)
    B_bins = r.shape[-1]
    half = B_bins // 2

    f1 = r.square().mean(dim=-1)                       # total local SE
    f2 = r[..., :half].square().mean(dim=-1)           # early onset SE
    f3 = r[..., half:].square().mean(dim=-1)           # late sustained SE
    f4 = (y * Mu_cand).mean(dim=-1)                    # temporal dot product
    f5 = F.relu(r).mean(dim=-1)                        # asymmetric positive burst excess
    f6 = F.relu(-r).mean(dim=-1)                       # asymmetric expected-spike deficit
    f7 = y.max(dim=-1).values - Mu_cand.max(dim=-1).values  # peak burst amplitude mismatch
    f8 = RF_e_cand                                     # local RF visual stroke energy
    f9 = f4 * RF_e_cand                                # local neural-visual energy interaction
    return torch.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], dim=-1).clamp(-10.0, 10.0)


def build_topM_view_feats(
    ll_base: np.ndarray,
    view_lls: List[np.ndarray],
    P_base: np.ndarray,
    cand_idx: np.ndarray,  # (N, M)
) -> np.ndarray:
    """Build candidate-relative per-view score features (N, M, F_v) with ZERO candidate-ID or hub features."""
    N, M = cand_idx.shape
    rows = np.arange(N)[:, None]
    feats = []

    def add_mat(mat):
        sub = mat[rows, cand_idx].astype(np.float32)
        mu = sub.mean(axis=1, keepdims=True)
        sd = np.maximum(sub.std(axis=1, keepdims=True), 1e-4)
        mx = sub.max(axis=1, keepdims=True)
        feats.append((sub - mu) / sd)
        feats.append(np.clip((sub - mx) / sd, -8.0, 0.0))

    add_mat(ll_base)
    p_sub = P_base[rows, cand_idx].astype(np.float32)
    lp_sub = np.log(np.maximum(p_sub, 1e-8))
    lp_mu = lp_sub.mean(axis=1, keepdims=True)
    lp_sd = np.maximum(lp_sub.std(axis=1, keepdims=True), 1e-4)
    feats.append(p_sub)
    feats.append((lp_sub - lp_mu) / lp_sd)
    for vll in view_lls:
        add_mat(vll)
    return np.stack(feats, axis=-1).astype(np.float32)  # (N, M, 4 + 2*len(view_lls))


def train_and_eval_reranker_fold(
    train_sessions: List[dict],
    val_session: dict,
    O_dir: np.ndarray,
    U: int,
    t_cal: float,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray]:
    """Train RFRerankerNet strictly on `train_sessions` (3 OOF folds), return (ll_val_reranked, ll_val_swapguard_null)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    M_top = val_session["cand_idx"].shape[1]
    F_v = val_session["view_feats"].shape[-1]

    O_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
    u_row = O_t.mean(dim=1, keepdim=True)  # (N_c, 1)
    O_sg_t = (O_t - u_row) / 100.0  # SwapGuard-centered exact OCF reward! (N_c, N_c)

    # Move training tensors to GPU (compact: ~35 MB per session!)
    tr_gpu = []
    for sd in train_sessions:
        tr_gpu.append({
            "cand": torch.as_tensor(sd["cand_idx"], dtype=torch.long, device=device),
            "vf": torch.as_tensor(sd["view_feats"], dtype=torch.float32, device=device),
            "ll_top": torch.as_tensor(sd["ll_top"] / max(float(t_cal), 1e-4), dtype=torch.float32, device=device),
            "Y_ub": torch.as_tensor(sd["Y_ub"], dtype=torch.float32, device=device),
            "Mu_ub": torch.as_tensor(sd["Mu_ub"], dtype=torch.float32, device=device),
            "RF_e": torch.as_tensor(sd["RF_e"], dtype=torch.float32, device=device),
        })

    model = RFRerankerNet(n_units=U, n_view_feats=F_v, d_model=64, n_heads=4, n_layers=2, max_delta=3.0).to(device)
    N_per_s = tr_gpu[0]["cand"].shape[0]
    S_tr = len(tr_gpu)
    steps_per_ep = S_tr * max(1, (N_per_s + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.20)

    ema_params = None
    ema_start = int(epochs * 0.50)
    ema_decay = 0.99

    model.train()
    for ep in range(epochs):
        for s_i in range(S_tr):
            tg = tr_gpu[s_i]
            perm = torch.randperm(N_per_s, device=device)
            for st in range(0, N_per_s, batch_size):
                idx = perm[st:st + batch_size]
                c_b = tg["cand"][idx]  # (B, M)
                vf_b = tg["vf"][idx]
                ll_b = tg["ll_top"][idx]
                uf_b = compute_batch_unit_rf_feats(tg["Y_ub"][idx], tg["Mu_ub"][c_b], tg["RF_e"][c_b])
                vis_sim = O_t[c_b[:, :, None], c_b[:, None, :]] / 100.0  # (B, M, M)

                opt.zero_grad(set_to_none=True)
                delta = model(vf_b, uf_b, vis_sim)
                logits = ll_b + delta
                P_64 = torch.softmax(logits, dim=-1)

                # SwapGuard-centered Expected-OCF loss (impossible to game generic hubs!)
                O_sg_b = O_sg_t[c_b, idx[:, None]]  # (B, M) = O_sg[pred=c_b, gt=idx]
                loss_dsg = -(P_64 * O_sg_b).sum(dim=-1).mean()

                # Auxiliary Top-64 CE on rows where gt is in Top-64
                in_top = (c_b == idx[:, None])
                has_gt = in_top.any(dim=1)
                if has_gt.any():
                    gt_pos = in_top[has_gt].float().argmax(dim=1)
                    loss_ce = F.cross_entropy(logits[has_gt], gt_pos)
                else:
                    loss_ce = logits.new_tensor(0.0)

                loss = loss_dsg + 0.15 * loss_ce + 0.01 * delta.square().mean()
                loss.backward()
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

    @torch.inference_mode()
    def infer_session(vs_dict: dict, row_perm: Optional[np.ndarray] = None) -> np.ndarray:
        N_v = len(vs_dict["ll_base"])
        cand = vs_dict["cand_idx"][row_perm] if row_perm is not None else vs_dict["cand_idx"]
        vf = vs_dict["view_feats"][row_perm] if row_perm is not None else vs_dict["view_feats"]
        Y_ub = vs_dict["Y_ub"][row_perm] if row_perm is not None else vs_dict["Y_ub"]
        ll_out = (vs_dict["ll_base"][row_perm] if row_perm is not None else vs_dict["ll_base"]).copy()

        cand_t = torch.as_tensor(cand, dtype=torch.long, device=device)
        vf_t = torch.as_tensor(vf, dtype=torch.float32, device=device)
        Y_t = torch.as_tensor(Y_ub, dtype=torch.float32, device=device)
        Mu_t = torch.as_tensor(vs_dict["Mu_ub"], dtype=torch.float32, device=device)
        RF_t = torch.as_tensor(vs_dict["RF_e"], dtype=torch.float32, device=device)
        deltas = np.zeros((N_v, M_top), dtype=np.float32)
        for st in range(0, N_v, 128):
            sl = slice(st, min(N_v, st + 128))
            c_b = cand_t[sl]
            uf_b = compute_batch_unit_rf_feats(Y_t[sl], Mu_t[c_b], RF_t[c_b])
            vis_sim = O_t[c_b[:, :, None], c_b[:, None, :]] / 100.0
            deltas[sl] = model(vf_t[sl], uf_b, vis_sim).cpu().numpy()
        rows_ar = np.arange(N_v)[:, None]
        ll_out[rows_ar, cand] = ll_out[rows_ar, cand] + float(t_cal) * deltas
        return ll_out

    ll_val_rr = infer_session(val_session, row_perm=None)
    perm_sg = np.random.default_rng(9900 + seed).permutation(len(val_session["ll_base"]))
    ll_val_null = infer_session(val_session, row_perm=perm_sg)
    del tr_gpu, model, O_t, O_sg_t
    torch.cuda.empty_cache()
    return ll_val_rr, ll_val_null


def run_rerank_t3(raw_1ch: np.ndarray, O_dir: np.ndarray, top_m: int, device: str) -> dict:
    print("\n" + "=" * 124)
    print(f"TRACK 3B-T3: `R_rf_rerank` STRICTLY-OOF TOP-{top_m} RF-ALIGNED PAIRWISE RERANKER (ALL-8 T3 + SWAPGUARD)")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)
    out_dir = PROD_V6_DIR / "track3b_rerank"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_o, base_d, base_mi = [], [], []
    rr_o, rr_d, rr_mi, rr_t1 = [], [], [], []
    null_logs = []

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        v5_lls = [[np.load(PROD_V5_DIR / mouse / vn / f"oof_T3_s{s+1}.npy") for vn in VIEWS7] for s in range(4)]
        t_v5 = [[fit_global_temp_nll(v5_lls[s][vi], all_chars, device=device) for vi in range(len(VIEWS7))] for s in range(4)]

        # Extract A1 t3_cal RF-aligned local visual energy & predicted neural templates (strictly rep=0..2!)
        models_a1, sh_l = [], []
        for sd in range(2):
            m, sh = load_v5_v1_checkpoint(a1_dir / f"t3_cal_seed_{sd}.pt", device=device)
            models_a1.append(m); sh_l.append(sh)

        sess_packs = []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            # Noise-normalize Y_ub and Mu_ub by per-(unit,bin) single-trial noise SD strictly from rep=0..2!
            tr_sd = np.maximum(np.sqrt(((tr3 - tr3.mean(1, keepdims=True)) ** 2).mean((0, 1)) * 1.5), 1e-4)  # (U, B)
            Y_ub = (te1[:, 0] / tr_sd[None]).astype(np.float32)

            pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_l]
            p_enc = predict_stn_tta(models_a1, raw_1ch, g9, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device).reshape(N_CHARS_TRAIN, U, B)
            mu_ub = ((0.55 * p_enc + 0.45 * tr3.mean(1)) / tr_sd[None]).astype(np.float32)

            # Extract unit RF visual energy ||hc_{c,u}|| from A1 seed 0 at canonical shift!
            cf0 = extract_stn_core_features_tta(models_a1[0], raw_1ch, g9, float(sh_l[0][s, 0]), float(sh_l[0][s, 1]), tta=False, device=device)
            with torch.inference_mode():
                sp0 = models_a1[0].spatial + models_a1[0].sess_d_spatial[s]
                hc0 = torch.einsum("ncp,up->nuc", cf0, sp0)
                rf_e = hc0.norm(dim=-1).cpu().numpy().astype(np.float32)  # (N, U)
            rf_e = (rf_e - rf_e.mean(0, keepdims=True)) / np.maximum(rf_e.std(0, keepdims=True), 1e-4)
            del cf0; torch.cuda.empty_cache()

            cs_l = [os for os in range(4) if os != s]
            ts_c = [float(np.mean([t_v5[cs][vi] for cs in cs_l])) for vi in range(len(VIEWS7))]
            ll_base = fuse_calibrated_lls(v5_lls[s], W_CLEAN_7, ts_c)
            t_post_c = float(np.mean([fit_sinkhorn_temp_nll(fuse_calibrated_lls(v5_lls[cs], W_CLEAN_7, ts_c), all_chars, n_iters=40, device=device) for cs in cs_l]))
            P_base = sinkhorn_log(ll_base, temp=t_post_c * 0.90, n_iters=50, device=device)
            # Top-M candidates by base Sinkhorn posterior P_base (or ll_base)
            cand_idx = np.argsort(-ll_base, axis=1)[:, :top_m].astype(np.int64)
            act_vlls = [v5_lls[s][vi] for vi in ACTIVE_IDX]
            vf = build_topM_view_feats(ll_base, act_vlls, P_base, cand_idx)
            rows_ar = np.arange(N_CHARS_TRAIN)[:, None]
            sess_packs.append({
                "ll_base": ll_base, "t_post_c": t_post_c, "cand_idx": cand_idx,
                "ll_top": ll_base[rows_ar, cand_idx].astype(np.float32),
                "view_feats": vf, "Y_ub": Y_ub, "Mu_ub": mu_ub, "RF_e": rf_e,
            })
        for m in models_a1:
            del m
        torch.cuda.empty_cache()

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            t_cal = sess_packs[val_s]["t_post_c"]
            ll_rr, ll_null = train_and_eval_reranker_fold(
                [sess_packs[cs] for cs in cal_ss], sess_packs[val_s], O_dir, U=U, t_cal=t_cal,
                epochs=35, batch_size=64, lr=1.5e-3, seed=9400 + val_s + (0 if mouse == "mice1" else 50), device=device,
            )
            np.save(out_dir / f"oof_T3_rerank_{mouse}_s{val_s+1}.npy", ll_rr)
            rb = eval_ll_exact_analytical(sess_packs[val_s]["ll_base"], all_chars, O_dir, sink_temp=t_cal * 0.90, device=device)
            rr = eval_ll_exact_analytical(ll_rr, all_chars, O_dir, sink_temp=t_cal * 0.90, device=device)
            rn = eval_ll_exact_analytical(ll_null, all_chars, O_dir, sink_temp=t_cal * 0.90, device=device)
            base_o.append(rb["OCF"]); base_d.append(rb["ex_dSG"]); base_mi.append(rb["MI"])
            rr_o.append(rr["OCF"]); rr_d.append(rr["ex_dSG"]); rr_mi.append(rr["MI"]); rr_t1.append(rr["Top1"])
            null_logs.append((f"{mouse}_s{val_s+1}", round(rn["OCF"], 2), round(rn["Top1"], 2)))
            print(
                f"  [T3 {mouse} s{val_s+1}] Base={rb['OCF']:6.3f} (dSG={rb['ex_dSG']:+6.3f}, MI={rb['MI']:.3f}b) -> "
                f"Rerank={rr['OCF']:6.3f} ({rr['OCF']-rb['OCF']:+6.3f}, dSG={rr['ex_dSG']:+6.3f}, MI={rr['MI']:.3f}b) | NULL={rn['OCF']:.2f} ({rn['Top1']:.2f}%)",
                flush=True,
            )

    res = {
        "base": {"ALL8": float(np.mean(base_o)), "ex_dSG": float(np.mean(base_d)), "MI": float(np.mean(base_mi)), "m1": float(np.mean(base_o[:4])), "m2": float(np.mean(base_o[4:]))},
        "rerank": {"ALL8": float(np.mean(rr_o)), "delta": float(np.mean(rr_o) - np.mean(base_o)), "ex_dSG": float(np.mean(rr_d)), "MI": float(np.mean(rr_mi)), "Top1": float(np.mean(rr_t1)), "m1": float(np.mean(rr_o[:4])), "m2": float(np.mean(rr_o[4:]))},
        "nulls": null_logs,
    }
    print(f"  >>> T3 ALL-8 SUMMARY: Base={res['base']['ALL8']:6.3f} -> Rerank={res['rerank']['ALL8']:6.3f} ({res['rerank']['delta']:+6.3f}) | ex_dSG: {res['base']['ex_dSG']:+6.3f} -> {res['rerank']['ex_dSG']:+6.3f} <<<", flush=True)
    return res


def run_rerank_t2(raw_1ch: np.ndarray, O_dir: np.ndarray, top_m: int, device: str) -> dict:
    print("\n" + "=" * 124)
    print(f"TRACK 3B-T2: `R_rf_rerank` STRICTLY-OOF TOP-{top_m} RF-ALIGNED PAIRWISE RERANKER ON v5.1 POST-EM (ALL-8 T2 + SWAPGUARD)")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g9 = DifferentiableGabor(2).to(device)
    out_dir = PROD_V6_DIR / "track3b_rerank"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_o, base_d, base_mi = [], [], []
    rr_o, rr_d, rr_mi, rr_t1 = [], [], [], []
    null_logs = []

    au_dir = PROD_V6_DIR / "track1a_au_cache_au"
    use_au_base = (au_dir / "mice2_s4.npz").exists()
    print(f"  [T2 Reranker Base = {'Track1A mg49_au_t065_p15 (48.797)' if use_au_base else 'v5.1 em5_mg_qp08 (47.801)'}]", flush=True)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        v51_m = [
            (
                np.load(au_dir / f"{mouse}_s{s+1}.npz", allow_pickle=False)["mg49_au_t065_p15"]
                if use_au_base else
                np.load(PROD_V5_DIR / "t2_v5_1_cv_cache" / f"{mouse}_s{s+1}.npz", allow_pickle=False)["em5_mg_qp08"]
            )
            for s in range(4)
        ]
        t_51_m = [fit_global_temp_nll(v51_m[s], all_chars, device=device) for s in range(4)]
        v5_pre = [[np.load(PROD_V5_DIR / mouse / vn / f"oof_T2_s{s+1}.npy") for vn in VIEWS7] for s in range(4)]

        sess_packs = []
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[os] for os in tr_ss], [pre_raw[os] for os in tr_ss], ev_raw[s], pre_raw[s])
            tr_sd = np.maximum(np.sqrt(np.mean([((Y - Y.mean(1, keepdims=True)) ** 2).mean((0, 1)) * (4.0 / 3.0) for Y in Y_tr], axis=0)), 1e-4)
            Y_ub = (Y_val.mean(1) / tr_sd[None]).astype(np.float32)

            with np.load(a1_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as zm:
                val_sh = tuple(float(x) for x in zm["val_shift"])
                w0_prox = zm["w0_prox"].astype(np.float32)
                pred_al = zm["pred_al"].astype(np.float32).reshape(N_CHARS_TRAIN, U, B)
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox)
            mu_ub = ((0.50 * pred_al + 0.50 * Y_emp0) / tr_sd[None]).astype(np.float32)

            m0, _ = load_v5_v1_checkpoint(a1_dir / f"loso_t2_s{s+1}_seed_0.pt", device=device)
            cf0 = extract_stn_core_features_tta(m0, raw_1ch, g9, val_sh[0], val_sh[1], tta=False, device=device)
            with torch.inference_mode():
                hc0 = torch.einsum("ncp,up->nuc", cf0, m0.spatial)
                rf_e = hc0.norm(dim=-1).cpu().numpy().astype(np.float32)
            rf_e = (rf_e - rf_e.mean(0, keepdims=True)) / np.maximum(rf_e.std(0, keepdims=True), 1e-4)
            del cf0, m0; torch.cuda.empty_cache()

            t_c = float(np.mean([t_51_m[cs] for cs in tr_ss]))
            ll_base = v51_m[s]
            P_base = sinkhorn_log(ll_base, temp=t_c * 0.65, n_iters=50, device=device)
            cand_idx = np.argsort(-ll_base, axis=1)[:, :top_m].astype(np.int64)
            act_vlls = [v5_pre[s][vi] for vi in ACTIVE_IDX]
            vf = build_topM_view_feats(ll_base, act_vlls, P_base, cand_idx)
            rows_ar = np.arange(N_CHARS_TRAIN)[:, None]
            sess_packs.append({
                "ll_base": ll_base, "t_c": t_c, "cand_idx": cand_idx,
                "ll_top": ll_base[rows_ar, cand_idx].astype(np.float32),
                "view_feats": vf, "Y_ub": Y_ub, "Mu_ub": mu_ub, "RF_e": rf_e,
            })

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            t_cal = sess_packs[val_s]["t_c"]
            ll_rr, ll_null = train_and_eval_reranker_fold(
                [sess_packs[cs] for cs in cal_ss], sess_packs[val_s], O_dir, U=U, t_cal=t_cal,
                epochs=35, batch_size=64, lr=1.5e-3, seed=9500 + val_s + (0 if mouse == "mice1" else 50), device=device,
            )
            np.save(out_dir / f"oof_T2_rerank_{mouse}_s{val_s+1}.npy", ll_rr)
            rb = eval_ll_exact_analytical(sess_packs[val_s]["ll_base"], all_chars, O_dir, sink_temp=t_cal * 0.65, device=device)
            rr = eval_ll_exact_analytical(ll_rr, all_chars, O_dir, sink_temp=t_cal * 0.65, device=device)
            rn = eval_ll_exact_analytical(ll_null, all_chars, O_dir, sink_temp=t_cal * 0.65, device=device)
            base_o.append(rb["OCF"]); base_d.append(rb["ex_dSG"]); base_mi.append(rb["MI"])
            rr_o.append(rr["OCF"]); rr_d.append(rr["ex_dSG"]); rr_mi.append(rr["MI"]); rr_t1.append(rr["Top1"])
            null_logs.append((f"{mouse}_s{val_s+1}", round(rn["OCF"], 2), round(rn["Top1"], 2)))
            print(
                f"  [T2 {mouse} s{val_s+1}] Base={rb['OCF']:6.3f} (dSG={rb['ex_dSG']:+6.3f}, MI={rb['MI']:.3f}b) -> "
                f"Rerank={rr['OCF']:6.3f} ({rr['OCF']-rb['OCF']:+6.3f}, dSG={rr['ex_dSG']:+6.3f}, MI={rr['MI']:.3f}b) | NULL={rn['OCF']:.2f} ({rn['Top1']:.2f}%)",
                flush=True,
            )

    res = {
        "base": {"ALL8": float(np.mean(base_o)), "ex_dSG": float(np.mean(base_d)), "MI": float(np.mean(base_mi)), "m1": float(np.mean(base_o[:4])), "m2": float(np.mean(base_o[4:]))},
        "rerank": {"ALL8": float(np.mean(rr_o)), "delta": float(np.mean(rr_o) - np.mean(base_o)), "ex_dSG": float(np.mean(rr_d)), "MI": float(np.mean(rr_mi)), "Top1": float(np.mean(rr_t1)), "m1": float(np.mean(rr_o[:4])), "m2": float(np.mean(rr_o[4:]))},
        "nulls": null_logs,
    }
    print(f"  >>> T2 ALL-8 SUMMARY: Base={res['base']['ALL8']:6.3f} -> Rerank={res['rerank']['ALL8']:6.3f} ({res['rerank']['delta']:+6.3f}) | ex_dSG: {res['base']['ex_dSG']:+6.3f} -> {res['rerank']['ex_dSG']:+6.3f} <<<", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default="t3,t2")
    ap.add_argument("--top-m", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    PROD_V6_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    tasks = [x.strip() for x in args.tasks.split(",")]
    out = {}
    if "t3" in tasks:
        out["t3"] = run_rerank_t3(raw_1ch, O_dir, args.top_m, device)
    if "t2" in tasks:
        out["t2"] = run_rerank_t2(raw_1ch, O_dir, args.top_m, device)
    p = PROD_V6_DIR / "track3b_rf_rerank.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 3B COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {p} <<<", flush=True)


if __name__ == "__main__":
    main()
