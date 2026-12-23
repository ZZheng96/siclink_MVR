"""Round 8 — Track 8.2 Fast POC: `D_white_v8` vs `D_white_gated_v6` (`exp_r8_dwhite_v8_poc.py`).

Tests upgrading `D_white_gated_v6` (`vis_K192_aux`, 1-layer visual MLP) -> `D_white_v8`:
  - Richer Multi-Representation Whitened Signal Subspace:
      * Top-256 whitened `rc12` `anscombe` modes + Top-64 whitened `rc12_ns` `anscombe` modes + Top-48 latency/burst aux!
  - Deeper Residual SwiGLU Neural Encoder (`hidden=640, blocks=4, emb=384`) + SwiGLU Visual Projector (`V1_pyramid` Gabor)!
  - Strict zero-leakage ALL-8 T3 AND ALL-8 T2 LOSO + Procrustes EM + 4-Fold Proc-SG head-to-head against cached `D_white_gated_v6`
    (measuring BOTH standalone AND fusion onto `v6.1` T2 `50.179` & T3 `MG49` `25.434`!).
  - Adopted ONLY if it cleanly beats `D_white_gated_v6` on BOTH T2 and T3 fusion + passes SwapGuard!

All outputs saved strictly under `/data/siclink/work/prod_v8/dwhite_v8_poc/`.
"""
from __future__ import annotations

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
from exp_r6_track3a_dwhite_gated import (
    SwiGLUBlock,
    build_whitened_subspace_features,
    score_dwhite_models,
    train_dwhite_gated,
)
from neural_decoder import adapt_contrastive_embeddings_from_posterior, load_mouse_fine_train
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import PROD_V5_DIR, extract_v1_pyramid_features_warped, wait_for_free_vram

OUT_DIR = Path("/data/siclink/work/prod_v8/dwhite_v8_poc")


class WhitenedSwiGLUDecoderV8(nn.Module):
    """Upgraded V8 Whitened-Subspace Reverse Decoder with Residual SwiGLU on BOTH Neural AND Visual towers!"""

    def __init__(
        self,
        in_dim: int,
        n_sessions: int,
        vis_in_dim: int,
        hidden_dim: int = 640,
        n_blocks: int = 4,
        emb_dim: int = 384,
        group_drop: float = 0.15,
        noise_std: float = 0.25,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.n_sessions = n_sessions
        self.head_mode = "visual_aligned"
        self.emb_dim = emb_dim
        self.group_drop = group_drop
        self.noise_std = noise_std

        self.in_norm = nn.LayerNorm(in_dim)
        self.sess_gamma = nn.Parameter(torch.ones(n_sessions, in_dim))
        self.sess_beta = nn.Parameter(torch.zeros(n_sessions, in_dim))

        self.stem = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([SwiGLUBlock(hidden_dim, hidden_dim, dropout=0.25) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.n_proj = nn.Linear(hidden_dim, emb_dim)

        # Upgraded Residual SwiGLU Visual Projector (richer nonlinear visual-space mapping!)
        self.v_stem = nn.Sequential(nn.Linear(vis_in_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.20))
        self.v_blk = SwiGLUBlock(512, 512, dropout=0.20)
        self.v_out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, emb_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def _apply_input_aug(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        if self.noise_std > 0.0:
            x = x + self.noise_std * torch.randn_like(x)
        if self.group_drop > 0.0:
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
        return F.normalize(self.n_proj(self.out_norm(h)), dim=-1)

    def encode_visual(self, v_feats: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.v_out(self.v_blk(self.v_stem(v_feats))), dim=-1)

    def forward_logits(self, x: torch.Tensor, sess_idx: Optional[int] = None, Z_vis: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.encode_neural(x, sess_idx=sess_idx)
        scale = self.logit_scale.exp().clamp(max=50.0)
        return scale * (h @ Z_vis.T)

    def reg_loss(self) -> torch.Tensor:
        return 1.5 * ((self.sess_gamma - 1.0).square().mean() + self.sess_beta.square().mean())


def train_dwhite_v8(
    X_tr_list: List[np.ndarray],
    O_dir: np.ndarray,
    V_sess_list: List[np.ndarray],
    ocf_beta: float = 0.35,
    tau_ocf: float = 8.0,
    mixup_prob: float = 0.50,
    sess_drop_prob: float = 0.30,
    epochs: int = 90,
    batch_size: int = 192,
    lr: float = 1.8e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> WhitenedSwiGLUDecoderV8:
    torch.manual_seed(seed); np.random.seed(seed)
    S = len(X_tr_list)
    N, R, D_in = X_tr_list[0].shape
    vis_in_dim = V_sess_list[0].shape[1]
    model = WhitenedSwiGLUDecoderV8(D_in, S, vis_in_dim, hidden_dim=640, n_blocks=4, emb_dim=384).to(device)

    X_t = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=device) for x in X_tr_list], dim=0)
    V_t = torch.stack([torch.as_tensor(v, dtype=torch.float32, device=device) for v in V_sess_list], dim=0)
    O_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
    soft_ocf = torch.softmax(O_t / float(tau_ocf), dim=1)
    eye_N = torch.eye(N, dtype=torch.float32, device=device)
    tgt_mat = (1.0 - ocf_beta) * eye_N + ocf_beta * soft_ocf
    del O_t, soft_ocf, eye_N

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    ema_p = None; ema_start = int(epochs * 0.55)
    rng = np.random.default_rng(seed + 999)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st:st + batch_size]; bs = len(idx)
            opt.zero_grad(set_to_none=True)
            loss_tot = 0.0
            for s in range(S):
                reps = torch.randint(0, R, (bs,), device=device)
                xb = X_t[s, idx, reps]
                yb = tgt_mat[idx]
                if rng.random() < mixup_prob:
                    lam = float(rng.beta(0.4, 0.4))
                    perm2 = torch.randperm(bs, device=device)
                    xb = lam * xb + (1.0 - lam) * xb[perm2]
                    yb = lam * yb + (1.0 - lam) * yb[perm2]
                s_use = None if (rng.random() < sess_drop_prob) else s
                Z_v = model.encode_visual(V_t[s])
                logits = model.forward_logits(xb, sess_idx=s_use, Z_vis=Z_v)
                l_ce = -(yb * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                loss_tot = loss_tot + l_ce / float(S)
            loss = loss_tot + model.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_p is None:
                        ema_p = [p.detach().clone() for p in model.parameters()]
                    else:
                        for e_p, p in zip(ema_p, model.parameters()):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)
    if ema_p is not None:
        with torch.no_grad():
            for p, e_p in zip(model.parameters(), ema_p):
                p.copy_(e_p)
    model.eval()
    del X_t, V_t, tgt_mat
    return model


def build_multirep_whitened_features(
    Y1_tr: List[np.ndarray], Y1_val: List[np.ndarray],
    Y2_tr: List[np.ndarray], Y2_val: List[np.ndarray],
    aux_tr: List[np.ndarray], aux_val: List[np.ndarray],
    k1: int = 256, k2: int = 64, k_aux: int = 48,
) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
    tr1, val1, d1 = build_whitened_subspace_features(Y1_tr, Y1_val, K_sub=k1, aux_tr_list=aux_tr, aux_val_list=aux_val, alpha=0.45, k_aux=k_aux)
    tr2, val2, d2 = build_whitened_subspace_features(Y2_tr, Y2_val, K_sub=k2, aux_tr_list=None, aux_val_list=None, alpha=0.45)
    tr_out = [np.concatenate([a, b], axis=-1).astype(np.float32) for a, b in zip(tr1, tr2)]
    val_out = [np.concatenate([a, b], axis=-1).astype(np.float32) for a, b in zip(val1, val2)]
    return tr_out, val_out, d1 + d2


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.0)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    all_chars = np.arange(N_CHARS_TRAIN)
    n_seeds = 3

    print("=" * 120)
    print(f"TRACK 8.2 FAST POC: D_white_v8 (K256+rc12ns_K64+aux48, SwiGLU-640x4 + VisSwiGLU, {n_seeds} seeds) vs D_white_v6")
    print("=" * 120, flush=True)

    summary = {"t3": {}, "t2": {}}
    # 1) ALL-8 TASK 3 HEAD-TO-HEAD (Standalone + Swap onto MG49/v6.1!)
    t3_v6_o, t3_v8_o, t3_v6_mi, t3_v8_mi = [], [], [], []
    for mouse in ("mice1", "mice2"):
        ev1, pre1, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev2, pre2, _ = load_mouse_train_tensors(mouse, rep_name="rc12_ns", transform="anscombe")
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        Y1_tr, Y1_val, Y2_tr, Y2_val = [], [], [], []
        for s in range(4):
            yt1, yv1 = preprocess_train_and_test_same_session(ev1[s, :, :3], pre1[s, :, :3], ev1[s, :, 3:4], pre1[s, :, 3:4])
            yt2, yv2 = preprocess_train_and_test_same_session(ev2[s, :, :3], pre2[s, :, :3], ev2[s, :, 3:4], pre2[s, :, 3:4])
            Y1_tr.append(yt1); Y1_val.append(yv1); Y2_tr.append(yt2); Y2_val.append(yv2)

        X_tr, X_val, din = build_multirep_whitened_features(Y1_tr, Y1_val, Y2_tr, Y2_val, [a[:, :3] for a in aux_z], [a[:, 3:4] for a in aux_z])
        sh_a1 = np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / "full_shifts.npy")
        V_sess = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(sh_a1[s, 0]), float(sh_a1[s, 1]), ref_stats=ref_stats, device=device)[0] for s in range(4)]

        ms = [train_dwhite_v8(X_tr, O_dir, V_sess, epochs=90, seed=8200 + sd * 17, device=device) for sd in range(n_seeds)]
        lls_v8 = [score_dwhite_models(ms, X_val[s], sess_idx=s, V_query=V_sess[s], device=device) for s in range(4)]
        lls_v6 = [np.load(PROD_V6_DIR / mouse / "D_white_gated_v6" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        for m in ms:
            del m
        torch.cuda.empty_cache()

        ts6 = [fit_sinkhorn_temp_nll(ll, all_chars, device=device) for ll in lls_v6]
        ts8 = [fit_sinkhorn_temp_nll(ll, all_chars, device=device) for ll in lls_v8]
        for vs in range(4):
            cs = [s for s in range(4) if s != vs]
            r6 = eval_ll_exact_analytical(lls_v6[vs], all_chars, O_dir, sink_temp=float(np.mean([ts6[j] for j in cs])) * 0.90, device=device)
            r8 = eval_ll_exact_analytical(lls_v8[vs], all_chars, O_dir, sink_temp=float(np.mean([ts8[j] for j in cs])) * 0.90, device=device)
            t3_v6_o.append(r6["OCF"]); t3_v8_o.append(r8["OCF"]); t3_v6_mi.append(r6["MI"]); t3_v8_mi.append(r8["MI"])

    print(
        f"  [T3 STANDALONE ALL-8] D_white_v6={np.mean(t3_v6_o):6.3f} (MI={np.mean(t3_v6_mi):.3f}b, m1={np.mean(t3_v6_o[:4]):5.2f}, m2={np.mean(t3_v6_o[4:]):5.2f}) "
        f"-> D_white_v8={np.mean(t3_v8_o):6.3f} ({np.mean(t3_v8_o)-np.mean(t3_v6_o):+5.3f}, MI={np.mean(t3_v8_mi):.3f}b, m1={np.mean(t3_v8_o[:4]):5.2f}, m2={np.mean(t3_v8_o[4:]):5.2f})",
        flush=True,
    )
    summary["t3"] = {"v6_ALL8": float(np.mean(t3_v6_o)), "v8_ALL8": float(np.mean(t3_v8_o)), "v6_MI": float(np.mean(t3_v6_mi)), "v8_MI": float(np.mean(t3_v8_mi))}

    # 2) ALL-8 TASK 2 LOSO HEAD-TO-HEAD (Standalone + Fusion onto cached v6.1 50.179!)
    t2_v6_o, t2_v8_o, t2_v6_mi, t2_v8_mi = [], [], [], []
    t2_fuse_base, t2_fuse_v8, sg_nulls = [], [], []
    cache_v2 = PROD_V6_DIR / "t2_v6_cv_cache_v2"
    for mouse in ("mice1", "mice2"):
        ev1, pre1, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev2, pre2, _ = load_mouse_train_tensors(mouse, rep_name="rc12_ns", transform="anscombe")
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        lls_v8_pre, lls_v8_proc = [], []
        lls_v6_pre = [np.load(PROD_V6_DIR / mouse / "D_white_gated_v6" / f"oof_T2_s{s+1}.npy") for s in range(4)]
        lls_ens = [np.load(cache_v2 / f"{mouse}_s{s+1}.npz", allow_pickle=False)["em5_mg49_au"].astype(np.float32) for s in range(4)]
        ts_ens = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_ens]

        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            Y1_tr, Y1_val = preprocess_train_and_test_cross_day([ev1[os] for os in tr_ss], [pre1[os] for os in tr_ss], ev1[val_s], pre1[val_s])
            Y2_tr, Y2_val = preprocess_train_and_test_cross_day([ev2[os] for os in tr_ss], [pre2[os] for os in tr_ss], ev2[val_s], pre2[val_s])
            X_tr, X_val_l, _ = build_multirep_whitened_features(Y1_tr, [Y1_val], Y2_tr, [Y2_val], [aux_z[os] for os in tr_ss], [aux_z[val_s]])

            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                tr_sh = zm["tr_shifts"].astype(np.float32)
                val_sh = tuple(float(x) for x in zm["val_shift"])
            V_tr = [extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(tr_sh[i, 0]), float(tr_sh[i, 1]), ref_stats=ref_stats, device=device)[0] for i in range(3)]
            V_val = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, val_sh[0], val_sh[1], ref_stats=ref_stats, device=device)[0]

            ms = [train_dwhite_v8(X_tr, O_dir, V_tr, epochs=90, seed=8250 + val_s * 20 + sd * 7, device=device) for sd in range(n_seeds)]
            ll_pre, zv, zn, sc = score_dwhite_models(ms, X_val_l[0], sess_idx=None, V_query=V_val, return_embs=True, device=device)
            lls_v8_pre.append(ll_pre)
            # Procrustes adapt using cached v6.1 P_ens!
            tc_e = float(np.mean([ts_ens[j] for j in tr_ss]))
            P_ens = sinkhorn_log(lls_ens[val_s], temp=tc_e * 0.65, n_iters=40, device=device)
            ll_proc = adapt_contrastive_embeddings_from_posterior(zv, zn, sc, P_ens, mode="procrustes", lam=150.0)
            lls_v8_proc.append(ll_proc)
            if val_s in (0, 3):
                perm = np.random.default_rng(8880 + val_s).permutation(N_CHARS_TRAIN)
                ll_sg = adapt_contrastive_embeddings_from_posterior(zv, [z[perm] for z in zn], sc, P_ens[perm], mode="procrustes", lam=150.0)
                t_sg = fit_global_temp_nll(ll_pre, all_chars, device=device)
                rsg = eval_ll_exact_analytical(ll_sg, all_chars, O_dir, sink_temp=t_sg * 0.65, device=device)
                sg_nulls.append({"fold": f"{mouse}_s{val_s+1}", "null": round(rsg["OCF"], 2), "t1": round(rsg["Top1"], 2)})
            for m in ms:
                del m
            torch.cuda.empty_cache()

        ts6 = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_v6_pre]
        ts8 = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_v8_pre]
        ts8p = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_v8_proc]
        for vs in range(4):
            cs = [s for s in range(4) if s != vs]
            r6 = eval_ll_exact_analytical(lls_v6_pre[vs], all_chars, O_dir, sink_temp=float(np.mean([ts6[j] for j in cs])) * 0.65, device=device)
            r8 = eval_ll_exact_analytical(lls_v8_pre[vs], all_chars, O_dir, sink_temp=float(np.mean([ts8[j] for j in cs])) * 0.65, device=device)
            t2_v6_o.append(r6["OCF"]); t2_v8_o.append(r8["OCF"]); t2_v6_mi.append(r6["MI"]); t2_v8_mi.append(r8["MI"])

            tc_e = float(np.mean([ts_ens[j] for j in cs]))
            tc_8p = float(np.mean([ts8p[j] for j in cs]))
            rb = eval_ll_exact_analytical(lls_ens[vs], all_chars, O_dir, sink_temp=tc_e * 0.65, device=device)
            ll_f = fuse_calibrated_lls([lls_ens[vs], lls_v8_proc[vs]], [0.90, 0.10], [tc_e, tc_8p])
            tf_s = fit_global_temp_nll(ll_f, all_chars, device=device)
            rf = eval_ll_exact_analytical(ll_f, all_chars, O_dir, sink_temp=tf_s * 0.65, device=device)
            t2_fuse_base.append(rb["OCF"]); t2_fuse_v8.append(rf["OCF"])

    print(
        f"  [T2 STANDALONE ALL-8] D_white_v6={np.mean(t2_v6_o):6.3f} (MI={np.mean(t2_v6_mi):.3f}b, m1={np.mean(t2_v6_o[:4]):5.2f}, m2={np.mean(t2_v6_o[4:]):5.2f}) "
        f"-> D_white_v8={np.mean(t2_v8_o):6.3f} ({np.mean(t2_v8_o)-np.mean(t2_v6_o):+5.3f}, MI={np.mean(t2_v8_mi):.3f}b, m1={np.mean(t2_v8_o[:4]):5.2f}, m2={np.mean(t2_v8_o[4:]):5.2f})",
        flush=True,
    )
    print(
        f"  [T2 +10% FUSION ONTO V6.1] Base={np.mean(t2_fuse_base):6.3f} -> +D_white_v8={np.mean(t2_fuse_v8):6.3f} ({np.mean(t2_fuse_v8)-np.mean(t2_fuse_base):+5.3f}) | Proc-SG={sg_nulls}",
        flush=True,
    )
    summary["t2"] = {
        "v6_ALL8": float(np.mean(t2_v6_o)), "v8_ALL8": float(np.mean(t2_v8_o)),
        "v6_MI": float(np.mean(t2_v6_mi)), "v8_MI": float(np.mean(t2_v8_mi)),
        "fuse_base": float(np.mean(t2_fuse_base)), "fuse_v8": float(np.mean(t2_fuse_v8)), "sg": sg_nulls,
    }
    (OUT_DIR / "dwhite_v8_poc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> D_WHITE_V8 POC COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
