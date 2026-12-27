"""Supervised link discriminator trained on posterior adjacency beliefs from EM (link sharpening step).

Uses EM posterior state (P_succ, P5, Q) -> reconstruct U_{r,p} -> W_next_r[i, j] (soft adjacency belief).
Train PairClassifier on (h_i, h_j) embeddings of trials with BCE against top-confidence successor pairs,
with hard negatives (other anchors' successors) + random negatives.
Outputs sharpened S_link_{out_tag}_{m}_s{s}.npy (trial_z standardized logits).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
from gpu_lock import gpu_session

OUT = Path(r"E:\siclink_work\order_recon")
G = 2748
NPOOL = 13740


def trial_z(S):
    for _ in range(2):
        S = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp(min=1e-6)
        S = (S - S.mean(0, keepdim=True)) / S.std(0, keepdim=True).clamp(min=1e-6)
    return S


class TrialEncoder(nn.Module):
    def __init__(self, U, d=192, hid=192):
        super().__init__()
        self.conv1 = nn.Conv1d(U, 96, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv1d(96, hid, kernel_size=3, stride=1, padding=1)
        self.gru = nn.GRU(hid, hid, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hid * 2, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):  # (B, 50, U)
        h = F.gelu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        h = F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2))
        o, _ = self.gru(h)
        return self.fc(torch.cat([o.mean(1), o[:, -1]], dim=-1))


class PairHead(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * d, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, hA, hB):
        return self.net(torch.cat([hA, hB, hA * hB, (hA - hB).abs()], dim=-1)).squeeze(-1)


def reconstruct_U_from_state(rec, P5_csp, Q_uc):
    Gg, Npool = G, rec.Npool
    kmask = rec.kmask
    K_c = kmask.sum(1)
    m_c = 5 - K_c
    perm = np.argsort((~kmask).astype(np.int64), axis=1, kind="stable")
    tr_perm = np.take_along_axis(rec.tr_rows_of_char, perm, axis=1)
    k_rows5 = np.zeros((Gg, 5), dtype=np.int64)
    k_rows5[:, :4] = tr_perm
    k_rows5[:, 4] = tr_perm[:, 0]
    slot_valid = np.arange(5)[None, :] < K_c[:, None]

    U = np.zeros((5, Gg, Npool), dtype=np.float32)
    wk = P5_csp * slot_valid[:, :, None].astype(np.float32)
    cs = np.where(slot_valid)
    cc_arr, ss_arr = cs[0], cs[1]
    for c, s in zip(cc_arr.tolist(), ss_arr.tolist()):
        pr = int(k_rows5[c, s])
        U[:, c, pr] += wk[c, s, :]
    q_miss = (P5_csp * (~slot_valid)[:, :, None].astype(np.float32)).sum(axis=1)
    u_part = Q_uc.T[None, :, :] * (q_miss.T[:, :, None] / np.maximum(m_c[None, :, None], 1.0))
    U[:, :, rec.u_pool] = u_part
    return U


def build_Wnext(U_np, P_succ_np):
    U = torch.as_tensor(U_np, dtype=torch.float32, device="cuda")
    Ps = torch.as_tensor(P_succ_np, dtype=torch.float32, device="cuda")
    Wn = torch.zeros((U.shape[-1], U.shape[-1]), device="cuda", dtype=torch.float32)
    for p in range(5):
        T1 = torch.mm(U[p].t(), Ps[p])  # (Npool, G)
        Wn.add_(torch.mm(T1, U[p]))
        del T1
    return Wn


def train_and_score(state_npz_path, fold=0, out_tag="sup1", steps=4000, bs=512, seed=0, prev_S_tag=None):
    sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
    from rehearsal import RecData

    st = np.load(state_npz_path)
    P_succ = st["P_succ"]
    keys = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]
    recs = {k: RecData(k[0], k[1], fold=fold, device="cpu") for k in keys}

    # 1) Compute W_next row-normalized and store only top-K candidate lists + full Wn row sums? Keep full float16 on CPU RAM (8*377MB=3GB)
    Wn_cpu = {}
    with gpu_session():
        try:
            for k in keys:
                tag = f"{k[0]}_s{k[1]}"
                U_np = reconstruct_U_from_state(recs[k], st[f"P5_{tag}"], st[f"Q_{tag}"])
                Wn = build_Wnext(U_np, P_succ)
                Wn[torch.arange(NPOOL), torch.arange(NPOOL)] = 0.0
                # row normalize over j to get P(j follows i)
                Wn = Wn / Wn.sum(1, keepdim=True).clamp(min=1e-12)
                Wn_cpu[k] = Wn.cpu().numpy().astype(np.float16)
                del Wn, U_np
            torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()

    rng = np.random.default_rng(seed)
    for m in ("mice1", "mice2"):
        m_keys = [(m, s) for s in (1, 2, 3, 4)]
        U_dim = recs[m_keys[0]].x_np.shape[1]
        print(f"=== Supervised link {out_tag} mouse {m} ===", flush=True)
        with gpu_session():
            try:
                torch.manual_seed(seed)
                X_norm = {}
                Pn_cpu, top1j, top1p = {}, {}, {}
                for k in m_keys:
                    arr = recs[k].x_np
                    mu = arr[:10992].mean(0, keepdims=True)
                    sd = arr[:10992].std(0, keepdims=True) + 1e-5
                    X_norm[k] = torch.as_tensor(np.ascontiguousarray((arr - mu) / sd).transpose(0, 2, 1), device="cuda", dtype=torch.float32)
                    Pn = Wn_cpu[k].astype(np.float32)
                    tj = Pn.argmax(1).astype(np.int32)
                    tp = Pn[np.arange(NPOOL), tj]
                    top1j[k], top1p[k] = tj, tp

                enc = TrialEncoder(U_dim, d=192).to("cuda")
                head = PairHead(d=192).to("cuda")
                params = list(enc.parameters()) + list(head.parameters())
                opt = torch.optim.AdamW(params, lr=6e-4, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=6e-5)

                t0 = time.time()
                for step in range(steps):
                    opt.zero_grad(set_to_none=True)
                    # Compute pair loss per recording (recompute encoder on sampled spikes for gradient flow)
                    losses = []
                    accs = []
                    for k in m_keys:
                        per = bs // len(m_keys)
                        conf = top1p[k]
                        # Sample anchors biased by confidence (mix uniform + weighted so all anchors get gradients)
                        u_rand = rng.integers(0, NPOOL, size=per // 2)
                        w = conf + 0.01
                        w /= w.sum()
                        w_sel = rng.choice(NPOOL, size=per - per // 2, p=w)
                        ii = np.concatenate([u_rand, w_sel], 0)
                        rng.shuffle(ii)
                        jj_pos = top1j[k][ii]
                        # Negatives: half random, half "other anchor's positive" (hard negatives from plausible links!)
                        ii_rand2 = rng.integers(0, NPOOL, size=per)
                        jj_neg_hard = top1j[k][ii_rand2]
                        jj_neg_rand = rng.integers(0, NPOOL, size=per)
                        jj_neg = np.where(rng.rand(per) < 0.5, jj_neg_hard, jj_neg_rand)
                        jj_neg = np.where(jj_neg == ii, (jj_neg + 1) % NPOOL, jj_neg)

                        i_b = np.concatenate([ii, ii], 0)
                        j_b = np.concatenate([jj_pos, jj_neg], 0)
                        y_b = np.concatenate([np.ones(len(ii), dtype=np.float32), np.zeros(len(ii), dtype=np.float32)], 0)
                        perm_idx = rng.permutation(len(i_b))
                        i_b, j_b, y_b = i_b[perm_idx], j_b[perm_idx], y_b[perm_idx]

                        xA = X_norm[k][torch.as_tensor(i_b, dtype=torch.long, device="cuda")]
                        xB = X_norm[k][torch.as_tensor(j_b, dtype=torch.long, device="cuda")]
                        hA = enc(xA)
                        hB = enc(xB)
                        logits = head(hA, hB)
                        yy = torch.as_tensor(y_b, dtype=torch.float32, device="cuda")
                        # Confidence weighting: weight positives by clip(top1p, 0.2, 1.0) so low-confidence pseudo-labels don't mislead?
                        losses.append(F.binary_cross_entropy_with_logits(logits, yy))
                        accs.append(((logits > 0) == (yy > 0.5)).float().mean().item())
                    loss = sum(losses) / len(losses)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()
                    sched.step()
                    if step == 0 or (step + 1) % 500 == 0:
                        print(f"  [{m}] step {step+1}/{steps} loss={loss.item():.4f} acc={np.mean(accs):.3f} t={time.time()-t0:.0f}s", flush=True)

                enc.eval()
                head.eval()
                with torch.no_grad():
                    for k in m_keys:
                        H = enc(X_norm[k])  # (Npool, 192) encode once!
                        S = torch.empty((NPOOL, NPOOL), device="cuda", dtype=torch.float32)
                        for i0 in range(0, NPOOL, 256):
                            ie = min(NPOOL, i0 + 256)
                            hA = H[i0:ie]
                            for j0 in range(0, NPOOL, 1024):
                                je = min(NPOOL, j0 + 1024)
                                hB = H[j0:je]
                                na, nb = hA.shape[0], hB.shape[0]
                                hA_e = hA[:, None, :].expand(na, nb, -1).reshape(na * nb, -1)
                                hB_e = hB[None, :, :].expand(na, nb, -1).reshape(na * nb, -1)
                                S[i0:ie, j0:je] = head(hA_e, hB_e).reshape(na, nb)
                        S = trial_z(S).clamp_(-5, 8)
                        fn = OUT / f"S_link_{out_tag}_{k[0]}_s{k[1]}.npy"
                        np.save(fn, S.cpu().numpy().astype(np.float16))
                        del S, H
                        torch.cuda.empty_cache()
                del X_norm
                torch.cuda.empty_cache()
            finally:
                torch.cuda.empty_cache()

    # Combine with previous S (ensemble of old + sharpened) or save pure sharpened? Save blended too
    print("SUPERVISED LINK TRAINING DONE ->", out_tag, flush=True)
