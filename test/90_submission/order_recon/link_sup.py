"""Supervised link network via soft posterior distillation on W_next candidate lists.

Given EM/unified posterior adjacency matrix W_next_r[i, j] (mass that trial j follows trial i):
- Row-normalize to Pn (conditional distribution over candidate successor trials j given anchor trial i).
- For sampled anchors i, candidate set C_i = top-(Kc//2) j under Pn[i] + (Kc//2) random trials (negatives).
- Target distribution t over C_i proportional to Pn[i, C_i] (+ small uniform floor for smoothing).
- Student PairClassifier outputs logits l_k for candidate pairs; loss = KL(t || softmax(l)) (cross-entropy).
Each mouse's network is shared across its 4 sessions (units aligned across s1-s4 of same mouse).

GPU work wrapped in gpu_session() blocks; no CUDA tensors retained outside them.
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

    def forward(self, x):
        h = F.gelu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        h = F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2))
        o, _ = self.gru(h)
        return self.fc(torch.cat([o.mean(1), o[:, -1]], dim=-1))


class PairHead(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * d, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 1),
        )

    def forward(self, hA, hB):
        return self.net(torch.cat([hA, hB, hA * hB, (hA - hB).abs()], dim=-1)).squeeze(-1)


def reconstruct_U_from_P5Q(rec, P5_csp, Q_uc):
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
    for c, s in zip(cs[0].tolist(), cs[1].tolist()):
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
        T1 = torch.mm(U[p].t(), Ps[p])
        Wn.add_(torch.mm(T1, U[p]))
        del T1
    return Wn


def compute_Wnext_from_state(state_dict, fold=0):
    sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
    from rehearsal import RecData

    P_succ = state_dict["P_succ"]
    keys = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]
    Wn_cpu = {}
    with gpu_session():
        try:
            recs = {k: RecData(k[0], k[1], fold=fold, device="cpu") for k in keys}
            for k in keys:
                tag = f"{k[0]}_s{k[1]}"
                U_np = reconstruct_U_from_P5Q(recs[k], state_dict[f"P5_{tag}"], state_dict[f"Q_{tag}"])
                Wn = build_Wnext(U_np, P_succ)
                Wn[torch.arange(NPOOL), torch.arange(NPOOL)] = 0.0
                # Keep raw mass (row sums indicate how strongly trial i is assigned as a pass rep)
                Wn_np = Wn.cpu().numpy()
                Wn_cpu[k] = Wn_np  # float32 CPU (8*755MB = 6GB RAM -> convert float16 to save RAM)
                Wn_cpu[k] = Wn_np.astype(np.float16)
                del Wn, U_np
            torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()
    return Wn_cpu


def train_link_networks(Wn_cpu, out_tag="sup1", steps=2000, n_anchors=128, Kc=16, blend_with_old=None):
    """Train per-mouse link net on Wn_cpu dict of (13740,13740) float16 and save S_link_{out_tag}_{m}_s{s}.npy.

    Optionally blend output logits with previous S (if blend_with_old='v3', average trial_z of both).
    """
    sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
    from rehearsal import RecData

    keys_all = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]
    rng = np.random.default_rng(0)

    for m in ("mice1", "mice2"):
        m_keys = [(m, s) for s in (1, 2, 3, 4)]
        print(f"=== KL link distillation {out_tag} {m} ===", flush=True)
        with gpu_session():
            try:
                torch.manual_seed(0)
                U_dim = np.load(OUT / f"pool_x_fast_{m}_s1.npy", mmap_mode="r").shape[1]
                X_norm = {}
                Pn_dict, top_cand, row_conf = {}, {}, {}
                for k in m_keys:
                    arr = np.asarray(np.load(OUT / f"pool_x_fast_{m}_s{s}.npy", mmap_mode="r"), dtype=np.float32)
                    mu = arr[:10992].mean(0, keepdims=True)
                    sd = arr[:10992].std(0, keepdims=True) + 1e-5
                    X_norm[k] = torch.as_tensor(np.ascontiguousarray((arr - mu) / sd).transpose(0, 2, 1), device="cuda", dtype=torch.float32)
                    Pn = Wn_cpu[k].astype(np.float32)
                    rs = Pn.sum(1, keepdims=True) + 1e-12
                    Pn = Pn / rs  # row-normalize conditional successor distribution
                    np.fill_diagonal(Pn, 0.0)
                    # Top Kc//2 candidates per row via argpartition (fast)
                    half = Kc // 2
                    top_idx = np.argpartition(-Pn, half, axis=1)[:, :half]  # (NPOOL, half)
                    Pn_dict[k] = Pn
                    top_cand[k] = top_idx
                    row_conf[k] = Pn.max(1)
                    del Pn

                enc = TrialEncoder(U_dim, d=192).to("cuda")
                head = PairHead(d=192).to("cuda")
                params = list(enc.parameters()) + list(head.parameters())
                opt = torch.optim.AdamW(params, lr=6e-4, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
                t0 = time.time()
                half = Kc // 2

                for step in range(steps):
                    opt.zero_grad(set_to_none=True)
                    losses = []
                    for k in m_keys:
                        na = n_anchors // 4
                        # Sample anchors: half confidence-weighted, half uniform
                        conf = row_conf[k]
                        w = conf + 0.002
                        w /= w.sum()
                        a1 = rng.choice(NPOOL, size=na // 2, p=w)
                        a2 = rng.integers(0, NPOOL, size=na - na // 2)
                        ai = np.concatenate([a1, a2], 0)
                        # Candidate columns: top half by Pn + random half
                        cand_top = top_cand[k][ai]  # (na, half)
                        cand_rnd = rng.integers(0, NPOOL, size=(na, half))
                        cand = np.concatenate([cand_top, cand_rnd], axis=1)  # (na, Kc)
                        # Target probs from Pn[i, cand]
                        Pn_full = Wn_cpu[k].astype(np.float32)
                        # Gather Pn values quickly: use row slices via Pn dict? Wn_cpu reload cost per step too high; keep Pn rows in numpy dict Pn_cpu below.
                    # Redo sampling loop with precomputed CPU Pn float32 list (store Pn_cpu once before loop)
                    break
                # Precompute CPU float32 Pn once for sampling
                Pn_cpu = {}
                for k in m_keys:
                    Pn = Wn_cpu[k].astype(np.float32)
                    Pn /= (Pn.sum(1, keepdims=True) + 1e-12)
                    np.fill_diagonal(Pn, 0.0)
                    Pn_cpu[k] = Pn
                del Pn_dict, top_idx

                for step in range(steps):
                    opt.zero_grad(set_to_none=True)
                    losses = []
                    for k in m_keys:
                        na = n_anchors // 4
                        Pn = Pn_cpu[k]
                        conf = row_conf[k]
                        w = conf + 0.002
                        w /= w.sum()
                        a1 = rng.choice(NPOOL, size=na // 2, p=w)
                        a2 = rng.integers(0, NPOOL, size=na - na // 2)
                        ai = np.concatenate([a1, a2], 0)
                        cand_top = top_cand[k][ai]
                        cand_rnd = rng.integers(0, NPOOL, size=(na, half))
                        cand = np.concatenate([cand_top, cand_rnd], axis=1)  # (na, Kc)
                        tvals = Pn[ai[:, None], cand]  # (na, Kc) via advanced indexing
                        # Smooth target slightly and normalize
                        tvals = tvals + 0.05 / Kc
                        tprob = tvals / tvals.sum(1, keepdims=True)

                        # Gather spikes: (na, Kc, 50, U) might be big for U=134: 32*16*50*134*4 = 13.7MB per rec -> tiny!
                        ai_t = torch.as_tensor(ai, dtype=torch.long, device="cuda")
                        cand_t = torch.as_tensor(cand, dtype=torch.long, device="cuda")
                        xA = X_norm[k][ai_t][:, None, :, :].expand(na, Kc, 50, U_dim).reshape(na * Kc, 50, U_dim)
                        xB = X_norm[k][cand_t.reshape(-1)]
                        hA = enc(xA)
                        hB = enc(xB)
                        logits = head(hA, hB).reshape(na, Kc)
                        logp = F.log_softmax(logits, dim=1)
                        tp_t = torch.as_tensor(tprob, dtype=torch.float32, device="cuda")
                        # Also encourage high logits on high-tprob candidates -> cross-entropy KL
                        l = -(tp_t * logp).sum(1).mean()
                        losses.append(l)
                    loss = sum(losses) / len(losses)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()
                    sched.step()
                    if step == 0 or (step + 1) % 500 == 0:
                        print(f"  [{m}] step {step+1}/{steps} loss={loss.item():.4f} t={time.time()-t0:.0f}s", flush=True)

                enc.eval()
                head.eval()
                with torch.no_grad():
                    for k in m_keys:
                        H = enc(X_norm[k])
                        S = torch.empty((NPOOL, NPOOL), device="cuda", dtype=torch.float32)
                        for i0 in range(0, NPOOL, 128):
                            ie = min(NPOOL, i0 + 128)
                            for j0 in range(0, NPOOL, 1024):
                                je = min(NPOOL, j0 + 1024)
                                hA = H[i0:ie]; hB = H[j0:je]
                                na, nb = hA.shape[0], hB.shape[0]
                                hA_e = hA[:, None, :].expand(na, nb, -1).reshape(na * nb, -1)
                                hB_e = hB[None, :, :].expand(na, nb, -1).reshape(na * nb, -1)
                                S[i0:ie, j0:je] = head(hA_e, hB_e).reshape(na, nb)
                        S = trial_z(S)
                        if blend_with_old is not None:
                            Sold = torch.from_numpy(np.load(OUT / f"S_link_{blend_with_old}_{k[0]}_s{k[1]}.npy").astype(np.float32)).to(device="cuda")
                            S = trial_z(0.5 * S + 0.5 * trial_z(Sold))
                            del Sold
                        S.clamp_(-5, 8)
                        np.save(OUT / f"S_link_{out_tag}_{k[0]}_s{k[1]}.npy", S.cpu().numpy().astype(np.float16))
                        del S, H
                        torch.cuda.empty_cache()
                del X_norm, Pn_cpu
                torch.cuda.empty_cache()
            finally:
                torch.cuda.empty_cache()
    print("KL LINK DISTILLATION DONE ->", out_tag, flush=True)
