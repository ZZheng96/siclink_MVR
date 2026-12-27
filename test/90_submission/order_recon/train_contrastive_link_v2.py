"""Train contrastive link networks inside single trials with same-character hard negatives.

Self-supervised, no order labels used:
- Anchor window A: width wA bins ending at t+wA (predecessor late activity).
- Target window B: width wB bins starting immediately at t+wA (+ small jitter) (immediately following activity).
  This matches physical back-to-back adjacency (A's last window ends at 250ms, B's first window starts at ~250ms).
- Positives: target window of the SAME trial.
- Hard negatives: target windows of OTHER trials of the SAME character from OTHER sessions (same mouse) ->
  prevents model from solving contrastive loss via character identity/template matching!
- Negatives also include batch negatives (other characters).

Saves zA, zB pool embeddings (13740, d) per model to E:, then builds ensemble S_link_v2_{m}_s{s}.npy.
Each model's training+extraction runs in its own gpu_session() block to share GPU fairly with T4 subagent.
"""
from __future__ import annotations

import subprocess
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


class LinkEncA(nn.Module):
    def __init__(self, U, wA, d=256, hid=256):
        super().__init__()
        # temporal conv + MLP over flattened window
        self.net = nn.Sequential(
            nn.Linear(wA * U, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.GELU(),
        )
        self.head = nn.Linear(hid, d)

    def forward(self, x):  # x: (B, wA, U)
        B = x.shape[0]
        return F.normalize(self.head(self.net(x.reshape(B, -1))), dim=-1)


class LinkEncB(nn.Module):
    def __init__(self, U, wB, d=256, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(wB * U, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.GELU(),
        )
        self.head = nn.Linear(hid, d)

    def forward(self, x):
        B = x.shape[0]
        return F.normalize(self.head(self.net(x.reshape(B, -1))), dim=-1)


def train_one_model(m, wA, wB, tA, nb_hard=2, steps=3500, bs=256, lr=8e-4, tau=0.1, seed=0, jitter_b=3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    U = np.load(OUT / f"pool_x_{m}_s1.npz")["x"].shape[1]
    dev = "cuda"
    # Load train features (only first 10992 pool rows are train) per session on GPU
    Xtr, TG = [], []
    for s in (1, 2, 3, 4):
        z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
        Xtr.append(torch.as_tensor(z["x"][:10992], device=dev, dtype=torch.float32).permute(0, 2, 1).contiguous())  # (10992, 50, U)
        TG.append(torch.as_tensor(z["tg_tr"], device=dev, dtype=torch.long))
    # Normalize per session unit mean/std computed on train trials
    for s in range(4):
        mu = Xtr[s].mean(0, keepdim=True)
        sd = Xtr[s].std(0, keepdim=True).clamp(min=1e-5)
        Xtr[s] = (Xtr[s] - mu) / sd

    # Build same-character lookup across OTHER sessions for hard negatives:
    # For char c and session s, list of train indices in other sessions of char c.
    tg_np = [t.cpu().numpy() for t in TG]
    Xall = torch.cat(Xtr, 0)  # (43968, 50, U)
    other_map = []
    for s in range(4):
        dmap = {}
        for c in range(G):
            dmap[c] = np.concatenate([np.flatnonzero(tg_np[so] == c) + so * 10992 for so in range(4) if so != s]).astype(np.int64)
        other_map.append(dmap)

    encA = LinkEncA(U, wA, d=256, hid=256).to(dev)
    encB = LinkEncB(U, wB, d=256, hid=256).to(dev)
    opt = torch.optim.AdamW(list(encA.parameters()) + list(encB.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for step in range(steps):
        s_idx = np.random.randint(0, 4, bs)
        i_idx = np.random.randint(0, 10992, bs)
        g_row = torch.as_tensor(s_idx * 10992 + i_idx, device=dev, dtype=torch.long)
        # anchor start tA plus small jitter? Keep anchor at fixed tA for clean matching, jitter B start in [wA, wA+jitter_b]
        ta = tA + np.random.randint(-2, 3, bs)  # small jitter on anchor start too (<= wA bounds)
        ta = np.clip(ta, 0, 50 - wA - wB)
        tb = ta + wA + np.random.randint(0, jitter_b + 1, bs)
        tb = np.minimum(tb, 50 - wB)

        t_ar = torch.as_tensor(ta, device=dev, dtype=torch.long)
        tb_ar = torch.as_tensor(tb, device=dev, dtype=torch.long)
        # gather windows from Xall
        wa_idx = t_ar[:, None] + torch.arange(wA, device=dev)[None, :]
        wb_idx = tb_ar[:, None] + torch.arange(wB, device=dev)[None, :]
        xA = Xall[g_row[:, None], wa_idx]  # (bs, wA, U)
        xB_pos = Xall[g_row[:, None], wb_idx]  # (bs, wB, U)

        # Hard negatives: for each anchor, pick nb_hard other-session same-char trials, use target window at fixed tA+wA (matching physical target pos)
        hard_rows = []
        hard_t = []
        for b in range(bs):
            s_b = int(s_idx[b])
            c_b = int(tg_np[s_b][i_idx[b]])
            pool_h = other_map[s_b][c_b]
            pick = pool_h[np.random.randint(0, len(pool_h), nb_hard)]
            hard_rows.extend(pick.tolist())
            # Use the SAME target window start tb[b] as this anchor's positive target
            hard_t.extend([int(tb[b])] * nb_hard)
        hard_rows_t = torch.as_tensor(hard_rows, device=dev, dtype=torch.long)
        hard_t_t = torch.as_tensor(hard_t, device=dev, dtype=torch.long)
        hard_wb_idx = hard_t_t[:, None] + torch.arange(wB, device=dev)[None, :]
        xB_hard = Xall[hard_rows_t[:, None], hard_wb_idx].reshape(bs, nb_hard, wB, U)

        zA = encA(xA)
        zB_pos = encB(xB_pos)
        zB_hard = encB(xB_hard.reshape(bs * nb_hard, wB, U)).reshape(bs * nb_hard, -1)
        logits_pos = (zA @ zB_pos.T) / tau  # (bs, bs)
        logits_hard_all = (zA @ zB_hard.T) / tau
        logits = torch.cat([logits_pos, logits_hard_all], dim=1)
        labels = torch.arange(bs, device=dev)
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encA.parameters()) + list(encB.parameters()), 2.0)
        opt.step()
        sched.step()
        if (step + 1) % 1000 == 0 or step == 0:
            with torch.no_grad():
                acc = (logits.argmax(1) == labels).float().mean().item()
            print(f"    [{m} wA{wA}wB{wB} seed{seed}] step {step+1}/{steps} loss={loss.item():.4f} top1={acc:.3f}", flush=True)

    encA.eval()
    encB.eval()
    # Extract pool embeddings zA (fixed tA = tA for predecessor end at window end matching tA+wA; for scoring A->B, use predecessor's LATE window ending at 50 for tA_train=25? )
    # Important alignment: training tA (anchor start) varies, and target B starts at tA + wA + ~0..jitter.
    # At inference between trials: predecessor A's last window is [50 - wA, 50] (ends at 250ms), successor B's first window is [0, wB] (starts ~250ms).
    # Training windows [ta, ta+wA] and [ta+wA, ta+wA+wB] have EXACTLY matching relative offset (start of B = end of A)!
    # So at inference use A window [50 - wA : 50] and B window [0 : wB]!
    zA_pool, zB_pool = {}, {}
    with torch.no_grad():
        for s in (1, 2, 3, 4):
            z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
            xp = torch.as_tensor(z["x"], device=dev, dtype=torch.float32).permute(0, 2, 1).contiguous()  # (Npool, 50, U)
            mu = xp[:10992].mean(0, keepdim=True)
            sd = xp[:10992].std(0, keepdim=True).clamp(min=1e-5)
            xp = (xp - mu) / sd
            xA_p = xp[:, 50 - wA:50, :]
            xB_p = xp[:, 0:wB, :]
            zA_pool[s] = encA(xA_p).cpu().numpy()
            zB_pool[s] = encB(xB_p).cpu().numpy()
    return zA_pool, zB_pool


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--steps", type=int, default=3500)
    args = ap.parse_args()

    t0 = time.time()
    configs = [
        ("mice1", 25, 8, 25, 2, args.steps, 0.1, 101),
        ("mice1", 20, 8, 30, 3, args.steps, 0.1, 202),  # wA20 tA30 -> ends at 50 too; tA arg unused for inference
        ("mice2", 25, 8, 25, 2, args.steps, 0.1, 101),
        ("mice2", 20, 8, 30, 3, args.steps, 0.1, 202),
        # Note: encoders are trained per mouse (U differs 134 vs 78). The loop below pairs per mouse properly.
    ]
    # Group by mouse so each mouse trains its own models on its own U
    per_mouse = {
        "mice1": [(25, 8, 2, 0.1, 101), (20, 8, 3, 0.1, 202), (30, 10, 2, 0.08, 303)],
        "mice2": [(25, 8, 2, 0.1, 101), (20, 8, 3, 0.1, 202), (30, 10, 2, 0.08, 303)],
    }
    emb = {m: [] for m in ("mice1", "mice2")}
    for m in ("mice1", "mice2"):
        for (wA, wB, nh, tau, sd) in per_mouse[m]:
            print(f"\n=== Training {m} wA={wA} wB={wB} nh={nh} tau={tau} seed={sd} (t={time.time()-t0:.0f}s) ===", flush=True)
            with gpu_session():
                try:
                    zA_p, zB_p = train_one_model(m, wA, wB, 50 - wA, nb_hard=nh, steps=args.steps, tau=tau, seed=sd)
                finally:
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            emb[m].append((wA, wB, zA_p, zB_p))

    # Build S_link_{tag} for all 8 recordings in one gpu_session block
    with gpu_session():
        try:
            for m in ("mice1", "mice2"):
                for s in (1, 2, 3, 4):
                    N = NPOOL
                    Sacc = torch.zeros((N, N), device="cuda", dtype=torch.float32)
                    for (wA, wB, zA_p, zB_p) in emb[m]:
                        zA = torch.as_tensor(zA_p[s], device="cuda", dtype=torch.float32)
                        zB = torch.as_tensor(zB_p[s], device="cuda", dtype=torch.float32)
                        S = (zA @ zB.T) * 10.0  # cosine in [-1,1] scaled by 10 before trial_z (scale irrelevant to z)
                        S = trial_z(S)
                        Sacc += S / len(emb[m])
                        del S, zA, zB
                        torch.cuda.empty_cache()
                    Sacc = trial_z(Sacc).clamp_(-5, 8)
                    fn = OUT / f"S_link_{args.tag}_{m}_s{s}.npy"
                    np.save(fn, Sacc.cpu().numpy().astype(np.float16))
                    print(f"saved {fn.name} (t={time.time()-t0:.0f}s)", flush=True)
                    del Sacc
                    torch.cuda.empty_cache()
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    print("CONTRASTIVE LINK V2 DONE", flush=True)


if __name__ == "__main__":
    main()
