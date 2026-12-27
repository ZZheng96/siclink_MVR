"""Siamese shared-encoder contrastive link network with same-character hard negatives (fast, vectorized).

Why Siamese + temporal-conv pooling: one shared position-invariant encoder E maps any width-w window to z.
- Training pairs inside single trials: x[t : t+w] and x[t+Delta : t+Delta+w] with Delta ~ w bins (physical lag from
  predecessor's last w bins to successor's first w bins on a back-to-back 250ms time axis).
- Because E is shared, successor windows at inference B[0:w] (bin position 0) were seen during training as anchor
  windows at t=0 -> no target-encoder out-of-distribution problem!
- Hard negatives: windows of OTHER sessions' trials of the SAME character (exactly 12 such trials per char -> fixed
  (4, G, 12) lookup tensor -> fully vectorized numpy sampling, no Python loop).
- All GPU work per model inside its own gpu_session() block to share GPU with T4 subagent.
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


class SiameseWinEnc(nn.Module):
    def __init__(self, U, d=256, hid=192):
        super().__init__()
        self.c1 = nn.Conv1d(U, hid, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(hid, hid, kernel_size=3, padding=1)
        self.ln = nn.LayerNorm(hid)
        self.attn = nn.Linear(hid, 1)
        self.head = nn.Sequential(nn.Linear(hid * 2, d), nn.LayerNorm(d))

    def forward(self, x):  # x: (B, w, U)
        h = x.transpose(1, 2)  # (B, U, w)
        h = F.gelu(self.c1(h))
        h = self.ln(F.gelu(self.c2(h)).transpose(1, 2)).transpose(1, 2)  # (B, hid, w)
        m1 = h.mean(-1)
        a = torch.softmax(self.attn(h.transpose(1, 2)).squeeze(-1), dim=-1)  # (B, w)
        m2 = (h.transpose(1, 2) * a[:, :, None]).sum(1)  # (B, hid)
        z = self.head(torch.cat([m1, m2], dim=-1))
        return F.normalize(z, dim=-1)


def train_one_model(m, w=10, delta=10, jitter_d=2, nb_hard=3, steps=4000, bs=256, lr=1e-3, tau=0.08, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    z1 = np.load(OUT / f"pool_x_{m}_s1.npz")
    U = z1["x"].shape[1]
    Xtr, tg_np = [], []
    for s in (1, 2, 3, 4):
        z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
        xt = torch.as_tensor(z["x"][:10992], device=dev, dtype=torch.float32).permute(0, 2, 1).contiguous()
        mu = xt.mean(0, keepdim=True)
        sd = xt.std(0, keepdim=True).clamp(min=1e-5)
        Xtr.append((xt - mu) / sd)
        tg_np.append(z["tg_tr"])
    Xall = torch.cat(Xtr, 0)  # (43968, 50, U)
    tg_cat = np.concatenate(tg_np, 0)  # (43968,)
    tg_ses = np.stack(tg_np, 0)  # (4, 10992)

    # Fixed 12 candidates per (session s, char c): rows in Xall from other sessions with same char
    other_arr = np.zeros((4, G, 12), dtype=np.int64)
    for s in range(4):
        for c in range(G):
            gids = np.concatenate([np.flatnonzero(tg_np[so] == c) + so * 10992 for so in range(4) if so != s])
            assert len(gids) == 12
            other_arr[s, c, :] = gids
    other_t = torch.as_tensor(other_arr, device=dev, dtype=torch.long)  # (4, G, 12) on GPU

    net = SiameseWinEnc(U, d=256, hid=192).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t_range = np.arange(0, 50 - delta - w + 1)  # valid t so t+delta+w <= 50

    t_off = torch.arange(w, device=dev)
    tg_ses_t = torch.as_tensor(tg_ses, device=dev)
    t_range_t = torch.as_tensor(t_range, device=dev)
    for step in range(steps):
        s_idx = torch.randint(0, 4, (bs,), device=dev)
        i_idx = torch.randint(0, 10992, (bs,), device=dev)
        row = s_idx * 10992 + i_idx  # (bs,)
        # Anchor time t: mix of uniform and high-t (near end of window, closer to physical predecessor end)
        t = torch.as_tensor(np.random.choice(t_range, size=bs), device=dev, dtype=torch.long)
        # Bias 50% of batch toward t near t_range max (predecessor late part)
        m_hi = torch.rand(bs, device=dev) < 0.5
        t_hi = torch.randint(max(0, len(t_range) - 6), len(t_range), (bs,), device=dev)
        t = torch.where(m_hi, t_range_t[t_hi], t)
        d = torch.full((bs,), delta, device=dev, dtype=torch.long)
        if jitter_d > 0:
            d = (d + torch.randint(-jitter_d, jitter_d + 1, (bs,), device=dev)).clamp(min=w)  # non-overlap with anchor (d >= w)
        tb = (t + d).clamp(max=50 - w)  # target start bin (guaranteed in [0, 50-w])

        xA = Xall[row[:, None], t[:, None] + t_off]  # (bs, w, U)
        xB = Xall[row[:, None], tb[:, None] + t_off]  # (bs, w, U)

        # Vectorized hard negative sampling on GPU
        c_label = tg_ses_t[s_idx, i_idx]  # (bs,)
        cols = torch.randint(0, 12, (bs, nb_hard), device=dev)
        hard_rows = other_t[s_idx[:, None], c_label[:, None], cols]  # (bs, nb_hard)
        # Give each hard negative target window at its own tb-equivalent relative to target position: use tb[b]
        hard_tb = tb[:, None] + torch.randint(0, max(1, jitter_d + 1), (bs, nb_hard), device=dev) - min(jitter_d, 1)
        hard_tb = hard_tb.clamp(min=0, max=50 - w)
        xH = Xall[hard_rows[:, :, None], (hard_tb[:, :, None] + t_off[None, None, :])]  # (bs, nb_hard, w, U)

        zA = net(xA)  # (bs, d)
        zB = net(xB)  # (bs, w target) -> d
        zH = net(xH.reshape(bs * nb_hard, w, U)).reshape(bs, nb_hard, -1)

        logits_pos = (zA @ zB.T) / tau  # (bs, bs)
        logits_hard = (zA @ zH.reshape(bs * nb_hard, -1).T) / tau  # (bs, bs*nb_hard)
        logits = torch.cat([logits_pos, logits_hard], dim=1)
        labels = torch.arange(bs, device=dev)
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        if step == 0 or (step + 1) % 1000 == 0:
            with torch.no_grad():
                acc = (logits.argmax(1) == labels).float().mean().item()
            print(f"  [{m} w{w} d{delta} sd{seed}] step {step+1}/{steps} loss={loss.item():.4f} top1={acc:.3f}", flush=True)

    net.eval()
    # Inference windows: predecessor last w bins [50-w:50], successor first w bins [0:w]
    zA_p, zB_p = {}, {}
    with torch.no_grad():
        for s in (1, 2, 3, 4):
            z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
            xp = torch.as_tensor(z["x"], device=dev, dtype=torch.float32).permute(0, 2, 1).contiguous()
            mu = xp[:10992].mean(0, keepdim=True)
            sd = xp[:10992].std(0, keepdim=True).clamp(min=1e-5)
            xp = (xp - mu) / sd
            # For anchor zA, also train distribution: xA ends at t+w <= 50-delta ~ 50-w (close to 50).
            zA_p[s] = net(xp[:, 50 - w:50, :]).cpu().numpy()
            zB_p[s] = net(xp[:, 0:w, :]).cpu().numpy()
    return zA_p, zB_p


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    t0 = time.time()
    configs = [
        (10, 10, 2, 3, 0.08, 11),
        (12, 12, 2, 3, 0.08, 22),
        (8, 10, 2, 4, 0.07, 33),
    ]
    emb = {m: [] for m in ("mice1", "mice2")}
    for m in ("mice1", "mice2"):
        for (w, d, jd, nh, tau, sd) in configs:
            print(f"\n=== Training v3 {m} w={w} d={d} nh={nh} sd={sd} (t={time.time()-t0:.0f}s) ===", flush=True)
            with gpu_session():
                try:
                    zA_p, zB_p = train_one_model(m, w=w, delta=d, jitter_d=jd, nb_hard=nh, steps=args.steps, tau=tau, seed=sd)
                finally:
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            emb[m].append(zA_p)  # store zA and zB separately below
            emb[m][-1] = (zA_p, zB_p)

    with gpu_session():
        try:
            for m in ("mice1", "mice2"):
                for s in (1, 2, 3, 4):
                    N = NPOOL
                    Sacc = torch.zeros((N, N), device="cuda", dtype=torch.float32)
                    for (zA_p, zB_p) in emb[m]:
                        zA = torch.as_tensor(zA_p[s], device="cuda", dtype=torch.float32)
                        zB = torch.as_tensor(zB_p[s], device="cuda", dtype=torch.float32)
                        S = trial_z(zA @ zB.T)
                        Sacc += S / len(emb[m])
                        del S, zA, zB
                        torch.cuda.empty_cache()
                    Sacc = trial_z(Sacc).clamp_(-5, 8)
                    fn = OUT / f"S_link_{args.tag}_{m}_s{s}.npy"
                    np.save(fn, Sacc.cpu().numpy().astype(np.float16))
                    print(f"saved {fn.name} (t={time.time()-t0:.0f}s)", flush=True)
                    del Sacc
            # Compute quick corrXM diagnostic on mean-aggregated M
            Gg = G
            eye = torch.eye(Gg, device="cuda", dtype=torch.bool)
            Ms = {}
            for m in ("mice1", "mice2"):
                tot = torch.zeros((Gg, Gg), device="cuda")
                for s in (1, 2, 3, 4):
                    S = torch.from_numpy(np.load(OUT / f"S_link_{args.tag}_{m}_s{s}.npy")[:10992, :10992].astype(np.float32)).to(device="cuda")
                    z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
                    tg = torch.as_tensor(z["tg_tr"], device="cuda", dtype=torch.long)
                    ord_t = torch.argsort(tg, stable=True)
                    Ss = S[ord_t][:, ord_t].view(Gg, 4, Gg, 4).permute(0, 2, 1, 3).reshape(Gg, Gg, 16).mean(-1)
                    Ss = (Ss - Ss.mean(1, keepdim=True)) / Ss.std(1, keepdim=True).clamp(min=1e-6)
                    Ss = (Ss - Ss.mean(0, keepdim=True)) / Ss.std(0, keepdim=True).clamp(min=1e-6)
                    tot += Ss / 4
                    del S, Ss
                Ms[m] = tot.cpu().numpy()
            rng = np.random.default_rng(0)
            ix = rng.integers(0, Gg, 3000000)
            iy = rng.integers(0, Gg, 3000000)
            keep = ix != iy
            ix, iy = ix[keep], iy[keep]
            rxm = np.corrcoef(Ms["mice1"][ix, iy], Ms["mice2"][ix, iy])[0, 1]
            tA = np.where(np.eye(Gg, dtype=bool), -1e9, Ms["mice1"]).argmax(1)
            t50 = np.argpartition(-np.where(np.eye(Gg, dtype=bool), -1e9, Ms["mice2"]), 50, axis=1)[:, :50]
            in50 = (t50 == tA[:, None]).any(1).mean()
            print(f"[{args.tag} link quality] corrXM={rxm:+.4f}, top1inTop50XM={in50:.4f} (chance .018)", flush=True)
            del Ms
            torch.cuda.empty_cache()
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    print("LINK V3 DONE", flush=True)


if __name__ == "__main__":
    main()
