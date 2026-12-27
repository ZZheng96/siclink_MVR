"""Valid test for pass cluster labels on train trials via 5x5 cross-session link matrix correlations.

Metric: C[p, q] = corr(M^{(p)}_{r1}, M^{(q)}_{r2}); score = max_{perm in S5} sum_p C[p, perm[p]].
Null: shuffle cluster labels within recording r1 (keeping cluster sizes) -> z-score of score.
All GPU work in short gpu_session() blocks; no CUDA tensors kept alive outside them.
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
from gpu_lock import gpu_session

OUT = Path(r"E:\siclink_work\order_recon")
DC = Path(r"D:\data\siclink\work\order_recon")
G = 2748
PERMS = np.array(list(itertools.permutations(range(5))), dtype=np.int64)


def best_perm_sum(C):
    return float(C[np.arange(5)[None, :], PERMS].sum(1).max())


def kmeans(X, k=5, iters=50, seed=0):
    torch.manual_seed(seed)
    N = X.shape[0]
    C = X[torch.randperm(N, device=X.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
    return a.cpu().numpy()


def char_resid_t(X, tg):
    s = torch.zeros((G, X.shape[1]), device=X.device).index_add_(0, tg, X)
    return X - (s / 4.0)[tg]


def char_rep_kmeans(X, tg, k=5, iters=40, lam=3.0, T=0.1, seed=0):
    torch.manual_seed(seed)
    a = kmeans(X, k, iters=30, seed=seed)
    N = X.shape[0]
    R = torch.zeros((N, k), device=X.device)
    R[torch.arange(N, device=X.device), torch.as_tensor(a, device=X.device)] = 1.0
    vscale = X.var(0).mean()
    for _ in range(iters):
        C = (R.T @ X) / R.sum(0, keepdim=True).T.clamp(min=1e-5)
        d = torch.cdist(X, C) ** 2
        Mc = torch.zeros((G, k), device=X.device)
        Mc.index_add_(0, tg, R)
        other_same = Mc[tg] - R
        R = torch.softmax(-(d + lam * other_same * vscale) / T, dim=1)
    return R.argmax(1).cpu().numpy()


def build_M_per_cluster(S_tr, tg_t, a_np):
    a_t = torch.as_tensor(a_np, dtype=torch.long, device=S_tr.device)
    dev = S_tr.device
    Ms = []
    for p in range(5):
        idx = torch.where(a_t == p)[0]
        if len(idx) < 50:
            Ms.append(torch.zeros(G * G, device=dev))
            continue
        g = tg_t[idx]
        n_p = len(idx)
        S_sub = S_tr[idx][:, idx]
        cnt = torch.zeros(G, device=dev).index_add_(0, g, torch.ones(n_p, device=dev)).clamp(min=1.0)
        E = torch.zeros((G, n_p), device=dev, dtype=torch.float32)
        E[g, torch.arange(n_p, device=dev)] = 1.0 / cnt[g]
        Mp = E @ S_sub @ E.T
        for _ in range(2):
            Mp = (Mp - Mp.mean(1, keepdim=True)) / Mp.std(1, keepdim=True).clamp(min=1e-6)
            Mp = (Mp - Mp.mean(0, keepdim=True)) / Mp.std(0, keepdim=True).clamp(min=1e-6)
        Mp.fill_diagonal_(0.0)
        v = Mp.reshape(-1)
        v = (v - v.mean()) / v.norm().clamp(min=1e-8)
        Ms.append(v)
    return torch.stack(Ms, 0)


def eval_cluster_set(labels_by_key, pairs, tag, n_null=12, seed=0):
    rng = np.random.default_rng(seed)
    all_z = []
    with gpu_session():
        try:
            S_cache = {}
            for k in set([p[0] for p in pairs] + [p[1] for p in pairs]):
                z = np.load(OUT / f"pool_x_{k[0]}_s{k[1]}.npz")
                tg = torch.as_tensor(z["tg_tr"], dtype=torch.long, device="cuda")
                Sfull = np.load(OUT / f"S_link_v1_{k[0]}_s{k[1]}.npy", mmap_mode="r")
                S_tr = torch.from_numpy(np.array(Sfull[:10992, :10992])).to(device="cuda", dtype=torch.float32)
                S_tr_cache_key = k
                S_cache[k] = (S_tr, tg)
            for (k1, k2) in pairs:
                S1, tg1 = S_cache[k1]
                S2, tg2 = S_cache[k2]
                M1 = build_M_per_cluster(S1, tg1, labels_by_key[k1])
                M2 = build_M_per_cluster(S2, tg2, labels_by_key[k2])
                C = (M1 @ M2.T).cpu().numpy()
                obs = best_perm_sum(C)
                nulls = []
                for _ in range(n_null):
                    a1 = rng.permutation(labels_by_key[k1])
                    Mn1 = build_M_per_cluster(S1, tg1, a1)
                    Cn = (Mn1 @ M2.T).cpu().numpy()
                    nulls.append(best_perm_sum(Cn))
                    del Mn1
                mu, sd = np.mean(nulls), np.std(nulls) + 1e-9
                zsc = (obs - mu) / sd
                all_z.append(zsc)
                print(f"  [{tag}] {k1} vs {k2}: obs={obs:.2f} null={mu:.2f}+-{sd:.2f} z={zsc:+.2f}", flush=True)
                del M1, M2
            del S_cache
            torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()
    print(f"[{tag}] MEAN Z = {np.mean(all_z):+.2f} (max {np.max(all_z):+.2f})\n", flush=True)
    return float(np.mean(all_z))


def main():
    t0 = time.time()
    pairs = [
        (("mice1", 1), ("mice1", 2)),
        (("mice1", 1), ("mice1", 3)),
        (("mice1", 2), ("mice1", 4)),
        (("mice1", 1), ("mice2", 1)),
        (("mice1", 2), ("mice2", 2)),
    ]
    keys = sorted(set([k for pr in pairs for k in pr]))
    x_np, tg_np = {}, {}
    for k in keys:
        z = np.load(OUT / f"pool_x_{k[0]}_s{k[1]}.npz")
        x_np[k], tg_np[k] = z["x"][:10992], z["tg_tr"]

    exist = {}
    ok = True
    for k in keys:
        p = DC / f"passclust_{k[0]}_s{k[1]}.npy"
        if p.exists():
            exist[k] = np.load(p)
        else:
            ok = False
    if ok:
        eval_cluster_set(exist, pairs, "saved_passclust")

    rng = np.random.default_rng(0)
    eval_cluster_set({k: rng.integers(0, 5, 10992) for k in keys}, pairs, "pure_random_labels", n_null=12)

    feats = {fn: {} for fn in ("raw_mean", "res_mean", "res_tb5", "res_pre40")}
    with gpu_session():
        try:
            for k in keys:
                xt = torch.as_tensor(x_np[k], device="cuda", dtype=torch.float32)
                tgt = torch.as_tensor(tg_np[k], device="cuda", dtype=torch.long)
                Rm = xt.mean(-1)
                R5 = xt.reshape(len(xt), -1, 5, 10).mean(-1).permute(0, 2, 1).reshape(len(xt), -1)
                Rp = xt[:, :, :8].mean(-1)
                raw_d = (("raw_mean", Rm), ("res_mean", char_resid_t(Rm, tgt)),
                         ("res_tb5", char_resid_t(R5, tgt)), ("res_pre40", char_resid_t(Rp, tgt)))
                for fn, t in raw_d:
                    t = (t - t.mean(0)) / t.std(0).clamp(min=1e-5)
                    C = (t.T @ t) / len(t)
                    ev, V = torch.linalg.eigh(C)
                    Xp = t @ V[:, -20:].flip(1)
                    Xp = (Xp - Xp.mean(0)) / Xp.std(0).clamp(min=1e-5)
                    feats[fn][k] = Xp.cpu().numpy()
            torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()

    for fn in ("raw_mean", "res_mean", "res_tb5", "res_pre40"):
        lab_pc1 = {}
        for k in keys:
            v = feats[fn][k][:, 0]
            order = np.argsort(v)
            a = np.empty(len(v), dtype=np.int64)
            a[order] = np.minimum(4, (np.arange(len(v)) * 5) // len(v))
            lab_pc1[k] = a
        eval_cluster_set(lab_pc1, pairs, f"pc1_quintile_{fn}", n_null=12)

        for sd in (0, 1):
            lab_km = {}
            with gpu_session():
                try:
                    for k in keys:
                        lab_km[k] = kmeans(torch.as_tensor(feats[fn][k], device="cuda"), k=5, iters=50, seed=sd)
                    torch.cuda.empty_cache()
                finally:
                    torch.cuda.empty_cache()
            eval_cluster_set(lab_km, pairs, f"kmeans_{fn}_s{sd}", n_null=12)

        lab_ckm = {}
        with gpu_session():
            try:
                for k in keys:
                    t = torch.as_tensor(x_np[k].mean(-1), device="cuda", dtype=torch.float32)
                    tgt_t = torch.as_tensor(tg_np[k], device="cuda", dtype=torch.long)
                    lab_ckm[k] = char_rep_kmeans(t, tgt_t, k=5, iters=40, lam=3.0, T=0.1, seed=0)
                torch.cuda.empty_cache()
            finally:
                torch.cuda.empty_cache()
        eval_cluster_set(lab_ckm, pairs, f"charkmeans_rawmean_{fn}", n_null=12)

    print(f"All pass-cluster tests done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
