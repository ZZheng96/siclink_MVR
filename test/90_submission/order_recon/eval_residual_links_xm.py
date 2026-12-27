"""Evaluate residualized trial-to-trial continuity link features with cross-mouse & split-session replication.
Removes character tuning templates from train trials (exact labels) to eliminate Mvis confound.
All GPU work inside gpu_session() so it serializes with T4 subagent.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
from gpu_lock import gpu_session

OUT = Path(r"E:\siclink_work\order_recon")
G = 2748
EYE = np.eye(G, dtype=bool)
RNG = np.random.default_rng(123)


def rowz(M):
    return (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True).clamp(min=1e-6)


def norm2(M):
    M = rowz(M)
    M = (M - M.mean(0, keepdim=True)) / M.std(0, keepdim=True).clamp(min=1e-6)
    return M


def trial_z(S):
    for _ in range(2):
        S = rowz(S)
        S = (S - S.mean(0, keepdim=True)) / S.std(0, keepdim=True).clamp(min=1e-6)
    return S


def char_residual_train(x_tr, tg):
    # x_tr: (Ntr, U, 50) torch cuda; tg: (Ntr,)
    mu = torch.zeros((G, x_tr.shape[1], x_tr.shape[2]), device=x_tr.device, dtype=torch.float32)
    mu.index_add_(0, tg, x_tr)
    mu = mu / 4.0
    R = x_tr - mu[tg]
    return R, mu


def build_S_from_pair(Phi, Psi, whiten=0.0):
    # Phi, Psi: (N, d) torch cuda, standardized per dim outside or inside
    if whiten > 0:
        def w(X):
            C = (X.T @ X) / X.shape[0]
            d = C.shape[0]
            ev, V = torch.linalg.eigh(C)
            W = (V * (ev + whiten * ev.mean()).rsqrt()) @ V.T
            return X @ W
        # Joint whitening on concat if dims equal
        if Phi.shape[1] == Psi.shape[1] and torch.allclose(Phi, Psi):
            Phi = w(Phi)
            Psi = Phi
        else:
            Phi = w(Phi)
            Psi = w(Psi)
    Phi = torch.nn.functional.normalize(Phi, dim=1)
    Psi = torch.nn.functional.normalize(Psi, dim=1)
    N = Phi.shape[0]
    S = torch.empty((N, N), device=Phi.device, dtype=torch.float32)
    for s in range(0, N, 2048):
        S[s:s + 2048] = Phi[s:s + 2048] @ Psi.T
    return trial_z(S)


def build_M(S, tg, agg="mean", lt=0.4):
    order = torch.argsort(tg, stable=True) if torch.is_tensor(tg) else torch.as_tensor(np.argsort(tg, kind="stable"), device=S.device)
    Ss = S[order][:, order]  # (10992, 10992)
    out = torch.empty((G, G), device=S.device, dtype=torch.float32)
    for g0 in range(0, G, 64):
        g1 = min(g0 + 64, G)
        blk = Ss[g0 * 4:g1 * 4].reshape(g1 - g0, 4, G, 4).permute(0, 2, 1, 3).reshape(g1 - g0, G, 16)
        if agg == "mean":
            out[g0:g1] = blk.mean(-1)
        elif agg == "max":
            out[g0:g1] = blk.amax(-1)
        elif agg == "lse":
            out[g0:g1] = torch.logsumexp(blk / lt, dim=-1) * lt
        elif agg == "top4":
            out[g0:g1] = blk.topk(4, dim=-1).values.mean(-1)
    return out


def top1ov(A, B):
    tA = np.where(EYE, -1e9, A).argmax(1)
    tB = np.where(EYE, -1e9, B).argmax(1)
    return int((tA == tB).sum())


def in_topk(A, B, K):
    tA = np.where(EYE, -1e9, A).argmax(1)
    tB_mask = np.where(EYE, -1e9, B)
    topk = np.argpartition(-tB_mask, K, axis=1)[:, :K]
    return float((topk == tA[:, None]).any(1).mean())


def sk_peel_overlap(M1, M2, n_perms=5, T=0.5):
    # Peel 5 permutations sequentially via Sinkhorn argmax and measure overlap matched by Hungarian on overlaps
    def peel(M):
        Mw = torch.as_tensor(M, device="cuda", dtype=torch.float32).clone()
        Mw[EYE] = -1e6
        perms = []
        for _ in range(n_perms):
            X = Mw / T
            for _ in range(25):
                X = X - torch.logsumexp(X, dim=1, keepdim=True)
                X = X - torch.logsumexp(X, dim=0, keepdim=True)
            # hard assignment via greedy argmax matching on X? Use argmax of X then deduplicate or use scipy hungarian on X cpu
            from scipy.optimize import linear_sum_assignment
            Xc = X.cpu().numpy()
            r, c = linear_sum_assignment(-Xc)
            p = np.empty(G, dtype=np.int64)
            p[r] = c
            perms.append(p)
            Mw[r, c] = -1e6
        return perms
    p1 = peel(M1)
    p2 = peel(M2)
    C = np.zeros((n_perms, n_perms), dtype=np.int64)
    for i in range(n_perms):
        e1 = set(zip(range(G), p1[i].tolist()))
        for j in range(n_perms):
            e2 = set(zip(range(G), p2[j].tolist()))
            C[i, j] = len(e1 & e2)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-C)
    return C[r, c].tolist(), int(C[r, c].sum())


def main():
    t0 = time.time()
    with gpu_session():
        # Load train spikes
        data = {}
        for m in ("mice1", "mice2"):
            for s in (1, 2, 3, 4):
                z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
                xtr = torch.as_tensor(z["x"][:10992], device="cuda", dtype=torch.float32)
                tg = torch.as_tensor(z["tg_tr"], device="cuda", dtype=torch.long)
                data[(m, s)] = (xtr, tg)

        # Feature configs -> dict (m,s) -> (Phi, Psi)
        feat_names = ["mean_full", "tb5", "late_to_early", "last50_to_first50", "evoked_resid_cos"]
        Ss = {fn: {} for fn in feat_names}
        for m in ("mice1", "mice2"):
            for s in (1, 2, 3, 4):
                xtr, tg = data[(m, s)]
                R, mu = char_residual_train(xtr, tg)
                Rm = R.mean(-1)
                Rm = (Rm - Rm.mean(0)) / Rm.std(0).clamp(min=1e-5)
                R5 = R.reshape(len(R), -1, 5, 10).mean(-1).permute(0, 2, 1).reshape(len(R), -1)
                R5 = (R5 - R5.mean(0)) / R5.std(0).clamp(min=1e-5)
                Rl = R[:, :, 25:].mean(-1); Rl = (Rl - Rl.mean(0)) / Rl.std(0).clamp(min=1e-5)
                Re = R[:, :, :15].mean(-1); Re = (Re - Re.mean(0)) / Re.std(0).clamp(min=1e-5)
                Rl50 = R[:, :, 40:].mean(-1); Rl50 = (Rl50 - Rl50.mean(0)) / Rl50.std(0).clamp(min=1e-5)
                Rf50 = R[:, :, :10].mean(-1); Rf50 = (Rf50 - Rf50.mean(0)) / Rf50.std(0).clamp(min=1e-5)
                pairs = {
                    "mean_full": (Rm, Rm),
                    "tb5": (R5, R5),
                    "late_to_early": (Rl, Re),
                    "last50_to_first50": (Rl50, Rf50),
                }
                for fn, (P, Q) in pairs.items():
                    Ss[fn][(m, s)] = build_S_from_pair(P, Q)
                # evoked resid cos with cosine in original R space (not feature-z)
                Ss["evoked_resid_cos"][(m, s)] = build_S_from_pair(Rm, Rm)

        # Null random pool for stratified stats
        NP = 500000
        PG = RNG.integers(0, G, NP)
        PH = RNG.integers(0, G, NP)
        keep = PG != PH
        PG, PH = PG[keep], PH[keep]

        for agg, lt in [("mean", 0.4), ("lse", 0.4), ("lse", 0.15), ("max", 0.4), ("top4", 0.4)]:
            print(f"\n=== AGG {agg} lt={lt} (t={time.time()-t0:.0f}s) ===", flush=True)
            Ms = {fn: {k: build_M(Ss[fn][k], data[k][1], agg=agg, lt=lt) for k in Ss[fn]} for fn in feat_names}
            # combinations
            combos = {fn: Ms[fn] for fn in feat_names[:4]}
            combos["ens4"] = {k: sum(norm2(Ms[fn][k]) for fn in feat_names[:4]) / 4 for k in Ms["mean_full"]}
            combos["ens_rm_tb5"] = {k: (norm2(Ms["mean_full"][k]) + norm2(Ms["tb5"][k])) / 2 for k in Ms["mean_full"]}

            for cname, Md in combos.items():
                M1 = (sum(norm2(Md[("mice1", s)]) for s in (1, 2, 3, 4)) / 4).cpu().numpy()
                M2 = (sum(norm2(Md[("mice2", s)]) for s in (1, 2, 3, 4)) / 4).cpu().numpy()
                Ma = ((norm2(Md[("mice1", 1)]) + norm2(Md[("mice1", 3)])) / 2).cpu().numpy()
                Mb = ((norm2(Md[("mice1", 2)]) + norm2(Md[("mice1", 4)])) / 2).cpu().numpy()
                # Cross-session char-level matrix correlation on random pairs (fast, clean SNR measure!)
                idx = RNG.integers(0, G, 2000000)
                idy = RNG.integers(0, G, 2000000)
                keep2 = idx != idy
                a = M1[idx[keep2], idy[keep2]]
                b = M2[idx[keep2], idy[keep2]]
                r_xm = float(np.corrcoef(a, b)[0, 1])
                a2 = Ma[idx[keep2], idy[keep2]]
                b2 = Mb[idx[keep2], idy[keep2]]
                r_ss = float(np.corrcoef(a2, b2)[0, 1])
                t50_xm = in_topk(M1, M2, 50)
                t50_ss = in_topk(Ma, Mb, 50)
                print(f"  {cname:14s}: M1-M2 corr={r_xm:.4f} top1inTop50={t50_xm:.4f} | M1(s1,3)-M1(s2,4) corr={r_ss:.4f} inTop50={t50_ss:.4f} top1ov={top1ov(M1, M2)}", flush=True)
                if agg == "lse" and abs(lt - 0.15) < 1e-6 and cname in ("mean_full", "ens4"):
                    for T in (0.1, 0.3, 0.6):
                        ov1, tot1 = sk_peel_overlap(M1, M2, 5, T)
                        print(f"     SK peel T={T}: M1 vs M2 overlaps={ov1} total={tot1}", flush=True)
                    np.save(OUT / f"Mtest_{cname}_{agg}{lt}_M1.npy", M1)
                    np.save(OUT / f"Mtest_{cname}_{agg}{lt}_M2.npy", M2)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
