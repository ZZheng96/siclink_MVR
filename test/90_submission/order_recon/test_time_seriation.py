"""Can slow neural drift reconstruct physical trial order from spikes alone?
Validation uses ONLY train target labels: in true physical order each pass is a permutation of 2748 chars,
so windows inside a pass have ~0 duplicate labels (vs ~7% at width 550 and ~32% at width 2748 for random order).
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

CACHE = Path(r"D:\data\siclink\work\order_recon")
G = 2748


def char_resid_t(X, tg):
    # X: (N, D) torch on cuda; tg: (N,) long
    sums = torch.zeros((G, X.shape[1]), device=X.device, dtype=torch.float32)
    sums.index_add_(0, tg, X)
    cnt = torch.bincount(tg, minlength=G).float().clamp(min=1)[:, None]
    return X - (sums / cnt)[tg]


def window_dup(tg_ordered, widths=(137, 550, 1100, 2748)):
    out = {}
    n = len(tg_ordered)
    for w in widths:
        # sliding stride w//4
        dups = []
        for st in range(0, n - w + 1, max(1, w // 4)):
            seg = tg_ordered[st:st + w]
            _, cnt = np.unique(seg, return_counts=True)
            dups.append(1.0 - len(cnt) / w)
        out[w] = round(float(np.mean(dups)), 4)
    return out


def knn_graph(Xp, k=20, metric="cos"):
    # Xp: (N, d) torch cuda. Return symmetric affinity matrix (dense for eigsh via sparse)
    N = Xp.shape[0]
    if metric == "cos":
        Xn = torch.nn.functional.normalize(Xp, dim=1)
        sim = Xn @ Xn.T
        sim.fill_diagonal_(-1e9)
        vals, idx = sim.topk(k, dim=1)
        # convert sim to positive weights via softmax-like shift
        w = torch.exp((vals - vals[:, :1]) * 5.0)
    else:
        d2 = torch.cdist(Xp, Xp) ** 2
        d2.fill_diagonal_(1e12)
        vals, idx = d2.topk(k, dim=1, largest=False)
        w = torch.exp(-vals / vals[:, -1:].clamp(min=1e-6))
    rows = np.repeat(np.arange(N), k)
    cols = idx.reshape(-1).cpu().numpy()
    ws = w.reshape(-1).cpu().numpy()
    A = csr_matrix((ws, (rows, cols)), shape=(N, N))
    A = (A + A.T) * 0.5
    return A


def tsp_refine(order, Dmat_or_sim, iters=3):
    # order: initial permutation of 0..N-1; improve path length by 2-opt on local window using precomputed knn
    pass


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        rng = np.random.default_rng(0)
        for m in ("mice1", "mice2"):
            for s in (1, 2):
                z = np.load(CACHE / f"counts5ms_{m}_s{s}.npz")
                x, tg = z["x"], z["tg"]  # (N,U,50)
                N, U, _ = x.shape
                xt = torch.as_tensor(x, device="cuda", dtype=torch.float32)
                tgt = torch.as_tensor(tg, device="cuda", dtype=torch.long)

                # Feature variants for residual slow state
                # 1) mean rate resid (U dims)
                Xm = xt.mean(-1)
                R1 = char_resid_t(Xm, tgt)
                # 2) 5 time-subbins (50ms) resid
                X5 = xt.reshape(N, U, 5, 10).mean(-1).permute(0, 2, 1).reshape(N, 5 * U)
                R5 = char_resid_t(X5, tgt)

                for fname, R in (("meanU", R1), ("tb5", R5)):
                    R = R / R.std(0, keepdim=True).clamp(min=1e-5)
                    C = (R.T @ R) / N
                    ev, V = torch.linalg.eigh(C)
                    ev = ev.flip(0)
                    V = V.flip(1)
                    print(f"\n[{m} s{s} {fname}] top15 eig ratio={np.round((ev[:15]/ev.sum()).cpu().numpy(), 4)}", flush=True)

                    # Null baseline
                    print("  rand null dup:", window_dup(rng.permutation(tg)), flush=True)

                    for k in (3, 8, 20, 50):
                        Xp = R @ V[:, :k]
                        Xp = (Xp - Xp.mean(0)) / Xp.std(0)
                        # spectral seriation via kNN graph Laplacian Fiedler vector
                        A = knn_graph(Xp, k=20, metric="cos")
                        deg = np.asarray(A.sum(1)).ravel()
                        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
                        Lsym = np.eye(N) - (A.multiply(dinv[:, None])).multiply(dinv[None, :])
                        vals, vecs = eigsh(csr_matrix(Lsym), k=4, which="SM", tol=1e-3, maxiter=3000)
                        # vecs[:, 1] is Fiedler vector
                        for vi in (1, 2):
                            order = np.argsort(vecs[:, vi])
                            d = window_dup(tg[order])
                            print(f"  k={k:2d} eig{vi}: dup={d}", flush=True)
        print(f"done in {time.time()-t0:.1f}s")
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
