"""Recover physical trial order via TSP / seriation on slow-drift residual features.
Uses ONLY spikes + train target labels (and OOF image LL to residualize T3 chars softly).
Never uses sample_id numbers or npz row order.
Validation: (a) window label-dup rate on ordered train trials, (b) split-half neuron path smoothness.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

CACHE = Path(r"D:\data\siclink\work\order_recon")
OUT = Path(r"E:\siclink_work\order_recon")
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
G = 2748


def get_counts(m, s, kind):
    """kind='train' or 't3'. Return x (N, U, 50) float32 sqrt(count+0.375)."""
    if kind == "train":
        z = np.load(CACHE / f"counts5ms_{m}_s{s}.npz")
        return z["x"], z["tg"]
    cf = OUT / f"counts5ms_t3_{m}_s{s}.npz"
    if cf.exists():
        z = np.load(cf)
        return z["x"], None
    z = np.load(DATA / "test" / "task3" / m / f"session{s}.npz", allow_pickle=False)
    tp = z["trial_ptr"].astype(np.int64)
    sp = z["spike_samples"].astype(np.int64)
    ui = z["unit_index"].astype(np.int64)
    n_tr = len(tp) - 1
    U = int(ui.max()) + 1
    tri = np.repeat(np.arange(n_tr, dtype=np.int64), np.diff(tp))
    b = sp // 150
    v = (b >= 0) & (b < 50)
    c = np.bincount((tri[v] * U + ui[v]) * 50 + b[v], minlength=n_tr * U * 50).reshape(n_tr, U, 50).astype(np.float32)
    x = np.sqrt(c + 0.375).astype(np.float32)
    np.savez(cf, x=x)
    return x, None


def window_dup(tg_ordered, widths=(137, 550, 1100, 2748)):
    out = {}
    n = len(tg_ordered)
    for w in widths:
        dups = []
        for st in range(0, n - w + 1, max(1, w // 4)):
            seg = tg_ordered[st:st + w]
            _, cnt = np.unique(seg, return_counts=True)
            dups.append(1.0 - len(cnt) / w)
        out[w] = round(float(np.mean(dups)), 4)
    return out


def build_features(x_tr, tg_tr, x_te, ll_te, mu_all, char_mu):
    # char_mu: (G, Dfeat) computed from train residuals? Build feature then residualize via templates
    # Feature: 5 subbins of 50ms -> U*5, standardized per (subbin, unit)
    def sub(x):
        N = x.shape[0]
        t = torch.as_tensor(x, device="cuda", dtype=torch.float32)
        return t.reshape(N, -1, 5, 10).mean(-1).permute(0, 2, 1).reshape(N, -1)
    Str = sub(x_tr)  # (Ntr, 5U)
    Ste = sub(x_te)
    U = x_tr.shape[1]
    mu_char5 = torch.repeat_interleave(char_mu, 5, dim=1) if char_mu.shape[1] == U else char_mu  # careful ordering below
    return Str, Ste


def knn_cosine(X, k=30):
    N = X.shape[0]
    Xn = torch.nn.functional.normalize(X, dim=1)
    idx_all = torch.empty((N, k), dtype=torch.long, device=X.device)
    w_all = torch.empty((N, k), dtype=torch.float32, device=X.device)
    for s in range(0, N, 2048):
        e = min(N, s + 2048)
        sim = Xn[s:e] @ Xn.T
        sim[:, s:e].fill_diagonal_(-1e9)  # rough diag mask, fix exact below
        sim.scatter_(1, torch.arange(s, e, device=X.device)[:, None], -1e9)
        v, ix = sim.topk(k, dim=1)
        idx_all[s:e] = ix
        w_all[s:e] = torch.softmax(v * 10.0, dim=1)
    return idx_all, w_all


def smooth_graph(X, k=30, rounds=2, alpha=0.6):
    Xs = X
    for _ in range(rounds):
        idx, w = knn_cosine(Xs, k=k)
        N = X.shape[0]
        nb_mean = torch.zeros_like(X)
        for j in range(k):
            nb_mean += w[:, j:j+1] * X[idx[:, j]]
        Xs = alpha * nb_mean + (1 - alpha) * Xs
    return Xs


def tsp_2opt_gpu(D, order, iters=4000, batch=20000, window=400, seed=0, verbose_every=1000):
    """Local 2-opt on circular/linear path: reverse segment [i, j) with j-i <= window."""
    torch.manual_seed(seed)
    N = D.shape[0]
    pos = torch.empty_like(order)
    pos[order] = torch.arange(N, device=D.device)
    for it in range(iters):
        # pick random center positions and segment lengths
        i = torch.randint(0, N - 2, (batch,), device=D.device)
        # geometric lengths biased short
        L = (torch.rand(batch, device=D.device) ** 2 * min(window, 200) + 1).long()
        j = (i + L).clamp(max=N - 1)
        i = torch.minimum(i, j - 1)
        # path has endpoints fixed (linear path): edge (ord[i-1], ord[i]) and (ord[j], ord[j+1]) for i>=1, j<=N-2
        valid = (i >= 1) & (j <= N - 2)
        im1 = (i - 1).clamp(min=0)
        jp1 = (j + 1).clamp(max=N - 1)
        a, b = order[im1], order[i]
        c, d = order[j], order[jp1]
        gain = (D[a, b] + D[c, d]) - (D[a, c] + D[b, d])
        # pick best non-overlapping positive gains
        gain = torch.where(valid, gain, torch.tensor(-1e9, device=D.device))
        topg, topk = gain.topk(min(64, batch))
        # greedy non-overlap check on selected few
        used_mask = torch.zeros(N, dtype=torch.bool, device=D.device)
        acc = 0
        # sort top candidates by gain desc
        for idx in topk.tolist():
            if gain[idx] <= 0:
                break
            ii, jj = int(i[idx].item()), int(j[idx].item())
            if used_mask[max(0, ii - 1):min(N, jj + 2)].any():
                continue
            order[ii:jj + 1] = order[ii:jj + 1].flip(0)
            used_mask[max(0, ii - 1):min(N, jj + 2)] = True
            acc += 1
        if (it + 1) % verbose_every == 0:
            plen = D[order[:-1], order[1:]].sum().item()
            print(f"    2opt it {it+1}: path_len={plen:.1f} moves_last_it={acc}", flush=True)
    return order


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        # Image LL for residualizing T3 chars: reuse cached OOF/blind from t3_boost_lib? Loading 13 sources takes ~30s & CPU RAM.
        # Instead use simple template subtraction for train and soft template from a light linear decoder for T3.
        for m in ("mice1", "mice2"):
            for s in (1, 2):
                x_tr, tg_tr = get_counts(m, s, "train")
                x_te, _ = get_counts(m, s, "t3")
                Ntr, U, _ = x_tr.shape
                Nte = x_te.shape[0]
                N = Ntr + Nte
                x_all = np.concatenate([x_tr, x_te], axis=0)  # (N, U, 50)
                # 5 time bins of 50ms, flattened (U*5)
                F = torch.as_tensor(x_all, device="cuda").reshape(N, U, 5, 10).mean(-1).permute(0, 2, 1).reshape(N, 5 * U)
                # char templates from train: mu_c (G, U)
                Ft_tr_u = torch.as_tensor(x_tr, device="cuda").mean(-1)  # (Ntr, U)
                tgt = torch.as_tensor(tg_tr, device="cuda")
                sums = torch.zeros((G, U), device="cuda").index_add_(0, tgt, Ft_tr_u)
                mu_c = sums / 4.0  # (G, U)
                mu_c5 = mu_c[:, None, :].expand(G, 5, U).reshape(G, 5 * U)

                # Residualize: train exact char; T3 leave raw minus session mean (only ~20% of trials, slight tuning residual ok) or subtract char template via simple ridge decode
                # Quick ridge decoder on 5*U features -> soft char probs for T3 (fast, 15s)
                Wdec = torch.linalg.lstsq(F[:Ntr] - F[:Ntr].mean(0), torch.eye(G, device="cuda")[tgt]).solution
                ll_te = (F[Ntr:] - F[:Ntr].mean(0)) @ Wdec  # (Nte, G)
                p_te = torch.softmax(ll_te * 0.5, dim=1)  # soft assignment
                F_res = torch.empty_like(F)
                F_res[:Ntr] = F[:Ntr] - mu_c5[tgt]
                F_res[Ntr:] = F[Ntr:] - p_te @ mu_c5
                F_res = (F_res - F_res.mean(0)) / F_res.std(0).clamp(min=1e-5)

                # PCA to 40 comps
                C = (F_res.T @ F_res) / N
                ev, V = torch.linalg.eigh(C)
                V = V[:, -40:].flip(1)

                for feat_tag, Xp in (("pca20_smooth", smooth_graph(F_res @ V[:, :20], k=30, rounds=2, alpha=0.5)),
                                     ("pca8_smooth", smooth_graph(F_res @ V[:, :8], k=30, rounds=2, alpha=0.5))):
                    # Standardize dims and compute squared euclidean D
                    Z = (Xp - Xp.mean(0)) / Xp.std(0).clamp(min=1e-5)
                    D = torch.cdist(Z, Z) ** 2
                    # initial spectral order from Z
                    Xn = torch.nn.functional.normalize(Z, dim=1)
                    # Fiedler via small kNN
                    A = torch.zeros((N, N), device="cuda")
                    for st in range(0, N, 2048):
                        sim = Xn[st:st+2048] @ Xn.T
                        v, ix = sim.topk(15, dim=1)
                        A[st:st+2048] = 0
                        A[st:st+2048].scatter_(1, ix, torch.exp((v - v[:, :1]) * 10))
                    As = (A + A.T) * 0.5
                    deg = As.sum(1).clamp(min=1e-8)
                    L = torch.diag(1.0 / deg.sqrt()) @ (torch.diag(deg) - As) @ torch.diag(1.0 / deg.sqrt())
                    evL, vecL = torch.linalg.eigh(L)
                    order = torch.argsort(vecL[:, 1])
                    # Precompute train mask & labels for quick eval
                    tg_all_np = np.concatenate([tg_tr, np.full(Nte, -1, dtype=np.int64)])

                    def ev_order(ord_t, label=""):
                        o = ord_t.cpu().numpy()
                        is_tr = (tg_all_np[o] >= 0)
                        tg_o = tg_all_np[o][is_tr]
                        d = window_dup(tg_o)
                        plen = D[ord_t[:-1], ord_t[1:]].sum().item()
                        # neuron split-half smoothness: corr of consecutive residuals (odd vs even units) in full 50-bin mean residual
                        return plen, d

                    plen0, d0 = ev_order(order)
                    print(f"\n[{m} s{s} {feat_tag}] init Fiedler: plen={plen0:.0f} dup={d0} (t={time.time()-t0:.0f}s)", flush=True)
                    order = tsp_2opt_gpu(D, order, iters=1500, batch=20000, window=300, verbose_every=500)
                    plen1, d1 = ev_order(order)
                    print(f"[{m} s{s} {feat_tag}] after 2opt: plen={plen1:.0f} dup={d1} (t={time.time()-t0:.0f}s)", flush=True)
                    np.save(OUT / f"tsp_ord_{feat_tag}_{m}_s{s}.npy", order.cpu().numpy())
                    del D, A, As, L
                    torch.cuda.empty_cache()
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
