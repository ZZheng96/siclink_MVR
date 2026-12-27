"""Test cross-recording character-link consensus (co-voting) with exact label-permutation null.

Uses ONLY train trials (known labels) and spike-based link scores.
Null: permute character labels tg independently within each recording (destroys shared order, keeps hubs/visual confounds).
If shared 5 permutations exist and link score carries adjacency info, true (a, succ_p[a]) pairs collect votes from
multiple recordings far above null.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
from gpu_lock import gpu_session

OUT = Path(r"E:\siclink_work\order_recon")
DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
G = 2748


def trial_z(S):
    for _ in range(2):
        S = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp(min=1e-6)
        S = (S - S.mean(0, keepdim=True)) / S.std(0, keepdim=True).clamp(min=1e-6)
    return S


def build_S_raw(m, s):
    z = np.load(DATA / "train" / m / f"session{s}.npz")
    tp = z["trial_ptr"].astype(np.int64)
    sp = z["spike_samples"].astype(np.int64)
    ui = z["unit_index"].astype(np.int64)
    n = len(tp) - 1
    U = int(ui.max()) + 1
    tri = np.repeat(np.arange(n), np.diff(tp))
    vecs = []
    for a, b in ((0, 1500), (6000, 7500)):
        k = (sp >= a) & (sp < b)
        c = np.bincount(tri[k] * U + ui[k], minlength=n * U).reshape(n, U).astype(np.float32)
        v = np.sqrt(c + 0.375)
        v = (v - v.mean(0)) / (v.std(0) + 1e-6)
        vecs.append(torch.as_tensor(v, device="cuda", dtype=torch.float32))
    first, last = vecs[0], vecs[1]
    # dot(last_i, first_j) = last @ first.T
    S = (last @ first.T) / U
    return S


def extract_char_scores(S_tr, tg_np, mode="topk", K=30, mutual=False, tau=2.0):
    N = S_tr.shape[0]
    tg_t = torch.as_tensor(tg_np, device="cuda", dtype=torch.long)
    S_tr.fill_diagonal_(-1e6)
    if mode == "topk":
        _, topj = S_tr.topk(K, dim=1)  # (N, K)
        ii = torch.arange(N, device="cuda")[:, None].expand(N, K).reshape(-1)
        jj = topj.reshape(-1)
        if mutual:
            _, topi = S_tr.topk(K, dim=0)  # (K, N): top predecessors of each column j
            # For pair (i, j) check i in topi[:, j]
            isin = torch.zeros(len(ii), dtype=torch.bool, device="cuda")
            for chunk in range(0, len(ii), 200000):
                ic = ii[chunk:chunk+200000]
                jc = jj[chunk:chunk+200000]
                # (chunk, K) compare ic[:,None] == topi[:, jc]
                m = (ic[:, None] == topi[:, jc].t()).any(1)
                isin[chunk:chunk+200000] = m
            ii, jj = ii[isin], jj[isin]
        vals = S_tr[ii, jj]
    else:
        ii, jj = torch.where(S_tr > tau)
        vals = S_tr[ii, jj]
    a, b = tg_t[ii], tg_t[jj]
    # Aggregate per (a, b) within recording: take max score per char pair (or count of edges? Use max + count>1)
    pair_idx = a * G + b
    # Count distinct edge votes for same (a,b) or max S:
    # Build char-level evidence M_r[a, b] = logsumexp over trial-pair scores of S that exceed something, or max
    M = torch.full((G * G,), -1e6, device="cuda", dtype=torch.float32)
    M.scatter_reduce_(0, pair_idx, vals, reduce="amax", include_self=True)
    M = M.reshape(G, G)
    return M


def main():
    t0 = time.time()
    keys = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]
    tg_dict = {}
    with gpu_session():
        try:
            for k in keys:
                tg_dict[k] = np.load(OUT / f"pool_x_{k[0]}_s{k[1]}.npz")["tg_tr"]

            for S_source in ("raw_dot", "v3", "mix"):
                S_all = {}
                for k in keys:
                    Sraw = trial_z(build_S_raw(k[0], k[1]))
                    Sraw.fill_diagonal_(-1e6)
                    if S_source == "raw_dot":
                        S_all[k] = Sraw
                    else:
                        Sv3 = torch.from_numpy(np.load(OUT / f"S_link_v3_{k[0]}_s{k[1]}.npy")[:10992, :10992].astype(np.float32)).to(device="cuda")
                        Sv3 = trial_z(Sv3)
                        Sv3.fill_diagonal_(-1e6)
                        S_all[k] = Sraw if S_source == "raw_dot" else ((Sv3 + Sraw) * 0.5 if S_source == "mix" else Sv3)
                        del Sv3
                torch.cuda.empty_cache()

                for mode, K, mutual, tau in [("topk", 20, False, 2.0), ("topk", 50, True, 2.0), ("topk", 100, True, 2.0), ("thr", 0, False, 2.0)]:
                    # Compute per-recording char-pair max S matrix (or binary hit matrix)
                    Bs = []
                    for k in keys:
                        M = extract_char_scores(S_all[k].clone(), tg_dict[k], mode=mode, K=K, mutual=mutual, tau=tau)
                        # Standardize M per row/col lightly? Use binary vote: edge present if finite (> -1e5)
                        B = (M > -1e5).float()
                        B.fill_diagonal_(0.0)
                        Bs.append(B)
                    V = torch.stack(Bs, 0).sum(0).cpu().numpy()  # (G, G) number of recordings voting for (a,b)
                    counts_obs = {thr: int((V >= thr).sum()) for thr in (2, 3, 4, 5)}
                    # Also count votes weighted by S? Keep binary vote count for crisp exact null!
                    null_counts = []
                    for rep in range(8):
                        Bn = []
                        rng = np.random.default_rng(1000 + rep)
                        for k, B in zip(keys, Bs):
                            # permute labels of recording's votes: permuting rows & cols of B by independent random perm simulates permuting tg within recording!
                            p1 = rng.permutation(G)
                            p2 = rng.permutation(G)
                            Bn.append(B[p1][:, p2])
                        Vn = torch.stack(Bn, 0).sum(0).cpu().numpy()
                        null_counts.append([int((Vn >= thr).sum()) for thr in (2, 3, 4, 5)])
                    mc = np.mean(null_counts, 0).round(1).tolist()
                    mx = np.max(null_counts, 0).tolist()
                    print(f"[{S_source} {mode} K={K} mut={mutual} tau={tau}] V>=2,3,4,5: OBS={list(counts_obs.values())} | NULL mean={mc} max={mx} (t={time.time()-t0:.0f}s)", flush=True)
                del S_all
                torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()
    print("CONSENSUS TEST DONE", flush=True)


if __name__ == "__main__":
    main()
