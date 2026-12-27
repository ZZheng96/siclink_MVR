"""Unbiased cross-recording correlation of character-link matrices (no top-k selection bias)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import torch

DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")


def load_counts(mouse: str, s: int):
    with np.load(DATA / "train" / mouse / f"session{s}.npz", allow_pickle=False) as z:
        tp = z["trial_ptr"]
        sp = z["spike_samples"].astype(np.int64)
        ui = z["unit_index"].astype(np.int64)
        tg = z["target"].astype(np.int64)
    n_tr = len(tp) - 1
    U = int(ui.max()) + 1
    tri = np.repeat(np.arange(n_tr, dtype=np.int64), np.diff(tp))
    nb = 25  # 10ms bins 0..250ms
    b = sp // 300
    v = (b >= 0) & (b < nb)
    c = np.bincount((tri[v] * U + ui[v]) * nb + b[v], minlength=n_tr * U * nb).reshape(n_tr, U, nb).astype(np.float32)
    return tg, np.sqrt(c + 0.375)


def link_matrix_for_windows(tg, x, win_a: slice, win_b: slice, mode: str = "lse", temp: float = 10.0):
    # x: (N, U, 25) sqrt counts
    U = x.shape[1]
    A = x[:, :, win_a].mean(axis=-1)  # (N, U)
    B = x[:, :, win_b].mean(axis=-1)
    # z-score per unit across trials
    A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-6)
    B = (B - B.mean(0)) / np.maximum(B.std(0), 1e-6)
    # cosine or z-scored dot
    if mode == "cos":
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    At = torch.as_tensor(A, device="cuda")
    Bt = torch.as_tensor(B, device="cuda")
    N = len(tg)
    G = 2748
    order = np.argsort(tg, kind="stable")
    At = At[order]
    Bt = Bt[order]  # both sorted by target (4 reps contiguous)
    # compute per (g, h) block of (4,4) sim without full NxN storage
    M_lse = np.zeros((G, G), dtype=np.float32)
    M_mean = np.zeros((G, G), dtype=np.float32)
    for g0 in range(0, G, 128):
        g1 = min(g0 + 128, G)
        a_blk = At[g0*4:g1*4]  # ((gc*4), U)
        # sim to ALL N trials: ((gc*4), N) -> reshape (gc, 4, G, 4)
        s = (a_blk @ Bt.T).cpu().numpy().reshape(g1 - g0, 4, G, 4).transpose(0, 2, 1, 3)  # (gc, G, 4, 4)
        mx = s.max(axis=(2, 3), keepdims=True)
        lse = (mx + np.log(np.exp(temp * (s - mx)).mean(axis=(2, 3), keepdims=True))).reshape(g1 - g0, G) / temp
        M_lse[g0:g1] = lse
        top2 = np.sort(s.reshape(g1 - g0, G, 16), axis=-1)[:, :, -4:].mean(axis=-1)  # top 4 of 16 mean
        M_mean[g0:g1] = top2
    return M_lse, M_mean


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    try:
        t0 = time.time()
        rng = np.random.default_rng(123)
        G = 2748
        # sample fixed off-diagonal (g,h) pairs: 200,000 pairs
        M_samp = 200000
        gs = rng.integers(0, G, M_samp)
        hs = rng.integers(0, G, M_samp)
        off = gs != hs
        gs, hs = gs[off], hs[off]

        for mouse in ("mice1", "mice2"):
            data = {s: load_counts(mouse, s) for s in (1, 2, 3, 4)}
            configs = [
                ("last50_first50", slice(20, 25), slice(0, 5), 10.0),
                ("last25_first25", slice(22, 25), slice(0, 3), 10.0),
                ("last100_first100", slice(15, 25), slice(0, 10), 10.0),
            ]
            for cname, wa, wb, temp in configs:
                mats_lse = {}
                mats_top4 = {}
                for s in (1, 2, 3, 4):
                    tg, x = data[s]
                    ml, mt = link_matrix_for_windows(tg, x, wa, wb, temp=temp)
                    mats_lse[s] = ml[gs, hs]
                    mats_top4[s] = mt[gs, hs]
                print(f"=== {mouse} {cname} cross-recording corr over {len(gs)} random (g,h) pairs ({time.time()-t0:.0f}s) ===", flush=True)
                for label, mm in [("LSE", mats_lse), ("top4mean", mats_top4)]:
                    corrs = []
                    for s1 in (1, 2, 3, 4):
                        row = []
                        for s2 in (1, 2, 3, 4):
                            r = np.corrcoef(mm[s1], mm[s2])[0, 1]
                            row.append(round(float(r), 5))
                        corrs.append(row)
                    print(f"  {label} session corr matrix (rows s1..4): {corrs}", flush=True)
                # negative control: shuffle labels of s2 link matrix relative to s1
                tg2, x2 = data[2]
                perm = np.random.default_rng(0).permutation(len(tg2))
                # relabel s2 targets randomly -> breaks (g,h) alignment
                Ml2_shuf, _ = link_matrix_for_windows(tg2[perm] if False else np.roll(tg2, 37), x2, wa, wb, temp=temp)
                # rolling tg by 37 permutes labels by cyclic shift -> still 4 reps contiguous? roll breaks contiguity, check via label shuffle within 4-trial groups? simpler: permute matrix rows/cols by perm of G
                pG = np.random.default_rng(0).permutation(G)
                M_shuf = mats_lse[2].reshape(-1)  # already sampled; instead permute s2 indices gs2, hs2 independently!
                r_null = np.corrcoef(mats_lse[1], mats_lse[2][rng.permutation(len(gs))])[0, 1]
                print(f"  negative control (randomly permuted s2 samples) corr = {r_null:.5f} (expected ~0 +- {1/np.sqrt(len(gs)):.5f})", flush=True)
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
