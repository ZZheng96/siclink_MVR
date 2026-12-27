"""Proper unbiased cross-recording link matrix correlation (1D ravel / fixed 200k sample pairs)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import torch

DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
CACHE = Path(r"D:\data\siclink\work\order_recon")


def load_tg_x(mouse: str, s: int):
    with np.load(CACHE / f"counts5ms_{mouse}_s{s}.npz") as z:
        return z["tg"], z["x"]  # x: (N, U, 50) sqrt counts in 5ms bins 0..250ms


def feat_win(x, b0, b1, time_resolved=True, zmode="unit"):
    # x: (N, U, 50)
    w = x[:, :, b0:b1]  # (N, U, nb)
    if not time_resolved:
        f = w.mean(axis=-1)  # (N, U)
        f = (f - f.mean(0)) / np.maximum(f.std(0), 1e-6)
    else:
        # z-score per (unit, bin) then flatten, OR z-score per unit across (trials,bins)
        if zmode == "unit":
            mu = w.mean(axis=0, keepdims=True)
            sd = np.maximum(w.std(axis=(0, 2), keepdims=True), 1e-6)  # (1, U, 1) std per unit across time&trial
            f = ((w - mu) / sd).reshape(len(x), -1)
        else:  # per (unit, bin)
            mu = w.mean(axis=0, keepdims=True)
            sd = np.maximum(w.std(axis=0, keepdims=True), 1e-6)
            f = ((w - mu) / sd).reshape(len(x), -1)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def build_M_fast(tg, A, B, ktop=4, gs=None, hs=None):
    # A, B: (N, d) L2-normalized features -> compute cos sim (At @ Bt.T)
    G = 2748
    order = np.argsort(tg, kind="stable")
    At = torch.as_tensor(A[order], device="cuda")
    Bt = torch.as_tensor(B[order], device="cuda")
    if gs is not None:
        # Only compute needed rows? Simpler compute all blocks for sampled gs in chunks of unique gs
        pass
    M = np.zeros((G, G), dtype=np.float32)
    for g0 in range(0, G, 128):
        g1 = min(g0 + 128, G)
        sc = (At[g0*4:g1*4] @ Bt.T).cpu().numpy().reshape(g1 - g0, 4, G, 4).transpose(0, 2, 1, 3).reshape(g1 - g0, G, 16)
        if ktop == 1:
            M[g0:g1] = sc.max(axis=-1)
        else:
            M[g0:g1] = np.sort(sc, axis=-1)[:, :, -ktop:].mean(axis=-1)
    return M


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        rng = np.random.default_rng(123)
        gs = rng.integers(0, 2748, 200000)
        hs = rng.integers(0, 2748, 200000)
        kp = gs != hs
        gs, hs = gs[kp], hs[kp]

        raw = {(m, s): load_tg_x(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)}

        configs = [
            ("avg_100_100", 30, 50, 0, 20, False, "unit", 4),
            ("tr_100_100_k4", 30, 50, 0, 20, True, "unit", 4),
            ("tr_100_100_k8", 30, 50, 0, 20, True, "unit", 8),
            ("tr_100_100_ubin", 30, 50, 0, 20, True, "ubin", 4),
            ("tr_80_80_k4", 34, 50, 0, 16, True, "unit", 4),
            ("tr_120_120_k4", 26, 50, 0, 24, True, "unit", 4),
            ("tr_60_60_k4", 38, 50, 0, 12, True, "unit", 4),
            ("tr_150_150_k6", 20, 50, 0, 30, True, "unit", 6),
        ]
        for tag, a0, a1, b0, b1, tr, zm, kt in configs:
            mats = {}
            for key, (tg, x) in raw.items():
                A = feat_win(x, a0, a1, tr, zm)
                B = feat_win(x, b0, b1, tr, zm)
                mats[key] = build_M_fast(tg, A, B, ktop=kt)
            # correlations on 200k sampled pairs
            r_pairs = []
            for i, k1 in enumerate(mats):
                for k2 in list(mats)[i+1:]:
                    r_pairs.append(np.corrcoef(mats[k1][gs, hs], mats[k2][gs, hs])[0, 1])
            r_mean = float(np.mean(r_pairs))
            # split-half sums (row-z within full M then sampled) — compute full row-z cheaply
            keys = list(mats)
            kA = [("mice1", 1), ("mice1", 3), ("mice2", 2), ("mice2", 4)]
            kB = [("mice1", 2), ("mice1", 4), ("mice2", 1), ("mice2", 3)]
            def rz(M):
                return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-8)
            H1 = sum(rz(mats[k]) for k in kA) / 4
            H2 = sum(rz(mats[k]) for k in kB) / 4
            r_halves = np.corrcoef(H1[gs, hs], H2[gs, hs])[0, 1]
            eye = np.eye(2748, dtype=bool)
            H1c = H1.copy(); H1c[eye] = -1e9
            H2c = H2.copy(); H2c[eye] = -1e9
            t1 = np.argsort(-H1c, axis=1)[:, :5]
            t2 = np.argsort(-H2c, axis=1)[:, :5]
            top1_ov = float((t1[:, 0] == t2[:, 0]).mean())
            top5_ov = float(np.mean([len(set(t1[i]) & set(t2[i])) / 5 for i in range(2748)]))
            full = (H1 + H2) / 2
            np.save(CACHE / f"Mfull_clean_{tag}.npy", full)
            print(f"{tag:18s}: mean pair corr={r_mean:.4f}, halves sum corr={r_halves:.4f}, top1 ov={top1_ov:.4f} ({int(round(top1_ov*2748))}/2748), top5 ov={top5_ov:.4f} ({time.time()-t0:.0f}s)", flush=True)
            del mats
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
