"""Test character-mean residualization (removing stimulus visual response) + covariance whitening on link features."""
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
        return z["tg"], z["x"]


def char_residual(x, tg):
    # x: (N, U) -> subtract mean over trials of same target within this recording
    out = x.copy()
    for g in range(2748):
        idx = np.flatnonzero(tg == g)
        out[idx] -= out[idx].mean(axis=0, keepdims=True)
    return out


def build_M(tg, A, B, ktop=4):
    order = np.argsort(tg, kind="stable")
    At = torch.as_tensor(A[order], dtype=torch.float32, device="cuda")
    Bt = torch.as_tensor(B[order], dtype=torch.float32, device="cuda")
    G = 2748
    M = np.zeros((G, G), dtype=np.float32)
    for g0 in range(0, G, 128):
        g1 = min(g0 + 128, G)
        sc = (At[g0*4:g1*4] @ Bt.T).cpu().numpy().reshape(g1 - g0, 4, G, 4).transpose(0, 2, 1, 3).reshape(g1 - g0, G, 16)
        M[g0:g1] = np.sort(sc, axis=-1)[:, :, -ktop:].mean(axis=-1)
    return M


def whiten(A, shrink=0.5):
    # A: (N, U) standardize per col then shrinkage whiten via Cholesky inverse
    z = (A - A.mean(0)) / np.maximum(A.std(0), 1e-6)
    N, U = z.shape
    C = (z.T @ z) / N
    S = (1 - shrink) * C + shrink * np.eye(U)
    L = np.linalg.cholesky(S)
    w = np.linalg.inv(L).T.astype(np.float32)  # z @ w -> covariance ~ I? (z @ L^{-T}) cov = L^{-1} C L^{-T}... standard: use W = L^{-T} so (z @ W) has cov W^T C W = L^{-1} C L^{-T} = I if S=C)
    out = z @ w
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        rng = np.random.default_rng(123)
        gs = rng.integers(0, 2748, 200000); hs = rng.integers(0, 2748, 200000)
        keep = gs != hs; gs, hs = gs[keep], hs[keep]
        raw = {(m, s): load_tg_x(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)}

        configs = [
            ("resid_last100_first100_k4", (30, 50), (0, 20), True, 0.0, 4),
            ("resid_last100_first100_k8", (30, 50), (0, 20), True, 0.0, 8),
            ("resid_last80_first60_k4", (34, 50), (0, 12), True, 0.0, 4),
            ("resid_last50_first50_k4", (40, 50), (0, 10), True, 0.0, 4),
            ("resid_last100_first50_k4", (30, 50), (0, 10), True, 0.0, 4),
            ("resid_last150_first100_k4", (20, 50), (0, 20), True, 0.0, 4),
            ("resid_whiten05_last100_first100_k4", (30, 50), (0, 20), True, 0.5, 4),
            ("resid_whiten08_last100_first100_k4", (30, 50), (0, 20), True, 0.8, 4),
        ]
        for tag, (a0, a1), (b0, b1), resid, shrink, ktop in configs:
            mats = {}
            for key, (tg, x) in raw.items():
                A = x[:, :, a0:a1].mean(axis=-1)
                B = x[:, :, b0:b1].mean(axis=-1)
                if resid:
                    A = char_residual(A, tg)
                    B = char_residual(B, tg)
                    # z-score residual per unit
                    A = A / np.maximum(A.std(0, keepdims=True), 1e-6)
                    B = B / np.maximum(B.std(0, keepdims=True), 1e-6)
                if shrink > 0:
                    A = whiten(A, shrink=shrink)
                    B = whiten(B, shrink=shrink)
                else:
                    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
                    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
                mats[key] = build_M(tg, A, B, ktop=ktop)

            keys = list(mats)
            r_pairs = [np.corrcoef(mats[k1][gs, hs], mats[k2][gs, hs])[0, 1] for i, k1 in enumerate(keys) for k2 in keys[i+1:]]
            kA = [("mice1", 1), ("mice1", 3), ("mice2", 2), ("mice2", 4)]
            kB = [("mice1", 2), ("mice1", 4), ("mice2", 1), ("mice2", 3)]
            rz = lambda M: (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-8)
            H1 = sum(rz(mats[k]) for k in kA) / 4
            H2 = sum(rz(mats[k]) for k in kB) / 4
            r_halves = np.corrcoef(H1[gs, hs], H2[gs, hs])[0, 1]
            eye = np.eye(2748, dtype=bool)
            H1c = H1.copy(); H1c[eye] = -1e9; H2c = H2.copy(); H2c[eye] = -1e9
            t1 = np.argsort(-H1c, axis=1)[:, :5]
            t2 = np.argsort(-H2c, axis=1)[:, :5]
            top1_ov = float((t1[:, 0] == t2[:, 0]).mean())
            top5_ov = float(np.mean([len(set(t1[i]) & set(t2[i])) / 5 for i in range(2748)]))
            full = (H1 + H2) / 2
            np.save(CACHE / f"Mfull_resid_{tag}.npy", full)
            print(f"{tag:40s}: pair_r={np.mean(r_pairs):.4f}, halves_sum_r={r_halves:.4f}, top1_ov={top1_ov:.4f} ({int(round(top1_ov*2748))}/2748), top5_ov={top5_ov:.4f} ({time.time()-t0:.0f}s)", flush=True)
            del mats
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
