"""Build full-pool (13740x13740) CCA link matrices on CPU (2 threads) -> S_link_cca_{m}_s{s}.npy (float16).

Ensemble of two CCA configs that gave best corrXM / in50XM:
  cfg1: mean L30-50 -> F0-10, d=64
  cfg2: sub3 L[(25,35),(35,45),(45,50)] -> F[(0,5),(5,10),(10,15)], d=32
Each config learns CCA on within-trial boundary window pairs across 4 train sessions of the same mouse.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import scipy.linalg as la

OUT = Path(r"E:\siclink_work\order_recon")


def norm2(M):
    M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)
    M = (M - M.mean(0, keepdims=True)) / (M.std(0, keepdims=True) + 1e-6)
    return M


def inv_sqrtm(C, reg=0.25):
    C = C + reg * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, v = la.eigh(C)
    w = np.maximum(w, 1e-8)
    return (v * (1.0 / np.sqrt(w))) @ v.T


def get_features(x, rel_slices, offset_t):
    parts = [x[:, :, offset_t + a: offset_t + b].mean(-1) for a, b in rel_slices]
    return np.concatenate(parts, axis=1).astype(np.float32)


def main():
    t0 = time.time()
    configs = [
        ("meanL3050", [(30 - 50, 50 - 50)], [(0, 10)], 64),
        ("sub3L_F", [(25 - 50, 35 - 50), (35 - 50, 45 - 50), (45 - 50, 50 - 50)], [(0, 5), (5, 10), (10, 15)], 32),
    ]
    # Accumulate per-recording S ensemble on CPU float16? Accumulate in float32 one rec at a time by storing zA/zB per config (tiny!)
    za_store, zb_store = {}, {}
    for m in ("mice1", "mice2"):
        for cname, in_rel, out_rel, d in configs:
            max_in_back = -min(a for a, b in in_rel)
            max_out_end = max(b for a, b in out_rel)
            t_starts = np.arange(max_in_back, 50 - max_out_end + 1)
            PX_l, PY_l = [], []
            for s in (1, 2, 3, 4):
                x = np.load(OUT / f"pool_x_fast_{m}_s{s}.npy", mmap_mode="r")
                for T in t_starts[::max(1, len(t_starts) // 6)]:
                    PX_l.append(get_features(x, in_rel, T))
                    PY_l.append(get_features(x, out_rel, T))
            PX = np.concatenate(PX_l, 0).astype(np.float64)
            PY = np.concatenate(PY_l, 0).astype(np.float64)
            muX, muY = PX.mean(0), PY.mean(0)
            PX -= muX; PY -= muY
            sdX = PX.std(0) + 1e-5; sdY = PY.std(0) + 1e-5
            PXn = PX / sdX; PYn = PY / sdY
            Ns = PXn.shape[0]
            Cxx = (PXn.T @ PXn) / Ns
            Cyy = (PYn.T @ PYn) / Ns
            Cxy = (PXn.T @ PYn) / Ns
            Wx = inv_sqrtm(Cxx, 0.25); Wy = inv_sqrtm(Cyy, 0.25)
            u, s, vt = la.svd(Wx @ Cxy @ Wy, full_matrices=False)
            dd = min(d, u.shape[1])
            Ap = (Wx @ u[:, :dd]) * np.sqrt(s[:dd])
            Bp = (Wy @ vt[:dd].T) * np.sqrt(s[:dd])
            for s_i in (1, 2, 3, 4):
                x = np.load(OUT / f"pool_x_fast_{m}_s{s_i}.npy", mmap_mode="r")
                zA = ((get_features(x, in_rel, 50) - muX) / sdX) @ Ap
                zB = ((get_features(x, out_rel, 0) - muY) / sdY) @ Bp
                # L2 normalize embeddings -> cosine kernel
                zA /= (np.linalg.norm(zA, axis=1, keepdims=True) + 1e-6)
                zB /= (np.linalg.norm(zB, axis=1, keepdims=True) + 1e-6)
                za_store[(m, s_i, cname)] = zA.astype(np.float32)
                zb_store[(m, s_i, cname)] = zB.astype(np.float32)
            print(f"built CCA embeddings {m} {cname} (t={time.time()-t0:.0f}s)", flush=True)

    for m in ("mice1", "mice2"):
        for s in (1, 2, 3, 4):
            zA1 = za_store[(m, s, "meanL3050")]; zB1 = zb_store[(m, s, "meanL3050")]
            zA2 = za_store[(m, s, "sub3L_F")]; zB2 = zb_store[(m, s, "sub3L_F")]
            S = np.empty((13740, 13740), dtype=np.float32)
            S[:] = 0.5 * (zA1 @ zB1.T) + 0.5 * (zA2 @ zB2.T)
            S = norm2(S)
            np.fill_diagonal(S, 0.0)
            np.save(OUT / f"S_link_cca_{m}_s{s}.npy", S.astype(np.float16))
            del S
            print(f"saved S_link_cca {m} s{s} (t={time.time()-t0:.0f}s)", flush=True)
    print("CCA S BUILD DONE", flush=True)


if __name__ == "__main__":
    main()
