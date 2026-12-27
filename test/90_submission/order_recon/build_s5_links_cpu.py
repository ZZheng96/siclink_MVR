"""CPU-only session5 link matrices (ridge carry-over predictors fit on s1/s2 train -> applied to session5).

All 10 recordings (8 x s1-s4 + 2 x s5) then have linear carry-over link matrices S_link_v1lin_{m}_s{s}.npy:
- For s=1..4 copy existing S_link_v1_{m}_s{s}.npy (they were built with same ridge method).
- For s=5 build from session5 spikes with ridge W fit on s1+s2 train of that mouse.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

OUT = Path(r"E:\siclink_work\order_recon")


def trial_z(M):
    for _ in range(2):
        M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)
        M = (M - M.mean(0, keepdims=True)) / (M.std(0, keepdims=True) + 1e-6)
    return M


def fit_ridge_lin(x_tr, ib, tw, flat=False):
    Ntr, U, _ = x_tr.shape
    a, b = ib
    delta_nom = 50 - a
    xs, ys = [], []
    for d in (delta_nom - 2, delta_nom, delta_nom + 2):
        tmax = 50 - d - tw
        if tmax < 0:
            continue
        ts = np.linspace(0, tmax, num=max(2, min(4, tmax // 5 + 1))).round().astype(int)
        for t in sorted(set(ts.tolist())):
            xi = x_tr[:, :, t:t + (b - a)]
            yo = x_tr[:, :, t + d:t + d + tw]
            if flat:
                xi = xi.transpose(0, 2, 1).reshape(Ntr, -1)
                yo = yo.transpose(0, 2, 1).reshape(Ntr, -1)
            else:
                xi = xi.mean(-1); yo = yo.mean(-1)
            xs.append(xi); ys.append(yo)
    X = np.concatenate(xs, 0).astype(np.float32)
    Y = np.concatenate(ys, 0).astype(np.float32)
    mx, my = X.mean(0, keepdims=True), Y.mean(0, keepdims=True)
    sx, sy = X.std(0, keepdims=True) + 1e-5, Y.std(0, keepdims=True) + 1e-5
    Xn = (X - mx) / sx
    Yn = (Y - my) / sy
    C = (Xn.T @ Xn) / Xn.shape[0]
    lam = 20.0 if not flat else 80.0
    W = np.linalg.solve(C + lam * np.eye(C.shape[0], dtype=np.float32), (Xn.T @ Yn) / Xn.shape[0]).astype(np.float32)
    return (ib, tw, flat, mx.astype(np.float32), sx.astype(np.float32), my.astype(np.float32), sy.astype(np.float32), W)


def apply_pred(x_pool, p):
    ib, tw, flat, mx, sx, my, sy, W = p
    xi = x_pool[:, :, ib[0]:ib[1]]
    yo = x_pool[:, :, 0:tw]
    if flat:
        xi = xi.transpose(0, 2, 1).reshape(len(x_pool), -1)
        yo = yo.transpose(0, 2, 1).reshape(len(x_pool), -1)
    else:
        xi = xi.mean(-1); yo = yo.mean(-1)
    pred = ((xi - mx) / sx) @ W
    yt = (yo - my) / sy
    pred /= (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
    yt /= (np.linalg.norm(yt, axis=1, keepdims=True) + 1e-8)
    return pred, yt


def main():
    t0 = time.time()
    specs = [
        ((40, 50), 10, False, 1.0),
        ((40, 50), 6, False, 1.0),
        ((40, 50), 12, False, 0.8),
        ((30, 50), 10, False, 1.0),
        ((30, 50), 8, False, 0.8),
        ((20, 50), 10, False, 0.8),
        ((35, 50), 10, False, 0.8),
        ((40, 50), 20, False, 0.7),
        ((35, 50), 8, True, 0.8),
        ((40, 50), 10, True, 0.6),
    ]
    for m in ("mice1", "mice2"):
        x_tr = np.concatenate([np.load(OUT / f"pool_x_fast_{m}_s{s}.npy", mmap_mode="r")[:10992] for s in (1, 2)], 0)
        params = [fit_ridge_lin(x_tr, ib, tw, flat) for ib, tw, flat, _ in specs]
        del x_tr
        x_s5 = np.load(OUT / f"s5_x_{m}.npy", mmap_mode="r")
        N = x_s5.shape[0]
        Sacc = np.zeros((N, N), dtype=np.float32)
        wsum = sum(s[3] for s in specs)
        for p, (_, _, _, w) in zip(params, specs):
            Phi, Psi = apply_pred(x_s5, p)
            S = (Phi @ Psi.T).astype(np.float32)
            S = trial_z(S)
            Sacc += (w / wsum) * S
            del S, Phi, Psi
        Sacc = np.clip(trial_z(Sacc), -5.0, 8.0).astype(np.float16)
        np.save(OUT / f"S_link_v1lin_{m}_s5.npy", Sacc)
        # Also copy v1 s1-s4 to v1lin naming for 10-rec consistency
        for s in (1, 2, 3, 4):
            shutil.copyfile(OUT / f"S_link_v1_{m}_s{s}.npy", OUT / f"S_link_v1lin_{m}_s{s}.npy")
        print(f"saved s5 ridge link for {m} shape={Sacc.shape} (t={time.time()-t0:.0f}s)", flush=True)
    print("S5 LINKS CPU DONE", flush=True)


if __name__ == "__main__":
    main()
