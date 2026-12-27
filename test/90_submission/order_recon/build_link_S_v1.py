"""Build trial-level link score matrices S_r (13740 x 13740 float16) for 8 recordings.

Link score S_r[i, j] = how likely trial j physically follows trial i (back-to-back stimuli, SOA ~250ms).
Predictors: ridge W trained ONLY on within-trial shifted windows (no order labels), matching physical lag
between predecessor window ib and successor early window [0, tw).
Training window offsets jittered by +-2 bins for robustness to SOA refresh quantization jitter.
Saved to E:\\siclink_work\\order_recon\\S_link_v1_{m}_s{s}.npy (float16, trial_z standardized).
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
G = 2748
NPOOL = 13740


def trial_z(S):
    for _ in range(2):
        S = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp(min=1e-6)
        S = (S - S.mean(0, keepdim=True)) / S.std(0, keepdim=True).clamp(min=1e-6)
    return S


def fit_ridge(x_tr, ib, tw, delta_nom, flat=False):
    """Fit W predicting target window of width tw bins at offset delta_nom (bins, start-to-start from ib[0])
    inside single training trials x_tr (Ntr, U, 50).
    Returns transform functions (or matrices + stats) to apply to pool trials.
    """
    Ntr, U, _ = x_tr.shape
    a, b = ib
    yw = tw
    # offsets delta around nominal delta_nom so target starts at t + d, xi = x[:, :, t:t+w]
    d_off = (b - a)
    # nominal start-to-start offset so that predecessor window start maps to successor window start:
    # In continuous time: pred bin a is at 5*a ms. Succ bin 0 is at SOA (~250ms = 50 bins) after pred trial onset.
    # So succ bin 0 start corresponds to pred-clock bin 50. Offset of succ start relative to pred ib[0]=a is (50 - a) bins.
    delta_nom = 50 - a
    # Streaming sufficient statistics to keep constant VRAM
    din = (b - a) * U if flat else U
    dout = yw * U if flat else U
    dev = x_tr.device
    sum_x = torch.zeros(din, device=dev, dtype=torch.float64)
    sum_y = torch.zeros(dout, device=dev, dtype=torch.float64)
    sum_xx = torch.zeros((din, din), device=dev, dtype=torch.float64)
    sum_xy = torch.zeros((din, dout), device=dev, dtype=torch.float64)
    sum_x2 = torch.zeros(din, device=dev, dtype=torch.float64)
    sum_y2 = torch.zeros(dout, device=dev, dtype=torch.float64)
    n_tot = 0

    def feats(t, d):
        xi = x_tr[:, :, t:t + (b - a)]
        yo = x_tr[:, :, t + d:t + d + yw]
        if flat:
            xi = xi.permute(0, 2, 1).reshape(len(x_tr), -1)
            yo = yo.permute(0, 2, 1).reshape(len(x_tr), -1)
        else:
            xi = xi.mean(-1)
            yo = yo.mean(-1)
        return xi.double(), yo.double()

    pairs = []
    for d in (delta_nom - 2, delta_nom, delta_nom + 2):
        tmax = 50 - d - yw
        if tmax < 0:
            continue
        ts = np.linspace(0, tmax, num=max(2, min(5, tmax // 5 + 1))).round().astype(int)
        for t in sorted(set(ts.tolist())):
            pairs.append((t, d))
    for t, d in pairs:
        xi, yo = feats(t, d)
        sum_x += xi.sum(0)
        sum_y += yo.sum(0)
        sum_x2 += (xi ** 2).sum(0)
        sum_y2 += (yo ** 2).sum(0)
        sum_xx += xi.T @ xi
        sum_xy += xi.T @ yo
        n_tot += xi.shape[0]

    mx = (sum_x / n_tot).float()[None, :]
    my = (sum_y / n_tot).float()[None, :]
    sx = ((sum_x2 / n_tot - (sum_x / n_tot) ** 2).clamp(min=1e-10).sqrt().float())[None, :]
    sy = ((sum_y2 / n_tot - (sum_y / n_tot) ** 2).clamp(min=1e-10).sqrt().float())[None, :]
    # Covariance of standardized variables: Cov(Xn, Yn) = (sum_xy - n*mx0*my0)/(sx0*sy0) / n
    mx0 = (sum_x / n_tot)[:, None]
    my0 = (sum_y / n_tot)[None, :]
    cov_xy = ((sum_xy - n_tot * mx0 @ my0) / n_tot).float()
    cov_xx = ((sum_xx - n_tot * mx0 @ mx0.T) / n_tot).float()
    cov_xx_n = cov_xx / (sx.T @ sx)
    cov_xy_n = cov_xy / (sx.T @ sy)
    lam = 20.0 if not flat else 80.0
    W = torch.linalg.solve(cov_xx_n + lam * torch.eye(din, device=dev), cov_xy_n)
    return (ib, tw, flat, mx, sx, my, sy, W)


def apply_pred(x_pool, params):
    ib, tw, flat, mx, sx, my, sy, W = params
    xi = x_pool[:, :, ib[0]:ib[1]]
    yo = x_pool[:, :, 0:tw]
    if flat:
        xi = xi.permute(0, 2, 1).reshape(len(x_pool), -1)
        yo = yo.permute(0, 2, 1).reshape(len(x_pool), -1)
    else:
        xi = xi.mean(-1)
        yo = yo.mean(-1)
    pred = ((xi - mx) / sx) @ W
    yt = (yo - my) / sy
    return torch.nn.functional.normalize(pred, dim=1), torch.nn.functional.normalize(yt, dim=1)


def build_S_for_rec(x_pool_all_sess_of_mouse, x_pool):
    # Fit ridge W on a subsample or all train sessions via separate fits averaged; simplest: use s1 train (10,992 trials) + s2
    # Fit on first 2 train sessions stacked (21,984 x U x 50 is small: 22k*134*50*4 = 580MB)
    x_tr_cat = torch.cat(x_pool_all_sess_of_mouse[:2], 0)
    specs = [
        ((40, 50), 10, False, 1.0),
        ((40, 50), 6, False, 1.0),
        ((40, 50), 12, False, 0.8),
        ((30, 50), 10, False, 1.0),
        ((30, 50), 8, False, 0.8),
        ((20, 50), 10, False, 0.8),
        ((35, 50), 10, False, 0.8),
        ((40, 50), 20, False, 0.7),
        ((35, 50), 8, True, 0.8),   # flat temporal bins ridge
        ((40, 50), 10, True, 0.6),
    ]
    params_list = [(fit_ridge(x_tr_cat, ib, tw, None, flat=f), s[3]) for (ib, tw, f, w) in specs for s in [(ib, tw, f, w)]]
    del x_tr_cat
    torch.cuda.empty_cache()
    return params_list


def score_with_params(params_ws, x_pool):
    N = x_pool.shape[0]
    Sacc = torch.zeros((N, N), device=x_pool.device, dtype=torch.float32)
    wsum = sum(w for _, w in params_ws)
    for params, w in params_ws:
        Phi, Psi = apply_pred(x_pool, params)
        S = torch.empty((N, N), device=x_pool.device, dtype=torch.float32)
        for st in range(0, N, 2048):
            S[st:st + 2048] = Phi[st:st + 2048] @ Psi.T
        S = trial_z(S)
        Sacc += (w / wsum) * S
        del S, Phi, Psi
        torch.cuda.empty_cache()
    Sacc = trial_z(Sacc)
    # Clip extreme outliers for numerical stability in EM expectations
    Sacc.clamp_(-5.0, 8.0)
    return Sacc


def main():
    t0 = time.time()
    with gpu_session():
        for m in ("mice1", "mice2"):
            x_pool_m = []
            x_train_by_s = []
            for s in (1, 2, 3, 4):
                z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
                xt = torch.as_tensor(z["x"], device="cuda", dtype=torch.float32)
                x_pool_m.append(xt)
                x_train_by_s.append(xt[:10992])
            params_ws = build_S_for_rec(x_train_by_s, x_pool_m[0])
            for s in (1, 2, 3, 4):
                S = score_with_params(params_ws, x_pool_m[s - 1])
                fn = OUT / f"S_link_v1_{m}_s{s}.npy"
                np.save(fn, S.cpu().numpy().astype(np.float16))
                print(f"saved {fn.name} mean={S.mean().item():.4f} std={S.std().item():.4f} t={time.time()-t0:.0f}s", flush=True)
                del S
            del x_pool_m, x_train_by_s
            torch.cuda.empty_cache()
    print("LINK S V1 BUILD DONE", flush=True)


if __name__ == "__main__":
    main()
