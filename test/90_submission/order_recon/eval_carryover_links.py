"""Fast cross-mouse/split-session evaluation of carry-over (predecessor last -> successor early) link scores.

Stimuli switch back-to-back (SOA ~250ms, no blank interval): B[0..30ms] is mostly leftover activity from A + state,
before B's own cortical sensory response arrives (~25-40ms).

Learns linear predictor W on WITHIN-TRIAL shifted windows only (no order labels, no cross-trial supervision).
All GPU work inside gpu_session().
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
EYE = np.eye(G, dtype=bool)


def norm2(M):
    M = (M - M.mean(1, keepdim=True)) / M.std(1, keepdim=True).clamp(min=1e-6)
    M = (M - M.mean(0, keepdim=True)) / M.std(0, keepdim=True).clamp(min=1e-6)
    return M


def trial_z(S):
    for _ in range(2):
        S = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp(min=1e-6)
        S = (S - S.mean(0, keepdim=True)) / S.std(0, keepdim=True).clamp(min=1e-6)
    return S


def build_M_from_S(S, ord_t, mode="mean", k=2, lt=0.2):
    # S: (10992, 10992) cuda; ord_t: sorted trial indices
    Ss = S.index_select(0, ord_t).index_select(1, ord_t)
    blk = Ss.view(G, 4, G, 4).permute(0, 2, 1, 3).reshape(G, G, 16)
    if mode == "mean":
        return blk.mean(-1)
    if mode == "lse":
        return torch.logsumexp(blk / lt, dim=-1) * lt
    if mode == "topk":
        return blk.topk(k, dim=-1).values.mean(-1)
    raise ValueError(mode)


def in_topk_np(A, B, K):
    tA = np.where(EYE, -1e9, A).argmax(1)
    tB = np.where(EYE, -1e9, B)
    topk = np.argpartition(-tB, K, axis=1)[:, :K]
    return float((topk == tA[:, None]).any(1).mean())


def top1ov_np(A, B):
    return int((np.where(EYE, -1e9, A).argmax(1) == np.where(EYE, -1e9, B).argmax(1)).sum())


def ridge_W(Xin, Yout, lam=1.0):
    # Xin: (N, din), Yout: (N, dout) already standardized
    mu_x, mu_y = Xin.mean(0, keepdim=True), Yout.mean(0, keepdim=True)
    Xc = Xin - mu_x
    Yc = Yout - mu_y
    C = (Xc.T @ Xc) / Xc.shape[0]
    C = C + lam * torch.eye(C.shape[0], device=Xin.device)
    W = torch.linalg.solve(C, (Xc.T @ Yc) / Xc.shape[0])
    return W


def main():
    t0 = time.time()
    with gpu_session():
        x_all, tg_all, ord_all = {}, {}, {}
        for m in ("mice1", "mice2"):
            for s in (1, 2, 3, 4):
                z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
                xtr = torch.as_tensor(z["x"][:10992], device="cuda", dtype=torch.float32)
                tg = torch.as_tensor(z["tg_tr"], device="cuda", dtype=torch.long)
                x_all[(m, s)] = xtr
                tg_all[(m, s)] = tg
                ord_all[(m, s)] = torch.argsort(tg, stable=True)

        rng = np.random.default_rng(0)
        idx = torch.as_tensor(rng.integers(0, G, 3000000), device="cuda")
        idy = torch.as_tensor(rng.integers(0, G, 3000000), device="cuda")
        kp = idx != idy
        idx, idy = idx[kp].cpu().numpy(), idy[kp].cpu().numpy()

        # Candidate configurations: (name, in_bins, tgt_bins, nwin_train_lag_bins, width_in, residualize_char)
        # in_bins, tgt_bins are bin slices (bin=5ms, 50 bins total)
        configs = [
            ("raw_l40_50__f0_10_dot", (40, 50), (0, 10), None, None, False),
            ("raw_l40_50__f0_6_dot", (40, 50), (0, 6), None, None, False),
            ("raw_l40_50__f0_10_ridgeW10_raw", (40, 50), (0, 10), 10, 10, False),
            ("raw_l40_50__f0_6_ridgeW10_raw", (40, 50), (0, 6), 10, 10, False),
            ("res_l40_50__f0_10_ridgeW10_res", (40, 50), (0, 10), 10, 10, True),
            ("res_l40_50__f0_6_ridgeW10_res", (40, 50), (0, 6), 10, 10, True),
            ("res_l30_50__f0_8_ridgeW10_res", (30, 50), (0, 8), 10, 20, True),
            ("raw_l30_50__f0_8_ridgeW10_raw", (30, 50), (0, 8), 10, 20, False),
            ("raw_flat_l40_50__f0_10_ridge_flat", (40, 50), (0, 10), 10, 10, "flat"),
            ("raw_flat_l20_50__f0_10_ridge_flat", (20, 50), (0, 10), 10, 30, "flat"),
            ("raw_l35_50__f0_12_ridgeW10_raw", (35, 50), (0, 12), 10, 15, False),
            ("res_l35_50__f0_12_ridgeW10_res", (35, 50), (0, 12), 10, 15, True),
        ]

        for cname, ib, tb, lagb, winb, resid in configs:
            Ms = {}
            for key in x_all:
                x = x_all[key]  # (Ntr, U, 50)
                tg = tg_all[key]
                N, U, _ = x.shape
                if resid == "flat":
                    # Flatten time bins of window: Xin (N, winb*U), Yout (N, tgtw*U)
                    pass
                is_res = (resid is True)
                xr = x
                if is_res:
                    mu = torch.zeros((G, U, 50), device="cuda").index_add_(0, tg, x) / 4.0
                    xr = x - mu[tg]

                # Build within-trial training pairs for ridge W
                Xin_tr, Yout_tr = [], []
                if lagb is not None:
                    starts = list(range(0, 50 - lagb - winb + 1, max(1, (50 - lagb - winb) // 3 or 1)))
                    for t in starts:
                        xi = xr[:, :, t:t + winb]
                        # target slice length = tb[1]-tb[0] bins starting at t+lagb (match target width)
                        yw = tb[1] - tb[0]
                        yo = xr[:, :, t + lagb:t + lagb + yw]
                        if resid == "flat":
                            xi = xi.permute(0, 2, 1).reshape(N, -1)
                            yo = yo.permute(0, 2, 1).reshape(N, -1)
                        else:
                            xi = xi.mean(-1)
                            yo = yo.mean(-1)
                        Xin_tr.append(xi)
                        Yout_tr.append(yo)
                    Xin_tr = torch.cat(Xin_tr, 0)
                    Yout_tr = torch.cat(Yout_tr, 0)
                    sd_x = Xin_tr.std(0, keepdim=True).clamp(min=1e-5)
                    sd_y = Yout_tr.std(0, keepdim=True).clamp(min=1e-5)
                    Xin_s = (Xin_tr - Xin_tr.mean(0)) / sd_x
                    Yout_s = (Yout_tr - Yout_tr.mean(0)) / sd_y
                    lam = 50.0 if Xin_tr.shape[1] > U * 5 else 10.0
                    W = ridge_W(Xin_s, Yout_s, lam=lam)

                    # Apply W to trial feature for predecessor
                    xi_all = xr[:, :, ib[0]:ib[1]]
                    if resid == "flat":
                        xi_all = xi_all.permute(0, 2, 1).reshape(N, -1)
                    else:
                        xi_all = xi_all.mean(-1)
                    pred = ((xi_all - Xin_tr.mean(0)) / sd_x) @ W  # (N, dout_s)
                    yi_all = xr[:, :, tb[0]:tb[1]]
                    if resid == "flat":
                        yi_all = yi_all.permute(0, 2, 1).reshape(N, -1)
                    else:
                        yi_all = yi_all.mean(-1)
                    yi_s = (yi_all - Yout_tr.mean(0)) / sd_y
                    Phi = torch.nn.functional.normalize(pred, dim=1)
                    Psi = torch.nn.functional.normalize(yi_s, dim=1)
                else:
                    # Direct dot/cos between predecessor ib and successor tb (raw sqrt counts z-scored per unit)
                    xi_all = x[:, :, ib[0]:ib[1]].mean(-1)
                    yi_all = x[:, :, tb[0]:tb[1]].mean(-1)
                    xi_all = (xi_all - xi_all.mean(0)) / xi_all.std(0).clamp(min=1e-5)
                    yi_all = (yi_all - yi_all.mean(0)) / yi_all.std(0).clamp(min=1e-5)
                    Phi = torch.nn.functional.normalize(xi_all, dim=1)
                    Psi = torch.nn.functional.normalize(yi_all, dim=1)

                S = torch.empty((N, N), device="cuda", dtype=torch.float32)
                for st in range(0, N, 2048):
                    S[st:st + 2048] = Phi[st:st + 2048] @ Psi.T
                S = trial_z(S)
                Ms[key] = {mname: build_M_from_S(S, ord_all[key], mname, k=2, lt=0.2) for mname in ("mean", "lse", "topk")}
                del S
                torch.cuda.empty_cache()

            for mname in ("mean", "lse", "topk"):
                M1 = (sum(norm2(Ms[("mice1", s)][mname]) for s in (1, 2, 3, 4)) / 4).cpu().numpy()
                M2 = (sum(norm2(Ms[("mice2", s)][mname]) for s in (1, 2, 3, 4)) / 4).cpu().numpy()
                Ma = ((norm2(Ms[("mice1", 1)][mname]) + norm2(Ms[("mice1", 3)][mname])) / 2).cpu().numpy()
                Mb = ((norm2(Ms[("mice1", 2)][mname]) + norm2(Ms[("mice1", 4)][mname])) / 2).cpu().numpy()
                r_xm = float(np.corrcoef(M1[idx, idy], M2[idx, idy])[0, 1])
                r_ss = float(np.corrcoef(Ma[idx, idy], Mb[idx, idy])[0, 1])
                t50_xm = in_topk_np(M1, M2, 50)
                t50_ss = in_topk_np(Ma, Mb, 50)
                print(f"{cname:34s} {mname:5s}: corrXM={r_xm:+.4f} in50XM={t50_xm:.4f} top1ovXM={top1ov_np(M1,M2):4d} | corrSS={r_ss:+.4f} in50SS={t50_ss:.4f} (t={time.time()-t0:.0f}s)", flush=True)
                if mname == "lse":
                    np.save(OUT / f"Mcand_{cname}_{mname}_M1.npy", M1)
                    np.save(OUT / f"Mcand_{cname}_{mname}_M2.npy", M2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
