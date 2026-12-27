"""CPU-only CCA link scoring (no GPU lock needed, clean structured loops)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import scipy.linalg as la

OUT = Path(r"E:\siclink_work\order_recon")
G = 2748


def norm2(M):
    M = M.astype(np.float32)
    M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)
    M = (M - M.mean(0, keepdims=True)) / (M.std(0, keepdims=True) + 1e-6)
    return M


def inv_sqrtm(C, reg=0.05):
    C = C + reg * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, v = la.eigh(C)
    w = np.maximum(w, 1e-8)
    return (v * (1.0 / np.sqrt(w))) @ v.T


def get_features(x, slices, offset_t=0):
    # slices relative to slice origin: (a, b) -> window [offset_t + a, offset_t + b]
    parts = [x[:, :, offset_t + a: offset_t + b].mean(-1) for a, b in slices]
    return np.concatenate(parts, axis=1).astype(np.float32)


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    ix = rng.integers(0, G, 1500000)
    iy = rng.integers(0, G, 1500000)
    keep = ix != iy
    ix, iy = ix[keep], iy[keep]
    EYE = np.eye(G, dtype=bool)

    # Relative slices for predecessor (last window ends at 0 relative offset) and successor (first window)
    # In continuous bin coordinates: predecessor windows relative to its end: e.g. bins (50-20..50-10, 50-10..50) -> relative to end (50): [(-20,-10), (-10,0)]
    # Successor windows relative to successor start: [(0, 5), (5, 10)] (bin width ~2.5ms? bins are 5ms -> (0,10) is 50ms)
    configs = [
        ("meanL4050_F010", [(40, 50)], [(0, 10)]),
        ("meanL3050_F010", [(30, 50)], [(0, 10)]),
        ("sub2L_F", [(30, 40), (40, 50)], [(0, 5), (5, 10)]),
        ("sub3L_F", [(25, 35), (35, 45), (45, 50)], [(0, 5), (5, 10), (10, 15)]),
    ]

    all_M_tr = {}
    for cname, in_sl, out_sl in configs:
        # Convert in_sl to offsets relative to predecessor END (bin 50): shift = a - 50 (negative offsets)
        in_rel = [(a - 50, b - 50) for a, b in in_sl]  # negative offsets from end
        # Training within-trial pairs: pick boundary time T in [25..50-maxout] -> predecessor relative window [T + a_rel, T + b_rel] with offset_t = T
        # For in_rel negative, pass slices (a_rel, b_rel) and offset_t = T -> indices T + a_rel .. T + b_rel (valid for T >= -min(a_rel))
        max_in_back = -min(a for a, b in in_rel)
        max_out_end = max(b for a, b in out_sl)
        t_starts = np.arange(max_in_back, 50 - max_out_end + 1)  # valid T where both windows inside [0, 50)
        # Lag from predecessor window end (T) to successor window start (T) is 0 -> matches back-to-back boundary!

        Ms_all = {d: {} for d in (8, 32, 64)}
        for m in ("mice1", "mice2"):
            PX_list, PY_list = [], []
            for s in (1, 2, 3, 4):
                x = np.asarray(np.load(OUT / f"pool_x_fast_{m}_s{s}.npy", mmap_mode="r")[:10992], dtype=np.float32)
                for T in t_starts[::max(1, len(t_starts) // 6)]:
                    PX_list.append(get_features(x, in_rel, offset_t=T))
                    PY_list.append(get_features(x, out_sl, offset_t=T))
                del x
            PX = np.concatenate(PX_list, 0).astype(np.float64)
            PY = np.concatenate(PY_list, 0).astype(np.float64)
            muX, muY = PX.mean(0), PY.mean(0)
            PX -= muX; PY -= muY
            sdX = PX.std(0) + 1e-5; sdY = PY.std(0) + 1e-5
            PXn = PX / sdX; PYn = PY / sdY
            Ns = PXn.shape[0]
            Cxx = (PXn.T @ PXn) / Ns
            Cyy = (PYn.T @ PYn) / Ns
            Cxy = (PXn.T @ PYn) / Ns
            Wx = inv_sqrtm(Cxx, reg=0.25)
            Wy = inv_sqrtm(Cyy, reg=0.25)
            M = Wx @ Cxy @ Wy
            u_svd, s_svd, vt_svd = la.svd(M, full_matrices=False)
            A_proj = Wx @ u_svd
            B_proj = Wy @ vt_svd.T
            print(f"[{cname} {m}] top CCA corrs={np.round(s_svd[:8], 4)} (t={time.time()-t0:.0f}s)", flush=True)

            # Compute M matrices for 4 sessions of this mouse
            for s in (1, 2, 3, 4):
                x = np.asarray(np.load(OUT / f"pool_x_fast_{m}_s{s}.npy", mmap_mode="r")[:10992], dtype=np.float32)
                FL = (get_features(x, in_rel, offset_t=50) - muX) / sdX  # in_rel relative to window end (50)
                FF = (get_features(x, out_sl, offset_t=0) - muY) / sdY
                del x
                tg = np.load(OUT / f"tg_tr_{m}_s{s}.npy")
                ord_t = np.argsort(tg, kind="stable")
                for d in (8, 32, 64):
                    dd = min(d, A_proj.shape[1])
                    ZA = (FL @ A_proj[:, :dd]).astype(np.float32) * (s_svd[:dd].astype(np.float32) ** 0.5)
                    ZB = (FF @ B_proj[:, :dd]).astype(np.float32) * (s_svd[:dd].astype(np.float32) ** 0.5)
                    S = ZA @ ZB.T
                    del ZA, ZB
                    Ss = S[ord_t][:, ord_t]
                    M = Ss.reshape(G, 4, G, 4).mean(axis=(1, 3))
                    del S, Ss
                    Ms_all[d][(m, s)] = M
        for d in (8, 32, 64):
            Md = Ms_all[d]
            M1 = (sum(norm2(Md[("mice1", s)]) for s in (1, 2, 3, 4)) / 4).astype(np.float32)
            M2 = (sum(norm2(Md[("mice2", s)]) for s in (1, 2, 3, 4)) / 4).astype(np.float32)
            Ma = ((norm2(Md[("mice1", 1)]) + norm2(Md[("mice1", 3)])) / 2).astype(np.float32)
            Mb = ((norm2(Md[("mice1", 2)]) + norm2(Md[("mice1", 4)])) / 2).astype(np.float32)
            rxm = np.corrcoef(M1[ix, iy], M2[ix, iy])[0, 1]
            rss = np.corrcoef(Ma[ix, iy], Mb[ix, iy])[0, 1]
            tA = np.where(EYE, -1e9, M1).argmax(1)
            t50 = np.argpartition(-np.where(EYE, -1e9, M2), 50, axis=1)[:, :50]
            in50 = (t50 == tA[:, None]).any(1).mean()
            print(f"  RESULT [{cname} d={d}] corrXM={rxm:+.4f} in50XM={in50:.4f} | corrSS={rss:+.4f} (t={time.time()-t0:.0f}s)", flush=True)
            np.save(OUT / f"Mcca_{cname}_d{d}_M1.npy", M1)
            np.save(OUT / f"Mcca_{cname}_d{d}_M2.npy", M2)
        del Ms_all
    print("CPU CCA DONE", flush=True)


if __name__ == "__main__":
    main()
