"""Bootstrap link recovery: cache per-recording link matrices & measure split-half agreement."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import torch

DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
CACHE = Path(r"D:\data\siclink\work\order_recon")
CACHE.mkdir(parents=True, exist_ok=True)


def load_counts(mouse: str, s: int):
    cf = CACHE / f"counts5ms_{mouse}_s{s}.npz"
    if cf.exists():
        with np.load(cf) as z:
            return z["tg"], z["x"]
    with np.load(DATA / "train" / mouse / f"session{s}.npz", allow_pickle=False) as z:
        tp = z["trial_ptr"]
        sp = z["spike_samples"].astype(np.int64)
        ui = z["unit_index"].astype(np.int64)
        tg = z["target"].astype(np.int64)
    n_tr = len(tp) - 1
    U = int(ui.max()) + 1
    tri = np.repeat(np.arange(n_tr, dtype=np.int64), np.diff(tp))
    b = sp // 150
    v = (b >= 0) & (b < 50)
    c = np.bincount((tri[v] * U + ui[v]) * 50 + b[v], minlength=n_tr * U * 50).reshape(n_tr, U, 50).astype(np.float32)
    x = np.sqrt(c + 0.375).astype(np.float32)
    np.savez(cf, tg=tg, x=x)
    return tg, x


def compute_M(tg, x, wa, wb, k_top):
    U = x.shape[1]
    A = x[:, :, wa].mean(axis=-1)
    B = x[:, :, wb].mean(axis=-1)
    A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-6)
    B = (B - B.mean(0)) / np.maximum(B.std(0), 1e-6)
    A /= (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B /= (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    At = torch.as_tensor(A, device="cuda")
    Bt = torch.as_tensor(B, device="cuda")
    order = np.argsort(tg, kind="stable")
    At, Bt = At[order], Bt[order]
    G = 2748
    M = np.zeros((G, G), dtype=np.float32)
    for g0 in range(0, G, 128):
        g1 = min(g0 + 128, G)
        s = (At[g0*4:g1*4] @ Bt.T).cpu().numpy().reshape(g1 - g0, 4, G, 4).transpose(0, 2, 1, 3).reshape(g1 - g0, G, 16)
        M[g0:g1] = np.sort(s, axis=-1)[:, :, -k_top:].mean(axis=-1)
    return M


def row_z(M):
    return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        for tag, wa, wb, ktop in [
            ("w100_100_k4", slice(30, 50), slice(0, 20), 4),
            ("w120_100_k4", slice(26, 50), slice(0, 20), 4),
            ("w100_120_k4", slice(30, 50), slice(0, 24), 4),
            ("w100_100_k3", slice(30, 50), slice(0, 20), 3),
        ]:
            mats = {}
            for m in ("mice1", "mice2"):
                for s in (1, 2, 3, 4):
                    cf = CACHE / f"M_{tag}_{m}_s{s}.npy"
                    if cf.exists():
                        mats[(m, s)] = np.load(cf)
                    else:
                        tg, x = load_counts(m, s)
                        M = compute_M(tg, x, wa, wb, ktop)
                        np.save(cf, M)
                        mats[(m, s)] = M
            # row-z each before summing? Compare raw mean vs row-z mean
            for norm_mode in ("raw", "rowz"):
                def comb(keys):
                    if norm_mode == "rowz":
                        return np.mean([row_z(mats[k]) for k in keys], axis=0)
                    return np.mean([mats[k] for k in keys], axis=0)

                # Two disjoint 4-recording halves (balanced across mice & sessions)
                half1 = comb([("mice1", 1), ("mice1", 3), ("mice2", 2), ("mice2", 4)])
                half2 = comb([("mice1", 2), ("mice1", 4), ("mice2", 1), ("mice2", 3)])
                full = comb([("mice1", s) for s in (1, 2, 3, 4)] + [("mice2", s) for s in (1, 2, 3, 4)])

                print(f"=== {tag} norm={norm_mode} ({time.time()-t0:.0f}s) ===", flush=True)
                G = 2748
                eye = np.eye(G, dtype=bool)
                for H in (half1, half2):
                    H = H.copy()
                    H[eye] = -1e9
                    # top-k of half1 vs half2 overlap
                H1 = half1.copy(); H1[eye] = -1e9
                H2 = half2.copy(); H2[eye] = -1e9
                for k in (1, 2, 3, 5, 8):
                    t1 = np.argsort(-H1, axis=1)[:, :k]
                    t2 = np.argsort(-H2, axis=1)[:, :k]
                    ov = np.mean([len(set(t1[i]) & set(t2[i])) / k for i in range(G)])
                    # agreement of top1 in half1 inside top-k of half2:
                    t1_top1 = t1[:, 0]
                    in_t2 = (t2 == t1_top1[:, None]).any(axis=1).mean()
                    print(f"  top{k}: overlap half1 vs half2 = {ov:.4f} (chance {k/(G-1):.4f}, ratio {ov/(k/(G-1)):.1f}x), top1 of H1 in top{k} of H2 = {in_t2:.4f}")
                # Top-1 of full ensemble: what are row max z-scores? How sharp are links?
                Zfull = row_z(full)
                Zfull[eye] = -1e9
                best_per_g = Zfull.max(axis=1)
                print(f"  Full-8 row-max Z percentiles (10,25,50,75,90,95,99): {np.percentile(best_per_g, [10,25,50,75,90,95,99]).round(3).tolist()}")
                np.save(CACHE / f"Mfull_{tag}_{norm_mode}.npy", full)
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
