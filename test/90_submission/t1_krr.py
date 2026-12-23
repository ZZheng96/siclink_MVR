"""Linear forward encoding (Gabor + pixel ridge KRR in whitened neural space) for Task 1 unseen 340 characters.

Clean-room independent, zero-leakage:
- Gabor quadrature magnitude + multi-scale intensity features (2,368 dims) from rendered glyphs.
- Neural targets projected into trial-noise-whitened space W_w fitted on training trial residuals.
- Ridge weights fitted only on training characters; strict character-held-out CV on 4 simulated 340-way unseen blocks
  per mouse (single-session 4-trial mean queries = lower bound vs 20-trial test blocks), LOFO NLL temperature.
- DC centering across block items + per-dimension gain calibration fitted on 5-fold cross-fitted train predictions.
- Lambda selected by CV exact official OCF (Hungarian assignment). Saves OOF & blind LLs to t1_krr_ll.npz atomically.
External predictions are used ONLY for post-hoc diagnostic agreement prints, never for fitting or selection.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve

ROOT = Path(r"D:\WORK\siclink")
sys.path.insert(0, str(ROOT / "test/90_submission/v10_port/src"))
sys.path.insert(0, str(ROOT / "test/90_submission"))

from siclink_core import load_mouse_train_tensors, load_mouse_test_blocks, sinkhorn_log
from pair_ocf import score_many
from pred_sources import load_bowen, load_alex

OUT_DIR = Path(r"D:\data\siclink\work\t1_krr")
POOL_NPZ = ROOT / "test/90_submission/pool340_bowen.npz"


def make_gabor_kernels():
    kernels = []
    for sig, lam in ((1.5, 5.0), (3.0, 10.0)):
        rad = int(3 * sig)
        c = np.arange(-rad, rad + 1, dtype=np.float64)
        yy, xx = np.meshgrid(c, c, indexing="ij")
        g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sig ** 2))
        g /= g.sum()
        for deg in (0, 45, 90, 135):
            th = np.deg2rad(deg)
            xr = xx * np.cos(th) + yy * np.sin(th)
            re = g * np.cos(2 * np.pi * xr / lam)
            im = g * np.sin(2 * np.pi * xr / lam)
            re -= re.mean()
            im -= im.mean()
            re /= (np.linalg.norm(re) + 1e-12)
            im /= (np.linalg.norm(im) + 1e-12)
            kernels.append(("mag", re, im))
    return kernels


def avg_pool(img_batch: np.ndarray, k: int) -> np.ndarray:
    N, H, W = img_batch.shape
    return img_batch.reshape(N, H // k, k, W // k, k).mean(axis=(2, 4))


def extract_features(imgs_gray255: np.ndarray) -> np.ndarray:
    t0 = time.time()
    x = (imgs_gray255.astype(np.float64) / 255.0)
    feats = []
    for kind, re, im in make_gabor_kernels():
        r = np.stack([fftconvolve(im_i, re, mode="same") for im_i in x], axis=0)
        i = np.stack([fftconvolve(im_i, im, mode="same") for im_i in x], axis=0)
        mag = np.sqrt(r * r + i * i)
        feats.append(avg_pool(mag, 4).reshape(len(x), -1))
    feats.append(avg_pool(x, 4).reshape(len(x), -1))
    feats.append(avg_pool(x, 8).reshape(len(x), -1))
    F = np.concatenate(feats, axis=1).astype(np.float64)
    print(f"  features shape {F.shape} extracted in {time.time() - t0:.1f}s", flush=True)
    return F


def get_features():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / "features_v1.npz"
    if cache.exists():
        with np.load(cache) as z:
            return z["F_tr"], z["F_340"], z["gray340"], z["bin340"]
    pics = np.load(ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/train/pictures.npz")["images"]
    if not POOL_NPZ.exists():
        import subprocess
        subprocess.run([sys.executable, "-B", str(ROOT / "test/90_submission/build_pool340_bowen.py")], check=True)
    pool = np.load(POOL_NPZ)
    F_tr = extract_features(pics)
    F_340 = extract_features(pool["gray340"])
    np.savez(cache, F_tr=F_tr, F_340=F_340, gray340=pool["gray340"], bin340=pool["bin340"])
    return F_tr, F_340, pool["gray340"], pool["bin340"]


def ridge_fit(F_tr: np.ndarray, Y_tr_list: list[np.ndarray], lam: float):
    """Fit ridge weights for multiple target matrices sharing one Cholesky factorization."""
    mu = F_tr.mean(0)
    sd = F_tr.std(0) + 1e-6
    X = (F_tr - mu) / sd
    P = X.shape[1]
    A = X.T @ X + lam * np.eye(P)
    cf = cho_factor(A)
    D = Y_tr_list[0].shape[1]
    Ycat = np.concatenate(Y_tr_list, axis=1)
    Wcat = cho_solve(cf, X.T @ Ycat)
    Ws = [Wcat[:, i * D:(i + 1) * D].copy() for i in range(len(Y_tr_list))]
    yms = [Y_tr.mean(0) for Y_tr in Y_tr_list]
    return (mu.astype(np.float32), sd.astype(np.float32)), Ws, yms


def ridge_predict_from_model(model, F_q: np.ndarray) -> list[np.ndarray]:
    (mu, sd), Ws, yms = model
    Xq = ((F_q - mu) / sd).astype(np.float32)
    return [(Xq @ W + ym).astype(np.float32) for W, ym in zip(Ws, yms)]


def fit_ridge_predict_multi(F_tr: np.ndarray, Y_tr_list: list[np.ndarray], F_q: np.ndarray, lam: float) -> list[np.ndarray]:
    return ridge_predict_from_model(ridge_fit(F_tr, Y_tr_list, lam), F_q)


def neg_sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """-||A_i - B_j||^2 for A (N, D), B (M, D) via BLAS matmul (no 3D broadcast)."""
    return -np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * (A @ B.T), 0.0)


def session_ll(Q_raw: np.ndarray, mu_pred_raw: np.ndarray, W_w: np.ndarray, b_s: np.ndarray, nv: float) -> np.ndarray:
    """Single-session LL: project to whitened space, apply gain b_s, DC-center across block items."""
    Qw = (Q_raw @ W_w).astype(np.float64)
    Mw = (mu_pred_raw @ W_w).astype(np.float64) * b_s[None, :]
    Qc = Qw - Qw.mean(0, keepdims=True)
    Mc = Mw - Mw.mean(0, keepdims=True)
    return (neg_sqdist(Qc, Mc) / (2.0 * nv)).astype(np.float32)


def fit_gain_b(mu_cf_w: np.ndarray, Yw: np.ndarray) -> np.ndarray:
    """Per-dimension multiplicative gain fitted on centered cross-fitted predictions vs empirical targets."""
    Mc = mu_cf_w.astype(np.float64) - mu_cf_w.mean(0, keepdims=True)
    Yc = Yw.astype(np.float64) - Yw.mean(0, keepdims=True)
    return ((Mc * Yc).mean(0) / ((Mc * Mc).mean(0) + 1e-6)).astype(np.float64)


def decode_simple(z: np.ndarray, mode: str) -> np.ndarray:
    if mode == "argmax":
        return z.argmax(1)
    if mode == "hung":
        r, c = linear_sum_assignment(-z)
        p = np.empty(len(r), dtype=int); p[r] = c
        return p
    if mode.startswith("sk_"):
        tau = float(mode.split("_")[1])
        return sinkhorn_log(z, temp=tau, n_iters=40, device="cpu").argmax(1)
    raise ValueError(mode)


def main():
    from prod_common import fit_global_temp_nll
    t0 = time.time()
    F_tr, F_340, gray340, bin340 = get_features()
    N = F_tr.shape[0]
    print("Loaded features:", F_tr.shape, F_340.shape, flush=True)

    rng = np.random.default_rng(20261224)
    sim_blocks = [rng.choice(N, 340, replace=False) for _ in range(4)]
    perm5 = rng.permutation(N)
    folds5 = np.array_split(perm5, 5)

    lams = [10000.0, 20000.0, 30000.0, 50000.0]
    lam_cal = 30000.0
    modes_cv = ("argmax", "hung", "sk_0.5", "sk_1.0", "sk_2.0")

    # Store per mouse -> per lam -> list of 4 block LLs and t_self
    store = {}
    mouse_data = {}
    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        Y_all = [ev_r[s].mean(1).reshape(N, -1).astype(np.float32) for s in range(4)]
        res_all = np.concatenate([(ev_r[s] - ev_r[s].mean(1, keepdims=True)).reshape(-1, U * 12) for s in range(4)], axis=0)
        S_cov = (res_all.T @ res_all) / len(res_all)
        Sig = 0.5 * S_cov + 0.5 * np.diag(np.diag(S_cov)) + 1e-4 * np.eye(S_cov.shape[0])
        ev_v, ev_c = np.linalg.eigh(Sig)
        W_w = (ev_c / np.sqrt(np.maximum(ev_v, 1e-5))[None, :]) @ ev_c.T
        W_w = (W_w * (np.sqrt(W_w.shape[0]) / np.sqrt(np.sum(W_w ** 2)))).astype(np.float32)
        resw = res_all @ W_w
        nv = float((resw ** 2).mean(0).mean())
        Yw_all = [Y @ W_w for Y in Y_all]

        # Fixed cross-fitted calibrator predictions at lam_cal (projected to whitened space)
        mu_cf_w = [np.zeros_like(Yw_all[s]) for s in range(4)]
        for f in folds5:
            trm = np.ones(N, dtype=bool)
            trm[f] = False
            tr_idx = np.where(trm)[0]
            ps = fit_ridge_predict_multi(F_tr[tr_idx], [Yw_all[s][tr_idx] for s in range(4)], F_tr[f], lam_cal)
            for s in range(4):
                mu_cf_w[s][f] = ps[s]

        store[mouse] = {}
        mouse_data[mouse] = (W_w, nv, Yw_all, mu_cf_w)
        for lam in lams:
            ll_blocks = []
            t_self = []
            for bi, val_idx in enumerate(sim_blocks):
                s = bi  # block bi simulates single-session decoding in train session s = bi (session{bi+1})
                trm = np.ones(N, dtype=bool)
                trm[val_idx] = False
                tr_idx = np.where(trm)[0]
                mu_val = fit_ridge_predict_multi(F_tr[tr_idx], [Yw_all[s][tr_idx]], F_tr[val_idx], lam)[0]
                # b_s fitted on training indices only (calibrator cross-fitted)
                b_s = fit_gain_b(mu_cf_w[s][tr_idx] @ W_w, Yw_all[s][tr_idx])
                # session_ll expects mu_pred_raw in neural space before W_w, so bypass by passing already whitened:
                # Here mu_val is ALREADY whitened (target Yw_all), so compute directly:
                Qw = Yw_all[s][val_idx].astype(np.float64)
                Bw = (mu_val.astype(np.float64)) * b_s[None, :]
                Qc = Qw - Qw.mean(0, keepdims=True)
                Bc = Bw - Bw.mean(0, keepdims=True)
                ll = (neg_sqdist(Qc, Bc) / (2.0 * nv)).astype(np.float32)
                ll_blocks.append(ll)
                t_self.append(float(fit_global_temp_nll(ll, np.arange(340), device="cpu")))
            store[mouse][lam] = (ll_blocks, t_self)

    # Score CV modes for all (mouse, lam) in ONE score_many batch
    batch_pairs, meta = [], []
    for mouse in ("mice1", "mice2"):
        for lam in lams:
            ll_blocks, t_self = store[mouse][lam]
            for bi in range(4):
                val_idx = sim_blocks[bi]
                t_lofo = float(np.mean([t_self[j] for j in range(4) if j != bi]))
                ll = ll_blocks[bi]
                z = ll / max(t_lofo, 1e-6)
                for md in modes_cv:
                    p_loc = decode_simple(z, md)
                    batch_pairs.append((val_idx[p_loc], val_idx))
                    meta.append((mouse, lam, bi, md))
    sc_arr = score_many(batch_pairs)
    cv_scores = {(m, l, bi, md): float(sc.mean()) for (m, l, bi, md), sc in zip(meta, sc_arr)}

    lams_summary = {}
    for lam in lams:
        h_m1 = float(np.mean([cv_scores[("mice1", lam, bi, "hung")] for bi in range(4)]))
        h_m2 = float(np.mean([cv_scores[("mice2", lam, bi, "hung")] for bi in range(4)]))
        best_md_all = max(modes_cv, key=lambda md: float(np.mean([cv_scores[(m, lam, bi, md)] for m in ("mice1", "mice2") for bi in range(4)])))
        m_all = float(np.mean([cv_scores[(m, lam, bi, best_md_all)] for m in ("mice1", "mice2") for bi in range(4)]))
        lams_summary[str(int(lam))] = {"hung_m1": round(h_m1, 3), "hung_m2": round(h_m2, 3), "best_mode": best_md_all, "best_mode_all_ocf": round(m_all, 3)}
        print(f"[T1 KRR v4 CV lam={lam:.0f}] hung m1={h_m1:.3f} m2={h_m2:.3f} | best_mode={best_md_all} all={m_all:.3f}", flush=True)

    # Select lam by hung CV mean across both mice (scale-invariant, robust)
    best_lam = max(lams, key=lambda l: float(np.mean([cv_scores[(m, l, bi, "hung")] for m in ("mice1", "mice2") for bi in range(4)])))
    print(f"\nSelected best lambda by CV (hung) = {best_lam}", flush=True)

    bpx, _, _ = load_bowen()
    apx, _, _ = load_alex()
    bin340f = (bin340 >= 128).astype(np.float32)
    bf = bin340f.reshape(340, -1)
    binsq = (bf ** 2).sum(1)[None, :]

    out_all = {"best_lam": np.array(best_lam)}
    for mouse in ("mice1", "mice2"):
        W_w, nv, Yw_all, mu_cf_w = mouse_data[mouse]
        ll_blocks_best, ts_best = store[mouse][best_lam]
        for bi in range(4):
            out_all[f"oof_ll_{mouse}_{bi}"] = ll_blocks_best[bi]
            out_all[f"oof_val_idx_{mouse}_{bi}"] = sim_blocks[bi].astype(np.int64)
        out_all[f"oof_t_self_{mouse}"] = np.array(ts_best, dtype=np.float64)

        # Full-train ridge model at best_lam predicting whitened templates
        rmodel = ridge_fit(F_tr, [Yw_all[s] for s in range(4)], best_lam)
        mu340_w = ridge_predict_from_model(rmodel, F_340)  # 4 sessions in whitened target space

        te1 = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        t_cv = float(np.mean(ts_best))
        for s in range(4):
            b_s = fit_gain_b(mu_cf_w[s], Yw_all[s])
            blk = [b for b in te1 if b["session"] == f"session{s + 1}"][0]
            Q = blk["ev"].mean(1).reshape(340, -1).astype(np.float32)
            Qw = (Q @ W_w).astype(np.float64)
            Bw = (mu340_w[s].astype(np.float64)) * b_s[None, :]
            Qc = Qw - Qw.mean(0, keepdims=True)
            Bc = Bw - Bw.mean(0, keepdims=True)
            ll_b = (neg_sqdist(Qc, Bc) / (2.0 * nv)).astype(np.float32)
            ll_cal = (ll_b / max(t_cv, 1e-6)).astype(np.float32)
            sids_b = [str(x) for x in blk["sample_ids"]]

            out_all[f"ll_m_{mouse}_s{s + 1}"] = ll_b
            out_all[f"llcal_m_{mouse}_s{s + 1}"] = ll_cal
            out_all[f"sids_{mouse}_s{s + 1}"] = np.array(sids_b)
            # diagnostic agreements for hung & argmax (no external-based selection)
            r, c = linear_sum_assignment(-ll_cal)
            p_h = np.empty(len(r), dtype=int); p_h[r] = c
            for tag, p in (("hung", p_h), ("arg", ll_cal.argmax(1))):
                for ref_tag, px_d in (("b", bpx), ("a", apx)):
                    Qg = np.stack([(px_d[sid] >= 128).reshape(-1).astype(np.float32) for sid in sids_b])
                    inter = Qg @ bf.T
                    union = binsq + (Qg ** 2).sum(1)[:, None] - inter
                    ref = (inter / np.maximum(union, 1.0)).argmax(1)
                    out_all[f"ag_{tag}_{mouse}_s{s + 1}_{ref_tag}"] = np.array(float((p == ref).mean()), dtype=np.float32)
            print(f"  [blind {mouse} s{s+1}] hung agree b/a = {out_all[f'ag_hung_{mouse}_s{s + 1}_b']:.3f}/{out_all[f'ag_hung_{mouse}_s{s + 1}_a']:.3f}", flush=True)
        out_all["bin340"] = bin340.astype(np.uint8)

    import json
    out_all["cv_lam_summary_json"] = np.array(json.dumps(lams_summary))
    tmp_npz = OUT_DIR / "t1_krr_ll_writing.npz"
    np.savez(tmp_npz, **out_all)
    os.replace(tmp_npz, OUT_DIR / "t1_krr_ll.npz")
    print(f"\nSaved t1_krr_ll.npz (atomic) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
