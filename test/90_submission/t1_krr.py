"""Linear forward encoding (Gabor + pixel ridge KRR) for Task 1 unseen 340 characters.

Strict CV on training characters:
- 5-fold cross-fitted predictions for all 2,748 train characters -> used ONLY to fit score calibrator.
- For each simulated 340-way unseen block (sampled from train chars), ridge weights are fitted ONLY on
  the remaining non-held-out characters and evaluated on the held-out 340 characters (exact official OCF).
Zero test labels used anywhere. Saves blind T1 LLs for pool340_bowen and label-free external agreement.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve
from scipy.optimize import linear_sum_assignment

ROOT = Path(r"D:\WORK\siclink")
sys.path.insert(0, str(ROOT / "test/90_submission/v10_port/src"))
sys.path.insert(0, str(ROOT / "test/90_submission"))

from siclink_core import load_mouse_train_tensors, CalibratedWhitenedScorer, sinkhorn_log
from pair_ocf import score_pairs_exact, score_many
from pred_sources import load_bowen, load_alex

OUT_DIR = Path(r"D:\data\siclink\work\t1_krr")
POOL_NPZ = ROOT / "test/90_submission/pool340_bowen.npz"


def make_gabor_kernels():
    kernels = []
    # 2 scales x 4 orientations, quadrature pairs -> 8 magnitude channels + 2 pixel blur channels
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
    # img_batch: (N, H, W)
    N, H, W = img_batch.shape
    return img_batch.reshape(N, H // k, k, W // k, k).mean(axis=(2, 4))


def extract_features(imgs_gray255: np.ndarray) -> np.ndarray:
    t0 = time.time()
    x = (imgs_gray255.astype(np.float64) / 255.0)
    from scipy.signal import fftconvolve
    feats = []
    n_ch = 0
    for kind, re, im in make_gabor_kernels():
        # apply along last two dims via fftconvolve with s_mode
        r = np.stack([fftconvolve(im_i, re, mode="same") for im_i in x], axis=0)
        i = np.stack([fftconvolve(im_i, im, mode="same") for im_i in x], axis=0)
        mag = np.sqrt(r * r + i * i)
        feats.append(avg_pool(mag, 4).reshape(len(x), -1))  # 16x16 per channel
        n_ch += 1
    # pixel coarse features
    feats.append(avg_pool(x, 4).reshape(len(x), -1))  # 16x16 intensity
    feats.append(avg_pool(x, 8).reshape(len(x), -1))  # 8x8 coarse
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


def fit_ridge_predict_multi(F_tr: np.ndarray, Y_tr_list: list[np.ndarray], F_q: np.ndarray, lam: float) -> list[np.ndarray]:
    """Fit ridge for multiple target matrices (sessions) sharing one Cholesky factorization of X^T X."""
    from scipy.linalg import cho_factor, cho_solve
    mu = F_tr.mean(0)
    sd = F_tr.std(0) + 1e-6
    X = (F_tr - mu) / sd
    Xq = (F_q - mu) / sd
    P = X.shape[1]
    A = X.T @ X + lam * np.eye(P)
    cf = cho_factor(A)
    outs = []
    for Y_tr in Y_tr_list:
        ym = Y_tr.mean(0)
        Yc = Y_tr - ym
        W = cho_solve(cf, X.T @ Yc)
        outs.append((Xq @ W + ym).astype(np.float32))
    return outs


def fit_ridge_predict(F_tr: np.ndarray, Y_tr: np.ndarray, F_q: np.ndarray, lam: float) -> np.ndarray:
    return fit_ridge_predict_multi(F_tr, [Y_tr], F_q, lam)[0]


def main():
    pics = np.load(ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/train/pictures.npz")["images"]
    bin_tr = ((pics >= 128).astype(np.float32))
    F_tr, F_340, gray340, bin340 = get_features()
    N = F_tr.shape[0]
    print("Loaded features:", F_tr.shape, F_340.shape, flush=True)

    cv_oof_store = {}
    # 4 simulated 340-way unseen blocks for CV model/hyperparameter selection
    rng = np.random.default_rng(20261224)
    sim_blocks = [rng.choice(N, 340, replace=False) for _ in range(4)]
    # Also define 5-fold character partition for cross-fitted calibrator predictions
    perm5 = rng.permutation(N)
    folds5 = np.array_split(perm5, 5)

    lams = [1000.0, 3000.0, 10000.0, 30000.0]
    lam_scores = {lam: [] for lam in lams}
    lam_scores_sk = {lam: [] for lam in lams}

    from prod_common import fit_global_temp_nll
    cv_records = []  # (mouse, lam, mode, block_idx, ocf_float)
    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        Y_all = [ev_r[s].mean(1).reshape(N, -1).astype(np.float32) for s in range(4)]
        res_all = np.concatenate([(ev_r[s] - ev_r[s].mean(1, keepdims=True)).reshape(-1, U * 12) for s in range(4)], axis=0)
        S_cov = (res_all.T @ res_all) / len(res_all)
        Sig = 0.5 * S_cov + 0.5 * np.diag(np.diag(S_cov)) + 1e-4 * np.eye(S_cov.shape[0])
        ev_v, ev_c = np.linalg.eigh(Sig)
        W_w = (ev_c / np.sqrt(np.maximum(ev_v, 1e-5))[None, :]) @ ev_c.T
        W_w = W_w * (np.sqrt(W_w.shape[0]) / np.sqrt(np.sum(W_w ** 2)))
        resw = res_all @ W_w
        nv = float((resw ** 2).mean(0).mean())

        mu_cf = [np.zeros_like(Y_all[s]) for s in range(4)]
        lam_cal = 1000.0
        for f in folds5:
            tr_mask = np.ones(N, dtype=bool)
            tr_mask[f] = False
            tr_idx = np.where(tr_mask)[0]
            preds4 = fit_ridge_predict_multi(F_tr[tr_idx], [Y_all[s][tr_idx] for s in range(4)], F_tr[f], lam_cal)
            for s in range(4):
                mu_cf[s][f] = preds4[s]

        lam_pends = {lam: [] for lam in lams}
        lam_ll_blocks = {lam: [] for lam in lams}
        lam_t_self = {lam: [] for lam in lams}
        # Sum LLs over the 4 independent session queries (each session has 4-trial mean per character)
        for lam in lams:
            lam_ll_blocks[lam] = []
            for bi, val_idx in enumerate(sim_blocks):
                tr_mask = np.ones(N, dtype=bool)
                tr_mask[val_idx] = False
                tr_idx = np.where(tr_mask)[0]
                mu_val4 = fit_ridge_predict_multi(F_tr[tr_idx], [Y_all[s][tr_idx] for s in range(4)], F_tr[val_idx], lam)
                ll_sum = np.zeros((len(val_idx), len(val_idx)), dtype=np.float64)
                for s in range(4):
                    Mw_cal = mu_cf[s][tr_idx] @ W_w
                    Yw_cal = Y_all[s][tr_idx] @ W_w
                    b_s = ((Mw_cal * Yw_cal).mean(0) / ((Mw_cal * Mw_cal).mean(0) + 1e-6)).astype(np.float32)
                    a_s = (Yw_cal.mean(0) - b_s * Mw_cal.mean(0)).astype(np.float32)
                    Qw = Y_all[s][val_idx] @ W_w
                    Mw_val = (a_s[None] + b_s[None] * (mu_val4[s] @ W_w))
                    diff2 = np.maximum((Qw ** 2).sum(1)[:, None] + (Mw_val ** 2).sum(1)[None, :] - 2.0 * (Qw @ Mw_val.T), 0.0)
                    ll_sum += (-diff2 / (2.0 * nv))
                ll_mean = (ll_sum / 4.0).astype(np.float32)
                lam_ll_blocks[lam].append(ll_mean)
            ts_self = [float(fit_global_temp_nll(l, np.arange(len(l)), device="cpu")) for l in lam_ll_blocks[lam]]
            lam_t_self[lam] = ts_self
            t_lofo = [float(np.mean([ts_self[j] for j in range(len(ts_self)) if j != i])) for i in range(len(ts_self))]
            for bi, val_idx in enumerate(sim_blocks):
                ll = lam_ll_blocks[lam][bi]
                z = ll / max(t_lofo[bi], 1e-6)
                p_arg = ll.argmax(1)
                p_sk = sinkhorn_log(z, temp=1.0, n_iters=40, device="cpu").argmax(1)
                r, c = linear_sum_assignment(-z)
                p_h = np.empty(len(r), dtype=int); p_h[r] = c
                lam_pends[lam].append([(val_idx[p_arg], val_idx), (val_idx[p_sk], val_idx), (val_idx[p_h], val_idx)])

        # Batch score all pairs for this mouse in ONE subprocess
        flat_pairs = [pair for lam in lams for grp in lam_pends[lam] for pair in grp]
        flat_sc = score_many(flat_pairs)
        idx_pos = 0
        for lam in lams:
            per_mode = [[], [], []]
            for grp in lam_pends[lam]:
                for mi in range(3):
                    per_mode[mi].append(float(flat_sc[idx_pos].mean()))
                    idx_pos += 1
            m_arg, m_sk, m_hung = float(np.mean(per_mode[0])), float(np.mean(per_mode[1])), float(np.mean(per_mode[2]))
            print(f"[T1 KRR CV {mouse} lam={lam}] argmax={m_arg:.3f} sk1.0={m_sk:.3f} hung={m_hung:.3f} (4x4-trial cross-session mean pseudo-query, LOFO T)", flush=True)
            lam_scores[lam].append(m_sk)
            lam_scores_sk[lam].append((m_arg, m_sk, m_hung))
        cv_oof_store[mouse] = {lam: (lam_ll_blocks[lam], lam_t_self[lam]) for lam in lams}

    # Select best lambda by mean CV across both mice and modes
    best_lam = max(lams, key=lambda l: np.mean(lam_scores[l]))
    print(f"\nSelected best lambda from CV = {best_lam} (scores={lam_scores[best_lam]})", flush=True)

    # Predict blind T1 LLs for pool340 (4 sessions per mouse)
    bpx, _, _ = load_bowen()
    apx, _, _ = load_alex()
    bin340f = (bin340 >= 128).astype(np.float32)
    bf = bin340f.reshape(340, -1)
    binsq = (bf ** 2).sum(1)[None, :]

    out_all = {"best_lam": np.array(best_lam)}
    for m_key in ("mice1", "mice2"):
        ll_blocks_best, ts_best = cv_oof_store[m_key][best_lam]
        for bi in range(len(ll_blocks_best)):
            out_all[f"oof_ll_{m_key}_{bi}"] = ll_blocks_best[bi]
            out_all[f"oof_val_idx_{m_key}_{bi}"] = sim_blocks[bi].astype(np.int64)
        out_all[f"oof_t_self_{m_key}"] = np.array(ts_best, dtype=np.float64)

    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        Y_all = [ev_r[s].mean(1).reshape(N, -1).astype(np.float32) for s in range(4)]
        res_all = np.concatenate([(ev_r[s] - ev_r[s].mean(1, keepdims=True)).reshape(-1, U * 12) for s in range(4)], axis=0)
        S_cov = (res_all.T @ res_all) / len(res_all)
        Sig = 0.5 * S_cov + 0.5 * np.diag(np.diag(S_cov)) + 1e-4 * np.eye(S_cov.shape[0])
        ev_v, ev_c = np.linalg.eigh(Sig)
        W_w = (ev_c / np.sqrt(np.maximum(ev_v, 1e-5))[None, :]) @ ev_c.T
        W_w = W_w * (np.sqrt(W_w.shape[0]) / np.sqrt(np.sum(W_w ** 2)))
        resw = res_all @ W_w
        nv = float((resw ** 2).mean(0).mean())

        # cross-fitted mu_cf at best_lam for calibrator
        mu_cf = [np.zeros_like(Y_all[s]) for s in range(4)]
        for f in folds5:
            tr_mask = np.ones(N, dtype=bool); tr_mask[f] = False
            tr_idx = np.where(tr_mask)[0]
            preds4 = fit_ridge_predict_multi(F_tr[tr_idx], [Y_all[s][tr_idx] for s in range(4)], F_tr[f], best_lam)
            for s in range(4):
                mu_cf[s][f] = preds4[s]
        mu340_all = fit_ridge_predict_multi(F_tr, Y_all, F_340, best_lam)

        ll_sessions = []
        from siclink_core import load_mouse_test_blocks
        te1 = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        t_cv = float(np.mean(cv_oof_store[mouse][best_lam][1]))
        for s in range(4):
            Mw_tr = mu_cf[s] @ W_w
            Yw_tr = Y_all[s] @ W_w
            b_s = ((Mw_tr * Yw_tr).mean(0) / ((Mw_tr * Mw_tr).mean(0) + 1e-6)).astype(np.float32)
            a_s = (Yw_tr.mean(0) - b_s * Mw_tr.mean(0)).astype(np.float32)
            mu340 = mu340_all[s]
            Mw340 = a_s[None] + b_s[None] * (mu340 @ W_w)
            # load test task1 session s+1 features (session labels in catalog are 'session1'..'session4')
            blk = [b for b in te1 if b["session"] == f"session{s + 1}"][0]
            Q20 = blk["ev"].mean(1).reshape(340, -1).astype(np.float32)
            Qw = Q20 @ W_w
            diff2 = np.maximum((Qw ** 2).sum(1)[:, None] + (Mw340 ** 2).sum(1)[None, :] - 2.0 * (Qw @ Mw340.T), 0.0)
            ll_b = (-diff2 / (2.0 * nv)).astype(np.float32)
            ll_cal = (ll_b / max(t_cv, 1e-6)).astype(np.float32)

            sids_b = [str(x) for x in blk["sample_ids"]]
            gb, ga = [], []
            for px_d, acc in ((bpx, gb), (apx, ga)):
                Qg = np.stack([(px_d[sid] >= 128).reshape(-1).astype(np.float32) for sid in sids_b])
                inter = Qg @ bf.T
                union = binsq + (Qg ** 2).sum(1)[:, None] - inter
                iou = inter / np.maximum(union, 1.0)
                acc.append(iou.argmax(1))
            gb, ga = gb[0], ga[0]
            row = {}
            for tname, mat in (("ll_cal", ll_cal),):
                for tau in (0.5, 1.0, 2.0, 4.0):
                    p = sinkhorn_log(mat, temp=tau, n_iters=40, device="cpu").argmax(1)
                    row[f"{tname}_sk_t{tau}"] = (p, round(float((p == gb).mean()), 4), round(float((p == ga).mean()), 4))
                r, c = linear_sum_assignment(-mat)
                p = np.empty(len(r), dtype=int); p[r] = c
                row[f"{tname}_hung"] = (p, round(float((p == gb).mean()), 4), round(float((p == ga).mean()), 4))
            ll_sessions.append((ll_b, ll_cal, row, sids_b))
            if s == 0:
                print(f"\n[T1 blind {mouse} session s1 modes] (mode: agreement_with_bowen, agreement_with_alex)", flush=True)
            for k, (p, ab, aa) in row.items():
                print(f"  {mouse} s{s+1} {k:22s}: bowen={ab:.3f} alex={aa:.3f}", flush=True)

        # save all modes' predictions and raw/calibrated LLs for master packaging
        for s in range(4):
            ll_b, ll_cal, row, sids_b = ll_sessions[s]
            out_all[f"ll_m_{mouse}_s{s+1}"] = ll_b
            out_all[f"llcal_m_{mouse}_s{s+1}"] = ll_cal
            out_all[f"sids_{mouse}_s{s+1}"] = np.array(sids_b)
            for k, (p, ab, aa) in row.items():
                out_all[f"idx_{mouse}_s{s+1}_{k}"] = p
                out_all[f"agb_{mouse}_s{s+1}_{k}"] = np.array(ab)
                out_all[f"aga_{mouse}_s{s+1}_{k}"] = np.array(aa)
        out_all["bin340"] = bin340.astype(np.uint8)

    import os
    tmp_npz = OUT_DIR / "t1_krr_ll_writing.npz"
    np.savez(tmp_npz, **out_all)
    os.replace(tmp_npz, OUT_DIR / "t1_krr_ll.npz")
    print("\nSaved t1_krr_ll.npz (atomic)", flush=True)


if __name__ == "__main__":
    main()
