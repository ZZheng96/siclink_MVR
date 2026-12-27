"""T3 posterior-mean gray synthesis: ultra-fast paired exact-OCF screen on fixed small subsets.

Dev-A: 4 folds (m1_s1, m1_s3, m2_s2, m2_s4) x 128 fixed random rows = 512 pairs (~2s GPU exact score/cfg).
Dev-B (disjoint): remaining rows of those 4 folds -> first 192 rows per fold = 768 disjoint pairs, for top-6 confirm.
Baseline: exact online T3 mbrsk_t0.65 predictions on the SAME subset rows (paired comparison).
All GPU work in small gpu_session blocks (~2s each).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.append(str(REPO / "test" / "90_submission" / "v10_port" / "src"))
sys.path.append(r"D:\data\siclink\work")

import src
assert str(src.__file__).startswith(str(REPO / "src")), src.__file__

from gpu_lock import gpu_session
from src.ocf.score import score

DATA = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
O_HYB = r"D:\data\siclink\work\cache\ocf_t3boost_hybrid_2748.npy"


def sinkhorn_P(ll: np.ndarray, tau: float, n_iters: int = 40) -> np.ndarray:
    import torch
    with gpu_session(poll_s=0.15, verbose=False):
        L0 = torch.as_tensor(ll[None], dtype=torch.float32, device="cuda:0") / tau
        lu = torch.zeros((1, ll.shape[1]), device="cuda:0")
        lv = torch.zeros((1, ll.shape[1]), device="cuda:0")
        for _ in range(n_iters):
            lu = -torch.logsumexp(L0 + lv[:, None, :], dim=2)
            lv = -torch.logsumexp(L0 + lu[:, :, None], dim=1)
        P = torch.softmax(L0 + lu[:, :, None] + lv[:, None, :], dim=2)[0].cpu().numpy()
        del L0, lu, lv
    return P.astype(np.float32)


def score_gray_exact(p01: np.ndarray, gt: np.ndarray, bank: np.ndarray) -> np.ndarray:
    out = np.empty(len(p01), dtype=np.float64)
    for s in range(0, len(p01), 512):
        e = min(s + 512, len(p01))
        with gpu_session(poll_s=0.15, verbose=False):
            import torch
            torch.cuda.empty_cache()
            out[s:e] = score(p01[s:e].astype(np.float32), bank[gt[s:e]], device="cuda:0", batch_size=e - s)
            torch.cuda.empty_cache()
    return out


def post_variants(pm: np.ndarray) -> dict[str, np.ndarray]:
    """pm: (N,64,64) float32 in [0,1]. Return dict tag -> p01 float32 (unrounded, caller rounds to u8)."""
    out = {}
    mx = np.maximum(pm.max(axis=(1, 2), keepdims=True), 1e-6)
    xn = np.clip(pm / mx, 0, 1)
    for exp, gain in ((1.0, 1.0), (1.0, 1.2), (1.4, 1.0), (1.6, 1.12), (2.2, 1.0), (2.8, 1.0), (3.5, 1.1)):
        out[f"mxpow_e{exp:g}_g{gain:g}"] = np.clip((xn ** exp) * gain, 0, 1)
    # 98th percentile normalization
    q98 = np.maximum(np.quantile(pm.reshape(len(pm), -1), 0.98, axis=1).reshape(-1, 1, 1), 1e-6)
    xq = np.clip(pm / q98, 0, 1)
    for exp in (1.0, 1.6, 2.4):
        out[f"q98pow_e{exp:g}"] = np.clip(xq ** exp, 0, 1)
    # Quantile soft/binary thresholds to match ink coverage
    for q in (0.88, 0.91, 0.94):
        thr = np.quantile(pm.reshape(len(pm), -1), q, axis=1).reshape(-1, 1, 1)
        sd = pm.reshape(len(pm), -1).std(axis=1).reshape(-1, 1, 1) + 1e-5
        out[f"sigq_q{q:g}"] = 1.0 / (1.0 + np.exp(-np.clip(10.0 * (pm - thr) / sd, -30, 30)))
    return out


def build_pm(P: np.ndarray, K: int, bank_flat: np.ndarray) -> np.ndarray:
    if K is not None and K < P.shape[1]:
        idx = np.argpartition(-P, K, axis=1)[:, :K]
        rows = np.arange(len(P))[:, None]
        vals = P[rows, idx]
        vals = vals / np.maximum(vals.sum(1, keepdims=True), 1e-12)
        pm = np.einsum("nk,nkd->nd", vals, bank_flat[idx.reshape(-1)].reshape(len(P), K, -1)).reshape(-1, 64, 64)
    else:
        pm = (P @ bank_flat).reshape(-1, 64, 64)
    return pm.astype(np.float32)


def main():
    t0 = time.time()
    with np.load(DATA / "train" / "pictures.npz") as z:
        bank = (z["images"] >= 128).astype(np.float32)
    bank_flat = bank.reshape(len(bank), -1)

    dev_folds = [("mice1", 1), ("mice1", 3), ("mice2", 2), ("mice2", 4)]
    # Disjoint row indices per fold: perm[:128] = Dev-A; perm[128:320] = Dev-B1 (768 disjoint pairs)
    perm_map = {}
    for fi, k in enumerate(dev_folds):
        perm_map[k] = np.random.default_rng(20271227 + 37 * fi).permutation(2748)

    # Load baseline preds & ll per fold, slice immediately to keep RAM small
    dev_rows = []
    gt_dev = []
    ll_dev_per_key = {}
    for k in dev_folds:
        ll = np.load(rf"E:\siclink_work\order_recon\ll_oof_char_{k[0]}_s{k[1]}.npy").astype(np.float32)
        pm_idx = perm_map[k][:128]
        ll_dev_per_key[k] = ll
        dev_rows.append(pm_idx)
        gt_dev.append(pm_idx)

    gt_dev = np.concatenate(gt_dev)
    import t3_boost_lib as L
    dec = L.Decoder(o_mat_path=O_HYB)
    base_p_dev = []
    for k, idx in zip(dev_folds, dev_rows):
        ll = ll_dev_per_key[k]
        p_base_full = dec.decode_list([ll], "mbrsk_t0.65")[0]
        base_p_dev.append(p_base_full[idx])
    base_p_dev = np.concatenate(base_p_dev)
    base_img_dev = bank[base_p_dev]
    base_sc = score_gray_exact(base_img_dev, gt_dev, bank)
    print(f"Baseline (mbrsk_t0.65) on Dev-A n={len(gt_dev)}: exact OCF = {base_sc.mean():.4f} (time {time.time()-t0:.0f}s)", flush=True)

    # Precompute posterior matrices P on full fold rows then subset rows (strictly per-row conditional on fold Sinkhorn prior,
    # identical to baseline which also runs Sinkhorn on full 2748x2748 ll matrix)
    P_sk = {tau: {} for tau in (0.65, 1.0, 1.5)}
    P_sm = {tau: {} for tau in (0.5, 1.0, 1.5)}
    for k, idx in zip(dev_folds, dev_rows):
        ll = ll_dev_per_key[k]
        for tau in P_sk:
            P_sk[tau][k] = sinkhorn_P(ll, tau)[idx]
        Ln = (ll - ll.max(1, keepdims=True))
        for tau in P_sm:
            e = np.exp(Ln / tau)
            e /= e.sum(1, keepdims=True)
            P_sm[tau][k] = e[idx].astype(np.float32)
        del ll_dev_per_key[k]

    # Build candidate pm specs: ~24 (posterior, K) combos
    p_specs = []
    for tau in (0.65, 1.5):
        for K in (16, 32, 64, None):
            p_specs.append((f"sk{tau:g}_K{K or 'all'}", P_sk[tau], K))
    for tau in (0.5, 1.0):
        for K in (16, 64):
            p_specs.append((f"sm{tau:g}_K{K}", P_sm[tau], K))

    results = []
    # First pass: screen post variants on a 24-combo subset? Better: compute all (24 pm * 18 post) is 432 cfgs too many.
    # Curate compact post set per pm first: score 8 representative posts on first combo to find best exp range cheaply?
    # Simpler: run all pm variants with 8 core post variants = 12*8 = 96 cfgs * ~2.2s = ~210s GPU. Acceptable with short blocks!
    core_posts = None
    for name, Pdict, K in p_specs:
        pm_all = np.concatenate([build_pm(Pdict[k], K, bank_flat) for k in dev_folds], axis=0)
        posts = post_variants(pm_all)
        # Use a focused subset of posts for non-primary configs to stay <3.5 min
        sel_keys = ["mxpow_e1_g1", "mxpow_e1_g1.2", "mxpow_e1.6_g1.12", "mxpow_e2.2_g1", "mxpow_e2.8_g1", "q98pow_e1", "sigq_q0.91"]
        if name in ("sk0.65_K64", "sm1_K64"):
            sel_keys = list(posts.keys())
        for pk in sel_keys:
            u8 = np.round(np.clip(posts[pk], 0, 1) * 255.0) / 255.0
            sc = score_gray_exact(u8, gt_dev, bank)
            diff = sc - base_sc
            m = float(diff.mean())
            se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
            m1_mask = np.concatenate([np.full(128, k[0] == "mice1") for k in dev_folds])
            results.append({
                "cand": name, "post": pk, "ocf": round(float(sc.mean()), 4),
                "diff_vs_base": round(m, 4), "se": round(se, 4), "t_stat": round(m / max(se, 1e-6), 2),
                "m1_diff": round(float(diff[m1_mask].mean()), 4), "m2_diff": round(float(diff[~m1_mask].mean()), 4),
            })
        print(f"  done {name} (elapsed {time.time()-t0:.0f}s, best so far diff={max(r['diff_vs_base'] for r in results):+.3f})", flush=True)

    results.sort(key=lambda r: -r["diff_vs_base"])
    out_dir = Path(r"E:\siclink_work\t23_eocf")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t3_pm_devA_results.json").write_text(json.dumps({"base_ocf": float(base_sc.mean()), "results": results}, indent=2), encoding="utf-8")
    print("\n=== T3 posterior-mean Dev-A top 15 (paired exact OCF vs baseline) ===", flush=True)
    print(f"Baseline exact OCF on Dev-A: {base_sc.mean():.4f}", flush=True)
    for r in results[:15]:
        print(f"{r['cand']:14s} {r['post']:18s} OCF={r['ocf']:.3f} diff={r['diff_vs_base']:+.3f} ±{r['se']:.3f} (t={r['t_stat']:.1f}) m1={r['m1_diff']:+.2f} m2={r['m2_diff']:+.2f}", flush=True)


if __name__ == "__main__":
    main()
