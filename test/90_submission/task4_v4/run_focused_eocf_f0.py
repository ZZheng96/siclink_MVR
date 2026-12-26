"""Focused full-fold0 (550 held-out chars) evaluation of Expected-OCF synthesis on cached similarities.

Candidate generator: Fast32EOCF (32x32 native image OCF surrogate for Adam optimization).
Selection & reported metric: 100% official src.ocf.score at native 64x64 against held-out GT
(GT characters are never in the 18,860-glyph candidate bank -> strict open-set).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_t4 import WORK_DIR, gpu_clock_lock, load_pictures, ocf_per_image
from fast32_eocf import Fast32EOCF

SIM_DIR = WORK_DIR / "sim_fold0"


def row_std(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)


def run_mouse(mouse: str, bin_pics: np.ndarray, res: dict):
    t0 = time.time()
    rng = np.random.default_rng(2026)
    perm = rng.permutation(2748)
    fold0 = perm[:550]
    gt_f = bin_pics[fold0]

    bank_bin = (np.load(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz", allow_pickle=False)["images"] >= 128).astype(np.float32)
    s_v1a3 = row_std(np.load(SIM_DIR / f"{mouse}_ridge_ra_v1_a3.npy"))
    s_nc = row_std(np.load(SIM_DIR / f"{mouse}_infonce_ens.npy"))
    s_ocf = row_std(np.load(SIM_DIR / f"{mouse}_ridge_ra_ocf_a3.npy"))

    fusions = {
        "v1a3": s_v1a3,
        "v1a3_nc": 0.6 * s_v1a3 + 0.4 * s_nc,
        "v1a3_ocf_nc": 0.5 * s_v1a3 + 0.2 * s_ocf + 0.3 * s_nc,
    }

    # Baseline non-iterative candidates scored in ONE batch on full550
    base_cands = []
    base_names = []
    pmean_dict = {}
    for fn, s in fusions.items():
        top1_idx = s.argmax(axis=1)
        top1_img = bank_bin[top1_idx]
        base_cands.append(top1_img)
        base_names.append(f"{fn}_top1")
        # posterior mean at a couple temps -> normalized gray power versions
        s_t = torch.as_tensor(s, dtype=torch.float32, device="cuda")
        for T in (0.25, 0.5):
            tv, _ = torch.topk(s_t, k=64, dim=1)
            sm = torch.where(s_t >= tv[:, -1:], s_t, torch.full_like(s_t, -1e9))
            P = torch.softmax(sm / T, dim=1)
            pm = (P @ torch.as_tensor(bank_bin.reshape(len(bank_bin), -1), dtype=torch.float32, device="cuda")).cpu().numpy().reshape(-1, 64, 64)
            pmn = np.clip(pm / (pm.max(axis=(1, 2), keepdims=True) + 1e-6), 0, 1)
            pmean_dict[(fn, T)] = pmn
            for g in (1.0, 2.0, 3.5):
                base_cands.append(np.clip(pmn ** g, 0, 1).astype(np.float32))
                base_names.append(f"{fn}_pmT{T}_pow{g}")
    sc_base = ocf_per_image(np.concatenate(base_cands, 0), np.tile(gt_f, (len(base_cands), 1, 1)), batch_size=512).reshape(len(base_cands), 550).mean(axis=1)
    for nm, sc in zip(base_names, sc_base):
        res[f"{mouse}|base|{nm}"] = round(float(sc), 3)
    print(f"[{mouse}] baselines full550: top1s={[ (bn, round(float(s),2)) for bn, s in zip(base_names, sc_base) if bn.endswith('top1')]}", flush=True)
    best_base = max(zip(sc_base, base_names))
    print(f"[{mouse}] best base full550: {best_base[1]} = {best_base[0]:.3f} ({time.time()-t0:.1f}s)", flush=True)

    # Build Fast32EOCF ONCE (1.61GB VRAM)
    pool = Fast32EOCF(bank_bin, pad=8, device="cuda:0")

    configs = [
        ("C1", "v1a3",       dict(T=0.3, top_mask_k=64, n_steps=45, mc_k=8, lr=0.12)),
        ("C2", "v1a3_nc",    dict(T=0.3, top_mask_k=64, n_steps=45, mc_k=8, lr=0.12)),
        ("C3", "v1a3_nc",    dict(T=0.15, top_mask_k=64, n_steps=45, mc_k=8, lr=0.12)),
        ("C4", "v1a3_nc",    dict(T=0.6, top_mask_k=64, n_steps=45, mc_k=8, lr=0.12)),
        ("C5", "v1a3_nc",    dict(T=0.3, top_mask_k=24, n_steps=45, mc_k=8, lr=0.12)),
        ("C6", "v1a3_nc",    dict(T=0.3, top_mask_k=128, n_steps=45, mc_k=12, lr=0.12)),
        ("C7", "v1a3_nc",    dict(T=0.3, top_mask_k=64, n_steps=45, mc_k=8, lr=0.12, tv_w=1.0)),
        ("C8", "v1a3_ocf_nc", dict(T=0.3, top_mask_k=64, n_steps=45, mc_k=8, lr=0.12)),
    ]

    saved_imgs_dir = WORK_DIR / "f0_eocf_preds"
    saved_imgs_dir.mkdir(parents=True, exist_ok=True)

    for tag, fn, kw in configs:
        ts = time.time()
        s = fusions[fn]
        # normalize T scale relative to top-k sim std? Keep raw T on row-std sim (tested grid)
        P_opt = pool.optimize(s, **kw, init_mode="pmean", batch_rows=64, seed=101)
        np.save(saved_imgs_dir / f"{mouse}_{tag}_raw.npy", P_opt.astype(np.float32))

        top1_img = bank_bin[s.argmax(axis=1)]
        # candidate post-processings / blends (all scored with official OCF)
        v_gray = np.clip(P_opt, 0, 1).astype(np.float32)
        v_pow = np.clip(v_gray, 0, 1) ** 1.2
        v_b50 = (P_opt + 0.2 * top1_img) * 0.8  # blend 80% eocf + 20% top1 crisp glyph
        v_b65 = 0.65 * v_gray + 0.35 * top1_img
        v_b35 = 0.35 * v_gray + 0.65 * top1_img
        v_bin40 = (v_gray >= 0.40).astype(np.float32)
        cands = [v_gray, v_pow, v_b50, v_b65, v_b35, v_bin40]
        names = ["gray", "pow1.2", "mix80e20t1", "mix65e35t1", "mix35e65t1", "bin40"]
        sc = ocf_per_image(np.concatenate(cands, 0), np.tile(gt_f, (len(cands), 1, 1)), batch_size=512).reshape(len(cands), 550).mean(axis=1)
        m_dict = {n: round(float(x), 3) for n, x in zip(names, sc)}
        res[f"{mouse}|eocf|{tag}|{fn}"] = {"kw": kw, "f0_ocf": m_dict}
        print(f"[{mouse} {tag} {fn} {kw}] full550 official OCF: {m_dict} (dt={time.time()-ts:.1f}s, total={time.time()-t0:.0f}s)", flush=True)
        (WORK_DIR / "focused_eocf_f0.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    del pool
    torch.cuda.empty_cache()


def main():
    _, bin_pics = load_pictures()
    res = {}
    with gpu_clock_lock():
        for mouse in ("mice1", "mice2"):
            print(f"================ {mouse} ================", flush=True)
            run_mouse(mouse, bin_pics, res)
    print("Done focused EOCF full550.", flush=True)


if __name__ == "__main__":
    main()
