"""Evaluate a small focused set of FullResEOCF configs on full fold0 (550 chars), official OCF on uint8."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_t4 import WORK_DIR, gpu_clock_lock, load_pictures, ocf_per_image
from full_eocf import FullResEOCF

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

    # Top-1 and posterior mean baselines on full550 (one official OCF call)
    base_cands, base_names = [], []
    for fn, s in fusions.items():
        base_cands.append(bank_bin[s.argmax(axis=1)])
        base_names.append(f"{fn}_top1")
    sc_b = ocf_per_image(np.concatenate(base_cands, 0), np.tile(gt_f, (len(base_cands), 1, 1)), batch_size=512).reshape(len(base_cands), 550).mean(axis=1)
    for nm, sc in zip(base_names, sc_b):
        res[f"{mouse}|base|{nm}"] = round(float(sc), 3)
    print(f"[{mouse}] top1 full550 official OCF: {dict(zip(base_names, [round(float(x),3) for x in sc_b]))} ({time.time()-t0:.1f}s)", flush=True)

    # Pool = top 6,144 bank glyphs by marginal posterior mass on fold0 inputs (0 GT used)
    marg = np.zeros(s_v1a3.shape[1], dtype=np.float64)
    for fn in ("v1a3", "v1a3_nc"):
        sf = fusions[fn]
        st = torch.as_tensor(sf, dtype=torch.float32, device="cuda")
        marg += torch.softmax(st / 1.0, dim=1).sum(0).cpu().numpy().astype(np.float64)
        del st
    pool_idx = np.argsort(-marg)[:6144]
    pool_bin = bank_bin[pool_idx]
    pool_sims = {fn: s[:, pool_idx] for fn, s in fusions.items()}

    pool = FullResEOCF(pool_bin, pad=20, device="cuda:0")
    print(f"[{mouse}] FullResEOCF pool built M={pool.M}, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-t0:.1f}s)", flush=True)

    # Note: sim_pool columns are restricted to pool_idx (6144 glyphs) -> row-std within pool for consistent T
    def pstd(a):
        return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)
    pool_sims = {fn: pstd(s) for fn, s in pool_sims.items()}

    configs = [
        ("R1", "v1a3_nc",      dict(T=0.4,  top_mask_k=64, n_steps=50, mc_k=10, lr=0.12)),
        ("R2", "v1a3_nc",      dict(T=0.25, top_mask_k=64, n_steps=50, mc_k=10, lr=0.12)),
        ("R3", "v1a3_nc",      dict(T=0.4,  top_mask_k=32, n_steps=50, mc_k=8,  lr=0.12)),
        ("R4", "v1a3",         dict(T=0.4,  top_mask_k=64, n_steps=50, mc_k=10, lr=0.12)),
        ("R5", "v1a3_ocf_nc",  dict(T=0.4,  top_mask_k=64, n_steps=50, mc_k=10, lr=0.12)),
    ]
    out_dir = WORK_DIR / "f0_fullres_eocf"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_preds = {}

    for tag, fn, kw in configs:
        ts = time.time()
        s = pool_sims[fn]
        P_opt = pool.optimize(s, **kw, init_mode="pmean", batch_rows=32, seed=101)
        raw_preds[tag] = P_opt
        np.save(out_dir / f"{mouse}_{tag}.npy", P_opt.astype(np.float32))

        # bank top-1 image restricted to pool indices (use global top1 for blend comparison: bank_bin[global argmax])
        top1_img = bank_bin[fusions[fn].argmax(axis=1)]
        # Evaluate uint8-rounded (submission-exact) images with official OCF!
        def u8f(x):
            return (np.clip(x, 0, 1) * 255.0).round().astype(np.uint8).astype(np.float32) / 255.0

        cands = [
            u8f(P_opt),
            u8f(np.clip(P_opt, 0, 1) ** 1.15),
            u8f(0.85 * P_opt + 0.15 * top1_img),
            u8f(0.70 * P_opt + 0.30 * top1_img),
            u8f(0.50 * P_opt + 0.50 * top1_img),
            u8f((P_opt >= 0.45).astype(np.float32)),
        ]
        names = ["u8_gray", "u8_pow1.15", "u8_85e15t", "u8_70e30t", "u8_50e50t", "u8_bin45"]
        sc = ocf_per_image(np.concatenate(cands, 0), np.tile(gt_f, (len(cands), 1, 1)), batch_size=512).reshape(len(cands), 550).mean(axis=1)
        m_dict = {n: round(float(x), 3) for n, x in zip(names, sc)}
        res[f"{mouse}|{tag}|{fn}"] = {"kw": kw, "f0_u8_official_ocf": m_dict}
        print(f"[{mouse} {tag} {fn}] {kw} -> {m_dict} (dt={time.time()-ts:.1f}s, elapsed={time.time()-t0:.0f}s)", flush=True)
        (WORK_DIR / "eval_fullres_eocf_f0.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also ensemble average of top EOCF predictions (e.g. R1+R2 average) if available
    if "R1" in raw_preds and "R2" in raw_preds:
        ens = 0.5 * (raw_preds["R1"] + raw_preds["R2"])
        u8 = (np.clip(ens, 0, 1) * 255.0).round().astype(np.uint8).astype(np.float32) / 255.0
        s_ens = float(ocf_per_image(u8, gt_f, batch_size=512).mean())
        res[f"{mouse}|ens_R1_R2_u8"] = round(s_ens, 3)
        print(f"[{mouse}] ensemble 0.5*(R1+R2) u8 official OCF = {s_ens:.3f}", flush=True)
        (WORK_DIR / "eval_fullres_eocf_f0.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    del pool
    torch.cuda.empty_cache()


def main():
    _, bin_pics = load_pictures()
    res = {}
    with gpu_clock_lock():
        for mouse in ("mice1", "mice2"):
            print(f"================ {mouse} ================", flush=True)
            run_mouse(mouse, bin_pics, res)
    print("Done full-res EOCF f0.", flush=True)


if __name__ == "__main__":
    main()
