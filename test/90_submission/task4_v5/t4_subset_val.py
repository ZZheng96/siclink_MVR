"""Fast paired subset validation for Task 4 candidates.

Baseline (r3b) per-sample exact official OCF scores are precomputed once and cached.
Any candidate is evaluated ONLY on fixed subset indices and compared against the SAME
samples' baseline scores (paired difference -> paired SE / t-stat).

All CUDA work runs inside short gpu_session() blocks (EOCF in 16-row chunks, scoring in
128-pair chunks). Strictly independent=True: predictions for each test character are
computed only from that character's own neural trials and the fixed public bank.
"""
from __future__ import annotations

import argparse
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

import src
assert str(src.__file__).startswith(str(REPO / "src"))

WORK = Path(r"E:\siclink_work\task4_v5")
BASE_R3B_CFG = HERE / "t5_r3b_dn192mix.json"
SPLIT_FP = WORK / "t4_subset_splits.json"
CACHE_DIR = WORK / "subset_val_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

R3B_BASE_KEYS = {
    "fwdvar_rcw10_aux_llw_dn192_a15": 0.35,
    "fwdvar_fg_llw_a15": 0.35,
    "mlpkt_rcw10_v1": 0.30,
}


def get_fold_chars(fold: int) -> np.ndarray:
    perm = np.random.default_rng(2026).permutation(2748)
    return {0: perm[:550], 1: perm[550:1100], 2: perm[1100:1650]}[int(fold)]


def get_splits() -> dict:
    if SPLIT_FP.exists():
        return json.loads(SPLIT_FP.read_text(encoding="utf-8"))
    splits = {}
    # scr0: fold0 screen subset, 128 chars per mouse (positions 0..549 in fold holdout)
    rng = np.random.default_rng(777)
    idx0_scr = np.sort(rng.choice(550, size=128, replace=False))
    # holdout on fold0: disjoint from scr0
    rest0 = np.setdiff1d(np.arange(550), idx0_scr)
    idx0_hold = np.sort(np.random.default_rng(778).choice(rest0, size=128, replace=False))
    # fold1 screen & holdout (independent positions)
    idx1_scr = np.sort(np.random.default_rng(779).choice(550, size=128, replace=False))
    rest1 = np.setdiff1d(np.arange(550), idx1_scr)
    idx1_hold = np.sort(np.random.default_rng(780).choice(rest1, size=128, replace=False))
    # small quick screen (64/mouse on fold0) for ultra-fast pre-check
    idx0_tiny = np.sort(np.random.default_rng(781).choice(idx0_scr, size=64, replace=False))

    splits = {
        "tiny0": {0: idx0_tiny.tolist()},
        "scr0": {0: idx0_scr.tolist()},
        "scr01": {0: idx0_scr.tolist(), 1: idx1_scr.tolist()},
        "hold01": {0: idx0_hold.tolist(), 1: idx1_hold.tolist()},
        "_meta": {
            "note": "positions within fold holdout arrays (0..549); fold f GT chars = fchars[pos]",
            "scr0_seed": 777,
        },
    }
    SPLIT_FP.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def gt_bin_for_fold(fold: int, pos: np.ndarray) -> np.ndarray:
    DATA = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
    pics = (np.load(DATA / "train" / "pictures.npz", allow_pickle=False)["images"] >= 128).astype(np.float32)
    fchars = get_fold_chars(fold)
    return pics[fchars[np.asarray(pos, dtype=int)]]


def score_u8_chunked(u8: np.ndarray, gt: np.ndarray, session_pairs: int = 256) -> np.ndarray:
    """Score uint8 arrays in separate short gpu_session blocks of <= session_pairs."""
    from gpu_lock import gpu_session
    from src.ocf.score import score
    import torch

    out = np.empty(len(u8), dtype=np.float64)
    for s in range(0, len(u8), session_pairs):
        e = min(s + session_pairs, len(u8))
        p01 = u8[s:e].astype(np.float32) / 255.0
        with gpu_session(poll_s=0.1):
            try:
                torch.cuda.empty_cache()
                out[s:e] = score(p01, gt[s:e], device="cuda:0", batch_size=128)
            finally:
                torch.cuda.empty_cache()
        print(f"    [score] {e}/{len(u8)} done", flush=True)
    return out


def init_baseline() -> None:
    t0 = time.time()
    for fold in (0, 1, 2):
        summary = json.loads((WORK / f"cv_r3b_fold{fold}" / f"cv_fold{fold}_summary.json").read_text(encoding="utf-8"))
        for mouse in ("mice1", "mice2"):
            fp = CACHE_DIR / f"base_r3b_fold{fold}_{mouse}_scores.npy"
            u8 = np.load(WORK / f"cv_r3b_fold{fold}" / f"cv_fold{fold}_{mouse}_u8.npy")
            gt = gt_bin_for_fold(fold, np.arange(len(u8)))
            if not fp.exists():
                sc = score_u8_chunked(u8, gt, session_pairs=192)
                np.save(fp, sc)
            else:
                sc = np.load(fp)
            mean_ocf = float(sc.mean())
            ref = float(summary[mouse]["ocf"])
            print(f"[base fold{fold} {mouse}] cached OCF={mean_ocf:.4f} vs summary={ref:.4f} (diff={mean_ocf-ref:+.4f}) ({time.time()-t0:.0f}s)", flush=True)
            assert abs(mean_ocf - ref) < 0.02, f"Baseline mismatch: {mean_ocf} vs {ref}"

    # Self-test: verify compact_eocf on a 16-row slice reproduces full-CV r3b u8
    from gpu_lock import gpu_session
    from compact_eocf import compact_eocf
    from run_t4_v5 import apply_post_np, weighted_sim
    from compact_eocf import official_score_u8_np  # noqa: F401
    import torch

    cfg = json.loads(BASE_R3B_CFG.read_text(encoding="utf-8"))
    bank_bin = (np.load(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz", allow_pickle=False)["images"] >= 128).astype(np.float32)
    mouse = "mice1"
    sim_map = {k: np.load(WORK / f"sims_fold0" / f"{mouse}__{k}.npy") for k in R3B_BASE_KEYS}
    fused = weighted_sim(sim_map, R3B_BASE_KEYS, row_std_out=True)
    pos = np.sort(np.random.default_rng(999).choice(550, size=16, replace=False))
    t1 = time.time()
    with gpu_session(poll_s=0.1):
        torch.cuda.empty_cache()
        r = compact_eocf(fused[pos], bank_bin, seed=101, **cfg["eocf_kw"])
        torch.cuda.empty_cache()
    dt = time.time() - t1
    P_post = apply_post_np(r["final"], cfg["post"])
    u8_sub = np.clip(np.round(P_post * 255.0), 0, 255).astype(np.uint8)
    u8_ref = np.load(WORK / "cv_r3b_fold0" / "cv_fold0_mice1_u8.npy")[pos]
    diff_px = np.abs(u8_sub.astype(int) - u8_ref.astype(int))
    print(f"[self-test] 16-row compact_eocf took {dt:.2f}s (incl. session lock); max|u8 diff|={diff_px.max()}, frac(px diff>2)={np.mean(diff_px > 2):.5f}", flush=True)
    get_splits()
    print(f"[init] done in {time.time()-t0:.1f}s", flush=True)


def build_candidate_sim(mouse: str, fold: int, cand: dict) -> np.ndarray:
    from run_t4_v5 import load_fused_sim, weighted_sim

    base_cfg = json.loads(BASE_R3B_CFG.read_text(encoding="utf-8"))
    cfg = dict(base_cfg)
    if cand.get("extra_components"):
        cfg["extra_components"] = cand["extra_components"]
    if cand.get("comp_weights"):
        # merge mode: scale base weights by base_scale (default: remaining 1-sum(new weights))
        cw = dict(cand["comp_weights"])
        if cand.get("scale_base_with_new", True) and any(k not in R3B_BASE_KEYS for k in cw):
            new_sum = sum(float(v) for k, v in cw.items() if k not in R3B_BASE_KEYS)
            bscale = float(cand.get("base_scale", max(0.0, 1.0 - new_sum)))
            merged = {k: v * bscale for k, v in R3B_BASE_KEYS.items()}
            for k, v in cw.items():
                merged[k] = merged.get(k, 0.0) + float(v) if k in R3B_BASE_KEYS else float(v)
            # note: for keys already in R3B_BASE_KEYS in cw, treat cw value as absolute replacement if replace_base=True
            if cand.get("replace_base", False):
                merged = dict(cw)
            cfg["comp_weights"] = merged
        else:
            cfg["comp_weights"] = cw
    fused, _ = load_fused_sim(mouse, cfg, fold=fold)
    return fused.astype(np.float32)


def eval_candidate(name: str, cand: dict, split_name: str = "scr0", chunk_rows: int = 16, reuse: bool = True, session_rows: int = 32) -> dict:
    from gpu_lock import gpu_session
    from compact_eocf import compact_eocf
    from run_t4_v5 import apply_post_np
    import torch

    splits = get_splits()[split_name]
    base_cfg = json.loads(BASE_R3B_CFG.read_text(encoding="utf-8"))
    ekw = dict(base_cfg["eocf_kw"])
    ekw.update(cand.get("eocf_kw", {}))
    post = dict(base_cfg["post"])
    post.update(cand.get("post", {}))
    seed = int(cand.get("seed", 101))
    bank_bin = (np.load(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz", allow_pickle=False)["images"] >= 128).astype(np.float32)

    tag = cand.get("cache_tag", name)
    all_diffs = []
    per_part = {}
    t_start = time.time()

    for fold_s, pos_list in splits.items():
        fold = int(fold_s)
        pos = np.asarray(pos_list, dtype=int)
        gt = gt_bin_for_fold(fold, pos)
        for mouse in ("mice1", "mice2"):
            ck = f"{tag}__{split_name}_f{fold}_{mouse}"
            u8_fp = CACHE_DIR / f"{ck}_u8.npy"
            sc_fp = CACHE_DIR / f"{ck}_sc.npy"
            base_sc_full = np.load(CACHE_DIR / f"base_r3b_fold{fold}_{mouse}_scores.npy")
            base_sc_sub = base_sc_full[pos]

            if reuse and sc_fp.exists() and u8_fp.exists():
                cand_sc = np.load(sc_fp)
            else:
                fused = build_candidate_sim(mouse, fold, cand)
                sub_sim = np.ascontiguousarray(fused[pos])
                u8_out = np.zeros((len(pos), 64, 64), dtype=np.uint8)
                t_e = time.time()
                nsess = (len(pos) + session_rows - 1) // session_rows
                for s0 in range(0, len(pos), session_rows):
                    s1 = min(s0 + session_rows, len(pos))
                    tb = time.time()
                    with gpu_session(poll_s=0.1):
                        try:
                            torch.cuda.empty_cache()
                            for b0 in range(s0, s1, chunk_rows):
                                b1 = min(b0 + chunk_rows, s1)
                                r = compact_eocf(sub_sim[b0:b1], bank_bin, seed=seed, **ekw)
                                P_post = apply_post_np(r["final"], post)
                                u8_out[b0:b1] = np.clip(np.round(P_post * 255.0), 0, 255).astype(np.uint8)
                            torch.cuda.empty_cache()
                        finally:
                            torch.cuda.empty_cache()
                    dtb = time.time() - tb
                    print(f"  [{name} f{fold} {mouse}] session rows {s0}:{s1} took {dtb:.1f}s (session {s0//session_rows+1}/{nsess})", flush=True)
                dt_e = time.time() - t_e
                cand_sc = score_u8_chunked(u8_out, gt, session_pairs=128)
                np.save(u8_fp, u8_out)
                np.save(sc_fp, cand_sc)
                print(f"  [{name} f{fold} {mouse}] EOCF total {dt_e:.1f}s, cand OCF={cand_sc.mean():.4f}, base OCF={base_sc_sub.mean():.4f}", flush=True)

            diff = cand_sc - base_sc_sub
            all_diffs.append(diff)
            per_part[f"f{fold}_{mouse}"] = {
                "n": int(len(diff)),
                "base": round(float(base_sc_sub.mean()), 4),
                "cand": round(float(cand_sc.mean()), 4),
                "delta": round(float(diff.mean()), 4),
                "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4),
            }

    d = np.concatenate(all_diffs)
    n = len(d)
    mean_d = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    res = {
        "name": name,
        "split": split_name,
        "n_pairs": n,
        "delta_ocf": round(mean_d, 4),
        "se": round(se, 4),
        "ci95_lo": round(mean_d - 1.96 * se, 4),
        "ci95_hi": round(mean_d + 1.96 * se, 4),
        "t_stat": round(mean_d / max(se, 1e-9), 3),
        "win_frac": round(float(np.mean(d > 0)), 4),
        "std_diff": round(float(d.std(ddof=1)), 4),
        "parts": per_part,
        "wall_sec": round(time.time() - t_start, 1),
        "cand": cand,
    }
    log_fp = CACHE_DIR / "subset_results.jsonl"
    with log_fp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"[RESULT {name} | {split_name}] ΔOCF = {mean_d:+.4f} ± {1.96*se:.4f} (95% CI), SE={se:.4f}, t={res['t_stat']}, win%={res['win_frac']*100:.1f}%, wall={res['wall_sec']}s", flush=True)
    for k, v in per_part.items():
        print(f"    {k}: base={v['base']:.4f} cand={v['cand']:.4f} Δ={v['delta']:+.4f}±{1.96*v['se']:.4f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["init", "eval"])
    ap.add_argument("--name", default="cand")
    ap.add_argument("--cand-json", default=None, help="JSON file or inline JSON dict string for candidate spec")
    ap.add_argument("--split", default="scr0")
    ap.add_argument("--chunk-rows", type=int, default=16)
    ap.add_argument("--session-rows", type=int, default=32)
    ap.add_argument("--no-reuse", action="store_true")
    args = ap.parse_args()

    if args.mode == "init":
        init_baseline()
    else:
        cand = {}
        if args.cand_json:
            p = Path(args.cand_json)
            cand = json.loads(p.read_text(encoding="utf-8") if p.exists() else args.cand_json)
        eval_candidate(args.name, cand, split_name=args.split, chunk_rows=args.chunk_rows, reuse=not args.no_reuse, session_rows=args.session_rows)


if __name__ == "__main__":
    main()
