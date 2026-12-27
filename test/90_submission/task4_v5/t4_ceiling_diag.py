"""Ceiling diagnostic on scr0 subset (256 queries): EOCF vs top1 bank vs oracle@K single bank glyph."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(r"D:\WORK\siclink\test\90_submission\task4_v5")
REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from t4_subset_val import get_splits, gt_bin_for_fold, build_candidate_sim, CACHE_DIR, WORK
from run_t4_v5 import weighted_sim
from compact_eocf import official_score_u8_np  # noqa: F401


def score_u8_blocks(p_u8: np.ndarray, t_bin: np.ndarray, block: int = 512) -> np.ndarray:
    from gpu_lock import gpu_session
    from src.ocf.score import score
    import torch

    n = len(p_u8)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, block):
        e = min(s + block, n)
        with gpu_session(poll_s=0.1):
            try:
                torch.cuda.empty_cache()
                out[s:e] = score(p_u8[s:e].astype(np.float32) / 255.0, t_bin[s:e], device="cuda:0", batch_size=256)
                torch.cuda.empty_cache()
            finally:
                torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    splits = get_splits()["scr0"]
    B = {"fwdvar_rcw10_aux_llw_dn192_a15": 0.35, "fwdvar_fg_llw_a15": 0.35, "mlpkt_rcw10_v1": 0.3}
    bank_u8 = (np.load(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz", allow_pickle=False)["images"] >= 128).astype(np.uint8) * 255

    KMAX = 64
    for fold_s, pos_list in splits.items():
        fold = int(fold_s)
        pos = np.asarray(pos_list, dtype=int)
        gt = gt_bin_for_fold(fold, pos)
        for mouse in ("mice1", "mice2"):
            sdir = WORK / f"sims_fold{fint(fold)}"
            smap = {k: np.load(sdir / f"{mouse}__{k}.npy") for k in B}
            fused = weighted_sim(smap, B, row_std_out=True)
            sub_sim = fused[pos]
            topk = np.argsort(-sub_sim, axis=1)[:, :KMAX]  # (N, 64) bank indices

            base_sc = np.load(CACHE_DIR / f"base_r3b_fold{fold}_{mouse}_scores.npy")[pos]
            n = len(pos)
            # Build pair arrays: (n * KMAX)
            cand_imgs = bank_u8[topk.reshape(-1)]
            gt_rep = np.repeat(gt, KMAX, axis=0)
            G = score_u8_blocks(cand_imgs, gt_rep, block=512).reshape(n, KMAX)

            row = {
                "eocf_r3b": round(float(base_sc.mean()), 4),
                "bank_top1": round(float(G[:, 0].mean()), 4),
                "eocf_minus_top1": round(float(base_sc.mean() - G[:, 0].mean()), 4),
                "oracle_at1": round(float(G[:, :1].max(1).mean()), 4),
                "oracle_at4": round(float(G[:, :4].max(1).mean()), 4),
                "oracle_at8": round(float(G[:, :8].max(1).mean()), 4),
                "oracle_at24": round(float(G[:, :24].max(1).mean()), 4),
                "oracle_at64": round(float(G[:, :64].max(1).mean()), 4),
                "oracle_at64_minus_eocf": round(float(G[:, :64].max(1).mean() - base_sc.mean()), 4),
                "best_rank_of_gt_ocf_mean": round(float((G > G.max(1, keepdims=True) * 0.999).argmax(1).mean()), 2),
            }
            np.save(WORK / f"ceiling_diag_G_f{fold}_{mouse}.npy", G)
            np.save(WORK / f"ceiling_diag_topk_f{fold}_{mouse}.npy", topk)
            print(f"[f{fold} {mouse}] ({time.time()-t0:.0f}s) {row}", flush=True)


def fint(x):
    return int(x)


if __name__ == "__main__":
    main()
