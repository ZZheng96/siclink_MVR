import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(r"D:\WORK\siclink\test\90_submission\task4_v5")
REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from t4_subset_val import get_splits, gt_bin_for_fold, WORK
from run_t4_v5 import weighted_sim
from t4_ceiling_diag import score_u8_blocks


def main():
    t0 = time.time()
    splits = get_splits()
    B = {"fwdvar_rcw10_aux_llw_dn192_a15": 0.35, "fwdvar_fg_llw_a15": 0.35, "mlpkt_rcw10_v1": 0.3}
    bank_u8 = (np.load(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz", allow_pickle=False)["images"] >= 128).astype(np.uint8) * 255
    KMAX = 64

    for split_name in ("scr01", "hold01"):
        for fold_s, pos_list in splits[split_name].items():
            fold = int(fold_s)
            pos = np.asarray(pos_list, dtype=int)
            gt = gt_bin_for_fold(fold, pos)
            for mouse in ("mice1", "mice2"):
                g_fp = WORK / f"ceiling_G_{split_name}_f{fold}_{mouse}.npy"
                tk_fp = WORK / f"ceiling_tk_{split_name}_f{fold}_{mouse}.npy"
                if g_fp.exists() and tk_fp.exists():
                    print(f"exists {g_fp.name}, skip", flush=True)
                    continue
                sdir = WORK / f"sims_fold{fold}"
                smap = {k: np.load(sdir / f"{mouse}__{k}.npy") for k in B}
                fused = weighted_sim(smap, B, row_std_out=True)
                sub_sim = fused[pos]
                topk = np.argsort(-sub_sim, axis=1)[:, :KMAX]
                cand_imgs = bank_u8[topk.reshape(-1)]
                gt_rep = np.repeat(gt, KMAX, axis=0)
                G = score_u8_blocks(cand_imgs, gt_rep, block=512)
                G = G.reshape(len(pos), KMAX)
                np.save(g_fp, G)
                np.save(tk_fp, topk)
                print(f"saved {split_name} f{fold} {mouse} ({time.time()-t0:.0f}s), mean G[:,0]={G[:,0].mean():.3f}, oracle@24={G[:,:24].max(1).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
