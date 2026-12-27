from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(r"D:\WORK\siclink\test\90_submission\t23_eocf")
REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src"))
from src.ocf.score import score
from gpu_lock import gpu_session
from fast_metric import SurrogateScorer


def main():
    with np.load(REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset" / "train" / "pictures.npz") as z:
        bank = (z["images"] >= 128).astype(np.float32)
    ll = np.load(r"E:\siclink_work\order_recon\ll_oof_char_mice1_s1.npy").astype(np.float32)
    gt = np.arange(2748)

    # Generate diverse test predictions: argmax at various temps, top-k weighted means sharpened various ways
    preds = []
    names = []
    preds.append(bank[ll.argmax(1)]); names.append("argmax")
    for tau in (0.5, 1.0, 2.0):
        z = (ll - ll.max(1, keepdims=True)) / tau
        P = np.exp(z)
        P /= P.sum(1, keepdims=True)
        pm = (P @ bank.reshape(len(bank), -1)).reshape(-1, 64, 64).astype(np.float32)
        for exp in (1.0, 1.6, 2.5, 4.0):
            x = pm / np.maximum(pm.max((1, 2), keepdims=True), 1e-6)
            y = np.clip(x ** exp, 0, 1)
            u8 = np.round(y * 255.0) / 255.0
            preds.append(u8); names.append(f"pm_t{tau}_e{exp}")

    sur_sc = np.empty((len(preds), 2748), dtype=np.float64)
    off_sc = np.empty((len(preds), 2748), dtype=np.float64)
    with gpu_session(poll_s=0.15):
        ss = SurrogateScorer(bank)
        for i, pr in enumerate(preds):
            sur_sc[i] = ss.score_gray(pr, gt)
    print("Surrogate computed.", flush=True)
    # Official exact score in small chunks per gpu_session
    for i, pr in enumerate(preds):
        for s in range(0, 2748, 512):
            e = min(s + 512, 2748)
            with gpu_session(poll_s=0.15, verbose=False):
                import torch
                off_sc[i, s:e] = score(pr[s:e], bank[gt[s:e]], device="cuda:0", batch_size=e - s)
                torch.cuda.empty_cache()
        corr = np.corrcoef(sur_sc[i], off_sc[i])[0, 1]
        # per-row differences from first (argmax) and official diff
        print(f"{names[i]:14s}: sur={sur_sc[i].mean():.3f} off={off_sc[i].mean():.3f} row_corr={corr:.4f} d_off_vs_argmax={off_sc[i].mean()-off_sc[0].mean():+.3f} d_sur_vs_argmax={sur_sc[i].mean()-sur_sc[0].mean():+.3f}", flush=True)

    # Delta correlation across all rows (surrogate delta vs official delta relative to argmax)
    d_sur = (sur_sc[1:] - sur_sc[:1]).ravel()
    d_off = (off_sc[1:] - off_sc[:1]).ravel()
    print(f"Overall row-delta correlation vs argmax: {np.corrcoef(d_sur, d_off)[0,1]:.4f}; config-mean delta corr: {np.corrcoef(d_sur.reshape(len(preds)-1,2748).mean(1), d_off.reshape(len(preds)-1,2748).mean(1))[0,1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
