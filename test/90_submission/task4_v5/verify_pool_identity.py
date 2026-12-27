import numpy as np
from pathlib import Path

CACHE = Path(r"D:\data\siclink\work\cache")
DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")

l1 = np.load(CACHE / "level1_3500_rendered.npz", allow_pickle=False)
print("level1 keys:", l1.files)
l1_chars = [str(c) for c in l1["chars"]]
l1_imgs = l1["images"]
t2l = l1["train_to_l1"]
u300_idx = l1["unseen_300_l1_idx"]

pics = np.load(DATA / "train" / "pictures.npz", allow_pickle=False)["images"]
match_t2l = np.mean([np.array_equal(pics[p], l1_imgs[t2l[p]]) for p in range(2748)])
print(f"pictures[p] == l1_imgs[train_to_l1[p]] exact pixel match: {match_t2l:.4f}")

# Build map from l1 char index -> bank row (for chars in bank)
zb = np.load(CACHE / "cjk_broad_unseen_pool.npz", allow_pickle=False)
b_chars = [str(c) for c in zb["chars"]]
b_imgs = zb["images"]
b_row_of_char = {c: i for i, c in enumerate(b_chars)}

# Check bank[0:300] vs l1_imgs[u300_idx]
exact_b0 = sum(np.array_equal(b_imgs[i], l1_imgs[u300_idx[i]]) for i in range(300))
bin_b0 = sum(np.array_equal(b_imgs[i] >= 128, l1_imgs[u300_idx[i]] >= 128) for i in range(300))
print(f"bank[0:300] exact u8 match to l1_imgs[u300]: {exact_b0}/300, binary match: {bin_b0}/300")

# How many of 2748 train chars are in bank? (Should be 0 by design)
train_chars = [l1_chars[t2l[p]] for p in range(2748)]
in_bank = sum(c in b_row_of_char for c in train_chars)
print(f"train chars present in bank chars: {in_bank}/2748")

# Now what IS the GT bank row for fold CV in previous scripts? Check diag_v5b.py or run_t4_v5.py GT mapping!
# If train chars are NOT in bank, then CV GT character is NOT in the 18,860 bank!
# Let's check OCF of pictures[f0] vs its top-sim bank image (we already have u8 predictions for r3b CV!)
# What was the mean OCF when predicting ONLY top-1 bank image (pure binary glyph from bank)?
import sys
sys.path.insert(0, str(Path(r"D:\WORK\siclink")))
from src.ocf.score import score
from gpu_lock import gpu_session
sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")

gt_bin = (pics >= 128).astype(np.float32)
bank_bin = (b_imgs >= 128).astype(np.float32)
f0 = np.random.default_rng(2026).permutation(2748)[:550]

for m in ("mice1", "mice2"):
    s1 = np.load(rf"E:\siclink_work\task4_v5\sims_fold0\{m}__fwdvar_rcw10_aux_llw_dn192_a15.npy")
    s2 = np.load(rf"E:\siclink_work\task4_v5\sims_fold0\{m}__fwdvar_fg_llw_a15.npy")
    s3 = np.load(rf"E:\siclink_work\task4_v5\sims_fold0\{m}__mlpkt_rcw10_v1.npy")
    rs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)
    f = rs(0.35 * rs(s1) + 0.35 * rs(s2) + 0.3 * rs(s3))
    top1_img = bank_bin[f[:200].argmax(1)]
    # Oracle best bank image among top-64 sim candidates by actual OCF on CPU? Too slow on CPU.
    # Check mean IoU of top1 bank image with GT picture:
    gt_sub = gt_bin[f0[:200]].reshape(200, -1)
    t1_flat = top1_img.reshape(200, -1)
    iou = (t1_flat * gt_sub).sum(1) / np.maximum(1.0, t1_flat.sum(1) + gt_sub.sum(1) - (t1_flat * gt_sub).sum(1))
    print(f"{m}: top1 bank glyph raw IoU with GT picture mean={iou.mean():.4f} (random pair baseline ~0.09)")

# Also compute OCF between r3b u8 prediction and its nearest training picture (is r3b outputting a training char or a bank char?)
u8 = np.load(r"E:\siclink_work\task4_v5\cv_r3b_fold0\cv_fold0_mice1_u8.npy")[:200]
pred_bin = (u8 >= 128).astype(np.float32).reshape(200, -1)
gt_all = gt_bin.reshape(2748, -1)
# cosine similarity to training pics
pcos = (pred_bin @ gt_all.T) / (np.linalg.norm(pred_bin, axis=1, keepdims=True) * np.linalg.norm(gt_all, axis=1)[None, :] + 1e-8)
nn_train = pcos.argmax(1)
print(f"r3b output cosine to GT train picture mean={pcos[np.arange(200), np.random.default_rng(0).integers(0,2748,200)].mean():.3f} (rand) vs max-cos over all 2748 train pics mean={pcos.max(1).mean():.3f}; frac nn_train == fold0[:200]={np.mean(nn_train == f0[:200]):.3f}")
