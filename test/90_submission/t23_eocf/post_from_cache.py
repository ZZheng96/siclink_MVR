"""Score cached EOCF P_opt with stronger post-processing on Dev-A (no EOCF recompute)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\WORK\siclink")
sys.path.insert(0, str(HERE))
from t23_fast_subset import load_bank, score_gray_exact, post_u8, CACHE_DIR


def main():
    bank = load_bank()
    # T3 Dev-A: 4 folds x 128 rows
    t3_folds = [("mice1", 1), ("mice1", 3), ("mice2", 2), ("mice2", 4)]
    t3_idx = np.concatenate([np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128] for fi in range(4)])
    import t3_boost_lib as L  # noqa  (path appended in t23_fast_subset)
    sys.path.append(r"D:\data\siclink\work")
    import t3_boost_lib as L
    dec = L.Decoder(o_mat_path=r"D:\data\siclink\work\cache\ocf_t3boost_hybrid_2748.npy")
    b3 = []
    for k in t3_folds:
        ll = np.load(rf"E:\siclink_work\order_recon\ll_oof_char_{k[0]}_s{k[1]}.npy")
        b3.append(dec.decode_list([ll], "mbrsk_t0.65")[0][:0])  # placeholder replaced below
    b3 = []
    for fi, k in enumerate(t3_folds):
        ll = np.load(rf"E:\siclink_work\order_recon\ll_oof_char_{k[0]}_s{k[1]}.npy")
        idx = np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128]
        b3.append(dec.decode_list([ll], "mbrsk_t0.65")[0][idx])
    base3_sc = score_gray_exact(bank[np.concatenate(b3)], t3_idx, bank)
    print(f"T3 base on Dev-A: {base3_sc.mean():.4f}", flush=True)

    for tag in ("t3_sk_T1_mc8_m64", "t3_sk_T2_mc8_m64"):
        P = np.concatenate([np.load(CACHE_DIR / f"{tag}__{c0}_{min(c0+64,512)}.npy") for c0 in range(0, 512, 64)], axis=0)
        for pk in ("pow1.6_g1.12", "pow2.0_g1.2", "qbin0.88", "qbin0.91", "qbin0.94", "pow3_g1.3"):
            u8 = custom_post(P, pk)
            sc = score_gray_exact(u8, t3_idx, bank)
            d = sc - base3_sc
            print(f"  {tag} {pk:14s}: OCF={sc.mean():.3f} diff={d.mean():+.3f}±{d.std(ddof=1)/np.sqrt(len(d)):.3f}", flush=True)

    # T2 Dev-A
    t2_folds = [("mice1", 3), ("mice1", 4), ("mice2", 3), ("mice2", 4)]
    t2_idx = np.concatenate([np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128] for fi in range(4)])
    from screen_phase1 import build_t2_oof_lls
    from fusion_pipeline import blend_ll
    raw_t2_cal, _ = build_t2_oof_lls((3, 4))
    b2 = []
    for fi, k in enumerate(t2_folds):
        # baseline sk_t0.5 argmax on same ll
        ll = build_t2_oof_lls.__globals__ and None
    # faster: rebuild ll once
    from fusion_pipeline import load_t2_sources, calibrate_sources_ll, blend_ll
    raw = load_t2_sources(); raw.pop("bowen", None)
    from pack_v6_fusion import add_v6_milestone_sources
    add_v6_milestone_sources(raw, None)
    cal = calibrate_sources_ll(raw, folds=(3, 4))
    w_pair = [("v6_full8_noa2_mg49", 0.6), ("nc_ans_t10", 0.2), ("nc_pow_t10", 0.2)]
    b2 = []
    for fi, k in enumerate(t2_folds):
        ll = blend_ll(cal, w_pair, k[0], "oof", k[1])
        idx = np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128]
        b2.append(ll.argmax(1)[idx])  # note sk_t0.5 differs slightly from argmax; compute exact sk below
    import torch
    from gpu_lock import gpu_session
    b2 = []
    for fi, k in enumerate(t2_folds):
        ll = blend_ll(cal, w_pair, k[0], "oof", k[1])
        idx = np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128]
        with gpu_session(poll_s=0.15, verbose=False):
            Lg = torch.as_tensor(ll[None], device="cuda:0") / 0.5
            lu = torch.zeros((1, 2748), device="cuda:0"); lv = torch.zeros((1, 2748), device="cuda:0")
            for _ in range(40):
                lu = -torch.logsumexp(Lg + lv[:, None, :], dim=2)
                lv = -torch.logsumexp(Lg + lu[:, :, None], dim=1)
            p = (Lg + lu[:, :, None] + lv[:, None, :])[0].argmax(1).cpu().numpy()
            torch.cuda.empty_cache()
        b2.append(p[idx])
    base2_sc = score_gray_exact(bank[np.concatenate(b2)], t2_idx, bank)
    print(f"T2 base (sk_t0.5) on Dev-A: {base2_sc.mean():.4f}", flush=True)
    for tag in ("t2_sk_T0.6_mc8_m48", "t2_sk_T1_mc8_m48"):
        P = np.concatenate([np.load(CACHE_DIR / f"{tag}__{c0}_{min(c0+64,512)}.npy") for c0 in range(0, 512, 64)], axis=0)
        for pk in ("pow1.6_g1.12", "pow2.0_g1.2", "qbin0.88", "qbin0.91", "qbin0.94", "pow3_g1.3"):
            u8 = custom_post(P, pk)
            sc = score_gray_exact(u8, t2_idx, bank)
            d = sc - base2_sc
            print(f"  {tag} {pk:14s}: OCF={sc.mean():.3f} diff={d.mean():+.3f}±{d.std(ddof=1)/np.sqrt(len(d)):.3f}", flush=True)


def custom_post(P, pk):
    x = np.clip(P, 0, 1).astype(np.float32)
    if pk.startswith("pow"):
        e = float(pk.split("_")[0][3:])
        g = float(pk.split("_g")[1])
        y = np.clip((x ** e) * g, 0, 1)
    elif pk.startswith("qbin"):
        q = float(pk[4:])
        thr = np.quantile(x.reshape(len(x), -1), q, axis=1).reshape(-1, 1, 1)
        y = (x > thr).astype(np.float32)
    else:
        return post_u8(x, pk)
    return (np.round(np.clip(y, 0, 1) * 255.0) / 255.0).astype(np.float32)


if __name__ == "__main__":
    main()
