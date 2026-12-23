"""Surgical 35-second Task 1 diagnostic:
1. Macroscopic eye-position shift (-8..8 px) per (mouse, session) using scale-invariant top1-top2 gap!
2. Clean pool test: T0 (300) + T3 (1,321) = 1,621 chars with cal=False + optimal shift -> check T0 hits & blind mice1<->mice2 agreement on extra 40!
"""
import numpy as np
import torch
from siclink_core import CACHE_DIR, load_mouse_test_blocks, load_mouse_train_tensors, sinkhorn_log
from v1_encoder import build_image_inputs, predict_encoder_tta
from prod_common import PROD_DIR, load_scorer, load_v1_checkpoint, preprocess_train_and_test_same_session

device = "cuda:0"
pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
pool_chars = [str(c) for c in pool["chars"]]
pool_tiers = pool["tiers"]
pool_imgs = pool["images"]

# Subset: T0 (300) + T3 (1,321) + T1 (452) = 2,073 chars (fast to test!)
sub_idx = np.where(np.isin(pool_tiers, [0, 1, 3]))[0]
sub_chars = [pool_chars[i] for i in sub_idx]
sub_tiers = pool_tiers[sub_idx]
sub_imgs = pool_imgs[sub_idx]
t0_mask = (sub_tiers == 0)
t3_mask = (sub_tiers == 3)
print(f"Sub-pool: total={len(sub_idx)} (T0={t0_mask.sum()}, T1={(sub_tiers==1).sum()}, T3={t3_mask.sum()})", flush=True)

img_t0 = build_image_inputs(sub_imgs[t0_mask], use_gabor=True, gabor_scales=2)
img_sub = build_image_inputs(sub_imgs, use_gabor=True, gabor_scales=2)

mass_by_mouse = {}
raw_max_by_mouse = {}

for mouse in ["mice1", "mice2"]:
    vdir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
    sc_t1, _ = load_scorer(vdir / "calib_t1.npz")
    ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    D = U * ev_tr.shape[-1]
    te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
    models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(3)]
    print(f"\n=== {mouse.upper()} SHIFT SCAN (-8..8) & CLEAN DISCOVERY ===", flush=True)

    mass_m = np.zeros(len(sub_idx), dtype=np.float64)
    raw_hits = np.zeros(len(sub_idx), dtype=np.float64)
    for s in range(4):
        _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True)
        Y_tr_s = Y_te.reshape(340, 20, D)
        Ym = Y_tr_s.mean(axis=1)
        V_blk = sc_t1.estimate_trial_var_from_block(Y_tr_s)

        # Scan shift in -8..8 (step 1) on T0 using 1 seed (fast!)
        best = []
        for dy in range(-8, 9):
            for dx in range(-8, 9):
                mu_sh = predict_encoder_tta(models[0], img_t0, sess_idx=s, tta_shifts=False, global_shift=(dy, dx), device=device)
                ll_sh = sc_t1.score_ll(Ym, mu_sh, V_query=V_blk, n_trials=20.0, use_calibration=False)
                s_sh = np.sort(ll_sh, axis=1)
                gap = float((s_sh[:, -1] - s_sh[:, -2]).mean())
                best.append((gap, dy, dx, float(s_sh[:, -1].mean())))
        best.sort(reverse=True)
        g00 = [x for x in best if x[1] == 0 and x[2] == 0][0]
        sh = (best[0][1], best[0][2]) if best[0][0] > g00[0] + 0.5 else (0, 0)
        print(f"  [{mouse} s{s+1}] (0,0): gap={g00[0]:.2f} | BEST={best[0][1:3]} gap={best[0][0]:.2f} | top3={[b[1:3] for b in best[:3]]} -> chosen={sh}", flush=True)

        # Score ALL 2,073 sub-pool glyphs with 3 seeds + TTA + chosen shift + cal=False!
        mu_sub = sum(predict_encoder_tta(m, img_sub, sess_idx=s, tta_shifts=True, global_shift=sh, device=device) for m in models) / len(models)
        ll_sub = sc_t1.score_ll(Ym, mu_sub, V_query=V_blk, n_trials=20.0, use_calibration=False)
        # Check raw argmax hits & rectangular Sinkhorn at sharp temp (T=2.5 on uncalibrated LL!)
        argm = ll_sub.argmax(axis=1)
        for c in argm:
            raw_hits[c] += 1.0
        P_r = sinkhorn_log(ll_sub, temp=2.5, n_iters=40, device=device)
        mass_m += P_r.sum(axis=0)
        print(f"    -> Raw argmax: T0={np.isin(argm, np.where(t0_mask)[0]).sum()}/340, T1={np.isin(argm, np.where(sub_tiers==1)[0]).sum()}, T3={np.isin(argm, np.where(t3_mask)[0]).sum()} | "
              f"RectSink(T=2.5) T0_mass={P_r[:, t0_mask].sum():.1f}/300, T1={P_r[:, sub_tiers==1].sum():.1f}, T3={P_r[:, t3_mask].sum():.1f} | maxP={P_r.max(1).mean():.3f}", flush=True)

    mass_by_mouse[mouse] = mass_m
    raw_max_by_mouse[mouse] = raw_hits
    for m in models:
        del m
    torch.cuda.empty_cache()

m1, m2 = mass_by_mouse["mice1"], mass_by_mouse["mice2"]
comb = m1 + m2
non_t0 = np.where(~t0_mask)[0]
t40_m1 = non_t0[np.argsort(-m1[non_t0])[:40]]
t40_m2 = non_t0[np.argsort(-m2[non_t0])[:40]]
ov = len(set(t40_m1.tolist()) & set(t40_m2.tolist()))
print(f"\n=== CLEAN POOL AUDIT (T0+T1+T3, N=2073, cal=False + Shift + TTA) ===")
print(f"  T0 (>2/4): m1={(m1[t0_mask]>2).sum()}/300, m2={(m2[t0_mask]>2).sum()}/300, comb(>4/8)={(comb[t0_mask]>4).sum()}/300")
print(f"  >>> EXTRA-40 BLIND CROSS-MOUSE AGREEMENT: {ov}/40 <<<")
top45 = non_t0[np.argsort(-comb[non_t0])[:45]]
for rk, i in enumerate(top45, 1):
    if rk == 41:
        print("  --- CLIFF ---")
    print(f"  #{rk:2d}: '{sub_chars[i]}' T{sub_tiers[i]} | comb={comb[i]:.3f}/8.0 (m1={m1[i]:.2f}, m2={m2[i]:.2f}) raw_hits=({int(raw_max_by_mouse['mice1'][i])},{int(raw_max_by_mouse['mice2'][i])})")
