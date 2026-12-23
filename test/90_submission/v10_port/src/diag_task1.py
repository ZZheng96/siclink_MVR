"""30-second surgical diagnostic of Task 1 test blocks: split-half SNR, z-score mode, calibration, shift, and pool mass."""
import numpy as np
import torch
from siclink_core import CACHE_DIR, RAW_DIR, load_mouse_test_blocks, load_mouse_train_tensors, load_train_pictures, sinkhorn_log
from v1_encoder import build_image_inputs, predict_encoder_tta
from prod_common import PROD_DIR, load_scorer, load_v1_checkpoint, preprocess_train_and_test_same_session

# 1. Check raw npz structure and split-half reliability of test/task1!
for mouse in ["mice1", "mice2"]:
    d = np.load(RAW_DIR / f"test/task1/{mouse}/session1.npz", allow_pickle=False)
    gp = d["group_ptr"]
    print(f"[{mouse} T1 s1] keys={list(d.keys())}, group_ptr[:5]={gp[:5]}, diffs={np.unique(np.diff(gp))}", flush=True)
    blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
    for s in range(4):
        ev = blks[s]["ev"]  # (340, 20, U, B)
        h1 = ev[:, :10].mean(axis=1).reshape(340, -1)
        h2 = ev[:, 10:].mean(axis=1).reshape(340, -1)
        h1 -= h1.mean(axis=0, keepdims=True); h2 -= h2.mean(axis=0, keepdims=True)
        r_sh = np.sum(h1 * h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-8)
        e1 = ev[:, 0::2].mean(axis=1).reshape(340, -1)
        e2 = ev[:, 1::2].mean(axis=1).reshape(340, -1)
        e1 -= e1.mean(axis=0, keepdims=True); e2 -= e2.mean(axis=0, keepdims=True)
        r_eo = np.sum(e1 * e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
        print(f"  {mouse} T1 s{s+1}: first10-vs-last10 r={r_sh:.4f} | even-vs-odd r={r_eo:.4f} | ev_mean={ev.mean():.4f} ev_std={ev.std():.4f}", flush=True)

# 2. Check zscore_own vs zscore_train AND calibration AND global shift on mice1 s1/s2 & mice2 s1/s2!
pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
t0_imgs = pool["images"][:300]
pics_tr, _ = load_train_pictures()
img_t0 = build_image_inputs(t0_imgs, use_gabor=True, gabor_scales=2)
img_tr = build_image_inputs(pics_tr[:300], use_gabor=True, gabor_scales=2)

for mouse in ["mice1", "mice2"]:
    vdir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
    sc_t1, _ = load_scorer(vdir / "calib_t1.npz")
    ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    D = U * ev_tr.shape[-1]
    te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
    models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device="cuda:0") for sd in range(3)]
    print(f"\n=== {mouse.upper()} T1 DIAGNOSTIC ===", flush=True)
    for s in [0, 1]:
        mu_t0 = sum(predict_encoder_tta(m, img_t0, sess_idx=s, tta_shifts=True, device="cuda:0") for m in models) / len(models)
        mu_tr = sum(predict_encoder_tta(m, img_tr, sess_idx=s, tta_shifts=True, device="cuda:0") for m in models) / len(models)
        for z_by_tr in [True, False]:
            _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=z_by_tr)
            Y_tr_s = Y_te.reshape(340, 20, D)
            V_blk = sc_t1.estimate_trial_var_from_block(Y_tr_s)
            Ym = Y_tr_s.mean(axis=1)
            for use_cal in [True, False]:
                ll_t0 = sc_t1.score_ll(Ym, mu_t0, V_query=V_blk, n_trials=20.0, kappa=0.5, use_calibration=use_cal)
                ll_tr = sc_t1.score_ll(Ym, mu_tr, V_query=V_blk, n_trials=20.0, kappa=0.5, use_calibration=use_cal)
                s_t0 = np.sort(ll_t0, axis=1)
                gap_t0 = (s_t0[:, -1] - s_t0[:, -2]).mean()
                s_tr = np.sort(ll_tr, axis=1)
                gap_tr = (s_tr[:, -1] - s_tr[:, -2]).mean()
                # Check rectangular Sinkhorn on T0 (300) + Tr300 (300) = 600 -> how many go to T0?!
                ll_600 = np.concatenate([ll_t0, ll_tr], axis=1)
                P600 = sinkhorn_log(ll_600, temp=1.5, n_iters=30, device="cuda:0")
                print(f"  [{mouse} s{s+1} zTr={str(z_by_tr):5s} cal={str(use_cal):5s}] maxLL(T0)={s_t0[:,-1].mean():7.1f} gap={gap_t0:5.1f} | "
                      f"maxLL(Tr300)={s_tr[:,-1].mean():7.1f} gap={gap_tr:5.1f} | n_t0>tr={(s_t0[:,-1]>s_tr[:,-1]).sum():3d}/340 | "
                      f"Sink600 T0_mass={P600[:,:300].sum():5.1f}/300", flush=True)
        # Global shift check!
        _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
        Ym = Y_te.reshape(340, 20, D).mean(axis=1)
        V_blk = sc_t1.estimate_trial_var_from_block(Y_te.reshape(340, 20, D))
        sh_res = []
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                mu_sh = predict_encoder_tta(models[0], img_t0, sess_idx=s, tta_shifts=False, global_shift=(dy, dx), device="cuda:0")
                ll_sh = sc_t1.score_ll(Ym, mu_sh, V_query=V_blk, n_trials=20.0, kappa=0.5, use_calibration=True)
                s_sh = np.sort(ll_sh, axis=1)
                sh_res.append(((s_sh[:, -1] - s_sh[:, -2]).mean(), dy, dx, s_sh[:, -1].mean()))
        sh_res.sort(reverse=True)
        print(f"  [{mouse} s{s+1}] Top-3 shifts: {[(dy, dx, round(float(g), 2), round(float(mx), 1)) for g, dy, dx, mx in sh_res[:3]]}", flush=True)
    for m in models:
        del m
    torch.cuda.empty_cache()
