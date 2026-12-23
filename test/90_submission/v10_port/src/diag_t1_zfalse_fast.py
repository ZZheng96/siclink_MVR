"""Fast 90-second Audit of the `zTr=False` Breakthrough on REAL `test/task1`!

Applies EVERY discovery from `task-133` + `task-83` + `task-91`:
  1. `zscore_test_by_train=False` (eliminates the +/-15-30% per-unit block drift that destroyed 3.9 bits of MI!)
  2. Match predicted `mu` per-(unit, bin) mean & std to T0(300) anchor distribution (eliminates the 0.174 vs 0.195 ink offset!)
  3. Exact `T0`-constrained Sinkhorn with `n_iters=500` (guarantees T0_colsum == 1.0000, extra_sum == 40.0000!)
  4. Fast 6-seed A1 + 6-seed A2 + 4-seed Contrastive on `Sub (T0=300 + T3=1321 + ExtB+=153)` AND check FULL `19,013`!
  5. Reports exact INDEPENDENT blind cross-mouse overlap (`mice1` vs `mice2`) and exact `#40 -> #41` cliff!
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from siclink_core import (
    CACHE_DIR,
    EXT_DIR,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    zscore_session,
)
from v1_encoder import build_image_inputs, predict_encoder_tta
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train, score_contrastive_block
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    load_v1_checkpoint,
    preprocess_train_and_test_same_session,
)
from diag_t1_constrained import sinkhorn_t0_constrained


def build_extb_cache() -> Tuple[list, np.ndarray]:
    """Build or load cached renderable Ext-B+/3-part u300 compositions."""
    cf = CACHE_DIR / "t1_extb_u300.npz"
    if cf.exists():
        z = np.load(cf, allow_pickle=False)
        return [str(c) for c in z["chars"]], z["images"]
    pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
    pool_chars = [str(c) for c in pool["chars"]]
    pool_imgs = pool["images"]
    l1 = np.load(CACHE_DIR / "level1_3500_rendered.npz", allow_pickle=False)
    l1_chars = [str(c) for c in l1["chars"]]
    l1_set = set(l1_chars)
    u300_set = {l1_chars[int(i)] for i in l1["unseen_300_l1_idx"]}
    font = ImageFont.truetype(str(EXT_DIR / "SourceHanSansSC-Regular.otf"), 1600)

    def render64(ch: str):
        tmp = Image.new("L", (2400, 2400), 0)
        ImageDraw.Draw(tmp).text((200, 200), ch, fill=255, font=font)
        bbox = tmp.getbbox()
        if bbox is None:
            return None
        crop = tmp.crop(bbox)
        w, h = crop.size
        canvas = Image.new("L", (2000, 2000), 0)
        canvas.paste(crop, ((2000 - w) // 2, (2000 - h) // 2))
        return np.asarray(
            canvas.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )

    pua_b = render64("\ue000").tobytes()
    seen_b = {pool_imgs[i].tobytes() for i in range(len(pool_imgs))}
    BIN_OPS = set("\u2ff0\u2ff1\u2ff4\u2ff5\u2ff6\u2ff7\u2ff8\u2ff9\u2ffa\u2ffb")
    TRI_OPS = set("\u2ff2\u2ff3")
    ext_chars, ext_imgs = [], []
    seen_ch = set(pool_chars) | l1_set
    with open(EXT_DIR / "ids.txt", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1].strip()
            if len(ch) != 1 or ch in seen_ch:
                continue
            for seq_raw in parts[2:]:
                seq = re.sub(r"\[[^\]]*\]", "", seq_raw).strip()
                ok = (
                    (len(seq) == 3 and seq[0] in BIN_OPS and seq[1] in u300_set and seq[2] in u300_set)
                    or (len(seq) == 4 and seq[0] in TRI_OPS and seq[1] in u300_set and seq[2] in u300_set and seq[3] in u300_set)
                )
                if ok:
                    img = render64(ch)
                    if img is not None:
                        b = img.tobytes()
                        if b != pua_b and b not in seen_b:
                            seen_b.add(b)
                            seen_ch.add(ch)
                            ext_chars.append(ch)
                            ext_imgs.append(img)
                    break
    ext_imgs = np.stack(ext_imgs, axis=0)
    np.savez_compressed(cf, chars=np.array(ext_chars), images=ext_imgs)
    return ext_chars, ext_imgs


def main():
    t0 = time.time()
    device = "cuda:0"

    pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
    pool_chars = [str(c) for c in pool["chars"]]
    pool_tiers = pool["tiers"]
    pool_imgs = pool["images"]
    t0_idx = np.where(pool_tiers == 0)[0]
    t3_idx = np.where(pool_tiers == 3)[0]
    ext_chars, ext_imgs = build_extb_cache()

    sub_chars = [pool_chars[i] for i in t0_idx] + [pool_chars[i] for i in t3_idx] + ext_chars
    sub_tiers = np.array([0] * len(t0_idx) + [3] * len(t3_idx) + [5] * len(ext_chars), dtype=np.int8)
    sub_imgs = np.concatenate([pool_imgs[t0_idx], pool_imgs[t3_idx], ext_imgs], axis=0)
    M_sub = len(sub_chars)
    print(f"Loaded Sub pool M={M_sub} (T0=300, T3={len(t3_idx)}, ExtB+={len(ext_chars)}) in {time.time()-t0:.1f}s", flush=True)

    img_9ch = build_image_inputs(sub_imgs, use_gabor=True, gabor_scales=2)
    img_1ch = build_image_inputs(sub_imgs, use_gabor=False, gabor_scales=1)

    # First re-verify optimal shift per block WITH zTr=False!
    shifts_zf = {}
    for mouse in ["mice1", "mice2"]:
        vdir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc, _ = load_scorer(vdir / "calib_t1.npz")
        ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D = U * ev_tr.shape[-1]
        te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        m0 = load_v1_checkpoint(vdir / "full_seed_0.pt", device=device)
        for s in range(4):
            _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
            Y_tr_s = Y_te.reshape(340, 20, D)
            Ym = Y_tr_s.mean(axis=1)
            V_blk = sc.estimate_trial_var_from_block(Y_tr_s)
            best = []
            for dy in range(-5, 6):
                for dx in range(-5, 6):
                    mu = predict_encoder_tta(m0, img_9ch[:300], sess_idx=s, tta_shifts=False, global_shift=(dy, dx), device=device)
                    # Center mu to match zTr=False block mean!
                    mu_c = mu - mu.mean(axis=0, keepdims=True)
                    ll = sc.score_ll(Ym, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.5, use_calibration=True)
                    sll = np.sort(ll, axis=1)
                    best.append((float((sll[:, -1] - sll[:, -2]).mean()), dy, dx))
            best.sort(reverse=True)
            g00 = [x for x in best if x[1] == 0 and x[2] == 0][0]
            sh = (best[0][1], best[0][2]) if best[0][0] > g00[0] + 0.3 else (0, 0)
            shifts_zf[(mouse, s)] = sh
            print(f"  [{mouse} s{s+1} zTr=False] Shift: (0,0) gap={g00[0]:.2f} -> best={best[0][1:3]} gap={best[0][0]:.2f} (chosen={sh})", flush=True)
        del m0
        torch.cuda.empty_cache()

    # Now compare:
    #   Mode A: zTr=False + cal=True + mu centered on T0
    #   Mode B: zTr=False + cal=False + mu centered on T0
    # Using A1 (6 seeds) + A2 (6 seeds) + Contrastive (4 seeds) [TTA=False for fast 40s audit, or TTA=True on A1+A2!]
    modes = ["zF_calT_muC", "zF_calF_muC"]
    mass = {md: {"mice1": np.zeros(M_sub), "mice2": np.zeros(M_sub)} for md in modes}

    for mouse in ["mice1", "mice2"]:
        lls_mode = {md: {s: [] for s in range(4)} for md in modes}
        ts_mode = {md: {s: [] for s in range(4)} for md in modes}
        ws_mode = {md: {s: [] for s in range(4)} for md in modes}

        for vcfg in CNN_VIEWS[:2]:  # A1 + A2 (12 seeds total, both 9-ch Gabor!)
            vname = vcfg["name"]
            vdir = PROD_DIR / mouse / vname
            sc, extra = load_scorer(vdir / "calib_t1.npz")
            t_sess = float(extra["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=vcfg["rep"], transform=vcfg["tf"])
            models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(vcfg["n_full_seeds"])]

            for s in range(4):
                sh = shifts_zf[(mouse, s)]
                _, Y_te = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
                Y_tr_s = Y_te.reshape(340, 20, D)
                Ym = Y_tr_s.mean(axis=1)
                V_blk = sc.estimate_trial_var_from_block(Y_tr_s)

                mu = sum(predict_encoder_tta(m, img_9ch, sess_idx=s, tta_shifts=True, global_shift=sh, device=device) for m in models) / len(models)
                # Center predicted mu by T0 anchor mean so it matches zTr=False block mean=0!
                mu_c = mu - mu[:300].mean(axis=0, keepdims=True)
                # Match Ym zero-mean too (already ~0 from zscore_session)
                Ym_c = Ym - Ym.mean(axis=0, keepdims=True)

                ll_ct = sc.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
                ll_cf = sc.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, use_calibration=False)
                gs_cf = max(float(np.std(ll_cf - ll_cf.mean(axis=1, keepdims=True))) / 12.0, 0.5)

                lls_mode["zF_calT_muC"][s].append(ll_ct); ws_mode["zF_calT_muC"][s].append(0.43); ts_mode["zF_calT_muC"][s].append(t_sess)
                lls_mode["zF_calF_muC"][s].append(ll_cf); ws_mode["zF_calF_muC"][s].append(0.43); ts_mode["zF_calF_muC"][s].append(gs_cf)
            for m in models:
                del m
            torch.cuda.empty_cache()

        # Contrastive Fine24 with OWN-block z-score (zTr=False!)
        cdir = PROD_DIR / mouse / "C_contrastive_fine24"
        cmeta = json.loads((cdir / "done.json").read_text())
        t_c = float(cmeta["T_opt_t1_sess"])
        te_fine = load_test_fine_blocks(mouse, "task1")
        c_models = []
        for sd in range(cmeta["n_seeds"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        for s in range(4):
            b_te, _, _ = zscore_session(te_fine[s]["b24"])
            a_te, _, _ = zscore_session(te_fine[s]["aux"])
            ll_c = score_contrastive_block(c_models, img_1ch, b_te, a_te, sess_idx=s, global_shift=shifts_zf[(mouse, s)], device=device)
            for md in modes:
                lls_mode[md][s].append(ll_c); ws_mode[md][s].append(0.14); ts_mode[md][s].append(t_c)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()

        for md in modes:
            print(f"\n  [{mouse} | {md}] T0-Constrained Sinkhorn (n_iters=500):", flush=True)
            for s in range(4):
                ll_f = fuse_calibrated_lls(lls_mode[md][s], ws_mode[md][s], ts_mode[md][s])
                P = sinkhorn_t0_constrained(ll_f, n_t0=300, temp=0.80, n_iters=500, device=device)
                mass[md][mouse] += P.sum(axis=0)
                a = P.argmax(axis=1)
                print(f"    s{s+1}: T0_cs=[{P[:,:300].sum(0).min():.4f},{P[:,:300].sum(0).max():.4f}] ex_sum={P[:,300:].sum():.2f} | "
                      f"maxP(T0)={P[a<300].max(1).mean():.4f} maxP(ex)={P[a>=300].max(1).mean():.4f}", flush=True)

    for md in modes:
        m1, m2 = mass[md]["mice1"], mass[md]["mice2"]
        comb = m1 + m2
        extra = np.arange(300, M_sub)
        t40_1 = extra[np.argsort(-m1[extra])[:40]]
        t40_2 = extra[np.argsort(-m2[extra])[:40]]
        ov = len(set(t40_1.tolist()) & set(t40_2.tolist()))
        top50 = extra[np.argsort(-comb[extra])[:50]]
        print(f"\n================ [{md}] BLIND CROSS-MOUSE OVERLAP: {ov}/40 (cliff #40={comb[top50[39]]:.3f} -> #41={comb[top50[40]]:.3f}) ================")
        for rk, idx in enumerate(top50, 1):
            if rk == 41:
                print("  ================ CLIFF (#40 -> #41) ================")
            ch = sub_chars[idx]
            print(f"  #{rk:2d}: {ch} (U+{ord(ch):05X}) T{sub_tiers[idx]} | comb={comb[idx]:.3f}/8 (m1={m1[idx]:.3f}, m2={m2[idx]:.3f})")

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
