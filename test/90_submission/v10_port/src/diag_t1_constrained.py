"""Unbiased Forensic Audit of Task 1 Extra-40 Discovery via Exact T0-Constrained Sinkhorn.

Fixes TWO fatal bugs in prior prod_task1.py:
  1. Uses calibrated likelihood (`use_calibration=True`, zero Block-EM corruption!).
  2. Enforces exact marginal constraint: ALL 300 known T0 characters have column sum = 1.0
     (L_pad[N, :300] = -inf), preventing visually similar non-T0 characters from stealing T0 rows!
Tests BOTH:
  - Pool A: T0 (300) + T3 (1,321) + newly added renderable Ext-B+/3-part u300 compositions (~153)
  - Pool B: FULL 19,013 renderable CJK + Ext-B+ universe (zero assumptions!)
and checks INDEPENDENT blind cross-mouse overlap (mice1 vs mice2) + #40 -> #41 cliff!
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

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
    load_v1_checkpoint,
    preprocess_train_and_test_same_session,
)
from prod_task1 import load_test_fine_blocks


def sinkhorn_t0_constrained(
    ll: np.ndarray,
    n_t0: int = 300,
    temp: float = 1.0,
    n_iters: int = 80,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact log-domain constrained-marginal Sinkhorn:
      - All N=340 rows sum to 1.0
      - All n_t0=300 known T0 columns sum to EXACTLY 1.0 (cannot go to slack row!)
      - Extra columns [n_t0:M] sum to <= 1.0, with total assigned mass = N - n_t0 = 40.
    """
    with torch.inference_mode():
        L = torch.as_tensor(ll, dtype=torch.float64, device=device) / max(float(temp), 1e-6)
        N, M = L.shape
        L = L - L.max(dim=1, keepdim=True).values
        slack = torch.zeros((1, M), dtype=torch.float64, device=device)
        slack[0, :n_t0] = -1e9
        L_pad = torch.cat([L, slack], dim=0)
        log_r = torch.zeros(N + 1, dtype=torch.float64, device=device)
        log_r[-1] = float(np.log(float(M - N)))
        log_u = torch.zeros(N + 1, dtype=torch.float64, device=device)
        log_v = torch.zeros(M, dtype=torch.float64, device=device)
        for _ in range(n_iters):
            log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
            log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
        P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
        P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return P.cpu().numpy().astype(np.float32)


def main():
    t0 = time.time()
    device = "cuda:0"

    pool = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
    pool_chars = [str(c) for c in pool["chars"]]
    pool_tiers = pool["tiers"]
    pool_imgs = pool["images"]
    t0_idx = np.where(pool_tiers == 0)[0]
    t3_idx = np.where(pool_tiers == 3)[0]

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

    sub_chars = [pool_chars[i] for i in t0_idx] + [pool_chars[i] for i in t3_idx] + ext_chars
    sub_tiers = np.array([0] * len(t0_idx) + [3] * len(t3_idx) + [5] * len(ext_chars), dtype=np.int8)
    sub_imgs = np.concatenate([pool_imgs[t0_idx], pool_imgs[t3_idx], ext_imgs], axis=0)
    M_sub = len(sub_chars)

    full_chars = pool_chars + ext_chars
    full_tiers = np.concatenate([pool_tiers, np.full(len(ext_chars), 5, dtype=np.int8)])
    full_imgs = np.concatenate([pool_imgs, ext_imgs], axis=0)
    M_full = len(full_chars)
    print(f"Pools ready ({time.time()-t0:.1f}s): Sub={M_sub} (T0=300, T3={len(t3_idx)}, ExtB+={len(ext_chars)}) | Full={M_full}", flush=True)

    img_sub_cache = {
        (False, 1): build_image_inputs(sub_imgs, use_gabor=False, gabor_scales=1),
        (True, 1): build_image_inputs(sub_imgs, use_gabor=True, gabor_scales=1),
        (True, 2): build_image_inputs(sub_imgs, use_gabor=True, gabor_scales=2),
    }
    img_full_9ch = build_image_inputs(full_imgs, use_gabor=True, gabor_scales=2)

    shifts = {
        ("mice1", 0): (-1, -1), ("mice1", 1): (-1, 0), ("mice1", 2): (-3, 1), ("mice1", 3): (-2, 2),
        ("mice2", 0): (-1, 2),  ("mice2", 1): (0, 0),  ("mice2", 2): (-2, 1), ("mice2", 3): (-1, 2),
    }
    w_views = {
        "A1_v1pro_rc12_ansc": 0.28,
        "A2_v1pro_rc12_raw": 0.28,
        "A3_v1pro_rc12ns_ansc": 0.18,
        "A4_v1pro_bin5_ansc": 0.12,
        "C_contrastive_fine24": 0.14,
    }

    ll_sub_by_ms = {}
    ll_full_by_ms = {}

    for mouse in ["mice1", "mice2"]:
        print(f"\n=== SCORING 24-MODEL CALIBRATED (NO Block-EM!) ON {mouse.upper()} ===", flush=True)
        s_lls_sub = {s: [] for s in range(4)}
        s_ws_sub = {s: [] for s in range(4)}
        s_ts_sub = {s: [] for s in range(4)}
        s_lls_full = {s: [] for s in range(4)}
        s_ts_full = {s: [] for s in range(4)}

        for vcfg in CNN_VIEWS:
            vname = vcfg["name"]
            vdir = PROD_DIR / mouse / vname
            sc, extra = load_scorer(vdir / "calib_t1.npz")
            t_sess = float(extra["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=vcfg["rep"], transform=vcfg["tf"])
            img_sub = img_sub_cache[(vcfg["use_gabor"], vcfg["gabor_scales"])]
            models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(vcfg["n_full_seeds"])]

            for s in range(4):
                sh = shifts[(mouse, s)]
                _, Y_te = preprocess_train_and_test_same_session(
                    ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True
                )
                Y_tr_s = Y_te.reshape(340, 20, D)
                Ym = Y_tr_s.mean(axis=1)
                V_blk = sc.estimate_trial_var_from_block(Y_tr_s)

                mu_sub = sum(predict_encoder_tta(m, img_sub, sess_idx=s, tta_shifts=True, global_shift=sh, device=device) for m in models) / len(models)
                ll_s = sc.score_ll(Ym, mu_sub, V_query=V_blk, n_trials=20.0, kappa=0.5, use_calibration=True)
                s_lls_sub[s].append(ll_s)
                s_ws_sub[s].append(w_views[vname])
                s_ts_sub[s].append(t_sess)

                if vname in ("A1_v1pro_rc12_ansc", "A2_v1pro_rc12_raw"):
                    mu_f = np.zeros((M_full, D), dtype=np.float32)
                    for m in models:
                        mu_f += predict_encoder_tta(m, img_full_9ch, sess_idx=s, tta_shifts=False, global_shift=sh, batch_size=512, device=device) / len(models)
                    ll_f = sc.score_ll(Ym, mu_f, V_query=V_blk, n_trials=20.0, kappa=0.5, use_calibration=True)
                    s_lls_full[s].append(ll_f)
                    s_ts_full[s].append(t_sess)
            for m in models:
                del m
            torch.cuda.empty_cache()

        cdir = PROD_DIR / mouse / "C_contrastive_fine24"
        cmeta = json.loads((cdir / "done.json").read_text())
        t_c = float(cmeta["T_opt_t1_sess"])
        b24_tr, aux_tr, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task1")
        c_models = []
        for sd in range(cmeta["n_seeds"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"]).to(device)
            cm.load_state_dict(ck["state_dict"])
            cm.eval()
            c_models.append(cm)
        for s in range(4):
            _, bmu, bsd = zscore_session(b24_tr[s])
            _, amu, asd = zscore_session(aux_tr[s])
            b_te = ((te_fine[s]["b24"] - bmu) / bsd).astype(np.float32)
            a_te = ((te_fine[s]["aux"] - amu) / asd).astype(np.float32)
            ll_c = score_contrastive_block(c_models, img_sub_cache[(False, 1)], b_te, a_te, sess_idx=s, global_shift=shifts[(mouse, s)], device=device)
            s_lls_sub[s].append(ll_c)
            s_ws_sub[s].append(w_views["C_contrastive_fine24"])
            s_ts_sub[s].append(t_c)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()

        for s in range(4):
            ll_sub_by_ms[(mouse, s)] = fuse_calibrated_lls(s_lls_sub[s], s_ws_sub[s], s_ts_sub[s])
            ll_full_by_ms[(mouse, s)] = fuse_calibrated_lls(s_lls_full[s], [0.5, 0.5], s_ts_full[s])

    for pool_name, ll_map, chars_p, tiers_p, n_tot in [
        ("SUB (T0+T3+ExtB+, 24-model)", ll_sub_by_ms, sub_chars, sub_tiers, M_sub),
        ("FULL (19,013 CJK+ExtB+, A1+A2)", ll_full_by_ms, full_chars, full_tiers, M_full),
    ]:
        print(f"\n==================== T0-CONSTRAINED SINKHORN: {pool_name} ====================", flush=True)
        mass_per_m = {"mice1": np.zeros(n_tot), "mice2": np.zeros(n_tot)}
        mass_80_m = {"mice1": np.zeros(n_tot), "mice2": np.zeros(n_tot)}
        for mouse in ["mice1", "mice2"]:
            Ps = []
            for s in range(4):
                P = sinkhorn_t0_constrained(ll_map[(mouse, s)], n_t0=300, temp=0.85, n_iters=80, device=device)
                Ps.append(P)
                mass_per_m[mouse] += P.sum(axis=0)
                if s == 1:
                    print(
                        f"  [{mouse} s2] T0_colsum=[{P[:,:300].sum(0).min():.3f},{P[:,:300].sum(0).max():.3f}] | "
                        f"extra_sum={P[:,300:].sum():.2f} | mean_maxP(T0)={P[P.argmax(1)<300].max(1).mean():.3f} | "
                        f"mean_maxP(extra)={P[P.argmax(1)>=300].max(1).mean():.3f}",
                        flush=True,
                    )
            anc = 1
            ll_80 = ll_map[(mouse, anc)].copy()
            for s in range(4):
                if s == anc:
                    continue
                sim = np.log(np.maximum(Ps[anc].astype(np.float64) @ Ps[s].astype(np.float64).T, 1e-12))
                _, col = linear_sum_assignment(-sim)
                ll_80 += ll_map[(mouse, s)][col]
            P80 = sinkhorn_t0_constrained(ll_80, n_t0=300, temp=1.6, n_iters=80, device=device)
            mass_80_m[mouse] = P80.sum(axis=0)

        for tag, mm in [("4-sess Sum(P)", mass_per_m), ("80-trial Aligned P80", mass_80_m)]:
            m1, m2 = mm["mice1"], mm["mice2"]
            comb = m1 + m2
            mx_scale = 8.0 if "4-sess" in tag else 2.0
            extra = np.arange(300, n_tot)
            t40_1 = extra[np.argsort(-m1[extra])[:40]]
            t40_2 = extra[np.argsort(-m2[extra])[:40]]
            ov = len(set(t40_1.tolist()) & set(t40_2.tolist()))
            top50 = extra[np.argsort(-comb[extra])[:50]]
            t_brk = {int(t): int((tiers_p[top50[:40]] == t).sum()) for t in np.unique(tiers_p[top50[:40]])}
            print(f"\n  --- [{pool_name} | {tag}] BLIND CROSS-MOUSE TOP-40 OVERLAP: {ov}/40 | tiers={t_brk} ---")
            for rk, idx in enumerate(top50, 1):
                if rk == 41:
                    print("    ================ CLIFF (#40 -> #41) ================")
                ch = chars_p[idx]
                print(f"    #{rk:2d}: {ch} (U+{ord(ch):05X}) T{tiers_p[idx]} | comb={comb[idx]:.3f}/{mx_scale:.0f} (m1={m1[idx]:.3f}, m2={m2[idx]:.3f})")

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
