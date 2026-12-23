"""Assumption-Free Exhaustive Font-Cmap Task 1 Audit (ALL ~27,800 renderable CJK glyphs in SourceHanSansSC-Regular.otf).

Uses fixed `zTr=False + cal=True + T0-centered mu` scoring with production A1 (6 seeds) + A2 (6 seeds) + A5 (6 seeds)
to discover EVERY true hidden Task 1 character across ALL Unicode CJK blocks in the verified font:
  T0: unseen_300 (L1[:3048] \\ train)
  T1: L1[3048:3500]
  T2: L2/L3 (characters.json[3500:])
  T3: u300 x u300 2-part IDS
  T5: ExtB+ / 3-part u300 IDS
  T6: mixed (u300 x train_2748) 2-part IDS
  T7: (train_2748 x train_2748) 2-part IDS (outside L1)
  T4: remaining BMP U+4E00..U+9FFF
  T8: remaining CJK Ext-A U+3400..U+4DBF
  T9: remaining CJK Ext-B..F / Compat / Radicals
"""
from __future__ import annotations

import json
import re
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from siclink_core import (
    CACHE_DIR,
    EXT_DIR,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
)
from v1_encoder import build_image_inputs, predict_encoder_tta
from v1_pyramid_se import predict_pyramid_tta
from prod_train_a5 import load_pyramid_checkpoint
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    fuse_calibrated_lls,
    load_scorer,
    load_v1_checkpoint,
    preprocess_train_and_test_same_session,
)
from prod_task1 import run_subset_prior_em, sinkhorn_t0_constrained_prior

FONT_PATH = str(EXT_DIR / "SourceHanSansSC-Regular.otf")
_FONT = None


def _init_worker():
    global _FONT
    _FONT = ImageFont.truetype(FONT_PATH, 1600)


def _render64(ch: str):
    tmp = Image.new("L", (2400, 2400), 0)
    ImageDraw.Draw(tmp).text((200, 200), ch, fill=255, font=_FONT)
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


def get_font_cjk_codepoints(font_path: Path) -> list[int]:
    data = font_path.read_bytes()
    ntables = struct.unpack(">H", data[4:6])[0]
    cmap_off = None
    for i in range(ntables):
        off = 12 + i * 16
        if data[off:off + 4] == b"cmap":
            cmap_off = struct.unpack(">I", data[off + 8:off + 12])[0]
            break
    nsub = struct.unpack(">H", data[cmap_off + 2:cmap_off + 4])[0]
    cps = set()
    for i in range(nsub):
        _, _, sub_off = struct.unpack(">HHI", data[cmap_off + 4 + i * 8:cmap_off + 12 + i * 8])
        fmt = struct.unpack(">H", data[cmap_off + sub_off:cmap_off + sub_off + 2])[0]
        if fmt == 12:
            ngrp = struct.unpack(">I", data[cmap_off + sub_off + 12:cmap_off + sub_off + 16])[0]
            for g in range(ngrp):
                sc, ec, _ = struct.unpack(">III", data[cmap_off + sub_off + 16 + g * 12:cmap_off + sub_off + 28 + g * 12])
                cps.update(range(sc, ec + 1))
        elif fmt == 4:
            segCount = struct.unpack(">H", data[cmap_off + sub_off + 6:cmap_off + sub_off + 8])[0] // 2
            endCodes = struct.unpack(f">{segCount}H", data[cmap_off + sub_off + 14:cmap_off + sub_off + 14 + 2 * segCount])
            startCodes = struct.unpack(f">{segCount}H", data[cmap_off + sub_off + 16 + 2 * segCount:cmap_off + sub_off + 16 + 4 * segCount])
            for sc, ec in zip(startCodes, endCodes):
                if sc != 0xFFFF:
                    cps.update(range(sc, ec + 1))

    def is_cjk_cp(cp: int) -> bool:
        return (
            (0x2E80 <= cp <= 0x2FDF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0x4E00 <= cp <= 0x9FFF)
            or (0xF900 <= cp <= 0xFAFF)
            or (0x20000 <= cp <= 0x2EBEF)
        )

    return sorted(cp for cp in cps if is_cjk_cp(cp))


def parse_ids_map() -> dict[str, list[str]]:
    mp: dict[str, list[str]] = {}
    with open(EXT_DIR / "ids.txt", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1].strip()
            if len(ch) == 1:
                seqs = [re.sub(r"\[[^\]]*\]", "", s).strip() for s in parts[2:]]
                mp[ch] = seqs
    return mp


def build_or_load_full_cmap_pool():
    out_p = CACHE_DIR / "cjk_full_cmap_unseen_pool.npz"
    if out_p.exists():
        z = np.load(out_p, allow_pickle=False)
        return [str(c) for c in z["chars"]], z["tiers"], z["images"]

    t0 = time.time()
    l1 = np.load(CACHE_DIR / "level1_3500_rendered.npz", allow_pickle=False)
    l1_chars = [str(c) for c in l1["chars"]]
    l1_imgs = l1["images"]
    train_idx = set(int(i) for i in l1["train_to_l1"])
    train_set = {l1_chars[i] for i in train_idx}
    u300_set = {l1_chars[int(i)] for i in l1["unseen_300_l1_idx"]}

    broad = np.load(CACHE_DIR / "cjk_broad_unseen_pool.npz", allow_pickle=False)
    b_chars = [str(c) for c in broad["chars"]]
    b_tiers = broad["tiers"].copy()
    b_imgs = broad["images"]

    extb = np.load(CACHE_DIR / "t1_extb_u300.npz", allow_pickle=False)
    e_chars = [str(c) for c in extb["chars"]]
    e_imgs = extb["images"]

    ids_map = parse_ids_map()
    BIN_OPS = set("\u2ff0\u2ff1\u2ff4\u2ff5\u2ff6\u2ff7\u2ff8\u2ff9\u2ffa\u2ffb")

    def classify_ids(ch: str) -> int | None:
        for seq in ids_map.get(ch, []):
            if len(seq) == 3 and seq[0] in BIN_OPS:
                a, b = seq[1], seq[2]
                if (a in u300_set and b in train_set) or (a in train_set and b in u300_set):
                    return 6  # mixed u300 x train_2748
                if a in train_set and b in train_set:
                    return 7  # train_2748 x train_2748
        return None

    # Start with broad pool (re-tagging T2/T4 if they are T6/T7? Keep T0, T1, T2, T3 intact, tag T4 if mixed!)
    all_chars = list(b_chars) + list(e_chars)
    all_tiers = list(b_tiers.tolist()) + [5] * len(e_chars)
    all_imgs = [b_imgs[i] for i in range(len(b_chars))] + [e_imgs[i] for i in range(len(e_chars))]

    seen_ch = set(train_set) | set(all_chars)
    seen_hashes = {l1_imgs[i].tobytes() for i in train_idx} | {im.tobytes() for im in all_imgs}

    # Find every remaining CJK codepoint in SourceHanSansSC-Regular.otf cmap!
    cjk_cps = get_font_cjk_codepoints(Path(FONT_PATH))
    to_render = []
    to_tiers = []
    for cp in cjk_cps:
        ch = chr(cp)
        if ch in seen_ch:
            continue
        seen_ch.add(ch)
        if 0x3400 <= cp <= 0x4DBF:
            tr = 8
        elif 0x4E00 <= cp <= 0x9FFF:
            tr = 4
        else:
            tr = 9
        ids_tr = classify_ids(ch)
        if ids_tr is not None:
            tr = ids_tr
        to_render.append(ch)
        to_tiers.append(tr)

    print(f"Rendering {len(to_render)} remaining CJK cmap glyphs (Ext-A, Ext-B..F, Compat, Radicals)...", flush=True)
    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker) as ex:
        pua_img = list(ex.map(_render64, ["\ue000"]))[0]
        pua_b = pua_img.tobytes() if pua_img is not None else b""
        imgs_out = list(ex.map(_render64, to_render, chunksize=64))

    added = 0
    for ch, tr, im in zip(to_render, to_tiers, imgs_out):
        if im is None:
            continue
        b = im.tobytes()
        if b == pua_b or b in seen_hashes:
            continue
        seen_hashes.add(b)
        all_chars.append(ch)
        all_tiers.append(tr)
        all_imgs.append(im)
        added += 1

    # Also tag T4 chars that are T6/T7? Better keep original T0/T1/T2/T3/T5 untouched and check IDS separately in printout!
    all_imgs_arr = np.stack(all_imgs, axis=0).astype(np.uint8)
    all_tiers_arr = np.array(all_tiers, dtype=np.int8)
    np.savez_compressed(out_p, chars=np.array(all_chars), tiers=all_tiers_arr, images=all_imgs_arr)
    print(f"Saved {out_p}: M={len(all_chars)} (+{added} new glyphs) in {time.time()-t0:.1f}s", flush=True)
    for t in sorted(set(all_tiers_arr.tolist())):
        print(f"  Tier {t}: {(all_tiers_arr==t).sum()}", flush=True)
    return all_chars, all_tiers_arr, all_imgs_arr


def main():
    t0 = time.time()
    device = "cuda:0"
    chars, tiers, imgs = build_or_load_full_cmap_pool()
    M = len(chars)
    ids_map = parse_ids_map()

    # Load verified block shifts from v3 diagnostics!
    d1 = json.loads((PROD_DIR / "task1_diagnostics_v3.json").read_text())
    block_shifts = {}
    for mouse in ("mice1", "mice2"):
        for s in range(4):
            block_shifts[(mouse, s)] = tuple(d1["blocks"][f"{mouse}_s{s+1}"]["shift"])
    print(f"Loaded M={M} full-cmap CJK pool. Shifts: {block_shifts}", flush=True)

    # Also know old 1774 pool membership (T0, T3, T5)
    in_old_1774 = np.isin(tiers, [0, 3, 5])
    l1 = np.load(CACHE_DIR / "level1_3500_rendered.npz", allow_pickle=False)
    l1_chars = [str(c) for c in l1["chars"]]
    train_set = {l1_chars[int(i)] for i in l1["train_to_l1"]}
    u300_set = {l1_chars[int(i)] for i in l1["unseen_300_l1_idx"]}

    def describe_ids(ch: str) -> str:
        seqs = ids_map.get(ch, [])
        if not seqs:
            return "no-IDS"
        seq = seqs[0]
        tags = []
        for c in seq:
            if c in u300_set:
                tags.append(f"{c}(U)")
            elif c in train_set:
                tags.append(f"{c}(T)")
            else:
                tags.append(c)
        return "".join(tags)

    # Build 9-ch Gabor inputs in chunks or all at once? 27,800 x 9 x 64 x 64 float32 = 4.0 GB RAM (plenty on 377GB server!)
    print("Building 9-ch Gabor inputs for all M glyphs...", flush=True)
    img_9ch = np.empty((M, 9, 64, 64), dtype=np.float32)
    for st in range(0, M, 2048):
        en = min(M, st + 2048)
        img_9ch[st:en] = build_image_inputs(imgs[st:en], use_gabor=True, gabor_scales=2)
    print(f"Built img_9ch {img_9ch.shape} in {time.time()-t0:.1f}s", flush=True)

    # Score ALL M candidates across all 8 blocks using A1 (6 seeds) + A2 (6 seeds) + A5 (6 seeds)
    # Using tta_shifts=False for fast 1st-pass full-font screening (~35s total on 5090!)
    fused_ll = {}
    views_to_run = [
        ("A1_v1pro_rc12_ansc", "rc12", "anscombe", False, 6, 0.34),
        ("A2_v1pro_rc12_raw", "rc12", "raw", False, 6, 0.33),
        ("A5_v1pyramid_se_rc12_pow75", "rc12", "pow75", True, 6, 0.33),
    ]

    for mouse in ("mice1", "mice2"):
        s_lls = {s: [] for s in range(4)}
        s_ws = {s: [] for s in range(4)}
        s_ts = {s: [] for s in range(4)}
        for vname, rep, tf, is_pyr, n_sd, w in views_to_run:
            vdir = PROD_DIR / mouse / vname
            sc, extra = load_scorer(vdir / "calib_t1.npz")
            t_sess = float(extra["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=rep, transform=tf)
            D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=rep, transform=tf)
            if is_pyr:
                models = [load_pyramid_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(n_sd)]
            else:
                models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(n_sd)]
            for s in range(4):
                sh = block_shifts[(mouse, s)]
                _, te_c = preprocess_train_and_test_same_session(ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False)
                Y_tr_s = te_c.reshape(340, 20, D)
                Ym = Y_tr_s.mean(axis=1)
                Ym_c = Ym - Ym.mean(axis=0, keepdims=True)
                V_blk = sc.estimate_trial_var_from_block(Y_tr_s)
                if is_pyr:
                    mu = sum(predict_pyramid_tta(m, img_9ch, sess_idx=s, tta_shifts=False, global_shift=sh, batch_size=512, device=device) for m in models) / len(models)
                else:
                    mu = sum(predict_encoder_tta(m, img_9ch, sess_idx=s, tta_shifts=False, global_shift=sh, batch_size=512, device=device) for m in models) / len(models)
                mu_c = mu - mu[:300].mean(axis=0, keepdims=True)
                ll_s = sc.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
                s_lls[s].append(ll_s); s_ws[s].append(w); s_ts[s].append(t_sess)
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vname} on ALL {M} chars ({time.time()-t0:.1f}s)", flush=True)
        for s in range(4):
            fused_ll[(mouse, s)] = fuse_calibrated_lls(s_lls[s], s_ws[s], s_ts[s])

    # Run BOTH Round-0 (no prior EM) and Round-4 (Subset-Prior EM) independently on mice1 & mice2 across ALL M chars!
    m1_blks = [fused_ll[("mice1", s)] for s in range(4)]
    m2_blks = [fused_ll[("mice2", s)] for s in range(4)]

    print(f"\n{'='*100}\nEXHAUSTIVE FULL-CMAP (M={M}) BLIND DISCOVERY AUDIT\n{'='*100}", flush=True)
    for lbl, n_rd, eta in [("Round-0 (No Prior EM)", 1, 0.0), ("Round-4 (Subset-Prior EM eta=0.75)", 4, 0.75)]:
        m1_ind, _ = run_subset_prior_em(m1_blks, n_t0=300, temp=0.80, n_rounds=n_rd, eta=eta, n_iters=500, device=device)
        m2_ind, _ = run_subset_prior_em(m2_blks, n_t0=300, temp=0.80, n_rounds=n_rd, eta=eta, n_iters=500, device=device)
        t40_1 = 300 + np.argsort(-m1_ind[300:])[:40]
        t40_2 = 300 + np.argsort(-m2_ind[300:])[:40]
        ov = len(set(t40_1.tolist()) & set(t40_2.tolist()))
        comb = m1_ind + m2_ind
        s_ex = np.sort(comb[300:])[::-1]
        print(f"  [{lbl:35s}] BLIND M1<->M2 OVERLAP = {ov:2d}/40 | #40={s_ex[39]:.3f} -> #41={s_ex[40]:.3f}", flush=True)
        if n_rd == 4:
            m1_4, m2_4 = m1_ind, m2_ind

    mass_joint, Ps_joint = run_subset_prior_em(m1_blks + m2_blks, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
    top60 = 300 + np.argsort(-mass_joint[300:])[:60]
    n_new_in_top40 = int((~in_old_1774[top60[:40]]).sum())
    print(f"\n  NEW CHARS OUTSIDE OLD 1,774 POOL IN TOP-40: {n_new_in_top40}/40!", flush=True)
    print(f"  Tier counts in TOP-40: { {int(t): int((tiers[top60[:40]]==t).sum()) for t in sorted(set(tiers[top60[:40]].tolist()))} }", flush=True)
    print(f"\n  [Joint 8-Block Full-CMAP Top-60 Extra Candidates]:", flush=True)
    for rk, idx in enumerate(top60, 1):
        if rk == 41:
            print("  ==================== CLIFF (#40 -> #41) ====================", flush=True)
        ch = chars[idx]
        tag = "OLD1774" if in_old_1774[idx] else "**NEW**"
        print(f"    #{rk:2d}: {ch} (U+{ord(ch):05X}) T{tiers[idx]} [{tag}] | joint={mass_joint[idx]:.3f}/8 (m1={m1_4[idx]:.2f}, m2={m2_4[idx]:.2f}) | IDS={describe_ids(ch)}", flush=True)

    # Check row-wise LL distribution: do the ~40 non-T0 rows have equally strong peak LL as T0 rows, or are any missing from the entire font?
    print("\n  [Row-wise Peak LL Diagnostic: T0-assigned vs Extra-assigned rows]:", flush=True)
    for b_i, (mouse, s) in enumerate([(m, s) for m in ("mice1", "mice2") for s in range(4)]):
        ll_b = fused_ll[(mouse, s)]
        P_b = Ps_joint[b_i]
        asgn = P_b.argmax(axis=1)
        row_max_ll = ll_b.max(axis=1)
        t0_mask = asgn < 300
        ex_mask = ~t0_mask
        ll_t0 = row_max_ll[t0_mask]
        ll_ex = row_max_ll[ex_mask]
        p_t0 = P_b[t0_mask].max(axis=1)
        p_ex = P_b[ex_mask].max(axis=1)
        print(f"    {mouse} s{s+1}: n_ex={ex_mask.sum():2d} | maxLL T0={ll_t0.mean():.2f} (p10={np.percentile(ll_t0,10):.2f}) vs EX={ll_ex.mean():.2f} (p10={np.percentile(ll_ex,10):.2f}) | "
              f"maxP T0={p_t0.mean():.3f} vs EX={p_ex.mean():.3f} (n_ex_maxP<0.5={(p_ex<0.5).sum()})", flush=True)

    # Also save top-200 indices & diagnostics for inspection
    np.savez_compressed(
        CACHE_DIR / "audit_t1_full_cmap_res.npz",
        top200_idx=300 + np.argsort(-mass_joint[300:])[:200],
        mass_joint=mass_joint,
        m1_4=m1_4,
        m2_4=m2_4,
    )
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
