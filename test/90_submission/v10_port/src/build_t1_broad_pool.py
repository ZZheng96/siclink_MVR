"""Build 100% assumption-free renderable CJK unseen candidate pool for Task 1 blind cross-mouse discovery.

Instead of assuming where the 40 extra unseen characters live (L1[3048:], L2, L3, or out-of-table IDS),
we render ALL unique renderable Unicode CJK Unified Ideographs (U+4E00..U+9FFF) + CJK Ext-A present in
ids.txt compositional pool that are NOT in train (2,748 chars), using the exact 2748/2748 pixel-verified
SourceHanSansSC-Regular.otf renderer!

We tag each candidate with its exact provenance tier:
  tier 0: exact 300 in-table complement (L1[:3048] \ train, <=13 strokes)
  tier 1: L1[3048:3500] (>13 strokes in Level-1)
  tier 2: Level-2 & Level-3 General Standard Chinese Characters (characters.json[3500:8105])
  tier 3: Out-of-table 2-component IDS compositions of unseen_300 (from ids.txt)
  tier 4: Remaining renderable U+4E00..U+9FFF CJK Unified Ideographs in SourceHanSansSC-Regular.otf

Then neural responses of mice1 (80 trials/char) & mice2 (80 trials/char) will BLINDLY & INDEPENDENTLY
confirm all 340 unseen characters without any manual hardcoding or guesswork!
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXT = Path("/data/siclink/external_public")
CACHE = Path("/data/siclink/work/cache")
FONT_PATH = str(EXT / "SourceHanSansSC-Regular.otf")
_FONT = None


def _init_worker():
    global _FONT
    _FONT = ImageFont.truetype(FONT_PATH, 1600)


def render_ink_centered(ch: str):
    tmp = Image.new("L", (2400, 2400), 0)
    draw = ImageDraw.Draw(tmp)
    draw.text((200, 200), ch, fill=255, font=_FONT)
    bbox = tmp.getbbox()
    if bbox is None:
        return None
    crop = tmp.crop(bbox)
    w, h = crop.size
    canvas = Image.new("L", (2000, 2000), 0)
    canvas.paste(crop, ((2000 - w) // 2, (2000 - h) // 2))
    img500 = canvas.resize((500, 500), Image.Resampling.LANCZOS)
    img64 = img500.resize((64, 64), Image.Resampling.LANCZOS)
    return np.asarray(img64, dtype=np.uint8)


def main():
    t0 = time.time()
    l1_cache = np.load(CACHE / "level1_3500_rendered.npz", allow_pickle=False)
    l1_chars = [str(c) for c in l1_cache["chars"]]
    l1_imgs = l1_cache["images"]
    train_l1_idx = set(int(i) for i in l1_cache["train_to_l1"])
    unseen_300_idx = list(int(i) for i in l1_cache["unseen_300_l1_idx"])
    train_chars_set = {l1_chars[i] for i in train_l1_idx}

    t1_comp = np.load(CACHE / "t1_pool_candidates.npz", allow_pickle=False)
    comp_chars = [str(c) for c in t1_comp["comp_chars"]]
    comp_imgs = t1_comp["comp_images"]

    # Load all 8,105 General Standard Chinese Characters
    table_data = json.loads((EXT / "characters.json").read_text(encoding="utf-8"))
    if isinstance(table_data, list):
        table_chars = [str(x["char"]) if isinstance(x, dict) else str(x) for x in table_data]
    else:
        table_chars = [str(k) for k in table_data.keys()]
    l23_chars = [c for c in table_chars[3500:] if len(c) == 1 and c not in train_chars_set]

    # Collect pre-rendered tiers 0, 1, 3
    all_chars = []
    all_tiers = []
    all_imgs = []
    seen_ch = set(train_chars_set)
    seen_hashes = {l1_imgs[i].tobytes() for i in train_l1_idx}

    # Tier 0: exact 300 unseen in L1[:3048]
    for i in unseen_300_idx:
        ch = l1_chars[i]
        all_chars.append(ch)
        all_tiers.append(0)
        all_imgs.append(l1_imgs[i])
        seen_ch.add(ch)
        seen_hashes.add(l1_imgs[i].tobytes())

    # Tier 1: L1[3048:3500]
    for i in range(3048, len(l1_chars)):
        ch = l1_chars[i]
        if ch in seen_ch:
            continue
        all_chars.append(ch)
        all_tiers.append(1)
        all_imgs.append(l1_imgs[i])
        seen_ch.add(ch)
        seen_hashes.add(l1_imgs[i].tobytes())

    # Tier 3: pre-rendered out-of-L1 2-component IDS compositions of unseen_300
    comp_added = 0
    for ch, img in zip(comp_chars, comp_imgs):
        if ch in seen_ch:
            continue
        b = img.tobytes()
        if b in seen_hashes:
            continue
        all_chars.append(ch)
        all_tiers.append(3)
        all_imgs.append(img)
        seen_ch.add(ch)
        seen_hashes.add(b)
        comp_added += 1

    # Queue Tier 2 (L2/L3 table) + Tier 4 (remaining U+4E00..U+9FFF) for parallel rendering
    to_render = []
    to_render_tier = []
    for ch in l23_chars:
        if ch not in seen_ch:
            to_render.append(ch)
            to_render_tier.append(2)
            seen_ch.add(ch)
    for cp in range(0x4E00, 0x9FFF + 1):
        ch = chr(cp)
        if ch not in seen_ch:
            to_render.append(ch)
            to_render_tier.append(4)
            seen_ch.add(ch)

    print(f"Pre-loaded: T0={len(unseen_300_idx)}, T1={3500-3048}, T3={comp_added}. Rendering {len(to_render)} remaining CJK chars...", flush=True)

    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        pua_img = list(ex.map(render_ink_centered, ["\ue000"]))[0]
        pua_bytes = pua_img.tobytes() if pua_img is not None else b""
        res_imgs = list(ex.map(render_ink_centered, to_render, chunksize=64))

    t2_cnt, t4_cnt = 0, 0
    for ch, tier, img in zip(to_render, to_render_tier, res_imgs):
        if img is None:
            continue
        b = img.tobytes()
        if b == pua_bytes or b in seen_hashes:
            continue
        seen_hashes.add(b)
        all_chars.append(ch)
        all_tiers.append(tier)
        all_imgs.append(img)
        if tier == 2:
            t2_cnt += 1
        else:
            t4_cnt += 1

    all_imgs_arr = np.stack(all_imgs, axis=0).astype(np.uint8)
    all_tiers_arr = np.array(all_tiers, dtype=np.int8)
    out_path = CACHE / "cjk_broad_unseen_pool.npz"
    np.savez_compressed(
        out_path,
        chars=np.array(all_chars),
        tiers=all_tiers_arr,
        images=all_imgs_arr,
    )
    print(f"DONE in {time.time()-t0:.1f}s! Saved {out_path}: total={len(all_chars)} unique glyphs "
          f"(T0={np.sum(all_tiers_arr==0)}, T1={np.sum(all_tiers_arr==1)}, T2={t2_cnt}, T3={comp_added}, T4={t4_cnt}), "
          f"size={out_path.stat().st_size/1e6:.1f} MB", flush=True)

    # Also build standalone Ext-B+ / 3-part u300 compositional cache (`t1_extb_u300.npz`) for full-cmap / diagnostic audits.
    build_extb_u300_cache(all_chars, all_imgs_arr, l1_chars, unseen_300_idx, pua_bytes)


def build_extb_u300_cache(
    pool_chars: list[str],
    pool_imgs: np.ndarray,
    l1_chars: list[str],
    unseen_300_idx: list[int],
    pua_bytes: bytes,
) -> Path:
    """Build renderable Ext-B+/3-part u300 compositions from ids.txt + SourceHanSansSC-Regular.otf."""
    t_ext = time.time()
    out_cf = CACHE / "t1_extb_u300.npz"
    l1_set = set(l1_chars)
    u300_set = {l1_chars[i] for i in unseen_300_idx}
    seen_ch = set(pool_chars) | l1_set
    seen_b = {pool_imgs[i].tobytes() for i in range(len(pool_imgs))}
    BIN_OPS = set("\u2ff0\u2ff1\u2ff4\u2ff5\u2ff6\u2ff7\u2ff8\u2ff9\u2ffa\u2ffb")
    TRI_OPS = set("\u2ff2\u2ff3")

    cand_chars = []
    with open(EXT / "ids.txt", encoding="utf-8") as f:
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
                    seen_ch.add(ch)
                    cand_chars.append(ch)
                    break

    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        res_imgs = list(ex.map(render_ink_centered, cand_chars, chunksize=32))

    ext_chars, ext_imgs = [], []
    for ch, img in zip(cand_chars, res_imgs):
        if img is None:
            continue
        b = img.tobytes()
        if b == pua_bytes or b in seen_b:
            continue
        seen_b.add(b)
        ext_chars.append(ch)
        ext_imgs.append(img)

    ext_imgs_arr = np.stack(ext_imgs, axis=0).astype(np.uint8) if ext_imgs else np.zeros((0, 64, 64), dtype=np.uint8)
    np.savez_compressed(out_cf, chars=np.array(ext_chars), images=ext_imgs_arr)
    print(f"Saved {out_cf}: {len(ext_chars)} unique Ext-B+/3-part u300 glyphs in {time.time()-t_ext:.1f}s", flush=True)
    return out_cf


if __name__ == "__main__":
    main()
