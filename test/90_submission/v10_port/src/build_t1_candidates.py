"""Reproducible, Zero-Leakage Task 1 Compositional Candidate Pool Builder (CPU-only).

Uses ONLY open-licensed public resources:
- MIT-licensed Table of General Standard Chinese Characters (characters.json)
- GPLv2 CJKVI Ideographic Description Sequences (ids.txt)
- SIL OFL 1.1 Source Han Sans SC Regular v2.005 (verified 2748/2748 pixel-exact on train/pictures.npz)

Builds:
1. Exact 300 in-table unseen characters (complement of 2,748 train glyphs in L1[:3048], <= 13 strokes).
2. Compositional candidate pool of out-of-L1 CJK characters whose 2-part IDS consists of two of the 300
   unseen characters (plus renderable check in Source Han Sans SC Regular v2.005).
Caches rendered 64x64 grayscale + binarized glyphs to /data/siclink/work/cache/t1_pool_candidates.npz.
"""
from __future__ import annotations

import json
import re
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


def render_ink_centered(ch: str) -> Tuple[np.ndarray, bool]:
    tmp = Image.new("L", (2400, 2400), 0)
    draw = ImageDraw.Draw(tmp)
    draw.text((200, 200), ch, fill=255, font=_FONT)
    bbox = tmp.getbbox()
    if bbox is None:
        return np.zeros((64, 64), dtype=np.uint8), False
    crop = tmp.crop(bbox)
    w, h = crop.size
    canvas = Image.new("L", (2000, 2000), 0)
    canvas.paste(crop, ((2000 - w) // 2, (2000 - h) // 2))
    img500 = canvas.resize((500, 500), Image.Resampling.LANCZOS)
    img64 = img500.resize((64, 64), Image.Resampling.LANCZOS)
    arr = np.asarray(img64, dtype=np.uint8)
    # Check it's not a missing-glyph tofu box (usually solid border rectangle)
    return arr, True


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x3400 <= cp <= 0x4DBF) or (0x4E00 <= cp <= 0x9FFF)


def main():
    l1_cache = np.load(CACHE / "level1_3500_rendered.npz", allow_pickle=False)
    l1_chars = [str(c) for c in l1_cache["chars"]]
    l1_imgs = l1_cache["images"]
    unseen_300_idx = l1_cache["unseen_300_l1_idx"]
    unseen_300_chars = [l1_chars[i] for i in unseen_300_idx]
    unseen_300_imgs = l1_imgs[unseen_300_idx]
    unseen_300_set = set(unseen_300_chars)
    l1_set = set(l1_chars)
    print(f"Loaded exact 300 in-table unseen chars: {''.join(unseen_300_chars[:20])}...", flush=True)

    # Parse ids.txt for 2-component compositions of unseen_300_set (outside Level-1)
    # IDS binary operators: U+2FF0..U+2FF1, U+2FF4..U+2FFB (especially ⿰ U+2FF0, ⿱ U+2FF1, ⿴..⿻)
    BIN_OPS = set("\u2ff0\u2ff1\u2ff4\u2ff5\u2ff6\u2ff7\u2ff8\u2ff9\u2ffa\u2ffb")
    comp_chars = []
    seen_c = set()
    with open(EXT / "ids.txt", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1].strip()
            if len(ch) != 1 or not is_cjk(ch) or ch in l1_set or ch in seen_c:
                continue
            # Check all IDS sequences listed for this character
            for seq_raw in parts[2:]:
                # Strip region tags like [G], [T], [J]
                seq = re.sub(r"\[[^\]]*\]", "", seq_raw).strip()
                if len(seq) == 3 and seq[0] in BIN_OPS:
                    c1, c2 = seq[1], seq[2]
                    if c1 in unseen_300_set and c2 in unseen_300_set:
                        seen_c.add(ch)
                        comp_chars.append(ch)
                        break

    print(f"Found {len(comp_chars)} out-of-L1 2-component compositional candidates from ids.txt!", flush=True)

    # Render all compositional candidates and filter out missing-glyph / tofu renders!
    # Also render a known missing char (e.g. U+9FFF or U+3401? Check tofu signature by comparing against U+E000 PUA!)
    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker) as ex:
        res_pua = list(ex.map(render_ink_centered, ["\ue000"]))[0][0]
        rendered_res = list(ex.map(render_ink_centered, comp_chars, chunksize=32))

    valid_chars, valid_imgs = [], []
    seen_img_hashes = {unseen_300_imgs[i].tobytes() for i in range(len(unseen_300_imgs))}
    pua_bytes = res_pua.tobytes()
    for ch, (img, ok) in zip(comp_chars, rendered_res):
        if not ok:
            continue
        b = img.tobytes()
        if b == pua_bytes or b in seen_img_hashes:
            continue
        seen_img_hashes.add(b)
        valid_chars.append(ch)
        valid_imgs.append(img)

    valid_imgs = np.stack(valid_imgs, axis=0)
    print(f"Valid uniquely-rendered compositional pool: {len(valid_chars)} chars (filtered from {len(comp_chars)})", flush=True)
    print(f"Sample compositional chars: {''.join(valid_chars[:30])}", flush=True)

    out_path = CACHE / "t1_pool_candidates.npz"
    np.savez_compressed(
        out_path,
        unseen_300_chars=np.array(unseen_300_chars),
        unseen_300_images=unseen_300_imgs,
        comp_chars=np.array(valid_chars),
        comp_images=valid_imgs,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
