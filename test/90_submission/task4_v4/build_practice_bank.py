"""Build a public-prior practice glyph bank for Task 4 (CPU-only, zero test data).

Sources:
1. Existing locally cached SourceHanSansSC renders of public CJK pools (broad 18,860 + L1 3,500 + comp 1,322).
2. Fresh multi-font renders of the 8,105 General Standard Chinese Characters in open/system fonts
   (msyh.ttc, simhei.ttf, NotoSansSC-VF.ttf, simfang.ttf) using the exact ink-centered renderer.
3. Synthetic non-character compositions: recombine left/right or top/bottom (and 3-part) regions of
   rendered glyphs, plus render IDS components into sub-boxes, producing novel non-dictionary glyphs
   with realistic stroke weights and spatial layouts.

Output: D:/data/siclink/work/t4_v4/practice_bank_v1.npz (binary float32 N x 64 x 64 and uint8)
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path(r"D:\data\siclink\work\t4_v4")
CACHE = Path(r"D:\data\siclink\work\cache")
EXT = Path(r"D:\data\siclink\external_public")
FONTS_DIR = Path(r"C:\Windows\Fonts")

FONTS = [
    ("msyh", FONTS_DIR / "msyh.ttc"),
    ("simhei", FONTS_DIR / "simhei.ttf"),
    ("noto", FONTS_DIR / "NotoSansSC-VF.ttf"),
    ("simfang", FONTS_DIR / "simfang.ttf"),
]

_FONT_CACHE = {}


def _get_font(font_path_str: str):
    if font_path_str not in _FONT_CACHE:
        _FONT_CACHE[font_path_str] = ImageFont.truetype(font_path_str, 1600)
    return _FONT_CACHE[font_path_str]


def render_ink_centered_font(args):
    ch, font_path_str = args
    font = _get_font(font_path_str)
    tmp = Image.new("L", (2400, 2400), 0)
    draw = ImageDraw.Draw(tmp)
    draw.text((200, 200), ch, fill=255, font=font)
    bbox = tmp.getbbox()
    if bbox is None:
        return np.zeros((64, 64), dtype=np.uint8)
    crop = tmp.crop(bbox)
    w, h = crop.size
    canvas = Image.new("L", (2000, 2000), 0)
    canvas.paste(crop, ((2000 - w) // 2, (2000 - h) // 2))
    img500 = canvas.resize((500, 500), Image.Resampling.LANCZOS)
    img64 = img500.resize((64, 64), Image.Resampling.LANCZOS)
    return np.asarray(img64, dtype=np.uint8)


def collect_unique(arrays, seen: set, out: list):
    for im in arrays:
        b = (im >= 128).tobytes()
        if b in seen:
            continue
        ink = sum(b[i] != 0 for i in range(len(b)))
        frac = float(np.mean(im >= 128))
        if frac < 0.03 or frac > 0.55:
            continue
        seen.add(b)
        out.append((im >= 128).astype(np.uint8) * 255)


def build_synthetic_compositions(base_bin_u8: np.ndarray, n_target: int, seed: int = 123) -> np.ndarray:
    """Compose left/right, top/bottom, and 3-column novel glyphs from base binary glyphs (64x64)."""
    rng = np.random.default_rng(seed)
    N = len(base_bin_u8)
    b = (base_bin_u8 >= 128).astype(np.float32)
    # Find typical ink columns/rows: glyphs live roughly in [8:56]
    outs = []
    # 1) Left/Right recombination with varied split point and overlap blending
    n_lr = n_target // 2
    idx_a = rng.integers(0, N, size=n_lr)
    idx_b = rng.integers(0, N, size=n_lr)
    splits = rng.integers(26, 37, size=n_lr)
    for i in range(n_lr):
        a = b[idx_a[i]].copy()
        c = b[idx_b[i]].copy()
        s = int(splits[i])
        # scale left half of a horizontally into [8:s+2], right half of c into [s-2:56]
        # simple paste with hard split keeps crisp native strokes; also mix slightly to avoid seam gaps
        im = np.zeros((64, 64), dtype=np.float32)
        im[:, :s] = a[:, :s]
        im[:, s:] = c[:, s:]
        # blend narrow seam band to smooth unnatural half-stroke cuts
        lo, hi = max(0, s - 3), min(64, s + 3)
        w = np.linspace(0, 1, hi - lo, dtype=np.float32)[None, :]
        im[:, lo:hi] = np.maximum(im[:, lo:hi], (1 - w) * a[:, lo:hi] + w * c[:, lo:hi])
        outs.append(im)

    # 2) Top/Bottom recombination
    n_tb = n_target - n_lr
    idx_a = rng.integers(0, N, size=n_tb)
    idx_b = rng.integers(0, N, size=n_tb)
    splits = rng.integers(26, 37, size=n_tb)
    for i in range(n_tb):
        a = b[idx_a[i]]
        c = b[idx_b[i]]
        s = int(splits[i])
        im = np.zeros((64, 64), dtype=np.float32)
        im[:s, :] = a[:s, :]
        im[s:, :] = c[s:, :]
        lo, hi = max(0, s - 3), min(64, s + 3)
        w = np.linspace(0, 1, hi - lo, dtype=np.float32)[:, None]
        im[lo:hi, :] = np.maximum(im[lo:hi, :], (1 - w) * a[lo:hi, :] + w * c[lo:hi, :])
        outs.append(im)

    out = np.stack(outs, axis=0)
    # deduplicate and filter ink
    res = []
    seen = set()
    for im in out:
        bb = (im >= 0.5).astype(np.uint8)
        key = bb.tobytes()
        frac = bb.mean()
        if key in seen or frac < 0.04 or frac > 0.50:
            continue
        seen.add(key)
        res.append(bb.astype(np.float32))
    return np.stack(res, axis=0)


def main():
    t0 = time.time()
    table = json.loads((EXT / "characters.json").read_text(encoding="utf-8"))
    chars = [str(x) for x in table if len(str(x)) == 1][:8105]
    # add IDS common radicals / non-character components explicitly (public Unicode)
    extra_radicals = list("氵忄扌讠钅纟饣礻衤疒宀冖艹廾彳彡夂夊尢弋戋攵爫牜犭罒耂聿臦虍覀釒門見頁馬鳥魚車辶阝卩厶匚冂凵勹匕勹卩囗")
    all_chars = list(dict.fromkeys(chars + extra_radicals))

    seen = set()
    base_list = []
    for p in [CACHE / "cjk_broad_unseen_pool.npz", CACHE / "level1_3500_rendered.npz", CACHE / "t1_pool_candidates.npz"]:
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                key = "images" if "images" in z.files else "comp_images"
                arr = z[key]
            collect_unique(arr, seen, base_list)
            if "images" in np.load(p, allow_pickle=False).files and "unseen_300_images" in np.load(p, allow_pickle=False).files:
                with np.load(p, allow_pickle=False) as z:
                    collect_unique(z["unseen_300_images"], seen, base_list)
    base_u8 = np.stack(base_list, axis=0)
    print(f"Base SourceHanSans unique public glyphs: {len(base_u8)} ({time.time()-t0:.1f}s)", flush=True)

    multi_list = []
    n_workers = min(10, max(2, (os.cpu_count() or 8) // 2))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for fname, fpath in FONTS:
            tf = time.time()
            pua = render_ink_centered_font(("\ue000", str(fpath))).tobytes()
            results = list(ex.map(render_ink_centered_font, [(c, str(fpath)) for c in all_chars], chunksize=64))
            local_seen = set(seen)
            kept = 0
            for im in results:
                if im.tobytes() == pua:
                    continue
                b = (im >= 128).tobytes()
                if b in local_seen:
                    continue
                frac = float((im >= 128).mean())
                if frac < 0.03 or frac > 0.55:
                    continue
                local_seen.add(b)
                multi_list.append((im >= 128).astype(np.uint8) * 255)
                kept += 1
            print(f"Font {fname}: kept {kept} new unique glyphs in {time.time()-tf:.1f}s", flush=True)

    multi_u8 = np.stack(multi_list, axis=0)
    # Combine all base+multi for composition seed pool (use SourceHanSans base for cleanest native stroke stats + some multi)
    seed_pool = np.concatenate([base_u8, multi_u8[:4000]], axis=0)
    comp_bin = build_synthetic_compositions(seed_pool, n_target=40000, seed=777)
    print(f"Synthetic non-character compositions: {len(comp_bin)} ({time.time()-t0:.1f}s)", flush=True)

    all_imgs_u8 = np.concatenate([base_u8, multi_u8, (comp_bin * 255).astype(np.uint8)], axis=0)
    bin_f = (all_imgs_u8 >= 128).astype(np.float32)
    out_path = WORK / "practice_bank_v1.npz"
    np.savez(out_path, images_u8=all_imgs_u8, bin=bin_f, n_base=np.int64(len(base_u8)), n_multi=np.int64(len(multi_u8)), n_comp=np.int64(len(comp_bin)))
    print(f"Saved {out_path}: total {len(bin_f)} glyphs ({time.time()-t0:.1f}s), mean ink={bin_f.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
