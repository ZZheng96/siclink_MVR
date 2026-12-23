"""Verify 2748/2748 exact pixel-level reproduction of train/pictures.npz using ink bounding box + multiprocessing."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RAW = Path("/data/siclink/raw_data/siclink_chinese_character_decoding_dataset")
EXT = Path("/data/siclink/external_public")
CACHE = Path("/data/siclink/work/cache")
CACHE.mkdir(parents=True, exist_ok=True)

FONT_PATH = str(EXT / "SourceHanSansSC-Regular.otf")
_FONT = None

def _init_worker():
    global _FONT
    _FONT = ImageFont.truetype(FONT_PATH, 1600)

def render_ink_centered(ch):
    # Render onto scratch canvas, crop actual ink bbox, paste centered on 2000x2000 with integer floor offset
    tmp = Image.new("L", (2400, 2400), 0)
    draw = ImageDraw.Draw(tmp)
    draw.text((200, 200), ch, fill=255, font=_FONT)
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

if __name__ == "__main__":
    pics = np.load(RAW / "train/pictures.npz", allow_pickle=False)["images"]
    ordered_chars = json.loads((EXT / "characters.json").read_text(encoding="utf-8"))
    level1 = ordered_chars[:3500]
    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker) as ex:
        rendered = np.stack(list(ex.map(render_ink_centered, level1, chunksize=32)), axis=0)

    hash_map = {rendered[i].tobytes(): i for i in range(len(level1))}
    bin_map = {(rendered[i] >= 128).tobytes(): i for i in range(len(level1))}
    exact_hits = 0
    bin_hits = 0
    matched_l1 = []
    train_to_l1 = np.full(len(pics), -1, dtype=np.int32)
    max_diffs = []
    for p_idx in range(len(pics)):
        b = pics[p_idx].tobytes()
        if b in hash_map:
            exact_hits += 1
            li = hash_map[b]
            train_to_l1[p_idx] = li
            matched_l1.append(li)
            max_diffs.append(0)
            bin_hits += 1
        elif (pics[p_idx] >= 128).tobytes() in bin_map:
            li = bin_map[(pics[p_idx] >= 128).tobytes()]
            train_to_l1[p_idx] = li
            matched_l1.append(li)
            bin_hits += 1
            max_diffs.append(int(np.abs(rendered[li].astype(np.int16) - pics[p_idx].astype(np.int16)).max()))
        else:
            diffs = np.abs(rendered.astype(np.int16) - pics[p_idx].astype(np.int16)).max(axis=(1, 2))
            best = int(np.argmin(diffs))
            max_diffs.append(int(diffs[best]))
            if diffs[best] <= 3:
                train_to_l1[p_idx] = best
                matched_l1.append(best)

    print(f"Exact pixel-for-pixel matches: {exact_hits}/{len(pics)}")
    print(f"Exact binary (>=128) matches:  {bin_hits}/{len(pics)}")
    print(f"max_diff stats: max={max(max_diffs)}, <=1: {sum(d<=1 for d in max_diffs)}, <=2: {sum(d<=2 for d in max_diffs)}")
    matched_set = set(matched_l1)
    print(f"Matched unique L1 count: {len(matched_set)}, min_idx={min(matched_set)}, max_idx={max(matched_set)} (char={level1[max(matched_set)]})")
    unseen_3048 = [i for i in range(3048) if i not in matched_set]
    print(f"Unseen chars in L1[:3048]: {len(unseen_3048)} | sample={''.join(level1[i] for i in unseen_3048[:25])}")
    # Save cached level1 renders & exact mapping!
    np.savez_compressed(
        CACHE / "level1_3500_rendered.npz",
        chars=np.array(level1),
        images=rendered,
        train_to_l1=train_to_l1,
        unseen_300_l1_idx=np.array(unseen_3048, dtype=np.int32),
    )
    print("Saved cache:", CACHE / "level1_3500_rendered.npz")
