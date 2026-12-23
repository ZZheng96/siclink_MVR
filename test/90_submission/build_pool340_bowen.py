"""Deterministically build pool340_bowen.npz (300 exact table-unseen + 40 Bowen unseen chars).

Requires Source Han Sans SC Regular (SIL OFL) font file (SourceHanSansCN-Regular.otf or SourceHanSansSC-Regular.otf).
Reproduces T1 binary candidate glyphs matching train/pictures.npz stimulation rendering pixel-for-pixel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "v10_port" / "src"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default=None, help="Path to SourceHanSansSC-Regular.otf / SourceHanSansCN-Regular.otf")
    ap.add_argument("--out", default=str(HERE / "pool340_bowen.npz"))
    args = ap.parse_args()

    font_candidates = [args.font] if args.font else []
    font_candidates += [
        r"D:\data\siclink\releases\SourceHanSansCN-Regular.otf",
        r"D:\data\siclink\releases\SourceHanSansSC-Regular.otf",
        r"D:\data\siclink\external_public\SourceHanSansSC-Regular.otf",
        "SourceHanSansSC-Regular.otf",
    ]
    font_path = next((p for p in font_candidates if p and Path(p).exists()), None)
    if font_path is None:
        raise FileNotFoundError("Source Han Sans SC Regular .otf not found; pass --font <path>")

    import sys
    sys.path.insert(0, str(SRC))
    import build_t1_candidates as btc
    btc.FONT_PATH = str(font_path)
    btc._init_worker()

    unseen300 = json.loads((HERE / "exact_unseen300.json").read_text(encoding="utf-8"))["unseen300"]
    bowen40 = json.loads((HERE / "extra40_compare.json").read_text(encoding="utf-8"))["bowen40"]
    chars = list(unseen300) + list(bowen40)
    assert len(chars) == 340, len(chars)

    gray = np.stack([btc.render_ink_centered(c)[0] for c in chars]).astype(np.uint8)
    binp = ((gray >= 128).astype(np.uint8)) * 255
    out = Path(args.out)
    np.savez(out, chars=np.array(chars), gray340=gray, bin340=binp)
    print(f"Saved {out} (340 glyphs) using font {font_path}", flush=True)


if __name__ == "__main__":
    main()
