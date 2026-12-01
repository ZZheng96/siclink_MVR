"""Extract production hidden features for an arbitrary set of 100 classes.

Verifies the extractor against the cached c0-c99 hidden banks
(data/derived/transfer_head_v1/*_hidden.npz) before being used on a new panel.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))

import r4_benchmark as B  # noqa: E402
from src.dataloader import load_images  # noqa: E402
from src.final import apply_session_normalizer, checkpoint_path  # noqa: E402
from src.neural import load_classifier  # noqa: E402

RUNS = (("e53_10e7", 10), ("e53_25e12", 25), ("e53_50e9", 50),
        ("v5_50e7", 50), ("v5_125e7", 125), ("v5_250e7", 250))
SEEDS = (42, 202, 777)
OUT = ROOT / "data/derived/repeat_bench_v1"
SPLIT = ROOT / "data/derived/repeat_split_v1"
UNITS = {"mice1": 134, "mice2": 78}
DATA = ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def counts_and_targets(mouse, session, repeat, width):
    path = SPLIT / mouse / f"session{session}_repeat{repeat}.npz"
    with np.load(path, allow_pickle=False) as f:
        event = SimpleNamespace(**{k: f[k] for k in ("spike_samples", "unit_index", "trial_ptr")},
                                n_units=UNITS[mouse], sample_rate_hz=30000, window_ms=250)
        y = f["target"].astype(np.int64)
    return B.trial_count_features(event, width), y


def hidden_for(run, width, mouse, session, repeat, seed, rows):
    raw, y = counts_and_targets(mouse, session, repeat, width)
    folder = OUT / run / "task3" / mouse
    with np.load(folder / f"session{session}_normalizer.npz") as f:
        x = apply_session_normalizer(raw, (f["mean"], f["scale"]))
    model = load_classifier(checkpoint_path(OUT / run, "task3", mouse, seed), device=DEVICE)
    xt = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    with torch.inference_mode():
        z = torch.log1p(xt.clamp_min(0))
        z = (z - model.feature_mean) / model.feature_scale
        h = model.network[:-1](z).float().cpu().numpy()
    order = np.argsort(y, kind="stable")
    pos = np.searchsorted(y[order], rows)
    return h[order[pos]]


def main():
    rows = np.arange(100)
    cached = np.load(ROOT / "data/derived/transfer_head_v1/m1_hidden.npz")["F"]
    print("cached shape", cached.shape, flush=True)
    best = {}
    for ci, (run, width) in enumerate(RUNS):
        for seed in SEEDS:
            h = hidden_for(run, width, "mice1", 1, 4, seed, rows)
            for cj in range(6):
                # compare with every cached config slot to discover the order
                ref = cached[cj, SEEDS.index(seed), 0, 3]
                c = float(np.corrcoef(h.ravel(), ref.ravel())[0, 1])
                if c > 0.9:
                    best[(ci, seed)] = (cj, round(c, 4))
        print(run, "done", flush=True)
    print("matches (run,seed) -> (cache config, corr):")
    for k in sorted(best):
        print("  ", RUNS[k[0]][0], k[1], "->", best[k], flush=True)
    found = {v[0] for v in best.values()}
    print("cache config slots matched:", sorted(found))


if __name__ == "__main__":
    main()
