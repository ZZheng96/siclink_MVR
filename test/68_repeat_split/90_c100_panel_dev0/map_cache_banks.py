"""Identify the exact (config, seed) mapping of the cached transfer_head_v1 banks.

Prints the full 6x6 correlation matrix between freshly extracted hidden features
(for every repeat_bench_v1 config at seed 42) and the six cached config slots,
then tries normalizer variants for the best pair.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "siclink_research_tmp"))

import verify_hidden_extractor as V  # noqa: E402

RUNS = V.RUNS
SEED = 42
ROWS = np.arange(100)


def extract(run, width, mouse, session, repeat, seed, norm_run=None, layer=slice(None, -1)):
    from src.final import apply_session_normalizer, checkpoint_path
    from src.neural import load_classifier

    raw, y = V.counts_and_targets(mouse, session, repeat, width)
    folder = V.OUT / (norm_run or run) / "task3" / mouse
    with np.load(folder / f"session{session}_normalizer.npz") as f:
        x = apply_session_normalizer(raw, (f["mean"], f["scale"]))
    model = load_classifier(checkpoint_path(V.OUT / run, "task3", mouse, seed), device=V.DEVICE)
    xt = torch.from_numpy(x.astype(np.float32)).to(V.DEVICE)
    with torch.inference_mode():
        z = torch.log1p(xt.clamp_min(0))
        z = (z - model.feature_mean) / model.feature_scale
        h = model.network[layer](z).float().cpu().numpy()
    order = np.argsort(y, kind="stable")
    pos = np.searchsorted(y[order], ROWS)
    return h[order[pos]]


def corr(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    cached = np.load(ROOT / "data/derived/transfer_head_v1/m1_hidden.npz")["F"][:, 0, 0, 3]
    hs = []
    for run, width in RUNS:
        hs.append(extract(run, width, "mice1", 1, 4, SEED))
        print("extracted", run, width, flush=True)
    print("rows = fresh config, cols = cached slot")
    best = {}
    for i, (run, width) in enumerate(RUNS):
        row = [corr(hs[i], cached[j]) for j in range(6)]
        best[run] = int(np.argmax(row))
        print(f"{run:>10} w={width:<4} " + " ".join(f"{v:6.3f}" for v in row), flush=True)
    print("best cache slot per run:", best, flush=True)
    # full-gallery check: normalizer from another run of the same width
    for run, width in RUNS:
        if best[run] >= 0:
            for norm_run, norm_w in RUNS:
                if norm_w != width or norm_run == run:
                    continue
                h = extract(run, width, "mice1", 1, 4, SEED, norm_run=norm_run)
                print(f"norm from {norm_run} for model {run}: corr="
                      f"{corr(h, cached[best[run]]):.4f}", flush=True)


if __name__ == "__main__":
    main()
