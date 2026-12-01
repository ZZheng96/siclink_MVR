"""Generic extractor: production hidden banks + base logits for ANY 100-class panel.

Verified to reproduce data/derived/transfer_head_v1/*_hidden.npz exactly
(correlation 1.000 on all 18 banks) and the three base logit sets of
86_transfer_head_soup/config_logits.npz:
    c0    = config e53_10e7, mean over seeds
    c4    = config v5_250e7, mean over seeds
    mean6 = mean over the six configs, each averaged over seeds

Output per mouse: F (6,3,4,4,100,512) hidden banks and
                  L (6,4,4,100,100) per-config seed-averaged logits on the panel classes.
"""
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))

from src.final import apply_session_normalizer, checkpoint_path  # noqa: E402
from src.neural import load_classifier  # noqa: E402

import r4_benchmark as B  # noqa: E402

OUT = ROOT / "data/derived/repeat_bench_v1"
SPLIT = ROOT / "data/derived/repeat_split_v1"
UNITS = {"mice1": 134, "mice2": 78}
SESSIONS = (1, 2, 3, 4)
REPEATS = (1, 2, 3, 4)
SEEDS = (42, 202, 777)
# cache order of transfer_head_v1 config axis
RUNS = (("e53_10e7", 10), ("e53_25e12", 25), ("e53_50e9", 50),
        ("v5_125e7", 125), ("v5_250e7", 250), ("v5_50e7", 50))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def counts(mouse, session, repeat, width):
    with np.load(SPLIT / mouse / f"session{session}_repeat{repeat}.npz", allow_pickle=False) as f:
        ev = SimpleNamespace(spike_samples=f["spike_samples"], unit_index=f["unit_index"],
                             trial_ptr=f["trial_ptr"], n_units=UNITS[mouse],
                             sample_rate_hz=30000, window_ms=250)
        y = f["target"].astype(np.int64)
    return B.trial_count_features(ev, width), y


def extract(mouse, classes, out_path, log=print):
    classes = np.asarray(sorted(classes), dtype=np.int64)
    n = len(classes)
    F = np.zeros((6, 3, 4, 4, n, 512), np.float32)
    L = np.zeros((6, 4, 4, n, n), np.float32)
    cache = {}
    for si, s in enumerate(SESSIONS):
        for ri, r in enumerate(REPEATS):
            for ci, (run, width) in enumerate(RUNS):
                key = (s, r, width)
                if key not in cache:
                    cache[key] = counts(mouse, s, r, width)
                x_all, y = cache[key]
                folder = OUT / run / "task3" / mouse
                with np.load(folder / f"session{s}_normalizer.npz") as f:
                    x = apply_session_normalizer(x_all, (f["mean"], f["scale"]))
                order = np.argsort(y, kind="stable")
                rows = order[np.searchsorted(y[order], classes)]
                xt = torch.from_numpy(x[rows].astype(np.float32)).to(DEVICE)
                acc = np.zeros((n, n), np.float32)
                for sj, seed in enumerate(SEEDS):
                    model = load_classifier(checkpoint_path(OUT / run, "task3", mouse, seed),
                                            device=DEVICE)
                    with torch.inference_mode():
                        F[ci, sj, si, ri] = model.network[:-1](xt).float().cpu().numpy()
                        acc += model.network(xt).float().cpu().numpy()[:, classes]
                L[ci, si, ri] = acc / len(SEEDS)
            log(f"{mouse} s{s}r{r} done")
    np.savez_compressed(out_path, F=F, L=L, classes=classes)
    return F, L


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "c0c99"
    classes = ([int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2
               else list(range(100)))
    for mouse in ("mice1", "mice2"):
        path = ROOT / f"siclink_research_tmp/panel_{name}_{mouse}.npz"
        extract(mouse, classes, path)
        print("wrote", path, flush=True)
