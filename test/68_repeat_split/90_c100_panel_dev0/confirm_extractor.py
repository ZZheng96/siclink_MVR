"""Confirm the exact extractor on all 18 banks and identify the base logit sets."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "siclink_research_tmp"))

import map_cache_banks as M  # noqa: E402
from src.final import apply_session_normalizer, checkpoint_path  # noqa: E402
from src.neural import load_classifier  # noqa: E402

CACHE = ROOT / "data/derived/transfer_head_v1"
K = 100


def feats(mouse, session, repeat, run, width):
    raw, y = M.V.counts_and_targets(mouse, session, repeat, width)
    folder = M.V.OUT / run / "task3" / mouse
    with np.load(folder / f"session{session}_normalizer.npz") as f:
        x = apply_session_normalizer(raw, (f["mean"], f["scale"]))
    order = np.argsort(y, kind="stable")
    return x, order[np.searchsorted(y[order], np.arange(K))]


def forward(run, mouse, session, repeat, width, seed):
    """Hidden (512) and full logits (2748) for the 100 panel rows."""
    x, idx = feats(mouse, session, repeat, run, width)
    model = load_classifier(checkpoint_path(M.V.OUT / run, "task3", mouse, seed), device=M.V.DEVICE)
    xt = torch.from_numpy(x[idx].astype(np.float32)).to(M.V.DEVICE)
    with torch.inference_mode():
        h = model.network[:-1](xt).float().cpu().numpy()
        logits = model.network(xt).float().cpu().numpy()
    return h, logits


def corr(a, b):
    return M.corr(a, b)


def main():
    cached = np.load(CACHE / "m1_hidden.npz")["F"]
    hits = {}
    for ci, (run, width) in enumerate(M.RUNS):
        for si, seed in enumerate(M.V.SEEDS):
            h, _ = forward(run, "mice1", 1, 4, width, seed)
            for cj in range(6):
                for sj in range(3):
                    if corr(h, cached[cj, sj, 0, 3]) > 0.999:
                        hits[(ci, si)] = (cj, sj)
        print("hidden", run, "checked", flush=True)
    print("hidden mapping (fresh ci,si)->(cache cj,sj):", hits, flush=True)
    print("cache slots covered:", sorted({v[0] for v in hits.values()}), flush=True)

    # base logit sets
    logits = {}
    for ci, (run, width) in enumerate(M.RUNS):
        acc = []
        for seed in M.V.SEEDS:
            _, lg = forward(run, "mice1", 1, 4, width, seed)
            acc.append(lg[:, :K])
        logits[ci] = np.mean(acc, 0)
    ref = np.load(ROOT / "test/68_repeat_split/86_transfer_head_soup/config_logits.npz")
    for name in ("c0", "c4", "mean6"):
        target = ref[name][0, 3]
        scores = {f"cfg{i}": corr(logits[i], target) for i in range(6)}
        scores["mean6"] = corr(np.mean([logits[i] for i in range(6)], 0), target)
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
        print(name, "best:", [(k, round(v, 4)) for k, v in top], flush=True)


if __name__ == "__main__":
    main()
