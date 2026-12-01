"""Pin down the exact hidden-feature layer/dtype used by transfer_head_v1."""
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

SLOTS = {"e53_10e7": 0, "e53_25e12": 1, "e53_50e9": 2, "v5_125e7": 3, "v5_250e7": 4, "v5_50e7": 5}


def hidden(run, width, layer, bf16):
    raw, y = M.V.counts_and_targets("mice1", 1, 4, width)
    folder = M.V.OUT / run / "task3" / "mice1"
    with np.load(folder / "session1_normalizer.npz") as f:
        x = apply_session_normalizer(raw, (f["mean"], f["scale"]))
    model = load_classifier(checkpoint_path(M.V.OUT / run, "task3", "mice1", 42), device=M.V.DEVICE)
    xt = torch.from_numpy(x.astype(np.float32)).to(M.V.DEVICE)
    with torch.inference_mode():
        use_bf16 = bf16 and M.V.DEVICE == "cuda"
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z = torch.log1p(xt.clamp_min(0))
            z = (z - model.feature_mean) / model.feature_scale
            h = model.network[:layer](z).float().cpu().numpy()
    order = np.argsort(y, kind="stable")
    return h[order[np.searchsorted(y[order], M.ROWS)]]


def main():
    cached = np.load(ROOT / "data/derived/transfer_head_v1/m1_hidden.npz")["F"][:, 0, 0, 3]
    for run, width in (("e53_10e7", 10), ("e53_50e9", 50), ("v5_250e7", 250)):
        slot = SLOTS[run]
        for layer in (3, 4, 5, 6, 7):
            try:
                h32 = hidden(run, width, layer, False)
            except RuntimeError:
                continue
            if h32.shape[1] != 512:
                print(run, "layer", layer, "dim", h32.shape[1], flush=True)
                continue
            h16 = hidden(run, width, layer, True)
            print(f"{run} layer {layer}: fp32 {M.corr(h32, cached[slot]):.4f}  "
                  f"bf16 {M.corr(h16, cached[slot]):.4f}", flush=True)


if __name__ == "__main__":
    main()
