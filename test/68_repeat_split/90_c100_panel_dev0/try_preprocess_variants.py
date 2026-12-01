"""Two preprocessing variants that could explain the remaining gap to the cache."""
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

SLOT = 0
RUN, WIDTH = "e53_10e7", 10


def rows_of(y):
    order = np.argsort(y, kind="stable")
    return order[np.searchsorted(y[order], M.ROWS)]


def main():
    cached = np.load(ROOT / "data/derived/transfer_head_v1/m1_hidden.npz")["F"][SLOT, 0, 0, 3]
    raw, y = M.V.counts_and_targets("mice1", 1, 4, WIDTH)
    idx = rows_of(y)
    folder = M.V.OUT / RUN / "task3" / "mice1"
    with np.load(folder / "session1_normalizer.npz") as f:
        sess = apply_session_normalizer(raw, (f["mean"], f["scale"]))
    model = load_classifier(checkpoint_path(M.V.OUT / RUN, "task3", "mice1", 42), device=M.V.DEVICE)
    net = model.network[:-1]

    def run(x_np, apply_model_log, apply_model_scale):
        xt = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(M.V.DEVICE)
        with torch.inference_mode():
            z = xt
            if apply_model_log:
                z = torch.log1p(z.clamp_min(0))
            if apply_model_scale:
                z = (z - model.feature_mean) / model.feature_scale
            return net(z).float().cpu().numpy()

    cands = {
        "session+model_log+model_scale (current)": run(sess, True, True),
        "raw counts + model_log+model_scale": run(raw, True, True),
        "session only": run(sess, False, False),
        "session+model_scale (no extra log)": run(sess, False, True),
        "raw only": run(raw, False, False),
    }
    for name, h in cands.items():
        hh = h[idx]
        print(f"{name:42s} corr={M.corr(hh, cached):.5f}", flush=True)


if __name__ == "__main__":
    main()
