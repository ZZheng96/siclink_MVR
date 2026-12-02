"""Train the production 2748-class extractor with different data budgets.

mode=15of16 : mice1 uses all blocks except session1/repeat4 (15/16); mice2 all 16.
mode=12of16 : mice1 and mice2 use repeat1-3 only (12/16) - the frozen benchmark
              budget, retrained here with the *same* recipe so the only change is
              the amount of data.

Recipe: 50 ms counts, hidden 512, dropout 0.2, wd 1e-3, 7 epochs, seeds 42/202/777,
session normalisation and encoding auxiliary alpha 0.01.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))

import r4_benchmark as B  # noqa: E402
from src.dataloader import load_images  # noqa: E402
from src.features import FeatureBlock, trial_count_features  # noqa: E402
from src.final import train_task  # noqa: E402

SPLIT = ROOT / "data/derived/repeat_split_v1"
DATA = ROOT / ("data/siclink-mouse-visual-reconstruction-bci-challenge/"
               "siclink_chinese_character_decoding_dataset")
BIN_MS = 50
EPOCHS = 7
SEEDS = (42, 202, 777)


def counts_for(mouse, session, repeat, bin_ms):
    with np.load(SPLIT / mouse / f"session{session}_repeat{repeat}.npz", allow_pickle=False) as z:
        y = z["target"].astype(np.int64)
        ev = SimpleNamespace(spike_samples=z["spike_samples"], unit_index=z["unit_index"],
                             trial_ptr=z["trial_ptr"], n_units=B.UNITS[mouse],
                             sample_rate_hz=30000, window_ms=250)
        x = trial_count_features(ev, bin_ms=bin_ms)
    return x, y


def block(mouse, session, repeats, bin_ms):
    parts = [counts_for(mouse, session, r, bin_ms) for r in repeats]
    x = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    n = len(y)
    return FeatureBlock(
        mouse=mouse, session=f"session{session}", split="train", task="task3",
        sample_ids=np.arange(n).astype(np.str_), group_ptr=np.arange(n + 1),
        targets=y, features=x, n_units=B.UNITS[mouse], bin_ms=bin_ms,
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "15of16"
    out = ROOT / f"data/derived/c100_{mode}_v1"
    m1_repeats = {1: (1, 2, 3)} if mode == "15of16" else {1: (1, 2, 3), 2: (1, 2, 3),
                                                          3: (1, 2, 3), 4: (1, 2, 3)}
    if mode == "15of16":
        m1_repeats = {2: (1, 2, 3, 4), 3: (1, 2, 3, 4), 4: (1, 2, 3, 4)}
        m1_repeats[1] = (1, 2, 3)
    images = (load_images(DATA) >= 128).astype(np.float32)
    config = json.loads((ROOT / "src/final_config.json").read_text(encoding="utf-8"))
    config["name"] = f"c100_{mode}_v1"
    config["task3"].update({
        "bin_ms": BIN_MS, "epochs": {"mice1": EPOCHS, "mice2": EPOCHS},
        "dropout": 0.2, "seeds": list(SEEDS), "session_norm": True,
        "assignment": True, "encoding_alpha": 0.01,
        "prototype_continuous": {"enabled": True, "temperature": 1.0,
                                 "fusion": "equal_row_zscore_mlp_encoding_continuous"},
    })
    m2_repeats = {s: (1, 2, 3, 4) if mode == "15of16" else (1, 2, 3) for s in (1, 2, 3, 4)}
    for mouse, reps in (("mice1", m1_repeats), ("mice2", m2_repeats)):
        blocks = [block(mouse, s, reps[s], BIN_MS) for s in (1, 2, 3, 4)]
        print(mouse, "blocks:", [len(b.targets) for b in blocks], flush=True)
        train_task(config, "task3", out, images=images, blocks=blocks, split=None,
                   skip_existing=True, device="cuda")
        del blocks
    print("done", mode, out, flush=True)


if __name__ == "__main__":
    main()
