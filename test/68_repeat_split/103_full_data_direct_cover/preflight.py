"""在合成数据上预检全部候选的16块拟合布局、四次推理接口和直接编码。"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from core import (
    DATA, EVAL_BLOCKS, SUPPORT_BLOCKS, WORK, check_support_only_design, direct_coverage,
)
from src.dataloader import load_images

WORK.mkdir(parents=True, exist_ok=True)
D = 134 * 50


def name_of(spec):
    return spec["name"] if isinstance(spec, dict) else str(spec)


def make_counts(seed, n):
    rng = np.random.default_rng(seed)
    population = 3 * n
    counts = rng.poisson(0.08, size=(16, population, D)).astype(np.float32)
    # 全部块加入稳定的类条件结构；块0-3同时用于拟合和推理。
    for glyph in range(population):
        counts[:, glyph, glyph % D] += 2
    return counts


def assert_state_layout(state, name, n):
    if state["name"].item() != name:
        raise AssertionError(f"{name}: incorrect state name")
    np.testing.assert_array_equal(state["support_blocks"], np.arange(16))
    np.testing.assert_array_equal(state["eval_blocks"], np.arange(4))
    np.testing.assert_array_equal(state["remaining"], (1 + 3 * np.arange(n)).astype(np.int64))
    for key, value in state.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise AssertionError(f"{name}: object state {key}")


def check_scores(scores, name, n):
    scores = np.asarray(scores)
    if scores.shape != (4, n, n) or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise AssertionError(f"{name}: invalid scores {scores.shape}/{scores.dtype}")
    coverage = direct_coverage(scores, np.arange(n))
    assert len(np.unique(coverage["consensus_codes"][coverage["selected"]])) == len(coverage["covered_ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=("all", "statistical", "nonlinear", "kaggle"), default="all"
    )
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args()
    if args.n < 1 or args.n > 32:
        parser.error("--n must be between 1 and 32")
    families = []
    if args.family in {"all", "statistical"}:
        from statistical import STATS_SPECS, run_statistical
        families.append(("statistical", STATS_SPECS, run_statistical))
    if args.family in {"all", "nonlinear"}:
        from nonlinear import NONLINEAR_SPECS, run_nonlinear
        families.append(("nonlinear", NONLINEAR_SPECS, run_nonlinear))
    if args.family in {"all", "kaggle"}:
        from kaggle_task3 import run_kaggle_task3
        families.append(("kaggle", ["kaggle_task3_seed3_fusion"], run_kaggle_task3))
    images = (load_images(DATA) >= 128).astype(np.float32)
    remaining = (1 + 3 * np.arange(args.n)).astype(np.int64)
    counts = make_counts(1001, args.n)
    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        temporary = Path(temporary)
        for family, specs, runner in families:
            for spec in specs:
                name = name_of(spec)
                if family == "statistical":
                    scores, state = runner(spec, counts, remaining, images, device="cuda")
                else:
                    scores, state = runner(
                        spec, counts, remaining, images, temporary / name, device="cuda"
                    )
                check_scores(scores, name, args.n)
                assert_state_layout(state, name, args.n)
                check_support_only_design(np.empty((16, args.n, 1)), remaining)
                print(f"PASS {name}: all16-fit/interface/direct-code", flush=True)
    checked = sum(len(specs) for _, specs, _ in families)
    if args.family == "all" and checked != 26:
        raise AssertionError(f"Expected all 26 candidates, got {checked}")
    assert SUPPORT_BLOCKS == tuple(range(16))
    assert EVAL_BLOCKS == (0, 1, 2, 3)
    print(f"{checked} candidate synthetic all16-fit preflights passed", flush=True)


if __name__ == "__main__":
    main()
