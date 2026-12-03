"""在合成数据上预检全部候选的接口、直接编码和目标session隔离。"""

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np

from core import DATA, WORK, direct_coverage
from src.dataloader import load_images

WORK.mkdir(parents=True, exist_ok=True)
D = 134 * 50


def name_of(spec):
    return spec["name"] if isinstance(spec, dict) else str(spec)


def make_counts(seed, n):
    rng = np.random.default_rng(seed)
    population = 3 * n
    counts = rng.poisson(0.08, size=(16, population, D)).astype(np.float32)
    # 支持块加入稳定的类条件结构；目标块在两个输入间可任意改变。
    for glyph in range(population):
        counts[4:, glyph, glyph % D] += 2
    return counts


def assert_state_equal(first, second, name):
    if set(first) != set(second):
        raise AssertionError(f"{name}: state keys depend on target-session input")
    for key in first:
        a = np.asarray(first[key])
        b = np.asarray(second[key])
        if a.dtype.hasobject or b.dtype.hasobject:
            raise AssertionError(f"{name}: object state {key}")
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"{name}: state layout changed at {key}")
        if np.issubdtype(a.dtype, np.number):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6, err_msg=f"{name}:{key}")
        else:
            np.testing.assert_array_equal(a, b, err_msg=f"{name}:{key}")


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
    rng = np.random.default_rng(909)
    images = (load_images(DATA) >= 128).astype(np.float32)
    remaining = (1 + 3 * np.arange(args.n)).astype(np.int64)
    first = make_counts(1001, args.n)
    second = first.copy()
    second[:4] = rng.poisson(1.2, size=second[:4].shape).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        temporary = Path(temporary)
        for family, specs, runner in families:
            for spec in specs:
                name = name_of(spec)
                spec_a = copy.deepcopy(spec)
                spec_b = copy.deepcopy(spec)
                if family == "statistical":
                    scores_a, state_a = runner(spec_a, first, remaining, images, device="cuda")
                    scores_b, state_b = runner(spec_b, second, remaining, images, device="cuda")
                else:
                    scores_a, state_a = runner(
                        spec_a, first, remaining, images, temporary / f"{name}_a", device="cuda"
                    )
                    scores_b, state_b = runner(
                        spec_b, second, remaining, images, temporary / f"{name}_b", device="cuda"
                    )
                check_scores(scores_a, name, args.n)
                check_scores(scores_b, name, args.n)
                assert_state_equal(state_a, state_b, name)
                print(f"PASS {name}: interface/direct-code/target-session isolation", flush=True)
    checked = sum(len(specs) for _, specs, _ in families)
    if args.family == "all" and checked != 26:
        raise AssertionError(f"Expected all 26 candidates, got {checked}")
    print(f"{checked} candidate synthetic isolation preflights passed", flush=True)


if __name__ == "__main__":
    main()
