"""实验108 单元测试：指标口径、逐 repeat 独立性与判别式码本确定性。"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import codebooks
import logistic
from run import K, evaluate, summarize


def test_summarize():
    codes = np.array([
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 5],
        [1, 2, 3, 4],
    ])
    entry = summarize(codes, 4)
    assert entry == {"total": 4, "consistent": 3, "unique_consensus": 3,
                     "collision_discards": 0}, entry
    collision = np.array([[1, 1, 7], [1, 1, 7], [1, 1, 7], [1, 1, 7]])
    entry = summarize(collision, 3)
    assert entry["consistent"] == 3
    assert entry["unique_consensus"] == 2
    assert entry["collision_discards"] == 1
    c100 = summarize(np.zeros((4, K), dtype=np.int64), 100)
    assert c100["consistent"] == 100 and c100["unique_consensus"] == 1


def test_evaluate_sessions():
    codes = np.tile(np.arange(K, dtype=np.int64), (16, 1))
    metrics = evaluate(codes)
    assert metrics["all16"]["consistent"] == K
    assert metrics["c100"]["consistent"] == 100
    assert metrics["train_argmax_accuracy"] == 1.0
    for session in metrics["sessions"].values():
        assert session["consistent"] == K


def test_per_repeat_independence():
    rng = np.random.default_rng(0)
    features = [rng.normal(size=(6, 5)).astype(np.float32) for _ in range(4)]
    model = {"kind": "proto", "W": rng.normal(size=(6, 5)).astype(np.float32)}
    before = codebooks.codes(features, model)
    changed = [f.copy() for f in features]
    changed[2] *= 100.0
    after = codebooks.codes(changed, model)
    assert np.array_equal(before[0], after[0])
    assert np.array_equal(before[1], after[1])
    assert np.array_equal(before[3], after[3])


def test_logistic_deterministic(tmp_path=None):
    rng = np.random.default_rng(0)
    classes, dim, blocks = 8, 16, 3
    centers = rng.normal(size=(classes, dim)).astype(np.float32)
    features = []
    for _ in range(blocks):
        features.append((centers + 0.35 * rng.normal(size=(classes, dim))).astype(np.float32))
    first = logistic.fit(features, epochs=150, lr=1e-2, seed=7, device="cpu", verbose=False)
    codes = codebooks.codes(features, first)
    assert first["train_accuracy"] == 1.0
    assert codes.shape == (blocks, classes)
    assert np.array_equal(codes, np.tile(np.arange(classes), (blocks, 1)))
    second = logistic.fit(features, epochs=150, lr=1e-2, seed=7, device="cpu", verbose=False)
    assert np.array_equal(first["W"], second["W"])
    assert np.array_equal(first["bias"], second["bias"])


def main():
    test_summarize()
    test_evaluate_sessions()
    test_per_repeat_independence()
    test_logistic_deterministic()
    print(json.dumps({"tests": "passed", "count": 4}))


if __name__ == "__main__":
    main()
