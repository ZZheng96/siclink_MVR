"""实验114合成测试：只验证公式、增益不变性、输入校验与确定性；不读真实数据。"""

import numpy as np

import run


def reference_scores(observations, rate):
    """float64手工参考：x@log(rate).T - (Σx)@log(Σrate)。"""
    x = np.asarray(observations, dtype=np.float64)
    r = np.asarray(rate, dtype=np.float64)
    return x @ np.log(r).T - x.sum(axis=1, keepdims=True) @ np.log(r.sum(axis=1)[None, :])


def test_matches_manual_formula():
    rng = np.random.default_rng(114)
    observations = rng.integers(0, 20, size=(7, 11)).astype(np.float32)
    rate = rng.uniform(0.2, 3.0, size=(5, 11)).astype(np.float32)
    actual = run.profile_gain_poisson_scores(observations, rate, "cpu", batch_size=3)
    expected = reference_scores(observations, rate)
    assert actual.shape == (7, 5) and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)


def test_profile_gain_invariance():
    """profile掉每行正增益后，逐行缩放观测不改变排序。"""
    rng = np.random.default_rng(7)
    observations = rng.integers(1, 30, size=(6, 13)).astype(np.float32)
    rate = rng.uniform(0.2, 3.0, size=(9, 13)).astype(np.float32)
    gains = rng.uniform(0.05, 20.0, size=(6, 1)).astype(np.float32)
    base = run.profile_gain_poisson_scores(observations, rate, "cpu")
    scaled = run.profile_gain_poisson_scores(observations * gains, rate, "cpu")
    assert np.array_equal(base.argmax(axis=1), scaled.argmax(axis=1))


def test_ordinary_poisson_is_not_gain_invariant():
    """普通Poisson的R*Σrate项不随观测缩放，构造反例证明排序可翻转。"""
    observations = np.array([[10.0, 0.0]], dtype=np.float32)
    rate = np.array([[1.0, 1.0], [10.0, 1e-4]], dtype=np.float32)
    repeat = 1
    before = run.EXP51.poisson_scores(observations, rate, repeat, "cpu")
    after = run.EXP51.poisson_scores(observations * 0.1, rate, repeat, "cpu")
    assert before.argmax(axis=1)[0] != after.argmax(axis=1)[0]


def test_input_validation():
    rate = np.ones((3, 4), dtype=np.float32)
    for bad_observations in (
        np.array([[-1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32),
    ):
        try:
            run.profile_gain_poisson_scores(bad_observations, rate, "cpu")
        except ValueError:
            pass
        else:
            raise AssertionError("非法观测未被拒绝")
    bad_rate = rate.copy()
    bad_rate[1, 2] = 0.0
    try:
        run.profile_gain_poisson_scores(np.ones((1, 4), dtype=np.float32), bad_rate, "cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("零rate未被拒绝")


def test_determinism():
    rng = np.random.default_rng(42)
    observations = rng.integers(0, 50, size=(4, 8)).astype(np.float32)
    rate = rng.uniform(0.1, 2.0, size=(6, 8)).astype(np.float32)
    first = run.profile_gain_poisson_scores(observations, rate, "cpu")
    second = run.profile_gain_poisson_scores(observations, rate, "cpu")
    assert np.array_equal(first, second)


def main():
    test_matches_manual_formula()
    test_profile_gain_invariance()
    test_ordinary_poisson_is_not_gain_invariant()
    test_input_validation()
    test_determinism()
    print("114 synthetic tests passed: formula/invariance/validation/determinism")


if __name__ == "__main__":
    main()
