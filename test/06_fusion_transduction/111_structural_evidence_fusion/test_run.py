"""不接触真实数据或候选指标的轻量合成单测。"""

import unittest

import numpy as np

import run as experiment
from src.features import FeatureBlock


class StructuralFusionTests(unittest.TestCase):
    def make_block(self):
        # 三个 sample 各四个 repeat，sample 顺序与 target 排序故意不同。
        features = np.arange(24, dtype=np.float32).reshape(12, 2)
        return FeatureBlock(
            mouse="mice1",
            session="session4",
            split="train",
            task="train",
            sample_ids=np.asarray(["s0", "s1", "s2"]),
            group_ptr=np.asarray([0, 4, 8, 12]),
            targets=np.asarray([2, 0, 1]),
            features=features,
            n_units=2,
            bin_ms=50,
        )

    def test_repeat_grouping_and_target_row_alignment(self):
        block = self.make_block()
        raw, targets, raw_counts, grouped = experiment.prepare_repeat_arrays(
            block, np.arange(block.n_trials)
        )
        np.testing.assert_array_equal(targets, [0, 1, 2])
        # target0 对应原 sample1（第 4--7 行），不是按 target 跨块拼接。
        np.testing.assert_array_equal(grouped[0], block.features[4:8])
        np.testing.assert_array_equal(grouped[1], block.features[8:12])
        np.testing.assert_array_equal(grouped[2], block.features[0:4])
        np.testing.assert_allclose(raw_counts, grouped.mean(axis=1))
        np.testing.assert_array_equal(raw, block.features)

    def test_formal_training_independent_rows_group_by_public_target(self):
        # 正式公开训练块每行一个 repeat，同字四行按稳定 target 排序组成原 sample。
        labels = np.asarray([2, 0, 1, 0, 2, 1, 1, 2, 0, 2, 1, 0])
        block = FeatureBlock(
            mouse="mice1", session="session4", split="train", task="train",
            sample_ids=np.asarray([f"s{i}" for i in range(12)]),
            group_ptr=np.arange(13), targets=labels,
            features=np.arange(24, dtype=np.float32).reshape(12, 2),
            n_units=2, bin_ms=50,
        )
        raw, targets, raw_counts, grouped = experiment.prepare_repeat_arrays(
            block, np.arange(block.n_trials)
        )
        order = np.argsort(labels, kind="stable")
        np.testing.assert_array_equal(targets, [0, 1, 2])
        np.testing.assert_array_equal(grouped, block.features[order].reshape(3, 4, 2))
        np.testing.assert_allclose(raw_counts, grouped.mean(axis=1))
        np.testing.assert_array_equal(raw, block.features)

    def test_all_four_by_three_logits_share_one_normalizer(self):
        block = self.make_block()
        raw, _, _, grouped = experiment.prepare_repeat_arrays(block, np.arange(block.n_trials))
        calls = []

        def fake_predict(model, features, device):
            calls.append((model, features.copy()))
            return np.stack((features[:, 0] + model, features[:, 1] - model), axis=1)

        actual = experiment.repeat_posterior_scores(
            raw, grouped, [0, 10, 100], "cpu", predictor=fake_predict
        )
        normalizer = experiment.prod.fit_session_normalizer(raw)
        expected_parts = []
        expected_call = 0
        for repeat in range(4):
            normalized = experiment.prod.apply_session_normalizer(grouped[:, repeat], normalizer)
            for model in (0, 10, 100):
                np.testing.assert_allclose(calls[expected_call][1], normalized)
                expected_parts.append(np.stack(
                    (normalized[:, 0] + model, normalized[:, 1] - model), axis=1
                ))
                expected_call += 1
        self.assertEqual(len(calls), 12)
        np.testing.assert_allclose(actual, np.mean(expected_parts, axis=0), rtol=1e-6, atol=1e-6)

    def test_repeat_permutation_invariance(self):
        block = self.make_block()
        raw, _, _, grouped = experiment.prepare_repeat_arrays(block, np.arange(block.n_trials))

        def fake_predict(model, features, device):
            return np.stack((features[:, 0] + model, features[:, 1] - model), axis=1)

        original = experiment.repeat_posterior_scores(
            raw, grouped, [0, 10, 100], "cpu", predictor=fake_predict
        )
        permuted = experiment.repeat_posterior_scores(
            raw, grouped[:, [2, 0, 3, 1]], [0, 10, 100], "cpu", predictor=fake_predict
        )
        np.testing.assert_allclose(permuted, original, rtol=1e-6, atol=1e-6)

    def test_raw_rank_is_before_hungarian_and_prediction_is_after(self):
        scores = np.asarray([[5, 4, 0], [5, 0, 0]], dtype=np.float32)
        top, assigned = experiment.preassignment_outputs(scores, top_n=2)
        # 两行原始 argmax 都是 0；Hungarian 必须把第一行改配为 1。
        np.testing.assert_array_equal(top[:, 0], [0, 0])
        np.testing.assert_array_equal(assigned, [1, 0])
        targets = np.asarray([1, 0])
        self.assertEqual(float(np.mean(top[:, 0] == targets)), 0.5)
        self.assertEqual(float(np.mean(np.any(top == targets[:, None], axis=1))), 1.0)
        self.assertEqual(float(np.mean(assigned == targets)), 1.0)

    def test_tune_screen_requires_each_mouse_to_pass(self):
        passing = {"groups": {
            "mice1/session4": {"ocf_mean": 0.1, "raw_top1": 0.0},
            "mice2/session4": {"ocf_mean": 0.2, "raw_top1": 0.1},
        }}
        self.assertTrue(experiment.tune_screen_passed(passing))
        zero_ocf = {"groups": {
            "mice1/session4": {"ocf_mean": 0.0, "raw_top1": 0.2},
            "mice2/session4": {"ocf_mean": 1.0, "raw_top1": 0.2},
        }}
        self.assertFalse(experiment.tune_screen_passed(zero_ocf))
        lower_raw = {"groups": {
            "mice1/session4": {"ocf_mean": 1.0, "raw_top1": -0.001},
            "mice2/session4": {"ocf_mean": 1.0, "raw_top1": 0.2},
        }}
        self.assertFalse(experiment.tune_screen_passed(lower_raw))


if __name__ == "__main__":
    unittest.main(verbosity=2)
