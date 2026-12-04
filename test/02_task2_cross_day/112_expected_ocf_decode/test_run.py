"""不接触真实数据、模型或 candidate 指标的合成单测。"""

import unittest

import numpy as np

import run as experiment


class ExpectedOCFTests(unittest.TestCase):
    def setUp(self):
        # 行 y 是真实字、列 c 是候选预测字；对角线 100 且每列有唯一最大值。
        self.similarity = np.asarray([
            [100.0, 85.0, 20.0],
            [70.0, 100.0, 30.0],
            [10.0, 40.0, 100.0],
        ], dtype=np.float32)

    def test_one_hot_correct_glyph_has_unique_maximum_utility(self):
        for correct in range(3):
            logits = np.full((1, 3), -1e6, dtype=np.float32)
            logits[0, correct] = 0.0
            utility = experiment.expected_utility(logits, self.similarity)
            np.testing.assert_allclose(utility, self.similarity[[correct]] / 100.0)
            self.assertEqual(int(utility.argmax(axis=1)[0]), correct)
            self.assertGreater(utility[0, correct], np.max(np.delete(utility[0], correct)))

    def test_manual_uniform_posterior_and_translation_invariance(self):
        logits = np.zeros((1, 3), dtype=np.float32)
        actual = experiment.expected_utility(logits, self.similarity)
        np.testing.assert_allclose(actual, self.similarity.mean(axis=0, keepdims=True) / 100.0)
        shifted = experiment.expected_utility(logits + 1234.5, self.similarity)
        np.testing.assert_allclose(shifted, actual, rtol=1e-12, atol=1e-12)

    def test_two_rows_and_extreme_logits_remain_finite(self):
        logits = np.asarray([[0.0, np.log(2.0), np.log(3.0)], [10000.0, 0.0, -10000.0]])
        actual = experiment.expected_utility(logits, self.similarity)
        expected_first = (
            self.similarity[0] + 2 * self.similarity[1] + 3 * self.similarity[2]
        ) / 600.0
        np.testing.assert_allclose(actual[0], expected_first)
        np.testing.assert_allclose(actual[1], self.similarity[0] / 100.0)
        self.assertTrue(np.isfinite(actual).all())

    def test_nonfinite_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            experiment.expected_utility(np.asarray([[0.0, np.nan, 0.0]]), self.similarity)
        bad = self.similarity.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            experiment.expected_utility(np.zeros((1, 3)), bad)


class ProductionInterceptionTests(unittest.TestCase):
    def make_interceptor(self):
        config = {"task2": {"seeds": [42, 202, 777], "mlp_weight": 0.5}}
        images = np.zeros((3, 64, 64), dtype=np.float32)
        similarity = np.asarray([
            [100.0, 80.0, 10.0], [80.0, 100.0, 20.0], [10.0, 20.0, 100.0]
        ], dtype=np.float32)
        raw_by_model = {
            42: np.asarray([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]]),
            202: np.asarray([[2.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]]),
            777: np.asarray([[4.0, 0.0, 0.0], [0.0, 3.0, 1.0], [2.0, 0.0, 2.0]]),
        }

        def predict(model, features, *, device):
            return raw_by_model[model].copy()

        captured = {}

        def rerank(model, base, mlp_z, encoding_z, mouse, images_arg, device, **kwargs):
            captured.update(base=base.copy(), mlp_z=mlp_z.copy(), encoding_z=encoding_z.copy(),
                            mouse=mouse, kwargs=kwargs)
            return base

        interceptor = experiment.CandidateInterceptor(
            config, images, similarity, experiment.prod.aggregate_by_target, predict, rerank
        )
        interceptor.expected_mice = ["mice1"]
        return interceptor, images, similarity, raw_by_model, captured

    def test_three_seed_collection_row_pairing_and_candidate_base(self):
        interceptor, images, similarity, raw_by_model, captured = self.make_interceptor()
        # 每字两行且输入顺序打乱；生产 aggregate 必须恢复 target 0/1/2 行序。
        raw = np.asarray([[10, 1], [1, 9], [5, 5], [2, 8], [8, 2], [4, 6]], dtype=np.float32)
        labels = np.asarray([0, 1, 2, 0, 1, 2])
        targets, counts = interceptor.aggregate(raw, labels)
        np.testing.assert_array_equal(targets, [0, 1, 2])
        features = experiment.prod.apply_session_normalizer(
            counts, experiment.prod.fit_session_normalizer(raw)
        )
        for model in (42, 202, 777):
            interceptor.predict(model, features, device="cpu")
        self.assertEqual(len(interceptor.current["calls"]), 3)
        raw_mean = np.mean(np.stack(list(raw_by_model.values())), axis=0, dtype=np.float32)
        mlp_z = experiment.prod.row_zscore(raw_mean)
        encoding_z = np.asarray([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]], dtype=np.float32)
        base = 0.5 * mlp_z + 0.5 * encoding_z
        returned = interceptor.rerank(
            None, base, mlp_z, encoding_z, "mice1", images, "cpu", top_n=3, k=1, batch_size=2
        )
        utility = experiment.expected_utility(raw_mean, similarity).astype(np.float32)
        expected_base = ((mlp_z + encoding_z + experiment.prod.row_zscore(utility)) / 3.0).astype(
            np.float32
        )
        np.testing.assert_array_equal(captured["base"], expected_base)
        np.testing.assert_array_equal(returned, expected_base)
        self.assertEqual(captured["kwargs"], {"top_n": 3, "k": 1, "batch_size": 2})
        self.assertIsNone(interceptor.current)
        self.assertEqual(len(interceptor.completed), 1)
        np.testing.assert_array_equal(interceptor.completed[0]["targets"], [0, 1, 2])

    def test_mispaired_seed_input_is_rejected(self):
        interceptor, images, _, raw_by_model, _ = self.make_interceptor()
        raw = np.asarray([[10, 1], [1, 9], [5, 5], [2, 8], [8, 2], [4, 6]], dtype=np.float32)
        labels = np.asarray([0, 1, 2, 0, 1, 2])
        _, counts = interceptor.aggregate(raw, labels)
        features = experiment.prod.apply_session_normalizer(
            counts, experiment.prod.fit_session_normalizer(raw)
        )
        for model in (42, 202, 777):
            interceptor.predict(model, features, device="cpu")
        interceptor.current["calls"][1]["features"][0, 0] += 1
        raw_mean = np.mean(np.stack(list(raw_by_model.values())), axis=0, dtype=np.float32)
        mlp_z = experiment.prod.row_zscore(raw_mean)
        encoding_z = np.zeros_like(mlp_z)
        with self.assertRaises(AssertionError):
            interceptor.rerank(None, 0.5 * mlp_z + 0.5 * encoding_z, mlp_z, encoding_z,
                               "mice1", images, "cpu", top_n=3, k=1, batch_size=2)


class MetricsAndGateTests(unittest.TestCase):
    def test_main_rank_uses_final_preassignment_scores(self):
        final_scores = np.asarray([[5, 4, 0], [5, 0, 0]], dtype=np.float32)
        top, assigned = experiment.preassignment_outputs(final_scores, top_n=2)
        # 两行最终 raw argmax 都是 0；Hungarian 必须把第一行改配为 1。
        np.testing.assert_array_equal(top[:, 0], [0, 0])
        np.testing.assert_array_equal(assigned, [1, 0])
        targets = np.asarray([1, 0])
        self.assertEqual(float(np.mean(top[:, 0] == targets)), 0.5)
        self.assertEqual(float(np.mean(np.any(top == targets[:, None], axis=1))), 1.0)
        self.assertEqual(float(np.mean(assigned == targets)), 1.0)

    def test_frozen_heldout_gate_boundaries(self):
        def delta(mouse1, mouse2):
            return {
                "overall": {"ocf_macro_mean": (mouse1 + mouse2) / 2},
                "groups": {
                    "mice1/session4": {"ocf_mean": mouse1},
                    "mice2/session4": {"ocf_mean": mouse2},
                },
            }

        self.assertTrue(experiment.heldout_gate_passed(delta(1.0, 1.0)))
        self.assertTrue(experiment.heldout_gate_passed(delta(0.5, 1.5)))
        self.assertFalse(experiment.heldout_gate_passed(delta(0.49, 1.49)))
        self.assertFalse(experiment.heldout_gate_passed(delta(0.0, 2.0)))
        self.assertFalse(experiment.heldout_gate_passed(delta(-0.1, 2.2)))
        self.assertIn("不值得继续", experiment.decision_conclusion(0.299, False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
