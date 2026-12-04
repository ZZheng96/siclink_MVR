"""revision3 精确截断后验诊断的纯合成测试。"""

import unittest

import numpy as np

import screen


class TruncatedPosteriorTests(unittest.TestCase):
    def test_fixed_top8_renormalized_softmax_and_translation(self):
        logits = np.arange(10, dtype=np.float32)[None]
        hypotheses, probabilities = screen.truncated_posterior(logits)
        np.testing.assert_array_equal(hypotheses, np.arange(9, 1, -1)[None])
        selected = np.arange(9, 1, -1, dtype=np.float64)
        expected = np.exp(selected - selected.max())
        expected /= expected.sum()
        np.testing.assert_allclose(probabilities, expected[None], rtol=1e-12, atol=1e-12)
        _, shifted = screen.truncated_posterior(logits + 128.0)
        np.testing.assert_allclose(shifted, probabilities, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-15)

    def test_extreme_logits_are_finite_and_ties_are_stable(self):
        logits = np.asarray([np.arange(9, -1, -1), np.zeros(10)], dtype=np.float32)
        logits[0, 0] = 10000
        logits[0, 1] = -10000
        hypotheses, probabilities = screen.truncated_posterior(logits)
        np.testing.assert_array_equal(hypotheses[0], [0, 2, 3, 4, 5, 6, 7, 8])
        np.testing.assert_array_equal(hypotheses[1], np.arange(8))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(float(probabilities[0, 0]), 1.0, places=15)


class ExactPairAndUtilityTests(unittest.TestCase):
    def test_all_32_by_8_pairs_have_exact_y_prediction_c_target_direction(self):
        images = np.zeros((40, 64, 64), dtype=np.float32)
        images[:] = np.arange(40, dtype=np.float32)[:, None, None]
        candidates = np.asarray([np.arange(32), np.arange(7, 39)])
        hypotheses = np.asarray([np.arange(8), np.arange(20, 28)])
        observed = {}

        def directed_score(predictions, targets, *, device, batch_size):
            observed["predictions"] = predictions[:, 0, 0].copy()
            observed["targets"] = targets[:, 0, 0].copy()
            observed["device"] = device
            return predictions[:, 0, 0] * 100 + targets[:, 0, 0]

        actual = screen.compute_pair_ocf(
            candidates, hypotheses, images, "cuda", score_function=directed_score
        )
        expected_y = np.repeat(candidates, 8, axis=1).ravel()
        expected_c = np.tile(hypotheses, (1, 32)).ravel()
        np.testing.assert_array_equal(observed["predictions"], expected_y)
        np.testing.assert_array_equal(observed["targets"], expected_c)
        self.assertEqual(observed["device"], "cuda")
        expected = (expected_y * 100 + expected_c).reshape(2, 32, 8)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.size, 2 * 32 * 8)

    def test_manual_utility_and_stable_argmax(self):
        candidates = np.arange(64, dtype=np.int64).reshape(2, 32)
        probabilities = np.zeros((2, 8), dtype=np.float64)
        probabilities[0, 0] = 0.25
        probabilities[0, 1] = 0.75
        probabilities[1] = 1 / 8
        pairs = np.zeros((2, 32, 8), dtype=np.float64)
        pairs[0, 3, 0] = 40
        pairs[0, 3, 1] = 80
        pairs[0, 7] = np.arange(8)
        pairs[1, 5] = 80
        pairs[1, 9] = 80
        prediction, utilities = screen.utility_predictions(candidates, probabilities, pairs)
        self.assertAlmostEqual(utilities[0, 3], 0.7)
        self.assertAlmostEqual(utilities[0, 7], 0.75 / 100)
        np.testing.assert_allclose(utilities[1, 5], 0.8)
        np.testing.assert_allclose(utilities[1, 9], 0.8)
        self.assertEqual(prediction[0], 3)
        self.assertEqual(prediction[1], 37)  # 平分保持 top32 原顺序。

    def test_invalid_shapes_and_nonfinite_values_are_rejected(self):
        with self.assertRaises(ValueError):
            screen.compute_pair_ocf(np.zeros((1, 31)), np.zeros((1, 8)), np.zeros((1, 64, 64)), "cpu")
        with self.assertRaises(ValueError):
            screen.utility_predictions(np.zeros((1, 32)), np.ones((1, 8)) / 8, np.zeros((1, 32, 7)))


class GateAndMetricTests(unittest.TestCase):
    def groups(self, mouse1, mouse2):
        return {
            "mice1/session4": {"ocf_delta": mouse1},
            "mice2/session4": {"ocf_delta": mouse2},
        }

    def test_gate_boundary_strict_positive_and_macro_one(self):
        passed = screen.screen_decision(self.groups(0.5, 1.5))
        self.assertTrue(passed["full_matrix_resume_gate_passed"])
        zero = screen.screen_decision(self.groups(0.0, 2.0))
        self.assertFalse(zero["full_matrix_resume_gate_passed"])
        negative = screen.screen_decision(self.groups(-0.1, 2.1))
        self.assertFalse(negative["full_matrix_resume_gate_passed"])

    def test_stop_and_intermediate_conclusions(self):
        stopped = screen.screen_decision(self.groups(0.2, 0.39))
        self.assertLess(stopped["macro_ocf_delta"], 0.3)
        self.assertIn("不值得继续，全矩阵停止", stopped["conclusion_zh"])
        middle = screen.screen_decision(self.groups(0.2, 0.8))
        self.assertGreaterEqual(middle["macro_ocf_delta"], 0.3)
        self.assertFalse(middle["full_matrix_resume_gate_passed"])
        self.assertIn("未通过全量续算门", middle["conclusion_zh"])
        self.assertEqual(middle["heldout_status"], "not_evaluated")
        self.assertFalse(middle["direct_adoption"])

    def test_gt_evaluation_is_paired_and_identity_does_not_gate(self):
        targets = np.asarray([1, 2, 3, 4])
        groups = np.asarray(["mice1/session4"] * 2 + ["mice2/session4"] * 2)
        baseline = np.asarray([1, 0, 3, 0])
        diagnostic = np.asarray([0, 2, 0, 4])
        metrics = screen.summarize(
            targets, groups, baseline, diagnostic,
            np.asarray([80.0, 20.0, 60.0, 10.0]),
            np.asarray([70.0, 40.0, 70.0, 20.0]),
        )
        self.assertEqual(metrics["groups"]["mice1/session4"]["ocf_delta"], 5.0)
        self.assertEqual(metrics["groups"]["mice2/session4"]["ocf_delta"], 10.0)
        self.assertEqual(metrics["overall"]["prediction_changed_fraction"], 1.0)
        self.assertEqual(metrics["overall"]["baseline_identity_top1"], 0.5)
        self.assertEqual(metrics["overall"]["diagnostic_identity_top1"], 0.5)


if __name__ == "__main__":
    unittest.main()
