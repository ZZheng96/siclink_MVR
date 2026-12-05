"""不读取真实数据、模型、字体或 candidate OCF 的合成单测。"""

import inspect
import unittest
from itertools import permutations
from unittest.mock import Mock

import numpy as np

import run as experiment


class RectangularAssignmentTests(unittest.TestCase):
    def setUp(self):
        # 三行原 argmax 为 [0,0,2]，前两行碰撞；五列确保是矩形分配。
        self.scores = np.asarray([
            [9.0, 8.0, 7.0, 0.0, 0.0],
            [9.0, 8.0, 7.0, 0.0, 0.0],
            [0.0, 1.0, 9.0, 8.0, 7.0],
        ], dtype=np.float32)
        self.bank = np.arange(5, dtype=np.float32)[:, None, None]
        self.raw = self.scores.argmax(axis=1)

    def test_rectangular_assignment_is_unique_and_globally_optimal(self):
        _, assigned = experiment.unique_from_scores(self.scores, self.bank, self.raw)
        self.assertEqual(assigned.shape, (3,))
        self.assertEqual(len(np.unique(assigned)), 3)
        self.assertEqual(experiment.duplicate_count(assigned), 0)
        actual_utility = self.scores[np.arange(3), assigned].sum()
        expected_utility = max(
            sum(self.scores[row, columns[row]] for row in range(3))
            for columns in permutations(range(5), 3)
        )
        self.assertEqual(actual_utility, expected_utility)

    def test_original_argmax_is_checked_exactly(self):
        np.testing.assert_array_equal(self.raw, [0, 0, 2])
        bad_reference = self.raw.copy()
        bad_reference[0] = 1
        with self.assertRaises(AssertionError):
            experiment.unique_from_scores(self.scores, self.bank, bad_reference)

    def test_candidate_uses_full_scores_and_has_no_target_parameter(self):
        original = Mock(return_value=(self.bank[self.raw].copy(), self.raw.copy()))
        score_function = Mock(return_value=self.scores.copy())
        assignment = Mock(wraps=experiment.prod.unique_assignment)
        retriever = experiment.UniqueAssignmentRetriever(
            original, score_function=score_function, assignment_function=assignment
        )
        self.assertNotIn("target", inspect.signature(retriever.__call__).parameters)
        self.assertNotIn("targets", inspect.signature(retriever.__call__).parameters)
        predictions = np.zeros((3, 1, 1), dtype=np.float32)
        output, assigned = retriever(predictions, self.bank, metric="directional2", device="cpu")
        np.testing.assert_array_equal(output, self.bank[assigned])
        # 分配函数只收到完整 3x5 scores，没有 target、topK 或截断矩阵。
        self.assertEqual(assignment.call_count, 1)
        self.assertEqual(len(assignment.call_args.args), 1)
        np.testing.assert_array_equal(assignment.call_args.args[0], self.scores)
        self.assertEqual(assignment.call_args.args[0].shape, (3, 5))
        self.assertEqual(score_function.call_args.kwargs["batch_size"], 64)
        self.assertTrue(retriever.records[0]["argmax_exactly_matches_original"])

    def test_non_rectangular_or_collision_output_is_rejected(self):
        with self.assertRaises(ValueError):
            experiment.unique_from_scores(self.scores[:, :2], self.bank[:2], self.raw[:2])
        collision = Mock(return_value=np.zeros(3, dtype=np.int64))
        with self.assertRaises(RuntimeError):
            experiment.unique_from_scores(
                self.scores, self.bank, self.raw, assignment_function=collision
            )


class FrozenGateTests(unittest.TestCase):
    @staticmethod
    def payload(macro, mouse1, mouse2):
        return {
            "overall": {"ocf_macro_delta": macro},
            "mice": {
                "mice1": {"session_macro_ocf_delta": mouse1},
                "mice2": {"session_macro_ocf_delta": mouse2},
            },
        }

    def test_heldout_gate_boundaries(self):
        self.assertTrue(experiment.heldout_decision(self.payload(1.0, 0.5, 1.5))["advance_gate_passed"])
        self.assertTrue(experiment.heldout_decision(self.payload(1.2, 0.1, 2.0))["advance_gate_passed"])
        low = experiment.heldout_decision(self.payload(0.299, 0.1, 0.4))
        self.assertTrue(low["stop_rule_triggered"])
        self.assertEqual(low["action"], "stop_no_production")
        nonpositive = experiment.heldout_decision(self.payload(2.0, 0.0, 4.0))
        self.assertFalse(nonpositive["advance_gate_passed"])
        self.assertTrue(nonpositive["stop_rule_triggered"])
        middle = experiment.heldout_decision(self.payload(0.8, 0.4, 1.2))
        self.assertFalse(middle["advance_gate_passed"])
        self.assertFalse(middle["stop_rule_triggered"])
        self.assertEqual(middle["action"], "intermediate_no_production_no_new_fold")


if __name__ == "__main__":
    unittest.main(verbosity=2)
