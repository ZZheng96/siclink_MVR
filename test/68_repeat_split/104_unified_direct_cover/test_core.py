"""实验104的独立代数、隔离、覆盖规则与双协议合成预检。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import run
from unified import core, features, fit, load_state, save_state


class UnifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(104)
        cls.counts = rng.binomial(1, .06, size=(16, 5, 6700)).astype(np.float32)
        cls.strict = [0, 1, 2, 3, *range(8, 16)]
        cls.state = fit(cls.counts, cls.strict)

    def test_row_z_reference(self):
        # 按103的支持张量布局独立计算，不使用统一状态作为参考输入。
        reference = []
        centered = []
        for i, (ms, transform) in enumerate(((10, 'sqrt'), (25, 'rate'), (25, 'binary'))):
            x = core.transform_counts(core.bin_counts(self.counts, ms), transform)
            support = x[self.strict]
            flat = support.reshape(-1, support.shape[-1])
            mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
            scale = np.maximum(flat.std(axis=0, dtype=np.float64).astype(np.float32), 1e-6)
            c = ((support - mean) / scale).mean(axis=0, dtype=np.float64).astype(np.float32)
            q = (x[4] - mean) / scale
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            s = q @ c.T
            reference.append((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6))
            centered.append(c - c.mean(axis=0))
            for key, expected in [('mean', mean), ('scale', scale), ('C', c)]:
                np.testing.assert_allclose(self.state[f'{key}{i}'], expected, atol=1e-7)
        f = features(self.counts[4], self.state)
        self.assertEqual(f.shape, (5, 6030))
        np.testing.assert_allclose(self.state['D'], np.concatenate(centered, axis=1), atol=1e-7)
        np.testing.assert_allclose(f @ self.state['D'].T, np.mean(reference, axis=0), atol=1e-5, rtol=1e-5)

    def test_strict_isolation_and_repeat_independence(self):
        changed = self.counts.copy()
        changed[4:8] = np.nan
        rebuilt = fit(changed, self.strict)
        np.testing.assert_array_equal(rebuilt['fit_blocks'], self.strict)
        self.assertEqual(self.state.keys(), rebuilt.keys())
        for key in rebuilt:
            np.testing.assert_array_equal(rebuilt[key], self.state[key])
        baseline = features(self.counts[0], self.state)
        features(self.counts[7], self.state)
        np.testing.assert_array_equal(features(changed[0], self.state), baseline)
        np.testing.assert_allclose(features(changed[0, :1], self.state), baseline[:1], atol=1e-5, rtol=1e-5)

    def test_zero_norm_and_zero_score_variance(self):
        counts = np.zeros_like(self.counts[:1, :2])
        state = fit(counts, [0])
        np.testing.assert_array_equal(features(counts[0], state), 0)
        for i in range(3):
            np.testing.assert_array_equal(state[f'scale{i}'], np.float32(1e-6))
        f = features(self.counts[4], state)
        self.assertTrue(np.isfinite(f).all() and np.any(f))
        np.testing.assert_array_equal(f @ state['D'].T, 0)

    def test_global_conflict_and_column_permutation(self):
        # 0与1争码，0虽有三次高置信但最弱一次落败；2与3同分，按原ID裁决。
        scores = np.tile([[5, 0, 0, 0], [3, 1, 0, 0], [0, 4, 0, 0],
                          [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 4]], (4, 1, 1)).astype(np.float32)
        scores[3, 0, 1] = 4.9
        scores[3, 5] = [4, 0, 0, 0]
        ids = [8, 9, 6, 2, 7, 5]
        perm = np.array([3, 1, 0, 2])
        original = core.direct_coverage(scores, ids)
        shuffled = core.direct_coverage(scores[..., perm], ids)
        for result in (original, shuffled):
            np.testing.assert_array_equal(result['covered_ids'], [9, 2, 7])
            self.assertEqual(result['consistent_before_collision'].sum(), 5)
            self.assertEqual(result['collision_discards'], 2)
            self.assertEqual(np.unique(result['consensus_codes'][result['selected']]).size, 3)
        np.testing.assert_array_equal(perm[shuffled['codes']], original['codes'])

    def test_protocol_preflight(self):
        protocol = json.loads(run.PROTOCOL.read_text(encoding='utf-8'))
        self.assertEqual(protocol['fit_blocks'], {'sample_in': list(range(16)), 'strict_m1s2': self.strict})
        self.assertEqual(protocol['eval_blocks'], {'m1s1': list(range(4)), 'm1s2': list(range(4, 8))})
        # 固定字形模板在每块中重现，严格和样本内都应得到满覆盖。
        counts = np.repeat(self.counts[:1], 16, axis=0)
        with TemporaryDirectory() as tmp:
            for name, blocks in protocol['fit_blocks'].items():
                state = fit(counts, blocks)
                path = Path(tmp) / (name + '.npz')
                save_state(path, state)
                loaded = load_state(path)
                self.assertEqual(loaded.keys(), state.keys())
                for key in loaded:
                    np.testing.assert_array_equal(loaded[key], state[key])
                for session, evaluation in protocol['eval_blocks'].items():
                    folder = Path(tmp) / name / session
                    result = run.evaluate(counts, evaluation, loaded, folder)
                    f = np.load(folder / 'features.npy')
                    s = np.load(folder / 'scores.npy')
                    self.assertEqual(f.shape, (4, 5, 6030))
                    np.testing.assert_allclose(s, f @ loaded['D'].T, atol=1e-5, rtol=1e-5)
                    np.testing.assert_array_equal(np.load(folder / 'codes.npy'), s.argmax(axis=-1))
                    for key in ('full2748', 'c100'):
                        self.assertEqual(result[key], dict(total=5, covered=5, consistent=5,
                                                          collision_discards=0, unique_consensus=5))


if __name__ == '__main__':
    unittest.main()
