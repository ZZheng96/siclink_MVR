"""实验101的反坍塌与码排列不变性测试。"""

import tempfile
from pathlib import Path

import numpy as np

from core import ROOT, WORK, bin_counts, direct_codes, direct_coverage, support_training_blocks
from audit import replay_codes
from integration import integration_round, row_z


def test_constant_extractor_covers_at_most_one():
    scores = np.zeros((4, 8, 5), dtype=np.float32)
    result = direct_coverage(scores)
    assert result["covered_ids"].tolist() == [0]
    assert result["consistent_before_collision"].sum() == 8
    assert result["selected"].sum() == 1
    assert result["collision_discards"] == 7


def test_code_permutation_preserves_coverage_and_confidence():
    rng = np.random.default_rng(101)
    scores = rng.normal(size=(4, 19, 23)).astype(np.float32)
    # 制造若干共识码冲突与完全并列的置信度。
    scores[:, 0, :] = scores[:, 1, :] = scores[:, 2, :]
    scores[:, 3, 4] = 100
    scores[:, 4, 4] = 100
    permutation = rng.permutation(scores.shape[2])
    original = direct_coverage(scores)
    permuted = direct_coverage(scores[..., permutation])
    np.testing.assert_array_equal(original["covered_ids"], permuted["covered_ids"])
    np.testing.assert_allclose(original["confidence"], permuted["confidence"], rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(
        original["codes"], permutation[permuted["codes"]]
    )


def test_row_permutation_does_not_change_per_glyph_codes():
    rng = np.random.default_rng(202)
    scores = rng.normal(size=(4, 11, 7)).astype(np.float32)
    glyph_ids = np.arange(100, 111, dtype=np.int64)
    permutation = rng.permutation(len(glyph_ids))
    original = direct_coverage(scores, glyph_ids)
    reordered = direct_coverage(scores[:, permutation], glyph_ids[permutation])
    original_by_id = {int(i): original["codes"][:, j] for j, i in enumerate(glyph_ids)}
    for j, glyph_id in enumerate(glyph_ids[permutation]):
        np.testing.assert_array_equal(original_by_id[int(glyph_id)], reordered["codes"][:, j])
    np.testing.assert_array_equal(
        np.sort(original["covered_ids"]), np.sort(reordered["covered_ids"])
    )


def test_direct_codes_are_independent_between_repeats():
    rng = np.random.default_rng(303)
    scores = rng.normal(size=(4, 9, 6)).astype(np.float32)
    before = direct_codes(scores)
    modified = scores.copy()
    modified[3] = rng.normal(size=modified[3].shape)
    after = direct_codes(modified)
    np.testing.assert_array_equal(before[:3], after[:3])


def test_no_consensus_code_is_shared_by_covered_glyphs():
    rng = np.random.default_rng(404)
    scores = rng.normal(size=(4, 50, 13)).astype(np.float32)
    result = direct_coverage(scores)
    selected_codes = result["consensus_codes"][result["selected"]]
    assert len(np.unique(selected_codes)) == len(selected_codes)


def test_target_session_is_not_a_support_block():
    support = support_training_blocks()
    assert support == tuple(range(4, 16))
    assert not set(support).intersection({0, 1, 2, 3})


def test_binning_preserves_total_counts():
    rng = np.random.default_rng(505)
    counts = rng.integers(0, 5, size=(2, 3, 134 * 50)).astype(np.float32)
    for bin_ms in (5, 10, 25, 50, 125, 250):
        binned = bin_counts(counts, bin_ms)
        np.testing.assert_array_equal(binned.sum(axis=-1), counts.sum(axis=-1))


def test_independent_audit_replay_matches_direct_coverage():
    rng = np.random.default_rng(606)
    for n in (1, 2, 17, 50):
        scores = rng.normal(size=(4, n, 7)).astype(np.float32)
        glyph_ids = (1000 + np.arange(n) * 3).astype(np.int64)
        original = direct_coverage(scores, glyph_ids)
        replay = replay_codes(original["codes"], original["confidence"], glyph_ids)
        np.testing.assert_array_equal(original["covered_ids"], replay["covered_ids"])
        np.testing.assert_array_equal(original["consistent_before_collision"], replay["consistent"])
        assert original["collision_discards"] == replay["collision_discards"]


def test_row_z_fusion_preserves_single_extractor_encoding():
    rng = np.random.default_rng(707)
    scores = rng.normal(size=(4, 30, 11)).astype(np.float32)
    original = direct_coverage(scores)
    normalized = direct_coverage(row_z(scores))
    np.testing.assert_array_equal(original["codes"], normalized["codes"])
    np.testing.assert_array_equal(
        original["consistent_before_collision"], normalized["consistent_before_collision"]
    )
    np.testing.assert_allclose(original["confidence"], normalized["confidence"], rtol=2e-5, atol=2e-6)


def test_integration_replay_keeps_fallback_coverage():
    n = 8
    rng = np.random.default_rng(808)
    codes = {}
    codes["A"] = rng.integers(0, n, size=(4, n))
    codes["A"][:, :4] = np.arange(4)[None, :]
    codes["B"] = np.tile(np.arange(n)[None, :], (4, 1))
    codes["C"] = codes["B"].copy()
    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        candidates = []
        for name, direct in codes.items():
            scores = np.zeros((4, n, n), dtype=np.float32)
            for repeat in range(4):
                scores[repeat, np.arange(n), direct[repeat]] = 1.0
            path = ROOT / temporary / f"{name}.npy"
            np.save(path, scores, allow_pickle=False)
            candidates.append({"name": name, "scores_path": path.relative_to(ROOT).as_posix()})
        entry = {
            "round": 1, "remaining_ids": list(range(n)), "candidates": candidates,
            "top3": ["A", "B", "C"], "winner": "A",
        }
        chosen, report = integration_round(entry, None, False)
        assert set(range(4)).issubset(chosen["covered_ids"])
        assert len(report["candidates"]) == 7
        current = [2, 3, 4, 5, 6, 7]
        chosen, report = integration_round(entry, current, False)
        assert {2, 3}.issubset(chosen["covered_ids"])
        assert report["remaining_after"] == len(current) - chosen["covered_count"]


def test_integration_fallback_uses_unnormalized_scores():
    sensitive = None
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        scores = rng.normal(size=(4, 4, 3)).astype(np.float32)
        scores[:, :, 0] = scores.max(axis=-1) + rng.uniform(0.01, 2.0, size=(4, 4))
        scores *= (10.0 ** np.linspace(-8, 8, 4, dtype=np.float32))[None, :, None]
        raw_ids = direct_coverage(scores)["covered_ids"]
        normalized_ids = direct_coverage(row_z(scores))["covered_ids"]
        if not np.array_equal(raw_ids, normalized_ids):
            sensitive = scores
            break
    assert sensitive is not None, "Failed to construct epsilon-sensitive collision regression"
    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        candidates = []
        for name in ("A", "B", "C"):
            path = ROOT / temporary / f"fallback_{name}.npy"
            np.save(path, sensitive, allow_pickle=False)
            candidates.append({"name": name, "scores_path": path.relative_to(ROOT).as_posix()})
        entry = {
            "round": 1, "remaining_ids": [0, 1, 2, 3], "candidates": candidates,
            "top3": ["A", "B", "C"], "winner": "A",
        }
        _, report = integration_round(entry, None, False)
        fallback = next(item for item in report["candidates"] if item["name"] == "A")
        np.testing.assert_array_equal(fallback["covered_ids"], direct_coverage(sensitive)["covered_ids"])


def test_top3_pruning_happens_after_recoverable_metadata():
    import run_open_cover as runner

    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        old_formal = runner.FORMAL
        try:
            runner.FORMAL = Path(temporary)
            round_dir = runner.FORMAL / "round_001"
            candidates = []
            for index, name in enumerate(("A", "B", "C", "D")):
                candidate_dir = round_dir / "candidates" / name
                candidate_dir.mkdir(parents=True)
                np.save(candidate_dir / "scores.npy", np.zeros((1, 1), dtype=np.float32))
                np.savez(candidate_dir / "state.npz", value=np.asarray(index))
                value = 11 if name == "D" else 10 - index
                candidates.append({
                    "name": name, "covered_count": value,
                    "consistent_count": value, "confidence_sum": float(value),
                })
            current = {"round": 1, "candidates": candidates, "top3": ["A", "B", "C"]}
            runner.retain_top3(current)
            assert current["top3"] == ["D", "A", "B"]
            assert (round_dir / "candidates/C/scores.npy").is_file()
            assert (round_dir / "candidates/C/state.npz").is_file()
            runner.prune_evicted(round_dir, current)
            assert not (round_dir / "candidates/C/scores.npy").exists()
            assert not (round_dir / "candidates/C/state.npz").exists()
            for name in current["top3"]:
                assert (round_dir / f"candidates/{name}/scores.npy").is_file()
                assert (round_dir / f"candidates/{name}/state.npz").is_file()
        finally:
            runner.FORMAL = old_formal


def test_integration_rejects_non_fallback_superset():
    n = 6
    rng = np.random.default_rng(909)
    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        candidates = []
        for name in ("A", "B", "C"):
            codes = rng.integers(0, n, size=(4, n))
            if name == "A":
                codes[:, :3] = np.arange(3)[None, :]
            elif name == "B":
                codes[:, 3:] = np.arange(3, 6)[None, :]
            scores = np.zeros((4, n, n), dtype=np.float32)
            for repeat in range(4):
                scores[repeat, np.arange(n), codes[repeat]] = 1.0
            path = ROOT / temporary / f"eligibility_{name}.npy"
            np.save(path, scores, allow_pickle=False)
            candidates.append({"name": name, "scores_path": path.relative_to(ROOT).as_posix()})
        entry = {
            "round": 1, "remaining_ids": list(range(n)), "candidates": candidates,
            "top3": ["A", "B", "C"], "winner": "A",
        }
        chosen, report = integration_round(entry, None, False)
        candidate_b = next(item for item in report["candidates"] if item["name"] == "B")
        assert not candidate_b["eligible"]
        assert candidate_b["missing_required_count"] > 0
        assert {0, 1, 2}.issubset(chosen["covered_ids"])


def run_all():
    tests = [(name, function) for name, function in list(globals().items()) if name.startswith("test_")]
    for name, function in tests:
        function()
        print(f"PASS {name}", flush=True)
    print(f"{len(tests)} anti-collapse/direct-code tests passed", flush=True)


if __name__ == "__main__":
    run_all()
