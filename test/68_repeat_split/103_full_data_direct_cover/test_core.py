"""实验103的反坍塌、码排列不变性、全数据拟合与Kaggle配方测试。"""

import ast
import json
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

from core import (
    CACHE, CACHE_META, ROOT, SOURCE_CACHE, WORK, bin_counts, direct_codes,
    direct_coverage, load_counts, support_training_blocks,
)
from audit import replay_codes
from integration import integration_round, row_z

WORK.mkdir(parents=True, exist_ok=True)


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


def test_all_blocks_fit_and_session1_repeats_also_infer():
    support = support_training_blocks()
    assert support == tuple(range(16))
    assert set(support) == set(range(16))
    assert {0, 1, 2, 3}.issubset(support)


def test_eb_statistics_use_all_sixteen_blocks():
    import statistical
    rng = np.random.default_rng(515)
    counts = rng.poisson(0.1, size=(16, 4, 6700)).astype(np.float32)
    remaining = np.arange(4, dtype=np.int64)
    scores, state = statistical.run_statistical(
        "eb_sqrt25_pca64", counts, remaining, None, device="cpu"
    )
    assert scores.shape == (4, 4, 4)
    np.testing.assert_array_equal(state["support_blocks"], np.arange(16))
    assert state["pca_basis"].shape[0] == 1340


def test_ridge_statistics_use_four_session_means():
    import statistical
    rng = np.random.default_rng(616)
    support = rng.normal(size=(16, 2, 4)).astype(np.float32)
    evaluation = rng.normal(size=(4, 2, 4)).astype(np.float32)
    images = (rng.random((2, 64, 64)) >= 0.5).astype(np.float32)
    captured = {}

    def fake_fit(session_means, targets, alpha, device):
        captured["session_means"] = session_means.copy()
        captured["targets"] = targets.copy()
        return (
            np.zeros((4, targets.shape[-1]), dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.zeros(targets.shape[-1], dtype=np.float32),
        )

    with mock.patch.object(statistical, "_fit_ridge", fake_fit):
        scores, _ = statistical._ridge_candidate(
            "ridge_glyph_dct8_alpha1", support, evaluation,
            np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32),
            np.arange(2), images, "cpu",
        )
    assert scores.shape == (4, 2, 2)
    assert captured["session_means"].shape == (4, 2, 4)
    assert captured["targets"].shape == (8, 64)
    np.testing.assert_allclose(
        captured["session_means"], support.reshape(4, 4, 2, 4).mean(axis=1)
    )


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


def test_count_cache_is_validated_and_read_only():
    assert CACHE.parent == SOURCE_CACHE
    assert CACHE_META.parent == SOURCE_CACHE
    counts = load_counts()
    assert counts.shape == (16, 2748, 6700)
    assert counts.dtype == np.float32
    assert not counts.flags.writeable


def test_kaggle_recipe_is_frozen_and_registered():
    directory = ROOT / "test/68_repeat_split/103_full_data_direct_cover"
    protocol = json.loads((directory / "preregistration.json").read_text(encoding="utf-8"))
    recipe = protocol["candidate_grid"]["kaggle_task3_recipe"]
    assert protocol["experiment"] == 103
    assert protocol["name"] == "full_data_direct_cover"
    assert protocol["data_boundary"]["target_session_fitting"] is True
    assert protocol["objective"]["sample_in_target_guided_diagnostic"] is True
    assert protocol["objective"]["held_out_or_generalization_claim"] is False
    assert protocol["candidate_grid"]["count"] == 26
    assert protocol["candidate_grid"]["kaggle"] == ["kaggle_task3_seed3_fusion"]
    assert recipe["bin_ms"] == 50
    assert recipe["hidden"] == 512 and recipe["dropout"] == 0.2
    assert recipe["epochs"] == 7 and recipe["seeds"] == [42, 202, 777]
    assert recipe["learning_rate"] == 3e-4 and recipe["weight_decay"] == 1e-3
    assert recipe["batch_size"] == 256 and recipe["label_smoothing"] == 0.05
    assert recipe["fresh_initialization_per_round"] is True
    assert recipe["seed_branch_or_weight_selection_on_target"] is False
    import kaggle_task3 as kaggle
    assert kaggle.N_FEATURES == 670 and kaggle.DCT_CUTOFF == 16
    assert kaggle.HIDDEN == 512 and kaggle.EPOCHS == 7
    assert kaggle.SEEDS == (42, 202, 777) and kaggle.ENCODING_ALPHA == 0.01
    assert kaggle.CONFIG["fresh_initialization_per_call"] is True
    assert kaggle.CONFIG["fit_blocks"] == list(range(16))
    assert kaggle.CONFIG["session1_normalizer_fitted"] is True
    import run_open_cover as runner
    entries = runner.all_specs(protocol)
    assert len(entries) == 26
    assert entries[-1] == (
        "kaggle_task3_seed3_fusion", "kaggle", "kaggle_task3_seed3_fusion"
    )
    assert "kaggle_task3.py" in runner.implementation_hashes()


def test_kaggle_seed_average_and_hand_fusion():
    import kaggle_task3 as kaggle
    rng = np.random.default_rng(111)
    logits = rng.normal(size=(3, 4, 4)).astype(np.float32)
    averaged = kaggle.average_seed_logits(logits)
    np.testing.assert_allclose(
        averaged, kaggle.average_seed_logits(logits[[2, 0, 1]]), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(averaged, logits.mean(axis=0), rtol=1e-6, atol=1e-6)
    branches = rng.normal(size=(3, 4, 5)).astype(np.float32)
    normalized = []
    for branch in branches:
        normalized.append(
            (branch - branch.mean(axis=1, keepdims=True))
            / np.maximum(branch.std(axis=1, keepdims=True), 1e-6)
        )
    expected = np.mean(normalized, axis=0).astype(np.float32)
    actual = kaggle.fuse_task3_scores(*branches)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


def test_kaggle_noncontinuous_remaining_label_alignment():
    import kaggle_task3 as kaggle
    rng = np.random.default_rng(222)
    counts = rng.poisson(0.2, size=(16, 6, 6700)).astype(np.float32)
    remaining = np.asarray([1, 4], dtype=np.int64)
    support, evaluation, train_x, train_y, normalized_eval, normalizer = kaggle.prepare_round(
        counts, remaining
    )
    binned = bin_counts(counts, 50)
    np.testing.assert_array_equal(support, binned[:, remaining])
    np.testing.assert_array_equal(evaluation, binned[:4][:, remaining])
    np.testing.assert_array_equal(train_y, np.tile(np.arange(2), 16))
    assert train_x.shape == (32, 670) and normalized_eval.shape == (4, 2, 670)
    assert len(normalizer) == 2


def test_kaggle_encoding_uses_four_session_means():
    import kaggle_task3 as kaggle
    rng = np.random.default_rng(333)
    support = rng.random((16, 2, 670)).astype(np.float32)
    remaining = np.asarray([1, 4], dtype=np.int64)
    bank_coefficients = rng.normal(size=(5, 3)).astype(np.float32)
    ridge = mock.Mock()
    model = mock.Mock()
    model.predict.side_effect = lambda coefficients: np.zeros(
        (len(coefficients), 670), dtype=np.float32
    )
    ridge.fit.return_value = ridge
    ridge.model.return_value = model
    with mock.patch.object(kaggle, "RidgePath", return_value=ridge):
        prototypes, returned = kaggle.fit_round_encoding(
            support, remaining, bank_coefficients
        )
    glyph_targets, neural = ridge.fit.call_args.args
    assert glyph_targets.shape == (8, 3) and neural.shape == (8, 670)
    np.testing.assert_allclose(
        neural,
        np.log1p(support.reshape(4, 4, 2, 670).mean(axis=1)).reshape(8, 670),
        rtol=2e-6, atol=2e-6,
    )
    np.testing.assert_array_equal(
        glyph_targets, np.tile(bank_coefficients[remaining], (4, 1))
    )
    ridge.model.assert_called_once_with(kaggle.ENCODING_ALPHA)
    assert returned is model and prototypes.shape == (2, 670)


def test_kaggle_each_call_constructs_fresh_models_even_for_resume():
    import kaggle_task3 as kaggle
    created = []
    original = kaggle.SpikeClassifier

    def factory(*args, **kwargs):
        model = original(*args, **kwargs)
        created.append(model)
        return model

    def fake_fit(model, features, targets, output, **kwargs):
        model.set_normalization(features)
        return [{"epoch": 1, "train_loss": 0.0}]

    features = np.zeros((2, 670), dtype=np.float32)
    targets = np.asarray([0, 1], dtype=np.int64)
    remaining = np.asarray([1, 4], dtype=np.int64)
    with tempfile.TemporaryDirectory(dir=WORK) as temporary:
        with mock.patch.object(kaggle, "SpikeClassifier", factory), mock.patch.object(
            kaggle, "fit_full", fake_fit
        ):
            first, _ = kaggle.train_round_seed(
                temporary, remaining, features, targets, 42, device="cpu", resume=False
            )
            second, _ = kaggle.train_round_seed(
                temporary, remaining, features, targets, 42, device="cpu", resume=True
            )
    assert len(created) == 2 and first is not second
    assert first.n_classes == second.n_classes == len(remaining)


def test_kaggle_source_forbids_hungarian_assignment():
    path = ROOT / "test/68_repeat_split/103_full_data_direct_cover/kaggle_task3.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Attribute):
                name = function.attr
            elif isinstance(function, ast.Name):
                name = function.id
            else:
                name = ""
            lowered = name.lower()
            if (
                "hungarian" in lowered
                or lowered in {"linear_sum_assignment", "unique_assignment", "load_classifier", "load"}
            ):
                forbidden.append(name)
    assert not forbidden


def run_all():
    tests = [(name, function) for name, function in list(globals().items()) if name.startswith("test_")]
    for name, function in tests:
        function()
        print(f"PASS {name}", flush=True)
    print(f"{len(tests)} anti-collapse/direct-code tests passed", flush=True)


if __name__ == "__main__":
    run_all()
