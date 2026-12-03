"""Preregistered Task3 unlabeled validation-block normalizer paired experiment."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.dataloader import load_images
from src.evaluation import score_predictions, summarize_scores
from src.features import load_feature_blocks
from src.final import DATA, file_sha256, fit_session_normalizer, predict_task
from src.splits import make_split

EXPERIMENT_DIR = Path(__file__).resolve().parent
PREREGISTRATION_PATH = EXPERIMENT_DIR / "preregistration.json"
SOURCE_MODELS = ROOT / "test/.cache/evaluate_final_task3_seed3_v1/models"
REFERENCE_RESULTS = ROOT / "test/.cache/evaluate_final_task3_seed3_v1/results_final_only.json"
CONFIG_PATH = ROOT / "src/final_config.json"
CACHE_ROOT = ROOT / "test/.cache/110_108_production_transfer"
CANDIDATE_MODELS = CACHE_ROOT / "models"
RESULTS_PATH = EXPERIMENT_DIR / "RESULTS_normalizer.json"
BATCH16_STOPPED = CACHE_ROOT / "baseline_batch16_stopped.json"
BATCH16_HISTORICAL = ROOT / "test/03_task3_single_trial/87_full_competition_seed3/heldout_batch16.json"
MICE = ("mice1", "mice2")
TOLERANCE = 1e-9


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def model_hashes(root):
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def hash_manifest_digest(hashes):
    digest = hashlib.sha256()
    for name, value in hashes.items():
        digest.update(f"{name}\0{value}\n".encode("utf-8"))
    return digest.hexdigest()


def assert_source_unchanged(before):
    after = model_hashes(SOURCE_MODELS)
    if after != before:
        raise RuntimeError("Source model files changed; candidate evaluation is forbidden.")
    return after


def compare_reference(actual, expected, prefix=""):
    differences = []
    for key, expected_value in expected.items():
        location = f"{prefix}.{key}" if prefix else key
        if key not in actual:
            differences.append(f"{location}: missing")
            continue
        actual_value = actual[key]
        if isinstance(expected_value, dict):
            if not isinstance(actual_value, dict):
                differences.append(f"{location}: expected object")
            else:
                differences.extend(compare_reference(actual_value, expected_value, location))
        elif isinstance(expected_value, float):
            if not isinstance(actual_value, (int, float)) or abs(actual_value - expected_value) > TOLERANCE:
                differences.append(f"{location}: actual={actual_value!r}, expected={expected_value!r}")
        elif actual_value != expected_value:
            differences.append(f"{location}: actual={actual_value!r}, expected={expected_value!r}")
    return differences


def assigned_indices(predictions, images):
    keys = [np.packbits(image.astype(np.uint8), axis=None).tobytes() for image in images]
    lookup = {key: index for index, key in enumerate(keys)}
    if len(lookup) != len(images):
        raise RuntimeError("The public glyph bank is not unique.")
    output = []
    for prediction in predictions:
        key = np.packbits(prediction.astype(np.uint8), axis=None).tobytes()
        if key not in lookup:
            raise RuntimeError("An assigned image is absent from the public glyph bank.")
        output.append(lookup[key])
    return np.asarray(output, dtype=np.int64)


def summarize_partition(prediction, mask, images, device, batch_size):
    targets = prediction["targets"][mask]
    raw_top1 = prediction["candidate_indices"][mask, 0]
    assigned = prediction["assigned_prediction"][mask]
    groups = prediction["groups"][mask]
    predictions = prediction["predictions"][mask]
    ocf = score_predictions(
        predictions, images[targets], device=device, batch_size=batch_size
    )
    if not np.isfinite(ocf).all():
        raise RuntimeError("Nonfinite official OCF.")
    summary = summarize_scores(ocf, groups)
    summary["metric"] = "official_ocf_png_parity"
    correct = raw_top1 == targets
    summary["raw_top1_accuracy"] = float(correct.mean())
    summary["raw_top1_group_macro_mean"] = float(np.mean([
        correct[groups == group].mean() for group in sorted(set(groups.tolist()))
    ]))
    for group, row in summary["groups"].items():
        group_mask = groups == group
        row["raw_top1_accuracy"] = float(correct[group_mask].mean())
    summary["mice"] = {}
    for mouse in MICE:
        mouse_mask = np.asarray([group.startswith(mouse + "/") for group in groups])
        session_keys = sorted(set(groups[mouse_mask].tolist()))
        if not mouse_mask.any() or len(session_keys) != 4:
            raise RuntimeError(f"Incomplete paired rows for {mouse}.")
        summary["mice"][mouse] = {
            "n": int(mouse_mask.sum()),
            "ocf_mean": float(ocf[mouse_mask].mean()),
            "raw_top1_accuracy": float(correct[mouse_mask].mean()),
            "session_macro_ocf_mean": float(np.mean([
                summary["groups"][key]["ocf_mean"] for key in session_keys
            ])),
            "session_macro_raw_top1_accuracy": float(np.mean([
                summary["groups"][key]["raw_top1_accuracy"] for key in session_keys
            ])),
        }
    summary["mouse_macro_ocf_mean"] = float(np.mean([
        summary["mice"][mouse]["ocf_mean"] for mouse in MICE
    ]))
    summary["mouse_macro_raw_top1_accuracy"] = float(np.mean([
        summary["mice"][mouse]["raw_top1_accuracy"] for mouse in MICE
    ]))
    if not np.array_equal(images[assigned].astype(np.float32), predictions.astype(np.float32)):
        raise RuntimeError("Assigned class indices do not match predicted images.")
    return summary, {
        "target": targets.astype(np.int64),
        "raw_top1": raw_top1.astype(np.int64),
        "assigned_prediction": assigned.astype(np.int64),
        "group": groups.astype(str),
    }


def partition_mask(prediction, pictures, n_blocks):
    mask = np.isin(prediction["targets"], pictures)
    if mask.sum() != len(pictures) * n_blocks:
        raise RuntimeError("Unexpected partition row count.")
    if set(prediction["targets"][mask].tolist()) != set(pictures.tolist()):
        raise RuntimeError("Unexpected partition target identities.")
    return mask


def paired_deltas(baseline, candidate):
    result = {"mice": {}, "groups": {}}
    for mouse in MICE:
        result["mice"][mouse] = {
            "ocf": candidate["mice"][mouse]["ocf_mean"] - baseline["mice"][mouse]["ocf_mean"],
            "raw_top1": (
                candidate["mice"][mouse]["raw_top1_accuracy"]
                - baseline["mice"][mouse]["raw_top1_accuracy"]
            ),
        }
    for group in baseline["groups"]:
        result["groups"][group] = {
            "ocf": candidate["groups"][group]["ocf_mean"] - baseline["groups"][group]["ocf_mean"],
            "raw_top1": (
                candidate["groups"][group]["raw_top1_accuracy"]
                - baseline["groups"][group]["raw_top1_accuracy"]
            ),
        }
    result["ocf_group_macro"] = candidate["group_macro_mean"] - baseline["group_macro_mean"]
    result["raw_top1_group_macro"] = (
        candidate["raw_top1_group_macro_mean"] - baseline["raw_top1_group_macro_mean"]
    )
    return result


def gate_passes(deltas):
    return all(
        deltas["mice"][mouse]["ocf"] > 0.0
        and deltas["mice"][mouse]["raw_top1"] >= 0.0
        for mouse in MICE
    )


def save_paired_cache(arm, partition, arrays):
    path = CACHE_ROOT / f"{arm}_{partition}_paired.npz"
    atomic_npz(path, **arrays)
    return str(path.relative_to(ROOT))


def clone_models():
    methods = {}
    for source in sorted(SOURCE_MODELS.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(SOURCE_MODELS)
        destination = CANDIDATE_MODELS / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        is_normalizer = source.name.endswith("_normalizer.npz")
        if is_normalizer:
            if destination.exists() and os.path.samefile(source, destination):
                destination.unlink()
            shutil.copy2(source, destination)
            if os.path.samefile(source, destination):
                raise RuntimeError("Normalizer copy is not independent.")
            methods[relative.as_posix()] = "independent_copy"
            continue
        if destination.exists():
            if file_sha256(destination) != file_sha256(source):
                raise RuntimeError(f"Stale non-normalizer clone: {relative}")
            methods[relative.as_posix()] = "hardlink" if os.path.samefile(source, destination) else "independent_copy"
            continue
        try:
            os.link(source, destination)
            methods[relative.as_posix()] = "hardlink"
        except OSError:
            shutil.copy2(source, destination)
            methods[relative.as_posix()] = "independent_copy"
    return methods


def fit_candidate_normalizers(blocks, split):
    records = {}
    for block in blocks:
        validation_trials = split.blocks[block.key].validation_trials
        normalizer = fit_session_normalizer(block.features[validation_trials])
        destination = CANDIDATE_MODELS / "task3" / block.mouse / f"{block.session}_normalizer.npz"
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, mean=normalizer[0], scale=normalizer[1])
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        if os.path.samefile(SOURCE_MODELS / destination.relative_to(CANDIDATE_MODELS), destination):
            raise RuntimeError("Atomic replacement linked a candidate normalizer to its source.")
        with np.load(destination, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["mean"], normalizer[0])
            np.testing.assert_array_equal(saved["scale"], normalizer[1])
        records[block.key] = {
            "validation_rows": int(len(validation_trials)),
            "targets_read": False,
            "source_sha256": file_sha256(
                SOURCE_MODELS / "task3" / block.mouse / f"{block.session}_normalizer.npz"
            ),
            "candidate_sha256": file_sha256(destination),
        }
    return records


def run_prediction(config, models, images, blocks, split, device):
    prediction = predict_task(
        config,
        "task3",
        models,
        images=images,
        blocks=blocks,
        split=split,
        device=device,
        candidate_top_n=1,
    )
    if prediction["candidate_indices"].shape != (len(prediction["targets"]), 1):
        raise RuntimeError("candidate_top_n=1 did not produce exactly one raw top1 per row.")
    prediction["assigned_prediction"] = assigned_indices(prediction["predictions"], images)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ocf-batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.ocf_batch_size < 1:
        parser.error("--ocf-batch-size must be positive")

    preregistration = json.loads(PREREGISTRATION_PATH.read_text(encoding="utf-8"))
    if preregistration["freeze_revision"] != 2:
        raise RuntimeError("This run requires freeze_revision=2.")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    reference = json.loads(REFERENCE_RESULTS.read_text(encoding="utf-8"))
    if config["task3"]["seeds"] != [42, 202, 777]:
        raise RuntimeError("The frozen three-seed Task3 ensemble is required.")
    images = (load_images(DATA) >= 128).astype(np.float32)
    blocks = load_feature_blocks(DATA, "train", task="task3", bin_ms=config["task3"]["bin_ms"])
    split = make_split(blocks, "task3", seed=42)
    order = np.random.default_rng(123).permutation(len(images))
    partitions = {"tune": np.sort(order[:256]), "heldout": np.sort(order[256:768])}
    for name, pictures in partitions.items():
        if reference["protocol"][f"{name}_pictures"] != pictures.tolist():
            raise RuntimeError(f"The frozen {name} picture partition does not match the reference.")

    source_before = model_hashes(SOURCE_MODELS)
    if len(source_before) != 22:
        raise RuntimeError("Expected exactly 22 source model files.")
    batch16_crosscheck = {"available": False}
    if BATCH16_STOPPED.exists():
        batch16_stopped = json.loads(BATCH16_STOPPED.read_text(encoding="utf-8"))
        batch16_historical = json.loads(BATCH16_HISTORICAL.read_text(encoding="utf-8"))
        batch16_differences = compare_reference(
            batch16_stopped["partitions"]["heldout"]["baseline"], batch16_historical, "heldout"
        )
        if batch16_differences:
            raise RuntimeError("The preserved batch16 result does not match its historical cross-check.")
        batch16_crosscheck = {
            "available": True,
            "stopped_result": str(BATCH16_STOPPED.relative_to(ROOT)),
            "stopped_result_sha256": file_sha256(BATCH16_STOPPED),
            "historical_reference": str(BATCH16_HISTORICAL.relative_to(ROOT)),
            "historical_reference_sha256": file_sha256(BATCH16_HISTORICAL),
            "heldout_matched": True,
            "heldout_ocf_mean": batch16_historical["ocf_mean"],
            "differences": batch16_differences,
        }
    result = {
        "experiment": "110A_task3_unlabeled_validation_normalizer",
        "status": "baseline_replay_running",
        "preregistration": {
            "path": str(PREREGISTRATION_PATH.relative_to(ROOT)),
            "freeze_revision": preregistration["freeze_revision"],
            "sha256": file_sha256(PREREGISTRATION_PATH),
        },
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "config_sha256": file_sha256(CONFIG_PATH),
        "source_models": str(SOURCE_MODELS.relative_to(ROOT)),
        "source_file_count": len(source_before),
        "source_manifest_sha256": hash_manifest_digest(source_before),
        "split": {"task": "task3", "seed": 42, "picture_seed": 123, "tune": 256, "heldout": 512},
        "candidate_top_n": 1,
        "ocf_batch_size": args.ocf_batch_size,
        "reference_ocf_batch_size": 128,
        "batch16_historical_crosscheck": batch16_crosscheck,
        "baseline_replay_tolerance": TOLERANCE,
        "partitions": {},
    }
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    baseline = run_prediction(config, SOURCE_MODELS, images, blocks, split, args.device)
    assert_source_unchanged(source_before)
    baseline_summaries = {}
    replay_differences = {}
    for name, pictures in partitions.items():
        mask = partition_mask(baseline, pictures, len(blocks))
        summary, arrays = summarize_partition(
            baseline, mask, images, args.device, args.ocf_batch_size
        )
        baseline_summaries[name] = summary
        cache = save_paired_cache("baseline", name, arrays)
        expected = reference["tasks"]["task3"][name]["final"]
        differences = compare_reference(summary, expected, name)
        replay_differences[name] = differences
        result["partitions"][name] = {"baseline": summary, "baseline_cache": cache}
    result["baseline_replay"] = {
        "matched": not any(replay_differences.values()),
        "differences": replay_differences,
        "reference": str(REFERENCE_RESULTS.relative_to(ROOT)),
    }
    result["source_hashes_unchanged_after_baseline"] = True
    if any(replay_differences.values()):
        result["status"] = "stopped_baseline_replay_mismatch"
        result["candidate_evaluated"] = False
        atomic_json(RESULTS_PATH, result)
        raise RuntimeError("Baseline replay mismatch; candidate was not run.")

    methods = clone_models()
    normalizer_records = fit_candidate_normalizers(blocks, split)
    assert_source_unchanged(source_before)
    candidate = run_prediction(config, CANDIDATE_MODELS, images, blocks, split, args.device)
    if not np.array_equal(candidate["targets"], baseline["targets"]):
        raise RuntimeError("Candidate and baseline target rows are not paired.")
    if not np.array_equal(candidate["groups"], baseline["groups"]):
        raise RuntimeError("Candidate and baseline groups are not paired.")
    result["candidate"] = {
        "models": str(CANDIDATE_MODELS.relative_to(ROOT)),
        "fit": "fit_session_normalizer(block.features[validation_trials])",
        "normalizers": normalizer_records,
        "clone_methods": methods,
    }

    tune_mask = partition_mask(candidate, partitions["tune"], len(blocks))
    candidate_tune, candidate_arrays = summarize_partition(
        candidate, tune_mask, images, args.device, args.ocf_batch_size
    )
    if not np.array_equal(candidate_arrays["target"], np.load(CACHE_ROOT / "baseline_tune_paired.npz")["target"]):
        raise RuntimeError("Tune cache pairing failed.")
    tune_deltas = paired_deltas(baseline_summaries["tune"], candidate_tune)
    tune_pass = gate_passes(tune_deltas)
    result["partitions"]["tune"].update({
        "candidate": candidate_tune,
        "candidate_cache": save_paired_cache("candidate", "tune", candidate_arrays),
        "delta_candidate_minus_baseline": tune_deltas,
        "gate_pass": tune_pass,
    })
    result["candidate_evaluated"] = True
    result["candidate_heldout_evaluated"] = False
    result["screen_pass"] = False
    if tune_pass:
        heldout_mask = partition_mask(candidate, partitions["heldout"], len(blocks))
        candidate_heldout, heldout_arrays = summarize_partition(
            candidate, heldout_mask, images, args.device, args.ocf_batch_size
        )
        heldout_deltas = paired_deltas(baseline_summaries["heldout"], candidate_heldout)
        heldout_pass = gate_passes(heldout_deltas)
        result["partitions"]["heldout"].update({
            "candidate": candidate_heldout,
            "candidate_cache": save_paired_cache("candidate", "heldout", heldout_arrays),
            "delta_candidate_minus_baseline": heldout_deltas,
            "gate_pass": heldout_pass,
        })
        result["candidate_heldout_evaluated"] = True
        result["screen_pass"] = heldout_pass
        result["status"] = "screen_pass" if heldout_pass else "stopped_heldout_gate"
    else:
        result["status"] = "stopped_tune_gate"
    result["source_hashes_unchanged_after_candidate"] = assert_source_unchanged(source_before) == source_before
    result["formal_adoption"] = False
    result["heldout_disclosure"] = "Historically reused public pictures; not pristine confirmation."
    atomic_json(RESULTS_PATH, result)
    print(json.dumps({
        "status": result["status"],
        "baseline_replay_matched": result["baseline_replay"]["matched"],
        "tune_gate_pass": tune_pass,
        "candidate_heldout_evaluated": result["candidate_heldout_evaluated"],
        "screen_pass": result["screen_pass"],
        "results": str(RESULTS_PATH),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
