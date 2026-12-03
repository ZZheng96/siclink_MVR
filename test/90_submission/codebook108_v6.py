"""Build a pure experiment-108 logistic-codebook Kaggle submission."""

import gc
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CODEBOOK_DIR = ROOT / "test/68_repeat_split/108_m2_session_aligned_codebook"
sys.path.insert(0, str(CODEBOOK_DIR))

import codebooks
import common
from src.dataloader import load_blocks, load_images
from src.features import load_feature_blocks
from src.kaggle_submission import COUNTS, convert
from src.retrieval import unique_assignment
from src.submission import pack_submission, save_images
from verify import verify_archive

DATA = ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset"
OUT = ROOT / "test/90_submission/artifacts/codebook108_logistic_v6"
MODEL_ROOT = ROOT / "data/derived/session_aligned_codebook_v1"
SOURCE_V5 = ROOT / "test/90_submission/artifacts/mlp_encoding_task2_rerank_task3_soft_v5_task3seed3/submission_png.zip"
MICE = ("mice1", "mice2")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path):
    path = Path(path)
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def official_task1_ids():
    blocks = sorted(
        load_blocks(DATA, split="test", task="task1"),
        key=lambda block: (block.mouse, block.session),
    )
    sample_ids = np.concatenate([block.sample_ids for block in blocks]).astype(str)
    expected = {f"test_task1_pic{index}" for index in range(COUNTS["task1"])}
    if len(sample_ids) != COUNTS["task1"] or set(sample_ids) != expected:
        raise ValueError("Task1 official sample IDs do not match the submission contract.")
    return sample_ids


def copy_task1(sample_ids):
    destination = OUT / "png/task1"
    destination.mkdir(parents=True)
    with zipfile.ZipFile(SOURCE_V5) as source:
        source_names = {
            info.filename for info in source.infolist()
            if not info.is_dir() and info.filename.startswith("task1/")
        }
        expected_names = {f"task1/{sample_id}.png" for sample_id in sample_ids}
        if source_names != expected_names:
            raise ValueError("Source v5 Task1 PNG IDs differ from the official test IDs.")
        for sample_id in sample_ids:
            name = f"task1/{sample_id}.png"
            (destination / f"{sample_id}.png").write_bytes(source.read(name))
    return sample_ids.tolist()


def codebook_features(raw_counts, module, state, task, session=None):
    parts = []
    for branch, (bin_ms, transform) in enumerate(common.BRANCHES):
        raw = module.transform_counts(module.bin_counts(raw_counts, bin_ms), transform)
        if task == "task2":
            mean, scale = common.fit_stats([raw])
        else:
            mean = state[f"mean{branch}_s{session}"]
            scale = state[f"scale{branch}_s{session}"]
        q = common._normalize(((raw - mean) / scale).astype(np.float32))
        del raw
        C = state[f"C{branch}"]
        tau = (q @ C.T).std(axis=1, keepdims=True) + 1e-6
        parts.append(q / (len(common.BRANCHES) * tau))
        del q, tau
    return np.concatenate(parts, axis=1)


def decode_block(block, module, state, model, images, task):
    if block.targets is not None or block.bin_ms != 5 or block.n_samples != common.K:
        raise ValueError(f"Invalid unlabeled 5ms test block: {task}/{block.key}")
    if task == "task2":
        if not np.all(np.diff(block.group_ptr) == 4):
            raise ValueError(f"Task2 requires four repeats per glyph: {block.key}")
        raw_counts = block.aggregate()
        session = None
    else:
        if not np.all(np.diff(block.group_ptr) == 1):
            raise ValueError(f"Task3 requires one trial per glyph: {block.key}")
        raw_counts = block.features
        session = int(block.session.removeprefix("session")) - 1
        if session not in range(common.SESSIONS):
            raise ValueError(f"Unknown Task3 training session: {block.session}")
    raw_shape = list(raw_counts.shape)
    features = codebook_features(raw_counts, module, state, task, session)
    feature_shape = list(features.shape)
    del raw_counts
    scores = codebooks.scores(features, model)
    del features
    raw_top1 = scores.argmax(axis=1).astype(np.int64)
    assigned = unique_assignment(scores)
    del scores
    if (len(np.unique(assigned)) != common.K or assigned.min() != 0
            or assigned.max() != common.K - 1):
        raise ValueError(f"Assignment is not a permutation of 2748 classes: {block.key}")

    npz_path = OUT / "audit" / f"{task}__{block.mouse}__{block.session}.npz"
    np.savez_compressed(
        npz_path,
        sample_ids=block.sample_ids.astype(str),
        raw_top1=raw_top1,
        assigned=assigned,
    )
    predictions = torch.from_numpy(images[assigned, None])
    save_images(
        predictions,
        block.sample_ids.tolist(),
        OUT / "png" / task,
        image_size=(64, 64),
    )
    del predictions
    return {
        "task": task,
        "mouse": block.mouse,
        "session": block.session,
        "npz": str(npz_path.relative_to(ROOT)).replace("\\", "/"),
        "sample_ids_shape": [len(block.sample_ids)],
        "raw_5ms_shape": raw_shape,
        "feature_shape": feature_shape,
        "raw_top1_shape": list(raw_top1.shape),
        "assigned_shape": list(assigned.shape),
        "sample_id_first": str(block.sample_ids[0]),
        "sample_id_last": str(block.sample_ids[-1]),
        "assigned_unique": int(np.unique(assigned).size),
        "assigned_min": int(assigned.min()),
        "assigned_max": int(assigned.max()),
    }


def load_logistic_model(mouse):
    model_path = MODEL_ROOT / mouse / "session_z__logistic__model.npz"
    result_path = CODEBOOK_DIR / f"RESULTS_{mouse}_logistic_stage3.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    expected_all16 = {
        "total": 2748, "consistent": 2748, "unique_consensus": 2748,
        "collision_discards": 0,
    }
    expected_c100 = {
        "total": 100, "consistent": 100, "unique_consensus": 100,
        "collision_discards": 0,
    }
    if (result["mouse"] != mouse or result["feature_mode"] != "session_z"
            or result["codebook"] != "logistic" or result["train_accuracy"] != 1.0
            or result["metrics"]["all16"] != expected_all16
            or result["metrics"]["c100"] != expected_c100):
        raise ValueError(f"Invalid stage3 logistic evidence for {mouse}: {result_path}")
    with np.load(model_path, allow_pickle=False) as archive:
        model = {
            "kind": str(archive["kind"].item()),
            "W": archive["W"],
            "bias": archive["bias"],
        }
    expected_dim = 6030 if mouse == "mice1" else 3510
    if (model["kind"] != "logistic" or model["W"].shape != (expected_dim, common.K)
            or model["bias"].shape != (common.K,)):
        raise ValueError(f"Invalid logistic model for {mouse}: {model_path}")
    if not np.isfinite(model["W"]).all() or not np.isfinite(model["bias"]).all():
        raise ValueError(f"Non-finite logistic model parameters for {mouse}")
    evidence = {
        "mouse": mouse,
        "codebook": "logistic",
        "kind": model["kind"],
        "W_shape": list(model["W"].shape),
        "bias_shape": list(model["bias"].shape),
        "model": file_record(model_path),
        "stage3_result": file_record(result_path),
        "train_accuracy": result["train_accuracy"],
        "all16": result["metrics"]["all16"],
        "c100": result["metrics"]["c100"],
    }
    return model, evidence


def process_mouse(mouse, images, task_blocks):
    model, evidence = load_logistic_model(mouse)
    counts, module = common.load_mouse(mouse)
    print(f"{mouse}: building public 16-block session_z state", flush=True)
    train_features, state = common.build(counts, module, "session_z")
    if model["W"].shape[0] != train_features[0].shape[1]:
        raise ValueError(f"Logistic W does not match the session_z feature dimension for {mouse}")
    del train_features, counts
    gc.collect()
    records = []
    for task in ("task2", "task3"):
        blocks = load_feature_blocks(DATA, "test", task=task, bin_ms=5, mouse=mouse)
        (OUT / "png" / task).mkdir(parents=True, exist_ok=True)
        for block in blocks:
            record = decode_block(block, module, state, model, images, task)
            records.append(record)
            task_blocks[task].extend(block.sample_ids.astype(str).tolist())
            print(
                f"{task}/{block.key}: rows={record['assigned_shape'][0]}, "
                f"unique={record['assigned_unique']}",
                flush=True,
            )
        del blocks
        gc.collect()
    del state, model, module
    gc.collect()
    return records, evidence


def main():
    if not SOURCE_V5.is_file():
        raise FileNotFoundError(SOURCE_V5)
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "audit").mkdir()
    images = (load_images(DATA) >= 128).astype(np.float32)
    task_blocks = {"task1": copy_task1(official_task1_ids()), "task2": [], "task3": []}
    records = []
    model_evidence = []
    for mouse in MICE:
        mouse_records, evidence = process_mouse(mouse, images, task_blocks)
        records.extend(mouse_records)
        model_evidence.append(evidence)
        gc.collect()
    del images
    gc.collect()

    for task, count in COUNTS.items():
        if len(task_blocks[task]) != count or len(set(task_blocks[task])) != count:
            raise ValueError(f"Unexpected {task} sample IDs or row count.")
    png_archive = OUT / "submission_png.zip"
    pack_submission(OUT / "png", png_archive, task_blocks)
    kaggle_archive = OUT / "kaggle_submission.zip"
    converted = convert(png_archive, kaggle_archive)
    verification = verify_archive(kaggle_archive)
    if converted != 30200 or verification["samples"] != 30200:
        raise ValueError("Final archive does not contain exactly 30,200 verified samples.")

    png_record = file_record(png_archive)
    kaggle_record = file_record(kaggle_archive)
    source_record = file_record(SOURCE_V5)
    task_sources = {
        "task1": "v5 submission_png.zip: direct byte-for-byte reuse of 2720 official-ID PNGs",
        "task2": "108 session_z logistic only; raw 5ms four-repeat mean; current-block unlabeled fit_stats([raw]) per branch",
        "task3": "108 session_z logistic only; single-trial raw 5ms; corresponding public-train session mean/scale per branch",
    }
    npz_manifest = []
    for record in records:
        path = ROOT / record["npz"]
        npz_manifest.append({
            "task": record["task"],
            "mouse": record["mouse"],
            "session": record["session"],
            **file_record(path),
        })
    verification_document = {
        "run": "codebook108_logistic_v6",
        "codebook": "logistic",
        "passed": True,
        "samples": verification["samples"],
        "converted_samples": converted,
        "verify_archive": verification,
        "task_counts": COUNTS,
        "task_sources": task_sources,
        "models": model_evidence,
        "files": {
            "kaggle_submission.zip": kaggle_record,
            "submission_png.zip": png_record,
        },
        "kaggle_submission_sha256": kaggle_record["sha256"],
        "kaggle_submission_bytes": kaggle_record["bytes"],
        "npz_blocks": npz_manifest,
    }
    write_json(OUT / "verification.json", verification_document)
    manifest = {
        "run": "codebook108_logistic_v6",
        "codebook": "logistic",
        "protocol": {
            "training": "common.load_mouse + common.build(counts, module, 'session_z') on all 16 public train blocks per mouse for state construction; saved logistic W/bias loaded without retraining",
            "codebook": "logistic W/bias from session_z__logistic__model.npz; no MLP, encoding, reranker, or fusion",
            "branches": [
                {"bin_ms": bin_ms, "transform": transform}
                for bin_ms, transform in common.BRANCHES
            ],
            "test_bin_ms": 5,
            "task2": "block.aggregate() on raw 5ms counts using official group_ptr; common.fit_stats([raw]) on each current unlabeled test block branch",
            "task3": "single-trial block.features; corresponding public-train session_z mean/scale",
            "per_branch": "q = row_l2((raw-mean)/scale); tau = std(q @ C.T) + 1e-6; F = q/(3*tau)",
            "score": "codebooks.scores(F, logistic_model) = F.astype(float64) @ W.astype(float64) + bias.astype(float64)",
            "assignment": "src.retrieval.unique_assignment independently per 2748-row block",
            "sample_order": "block.sample_ids",
            "test_targets_or_hidden_ground_truth_used": False,
            "test_index_target_inference_or_manual_id_alignment_used": False,
        },
        "models": model_evidence,
        "source_v5": source_record,
        "task_sources": task_sources,
        "samples": verification["samples"],
        "task_counts": COUNTS,
        "blocks": records,
        "outputs": {
            "submission_png.zip": png_record,
            "kaggle_submission.zip": kaggle_record,
        },
        "verification": verification,
    }
    write_json(OUT / "build_manifest.json", manifest)
    print(json.dumps({
        "status": "PASS",
        "samples": verification["samples"],
        "kaggle_submission": str(kaggle_archive),
        "kaggle_sha256": kaggle_record["sha256"],
        "kaggle_bytes": kaggle_record["bytes"],
        "submission_png_sha256": png_record["sha256"],
        "verification": verification,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
