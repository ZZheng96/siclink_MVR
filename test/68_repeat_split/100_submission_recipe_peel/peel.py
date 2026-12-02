"""Experiment 100: peel classes with the exact production Task3 three-branch recipe.

This is a target-guided diagnostic, not a blind test and not a deployable decoder.
Every round randomly initializes and trains three complete classifiers on the same
15 permitted blocks, refits the encoding ridge, and applies the production equal
row-zscore MLP/encoding/continuous fusion followed by unique assignment. The
specified Kaggle checkpoints are hash-only provenance and are never loaded.
"""

import argparse
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.dataloader import load_images  # noqa: E402
from src.encoding import response_scores  # noqa: E402
from src.features import aggregate_by_target, trial_count_features  # noqa: E402
from src.final import (  # noqa: E402
    DATA,
    apply_session_normalizer,
    file_sha256,
    fit_full,
    fit_session_normalizer,
    row_zscore,
)
from src.neural import SpikeClassifier, load_classifier, predict_logits  # noqa: E402
from src.retrieval import softmax_dct_similarity, unique_assignment  # noqa: E402
from src.ridge import RidgePath, dct_encode  # noqa: E402

OUT = Path(__file__).resolve().parent
WORK = ROOT / "data/derived/submission_recipe_peel_v2"
SPLIT = ROOT / "data/derived/repeat_split_v1/mice1"
RESULTS_PATH = OUT / "RESULTS.json"
STATE_PATH = WORK / "state.json"
ARTIFACT_NAME = "mlp_encoding_task2_rerank_task3_soft_v5_task3seed3"
ARTIFACT = ROOT / "test/90_submission/artifacts" / ARTIFACT_NAME
RUN_SUMMARY_PATH = ARTIFACT / "run_summary.json"
EXPECTED_CONFIG_SHA256 = "6cf2c885d200d07093c6c70beb4439e70f3148c0707608ed812c9b675c86efb1"
SOURCE_CHECKPOINT_SHA256 = {
    42: "5038d70fafae3114ba5ef79d658cf0bbe265cf69a3c6e22996984bb9a248caa3",
    202: "c4c7da01e595bc4965e714a3186e3b2bc51fe8a93d38f696fba04fe9ed0af657",
    777: "5c9aa032854fb073512e38e796cabd932a20da89dc2622b3802ae9b82d173a90",
}

K = 2748
NBLK = 16
N_UNITS = 134
N_FEATURES = 670
HIDDEN = 512
BIN_MS = 50
EPOCHS = 7
SEEDS = (42, 202, 777)
DEVICE = "cuda"
ENCODING_ALPHA = 0.01
DCT_CUTOFF = 16
BACKBONE_BLOCKS = tuple(block for block in range(NBLK) if block != 3)
STATE_SCHEMA = 1

PROTOCOL = {
    "mouse": "mice1",
    "classes_initial": K,
    "bin_ms": BIN_MS,
    "input_dim": N_FEATURES,
    "architecture": "SpikeClassifier",
    "hidden": HIDDEN,
    "dropout": 0.2,
    "apply_log": False,
    "session_norm": True,
    "epochs": EPOCHS,
    "seeds": list(SEEDS),
    "optimizer": "AdamW",
    "learning_rate": 3e-4,
    "weight_decay": 1e-3,
    "batch_size": 256,
    "label_smoothing": 0.05,
    "device": DEVICE,
    "source_artifact": str(ARTIFACT),
    "source_config_sha256": EXPECTED_CONFIG_SHA256,
    "source_checkpoint_sha256": {str(seed): digest for seed, digest in SOURCE_CHECKPOINT_SHA256.items()},
    "source_weights_usage": "SHA-256-only provenance; submission checkpoints are never loaded",
    "source_submission_training_visibility": (
        "The submitted mice1 Task3 classifiers saw all 16 blocks (43,968 rows), including m1s1R4. "
        "They are not evaluators in this experiment."
    ),
    "backbone_training_blocks": list(BACKBONE_BLOCKS),
    "encoding_training_blocks": list(BACKBONE_BLOCKS),
    "permanent_training_exclusion": {"session": 1, "repeat": 4, "block": 3},
    "honest_held_out_repeat": "m1s1R4",
    "in_sample_repeats": ["m1s1R1", "m1s1R2", "m1s1R3"],
    "four_repeat_fully_oof": False,
    "holdout_scope": (
        "Within every fresh 15-block retrain, m1s1R4 is held out from classifier and encoding fitting. "
        "R1-R3 are in-sample; no claim is made that all four repeats are out-of-fold."
    ),
    "session_normalizer_training_repeats": {
        "session1": [1, 2, 3],
        "session2": [1, 2, 3, 4],
        "session3": [1, 2, 3, 4],
        "session4": [1, 2, 3, 4],
    },
    "round_retraining": (
        "Every new round constructs three newly seeded, randomly initialized full classifiers with "
        "n_classes equal to the surviving set. No previous-round model, prototype, or hidden bank is "
        "reused. Resume may reload only completed seeds and encoding from the same unfinished round."
    ),
    "encoding": {
        "images": "(load_images(DATA) >= 128).astype(float32)",
        "basis": "dct_encode(images, 16)",
        "fit": "RidgePath on per-session target means over permitted repeats, sessions 1-4 in order",
        "alpha": ENCODING_ALPHA,
        "prediction": "fresh remaining-class prototypes every round; submission prototypes are never reused",
        "metric": "mse",
    },
    "continuous": {
        "enabled": True,
        "temperature": 1.0,
        "centering": "subtract the full 2748-class bank column mean before selecting remaining classes",
        "function": "src.retrieval.softmax_dct_similarity",
    },
    "fusion": "equal_row_zscore_mlp_encoding_continuous",
    "mlp_ensemble": "arithmetic mean of predict_logits over seeds 42, 202, 777",
    "assignment": "src.retrieval.unique_assignment on the restricted n by n fused score matrix",
    "solved_rule": "pred equals the class's remaining-set position for all four m1s1 repeats",
    "hidden_lda": False,
    "legacy_15_anchor_readout": False,
    "stop_rule": "zero newly solved classes => stalled; empty remaining set => covered; no max-round cap",
    "target_guided_diagnostic": True,
    "blind_test": False,
    "deployable": False,
    "warning": (
        "Known target IDs guide class restriction, identity scoring, and iterative removal. "
        "This label-guided peeling diagnostic is neither a blind test nor deployable decoding."
    ),
}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def atomic_npy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def hash_named_tensors(items):
    digest = hashlib.sha256()
    for name, value in sorted(items):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def backbone_items(model):
    return list(model.network[:-1].named_parameters())


def backbone_parameter_sha256(model):
    return hash_named_tensors(backbone_items(model))


def backbone_parameter_vector(model):
    return np.concatenate([
        value.detach().cpu().numpy().astype(np.float64, copy=False).ravel()
        for _, value in sorted(backbone_items(model))
    ])


def saved_backbone_vector(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["network_state_dict"]
    vector = np.concatenate([
        state[name].numpy().astype(np.float64, copy=False).ravel()
        for name in sorted(state)
    ])
    digest = hash_named_tensors(state.items())
    return vector, digest


def compare_backbones(current, previous):
    delta = current - previous
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "l2": float(np.linalg.norm(delta)),
        "change_fraction": float(np.count_nonzero(delta) / delta.size),
        "compared_parameters": int(delta.size),
        "definition": "absolute parameter L2 norm; exact nonzero-difference fraction",
    }


def source_checkpoint_name(seed):
    return "classifier.pt" if seed == 42 else f"classifier_seed{seed}.pt"


def local_checkpoint_name(seed):
    return source_checkpoint_name(seed)


def local_backbone_name(seed):
    return "backbone.pt" if seed == 42 else f"backbone_seed{seed}.pt"


def verify_provenance():
    """Hash the declared source files only; never deserialize submission weights."""
    summary = json.loads(RUN_SUMMARY_PATH.read_text(encoding="utf-8"))
    verification = summary["verification"]
    if summary.get("name") != ARTIFACT_NAME or summary.get("models_run_name") != ARTIFACT_NAME:
        raise ValueError("Source run_summary does not match the specified artifact")
    declared_config = str(verification["config"]).replace("\\", "/")
    config_path = ROOT / declared_config
    config_sha256 = file_sha256(config_path)
    if verification["config_sha256"] != EXPECTED_CONFIG_SHA256 or config_sha256 != EXPECTED_CONFIG_SHA256:
        raise ValueError("Source config SHA-256 mismatch")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    task3 = config["task3"]
    expected_task3 = {
        "bin_ms": BIN_MS,
        "architecture": "mlp",
        "hidden": HIDDEN,
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "session_norm": True,
        "assignment": True,
        "encoding_alpha": ENCODING_ALPHA,
        "seeds": list(SEEDS),
    }
    for key, expected in expected_task3.items():
        if task3[key] != expected:
            raise ValueError(f"Source Task3 config mismatch for {key}")
    if task3["epochs"]["mice1"] != EPOCHS:
        raise ValueError("Source Task3 mice1 epoch count mismatch")
    continuous = task3["prototype_continuous"]
    if (
        continuous.get("enabled") is not True
        or continuous.get("temperature") != 1.0
        or continuous.get("fusion") != "equal_row_zscore_mlp_encoding_continuous"
    ):
        raise ValueError("Source Task3 continuous/fusion config mismatch")

    checkpoints = []
    for seed in SEEDS:
        name = source_checkpoint_name(seed)
        key = f"mice1/{name}"
        declared = verification["task3_checkpoints"][key]
        path = ARTIFACT / "models/task3/mice1" / name
        actual_sha256 = file_sha256(path)
        actual_bytes = path.stat().st_size
        if declared["sha256"] != SOURCE_CHECKPOINT_SHA256[seed] or actual_sha256 != declared["sha256"]:
            raise ValueError(f"Source checkpoint SHA-256 mismatch for seed {seed}")
        if declared["bytes"] != actual_bytes:
            raise ValueError(f"Source checkpoint size mismatch for seed {seed}")
        checkpoints.append({
            "seed": seed,
            "path": str(path),
            "sha256": actual_sha256,
            "bytes": actual_bytes,
            "loaded": False,
        })
    return {
        "artifact": str(ARTIFACT),
        "run_summary": str(RUN_SUMMARY_PATH),
        "run_summary_name": summary["name"],
        "config": str(config_path),
        "config_sha256": config_sha256,
        "task3_mice1_checkpoints": checkpoints,
        "verification": "run_summary declarations and actual config/checkpoint files match pinned SHA-256 values",
        "weights_deserialized": False,
        "source_training_rows": 43968,
        "source_training_blocks": list(range(NBLK)),
        "source_training_includes_m1s1R4": True,
    }


def load_counts():
    blocks = []
    for session in range(1, 5):
        for repeat in range(1, 5):
            path = SPLIT / f"session{session}_repeat{repeat}.npz"
            with np.load(path, allow_pickle=False) as data:
                target = data["target"].astype(np.int64)
                if len(target) != K or not np.array_equal(np.sort(target), np.arange(K)):
                    raise ValueError(f"Target coverage is invalid in {path}")
                if not np.array_equal(data["group_ptr"], np.arange(K + 1)):
                    raise ValueError(f"Expected one trial per sample in {path}")
                if not np.all(data["repeat_index"] == repeat):
                    raise ValueError(f"Repeat index is invalid in {path}")
                events = SimpleNamespace(
                    spike_samples=data["spike_samples"],
                    unit_index=data["unit_index"],
                    trial_ptr=data["trial_ptr"],
                    n_units=N_UNITS,
                    sample_rate_hz=30000,
                    window_ms=250,
                )
                counts = trial_count_features(events, BIN_MS)
            order = np.argsort(target, kind="stable")
            counts = counts[order]
            if counts.shape != (K, N_FEATURES):
                raise ValueError(f"Unexpected count shape {counts.shape} in {path}")
            blocks.append(counts)
            print(f"loaded s{session}r{repeat}: block={(session - 1) * 4 + repeat - 1}", flush=True)
    result = np.stack(blocks).astype(np.float32, copy=False)
    assert result.shape == (NBLK, K, N_FEATURES)
    return result


def prepare_round(counts, remaining, round_dir):
    """Refit session normalizers on permitted rows, then normalize all 16 blocks."""
    assert 3 not in BACKBONE_BLOCKS and len(BACKBONE_BLOCKS) == 15
    n = len(remaining)
    assert n > 0 and np.array_equal(remaining, np.unique(remaining))
    selected = counts[:, remaining, :]
    normalized = np.empty((NBLK, n, N_FEATURES), dtype=np.float32)
    for session in range(1, 5):
        repeats = (1, 2, 3) if session == 1 else (1, 2, 3, 4)
        allowed_blocks = [(session - 1) * 4 + repeat - 1 for repeat in repeats]
        normalizer = fit_session_normalizer(np.concatenate([selected[block] for block in allowed_blocks]))
        atomic_npz(
            round_dir / f"session{session}_normalizer.npz",
            mean=normalizer[0],
            scale=normalizer[1],
            allowed_blocks=np.asarray(allowed_blocks, dtype=np.int64),
            remaining_ids=remaining,
        )
        for repeat in range(1, 5):
            block = (session - 1) * 4 + repeat - 1
            normalized[block] = apply_session_normalizer(selected[block], normalizer)
    train_x = np.concatenate([normalized[block] for block in BACKBONE_BLOCKS])
    train_y = np.tile(np.arange(n, dtype=np.int64), len(BACKBONE_BLOCKS))
    original_targets = np.tile(remaining, len(BACKBONE_BLOCKS))
    assert np.array_equal(remaining[train_y], original_targets)
    assert train_x.shape == (15 * n, N_FEATURES) and np.isfinite(train_x).all()
    print(f"prepared {n} classes: train rows={len(train_x)}, blocks={BACKBONE_BLOCKS}", flush=True)
    return normalized, train_x, train_y


def validate_round_metadata(metadata, remaining, round_number):
    if (
        metadata["round"] != round_number
        or metadata["remaining_ids"] != remaining.tolist()
        or metadata["n_classes"] != len(remaining)
        or metadata["protocol"] != PROTOCOL
    ):
        raise ValueError(f"Round {round_number} resume metadata does not match the current protocol")


def save_backbone(model, remaining, path):
    network_state = {
        name: value.detach().cpu().clone()
        for name, value in model.network[:-1].state_dict().items()
    }
    atomic_torch_save(path, {
        "network_state_dict": network_state,
        "feature_mean": model.feature_mean.detach().cpu().clone(),
        "feature_scale": model.feature_scale.detach().cpu().clone(),
        "remaining_ids": torch.from_numpy(remaining.copy()),
        "n_features": N_FEATURES,
        "n_classes": len(remaining),
        "hidden": HIDDEN,
    })


def load_same_round_seed(round_dir, remaining, round_number, seed, train_rows):
    metadata_path = round_dir / f"training_seed{seed}.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_round_metadata(metadata, remaining, round_number)
    if metadata["seed"] != seed or metadata["train_rows"] != train_rows:
        raise ValueError(f"Round {round_number} seed {seed} resume metadata mismatch")
    checkpoint = round_dir / local_checkpoint_name(seed)
    backbone_path = round_dir / local_backbone_name(seed)
    if file_sha256(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for round {round_number} seed {seed}")
    model = load_classifier(checkpoint, DEVICE)
    if (
        model.n_features != N_FEATURES
        or model.n_classes != len(remaining)
        or model.hidden != HIDDEN
        or model.dropout != 0.2
        or model.apply_log is not False
    ):
        raise ValueError(f"Checkpoint architecture mismatch for round {round_number} seed {seed}")
    if file_sha256(backbone_path) != metadata["backbone_file_sha256"]:
        raise ValueError(f"Backbone file hash mismatch for round {round_number} seed {seed}")
    current_sha = backbone_parameter_sha256(model)
    _, saved_sha = saved_backbone_vector(backbone_path)
    if current_sha != metadata["backbone_parameter_sha256"] or saved_sha != current_sha:
        raise ValueError(f"Backbone hash mismatch for round {round_number} seed {seed}")
    print(f"resumed round {round_number} seed {seed} from {checkpoint}", flush=True)
    return model, metadata, backbone_parameter_vector(model), True


def train_round_seed(round_dir, remaining, train_x, train_y, round_number, seed, resume):
    if resume:
        loaded = load_same_round_seed(round_dir, remaining, round_number, seed, len(train_x))
        if loaded is not None:
            return loaded

    # This is the only model-construction path. It never accepts a previous-round checkpoint.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = SpikeClassifier(
        N_FEATURES,
        n_classes=len(remaining),
        hidden=HIDDEN,
        dropout=0.2,
        apply_log=False,
    )
    initial_sha = backbone_parameter_sha256(model)
    checkpoint = round_dir / local_checkpoint_name(seed)
    history = fit_full(
        model,
        train_x,
        train_y,
        checkpoint,
        epochs=EPOCHS,
        regression=False,
        learning_rate=3e-4,
        weight_decay=1e-3,
        batch_size=256,
        device=DEVICE,
        seed=seed,
    )
    model.eval()
    parameter_sha = backbone_parameter_sha256(model)
    backbone_path = round_dir / local_backbone_name(seed)
    save_backbone(model, remaining, backbone_path)
    metadata = {
        "round": round_number,
        "seed": seed,
        "protocol": PROTOCOL,
        "remaining_ids": remaining.tolist(),
        "n_classes": len(remaining),
        "train_rows": int(len(train_x)),
        "initial_backbone_parameter_sha256": initial_sha,
        "backbone_parameter_sha256": parameter_sha,
        "checkpoint_sha256": file_sha256(checkpoint),
        "backbone_file_sha256": file_sha256(backbone_path),
        "history": history,
    }
    atomic_json(round_dir / f"training_seed{seed}.json", metadata)
    return model, metadata, backbone_parameter_vector(model), False


def fit_round_encoding(counts, remaining, bank_coefficients, round_dir, round_number, resume):
    metadata_path = round_dir / "encoding.json"
    prototype_path = round_dir / "encoding_prototypes.npy"
    if resume and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_round_metadata(metadata, remaining, round_number)
        if metadata["fit_blocks"] != list(BACKBONE_BLOCKS) or metadata["alpha"] != ENCODING_ALPHA:
            raise ValueError(f"Round {round_number} encoding resume metadata mismatch")
        if file_sha256(prototype_path) != metadata["encoding_sha256"]:
            raise ValueError(f"Round {round_number} encoding prototype hash mismatch")
        prototypes = np.load(prototype_path, allow_pickle=False)
        if prototypes.shape != (len(remaining), N_FEATURES) or not np.isfinite(prototypes).all():
            raise ValueError(f"Round {round_number} encoding prototype shape mismatch")
        print(f"resumed round {round_number} encoding from {prototype_path}", flush=True)
        return prototypes, metadata

    neural_parts = []
    target_parts = []
    session_blocks = []
    for session in range(1, 5):
        blocks = [block for block in BACKBONE_BLOCKS if block // 4 == session - 1]
        session_blocks.append(blocks)
        features = np.concatenate([counts[block, remaining, :] for block in blocks])
        targets = np.tile(remaining, len(blocks))
        mean_targets, mean_x = aggregate_by_target(features, targets)
        if not np.array_equal(mean_targets, remaining):
            raise AssertionError("Encoding target order mismatch")
        neural_parts.append(np.log1p(mean_x))
        target_parts.append(mean_targets)
    targets = np.concatenate(target_parts)
    ridge = RidgePath().fit(bank_coefficients[targets], np.concatenate(neural_parts))
    prototypes = ridge.predict(bank_coefficients[remaining], ENCODING_ALPHA).astype(np.float32, copy=False)
    if prototypes.shape != (len(remaining), N_FEATURES) or not np.isfinite(prototypes).all():
        raise ValueError("Invalid encoding prototypes")
    atomic_npy(prototype_path, prototypes)
    metadata = {
        "round": round_number,
        "protocol": PROTOCOL,
        "remaining_ids": remaining.tolist(),
        "n_classes": len(remaining),
        "fit_blocks": list(BACKBONE_BLOCKS),
        "fit_session_blocks": session_blocks,
        "fit_grouping": "per_session_target_mean_over_permitted_repeats",
        "alpha": ENCODING_ALPHA,
        "encoding_sha256": file_sha256(prototype_path),
        "source_submission_prototypes_reused": False,
    }
    atomic_json(metadata_path, metadata)
    print(f"fit round {round_number} encoding prototypes: sha256={metadata['encoding_sha256']}", flush=True)
    return prototypes, metadata


def center_full_bank(bank_coefficients):
    return bank_coefficients - bank_coefficients.mean(axis=0, keepdims=True)


def fuse_task3_scores(mlp_scores, encoding_scores, continuous_scores):
    return (row_zscore(mlp_scores) + row_zscore(encoding_scores) + row_zscore(continuous_scores)) / 3.0


def make_report(state):
    solved_at = np.asarray(state["solved_at"], dtype=np.int64)
    return {
        "schema": STATE_SCHEMA,
        "experiment": 100,
        "run_id": state["run_id"],
        "status": state["status"],
        "protocol": state["protocol"],
        "provenance": state["provenance"],
        "rounds": state["rounds"],
        "glyphs_covered": int(np.count_nonzero(solved_at > 0)),
        "glyphs_left": int(np.count_nonzero(solved_at < 0)),
        "rounds_used": len(state["rounds"]),
        "solved_at": state["solved_at"],
        "remaining_ids": state["remaining"],
        "error": state.get("error"),
    }


def persist(state):
    atomic_json(RESULTS_PATH, make_report(state))
    atomic_json(STATE_PATH, state)


def new_state(run_id, provenance):
    if run_id is None:
        run_id = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z") + "-" + uuid.uuid4().hex[:8]
    if not run_id or any(character.isspace() for character in run_id):
        raise ValueError("run_id must be non-empty and contain no whitespace")
    return {
        "schema": STATE_SCHEMA,
        "experiment": 100,
        "run_id": run_id,
        "status": "running",
        "protocol": PROTOCOL,
        "provenance": provenance,
        "next_round": 1,
        "solved_at": [-1] * K,
        "remaining": list(range(K)),
        "rounds": [],
        "error": None,
    }


def validate_state(state, provenance):
    if state["schema"] != STATE_SCHEMA or state["experiment"] != 100:
        raise ValueError("Unsupported resume state")
    if state["protocol"] != PROTOCOL or state["provenance"] != provenance:
        raise ValueError("Resume protocol/provenance differs from the current source artifact")
    solved_at = np.asarray(state["solved_at"], dtype=np.int64)
    remaining = np.asarray(state["remaining"], dtype=np.int64)
    if solved_at.shape != (K,) or not np.array_equal(remaining, np.flatnonzero(solved_at < 0)):
        raise ValueError("Resume remaining/solved_at arrays disagree")
    reconstructed = np.full(K, -1, dtype=np.int64)
    for expected_round, entry in enumerate(state["rounds"], start=1):
        if entry["round"] != expected_round:
            raise ValueError("Resume round sequence is invalid")
        solved = np.asarray(entry["solved_ids"], dtype=np.int64)
        if np.any(reconstructed[solved] >= 0):
            raise ValueError("A class was solved more than once")
        reconstructed[solved] = expected_round
        if entry["cumulative"] != int(np.count_nonzero(reconstructed > 0)):
            raise ValueError("Resume cumulative count is invalid")
    if not np.array_equal(reconstructed, solved_at):
        raise ValueError("Resume solved_at does not match per-round solved IDs")
    if state["next_round"] != len(state["rounds"]) + 1:
        raise ValueError("Resume next_round is invalid")


def previous_backbones(state):
    if not state["rounds"]:
        return {}
    entry = state["rounds"][-1]
    round_dir = WORK / f"round_{entry['round']:03d}"
    output = {}
    for seed_entry in entry["seeds"]:
        seed = seed_entry["seed"]
        vector, digest = saved_backbone_vector(round_dir / local_backbone_name(seed))
        if digest != seed_entry["backbone_parameter_sha256"]:
            raise ValueError(f"Previous backbone hash mismatch for seed {seed}")
        output[seed] = (vector, digest)
    return output


def run(resume=False, run_id=None):
    provenance = verify_provenance()
    print(json.dumps({"source_provenance_verified": provenance["verification"]}, ensure_ascii=False), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 100 requires CUDA")
    if resume and STATE_PATH.is_file():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        validate_state(state, provenance)
        if run_id is not None and state["run_id"] != run_id:
            raise ValueError("Requested run_id differs from the resume state")
        print(f"resuming run {state['run_id']} at round {state['next_round']}", flush=True)
    else:
        if not resume and (STATE_PATH.exists() or RESULTS_PATH.exists() or any(WORK.glob("round_*"))):
            raise FileExistsError("Formal artifacts already exist; use --resume instead of overwriting them")
        state = new_state(run_id, provenance)
        WORK.mkdir(parents=True, exist_ok=True)
        print(f"starting run {state['run_id']}", flush=True)
    if state["status"] in {"covered", "stalled"}:
        print(json.dumps(make_report(state), indent=2), flush=True)
        return
    state["status"] = "running"
    state["error"] = None
    persist(state)

    try:
        counts = load_counts()
        images = (load_images(DATA) >= 128).astype(np.float32)
        if images.shape != (K, 64, 64):
            raise ValueError(f"Unexpected image bank shape {images.shape}")
        bank_coefficients = dct_encode(images, DCT_CUTOFF).astype(np.float32, copy=False)
        centered_full = center_full_bank(bank_coefficients).astype(np.float32, copy=False)
        previous = previous_backbones(state)
        remaining = np.asarray(state["remaining"], dtype=np.int64)
        solved_at = np.asarray(state["solved_at"], dtype=np.int64)
        while len(remaining):
            round_number = state["next_round"]
            round_dir = WORK / f"round_{round_number:03d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            print(f"ROUND {round_number}: {len(remaining)} remaining", flush=True)
            normalized, train_x, train_y = prepare_round(counts, remaining, round_dir)
            models = []
            seed_training = []
            current_parameters = {}
            for seed in SEEDS:
                model, training, parameters, reused = train_round_seed(
                    round_dir, remaining, train_x, train_y, round_number, seed, resume
                )
                models.append(model)
                seed_training.append((training, reused))
                current_parameters[seed] = parameters
            del train_x, train_y
            prototypes, encoding = fit_round_encoding(
                counts, remaining, bank_coefficients, round_dir, round_number, resume
            )

            identity = np.arange(len(remaining))
            solved_mask = np.ones(len(remaining), dtype=bool)
            per_repeat_identity = []
            for repeat in range(1, 5):
                raw = counts[repeat - 1, remaining, :]
                mlp_scores = np.zeros((len(remaining), len(remaining)), dtype=np.float32)
                for model in models:
                    mlp_scores = mlp_scores + predict_logits(
                        model, normalized[repeat - 1], device=DEVICE
                    ) / len(models)
                encoding_scores = response_scores(
                    np.log1p(raw), prototypes, metric="mse", device=DEVICE
                )
                continuous_scores = softmax_dct_similarity(
                    mlp_scores, centered_full[remaining], device=DEVICE
                )
                scores = fuse_task3_scores(mlp_scores, encoding_scores, continuous_scores)
                prediction = unique_assignment(scores)
                correct = prediction == identity
                per_repeat_identity.append(int(correct.sum()))
                solved_mask &= correct
                print(
                    f"round {round_number} m1s1r{repeat}: identity={per_repeat_identity[-1]}, "
                    f"honest_held_out={repeat == 4}",
                    flush=True,
                )
            del normalized, models, prototypes
            torch.cuda.empty_cache()

            solved_ids = remaining[solved_mask]
            if np.any(solved_at[solved_ids] >= 0):
                raise AssertionError("A previously solved class was solved again")
            solved_at[solved_ids] = round_number
            next_remaining = remaining[~solved_mask]
            cumulative = int(np.count_nonzero(solved_at > 0))
            seed_entries = []
            for seed, (training, reused) in zip(SEEDS, seed_training):
                previous_vector, previous_sha = previous.get(seed, (None, None))
                comparison = (
                    compare_backbones(current_parameters[seed], previous_vector)
                    if previous_vector is not None else None
                )
                seed_entries.append({
                    "seed": seed,
                    "resumed_same_round": reused,
                    "checkpoint": str(round_dir / local_checkpoint_name(seed)),
                    "checkpoint_sha256": training["checkpoint_sha256"],
                    "backbone": str(round_dir / local_backbone_name(seed)),
                    "backbone_file_sha256": training["backbone_file_sha256"],
                    "initial_backbone_parameter_sha256": training["initial_backbone_parameter_sha256"],
                    "backbone_parameter_sha256": training["backbone_parameter_sha256"],
                    "previous_backbone_parameter_sha256": previous_sha,
                    "backbone_change_vs_previous_same_seed": comparison,
                    "history": training["history"],
                    "final_train_loss": training["history"][-1]["train_loss"],
                })
            entry = {
                "round": round_number,
                "candidate_pool": int(len(remaining)),
                "backbone_training_rows": int(seed_training[0][0]["train_rows"]),
                "backbone_training_blocks": list(BACKBONE_BLOCKS),
                "per_repeat_identity": per_repeat_identity,
                "per_repeat_honest_held_out": [False, False, False, True],
                "solved_this_round": int(len(solved_ids)),
                "solved_ids": solved_ids.tolist(),
                "cumulative": cumulative,
                "remaining": int(len(next_remaining)),
                "seeds": seed_entries,
                "encoding_prototypes": str(round_dir / "encoding_prototypes.npy"),
                "encoding_sha256": encoding["encoding_sha256"],
            }
            state["rounds"].append(entry)
            state["solved_at"] = solved_at.tolist()
            state["remaining"] = next_remaining.tolist()
            state["next_round"] = round_number + 1
            if len(solved_ids) == 0:
                state["status"] = "stalled"
            elif len(next_remaining) == 0:
                state["status"] = "covered"
            else:
                state["status"] = "running"
            persist(state)
            print(
                f"round {round_number}: solved={len(solved_ids)}, cumulative={cumulative}, "
                f"remaining={len(next_remaining)}, status={state['status']}",
                flush=True,
            )
            if state["status"] in {"stalled", "covered"}:
                break
            previous = {
                seed: (current_parameters[seed], seed_entries[index]["backbone_parameter_sha256"])
                for index, seed in enumerate(SEEDS)
            }
            remaining = next_remaining
            resume = True
    except Exception as error:
        state["status"] = "failed"
        state["error"] = str(error)
        persist(state)
        raise

    print(json.dumps({
        "run_id": state["run_id"],
        "status": state["status"],
        "glyphs_covered": int(np.count_nonzero(solved_at > 0)),
        "glyphs_left": len(state["remaining"]),
        "rounds_used": len(state["rounds"]),
    }, indent=2), flush=True)


def self_test():
    score = np.asarray([[4.0, 3.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(unique_assignment(score), np.asarray([1, 0, 2]))

    mlp = np.asarray([[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]], dtype=np.float32)
    encoding = np.asarray([[4.0, 1.0, 2.0], [0.0, 3.0, 1.0]], dtype=np.float32)
    continuous = np.asarray([[0.0, 5.0, 1.0], [2.0, 2.0, 4.0]], dtype=np.float32)
    expected = (row_zscore(mlp) + row_zscore(encoding) + row_zscore(continuous)) / 3.0
    np.testing.assert_allclose(fuse_task3_scores(mlp, encoding, continuous), expected, rtol=0, atol=0)

    bank = np.asarray([[0.0, 0.0], [2.0, 4.0], [8.0, 12.0]], dtype=np.float32)
    centered = center_full_bank(bank)
    np.testing.assert_allclose(centered, bank - bank.mean(axis=0, keepdims=True), rtol=0, atol=0)
    np.testing.assert_allclose(centered.mean(axis=0), np.zeros(2), rtol=0, atol=1e-6)
    assert not np.allclose(centered[[0, 2]].mean(axis=0), 0)

    tensors = {"b": torch.tensor([1.0, 2.0]), "a": torch.tensor([3], dtype=torch.int64)}
    digest = hash_named_tensors(tensors.items())
    assert digest == hash_named_tensors(reversed(list(tensors.items())))
    tensors["b"][0] = 9
    assert digest != hash_named_tensors(tensors.items())
    comparison = compare_backbones(
        np.asarray([1.0, 3.0, 5.0]), np.asarray([1.0, 1.0, 4.0])
    )
    assert comparison["max_abs"] == 2.0
    assert np.isclose(comparison["l2"], np.sqrt(5.0))
    assert np.isclose(comparison["change_fraction"], 2.0 / 3.0)

    metadata = {"round": 2, "remaining_ids": [1, 3], "n_classes": 2, "protocol": PROTOCOL}
    validate_round_metadata(metadata, np.asarray([1, 3]), 2)
    try:
        validate_round_metadata(metadata, np.asarray([1, 4]), 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched resume remaining IDs were accepted")
    verify_provenance()
    print("SELF-TEST PASS: Hungarian, row fusion, full-bank centering, hashes, resume metadata, provenance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.resume or args.run_id is not None:
            parser.error("--self-test cannot be combined with --resume or --run-id")
        self_test()
    else:
        run(resume=args.resume, run_id=args.run_id)


if __name__ == "__main__":
    main()
