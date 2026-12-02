"""Experiment 99: peel classes and retrain the complete neural backbone each round.

This is a target-guided diagnostic, not a blind test and not a deployable decoder.
Every round fits new session normalizers on surviving classes, randomly initializes
and trains a new SpikeClassifier, extracts its 512-D trunk, and only then refits the
cross-fitted shrinkage-LDA/Hungarian readout. m1s1 R4 (block 3) is permanently
excluded from backbone training, but is eligible for LDA training in other folds.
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

from src.final import (  # noqa: E402
    apply_session_normalizer,
    file_sha256,
    fit_full,
    fit_session_normalizer,
)
from src.features import trial_count_features  # noqa: E402
from src.neural import SpikeClassifier, load_classifier  # noqa: E402

OUT = Path(__file__).resolve().parent
WORK = ROOT / "data/derived/peel_backbone_retrain_v1"
SPLIT = ROOT / "data/derived/repeat_split_v1/mice1"
RESULTS_PATH = OUT / "RESULTS.json"
STATE_PATH = WORK / "state.json"

K = 2748
NBLK = 16
N_UNITS = 134
N_FEATURES = 670
HIDDEN = 512
BIN_MS = 50
EPOCHS = 7
SEED = 42
DEVICE = "cuda"
LAMS = (0.7, 0.85, 0.95)
BACKBONE_BLOCKS = tuple(b for b in range(NBLK) if b != 3)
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
    "epochs": EPOCHS,
    "optimizer": "AdamW",
    "learning_rate": 3e-4,
    "weight_decay": 1e-3,
    "batch_size": 256,
    "label_smoothing": 0.05,
    "seed": SEED,
    "device": DEVICE,
    "backbone_training_blocks": list(BACKBONE_BLOCKS),
    "permanent_backbone_exclusion": {"session": 1, "repeat": 4, "block": 3},
    "backbone_holdout": "m1s1R4",
    "backbone_in_sample_repeats": ["m1s1R1", "m1s1R2", "m1s1R3"],
    "four_repeat_fully_oof": False,
    "oof_scope": (
        "Only m1s1R4 is genuinely held out from the backbone. LDA leave-one-block-out "
        "cross-fitting on R1-R3 does not make those repeats out-of-fold for the backbone."
    ),
    "session_normalizer_training_repeats": {
        "session1": [1, 2, 3],
        "session2": [1, 2, 3, 4],
        "session3": [1, 2, 3, 4],
        "session4": [1, 2, 3, 4],
    },
    "lda_shrinkage": list(LAMS),
    "lda_train_blocks": "all 16 blocks except the held m1s1 repeat for that fold",
    "assignment": "restricted n by n Hungarian over remaining classes",
    "solved_rule": "pred equals the class's remaining-set position for all four m1s1 repeats",
    "round_retraining": (
        "Every new round constructs a newly seeded, randomly initialized full classifier with "
        "n_classes equal to the surviving set. No previous model or hidden bank is reused. "
        "Resume may reload only an unfinished instance of that same round."
    ),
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
            sorted_target = target[order]
            assert np.array_equal(sorted_target, np.arange(K))
            counts = counts[order]
            if counts.shape != (K, N_FEATURES):
                raise ValueError(f"Unexpected count shape {counts.shape} in {path}")
            blocks.append(counts)
            print(f"loaded s{session}r{repeat}: block={(session - 1) * 4 + repeat - 1}", flush=True)
    result = np.stack(blocks).astype(np.float32, copy=False)
    assert result.shape == (NBLK, K, N_FEATURES)
    return result


def prepare_round(counts, remaining, round_dir):
    """Refit normalizers on allowed backbone rows, then normalize all 16 blocks."""
    assert 3 not in BACKBONE_BLOCKS
    assert len(BACKBONE_BLOCKS) == 15
    n = len(remaining)
    assert n > 0
    assert np.array_equal(remaining, np.unique(remaining))
    selected = counts[:, remaining, :]
    normalized = np.empty((NBLK, n, N_FEATURES), dtype=np.float32)
    for session in range(1, 5):
        repeats = (1, 2, 3) if session == 1 else (1, 2, 3, 4)
        allowed_blocks = [(session - 1) * 4 + repeat - 1 for repeat in repeats]
        if session == 1:
            assert 3 not in allowed_blocks
        normalizer = fit_session_normalizer(np.concatenate([selected[b] for b in allowed_blocks]))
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
    train_x = np.concatenate([normalized[b] for b in BACKBONE_BLOCKS])
    train_y = np.tile(np.arange(n, dtype=np.int64), len(BACKBONE_BLOCKS))
    original_targets = np.tile(remaining, len(BACKBONE_BLOCKS))
    mapped_targets = np.searchsorted(remaining, original_targets)
    assert np.array_equal(train_y, mapped_targets)
    assert np.array_equal(remaining[mapped_targets], original_targets)
    assert np.all((train_y >= 0) & (train_y < n))
    assert train_x.shape == (15 * n, N_FEATURES)
    assert np.isfinite(train_x).all()
    print(
        f"prepared {n} classes: backbone rows={len(train_x)}, blocks={BACKBONE_BLOCKS}, excluded=3",
        flush=True,
    )
    return normalized, train_x, train_y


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


def load_same_round_training(round_dir, remaining, round_number):
    metadata_path = round_dir / "training.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata["round"] != round_number
        or metadata["remaining_ids"] != remaining.tolist()
        or metadata["n_classes"] != len(remaining)
        or metadata["protocol"] != PROTOCOL
    ):
        raise ValueError(f"Round {round_number} resume metadata does not match the current protocol")
    checkpoint = round_dir / "classifier.pt"
    backbone_path = round_dir / "backbone.pt"
    if file_sha256(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch in {round_dir}")
    model = load_classifier(checkpoint, DEVICE)
    if (
        model.n_features != N_FEATURES
        or model.n_classes != len(remaining)
        or model.hidden != HIDDEN
        or model.dropout != 0.2
        or model.apply_log is not False
    ):
        raise ValueError(f"Checkpoint architecture mismatch in {round_dir}")
    current_sha = backbone_parameter_sha256(model)
    _, saved_sha = saved_backbone_vector(backbone_path)
    if current_sha != metadata["backbone_parameter_sha256"] or saved_sha != current_sha:
        raise ValueError(f"Backbone hash mismatch in {round_dir}")
    print(f"resumed trained round {round_number} from {checkpoint}", flush=True)
    return model, metadata, backbone_parameter_vector(model)


def train_round(round_dir, remaining, train_x, train_y, round_number, resume):
    if resume:
        loaded = load_same_round_training(round_dir, remaining, round_number)
        if loaded is not None:
            return loaded

    # A new round never loads or warm-starts from any previous-round checkpoint.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    model = SpikeClassifier(
        N_FEATURES,
        n_classes=len(remaining),
        hidden=HIDDEN,
        dropout=0.2,
        apply_log=False,
    )
    initial_sha = backbone_parameter_sha256(model)
    checkpoint = round_dir / "classifier.pt"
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
        seed=SEED,
    )
    model.eval()
    parameter_sha = backbone_parameter_sha256(model)
    save_backbone(model, remaining, round_dir / "backbone.pt")
    metadata = {
        "round": round_number,
        "protocol": PROTOCOL,
        "remaining_ids": remaining.tolist(),
        "n_classes": len(remaining),
        "train_rows": int(len(train_x)),
        "initial_backbone_parameter_sha256": initial_sha,
        "backbone_parameter_sha256": parameter_sha,
        "checkpoint_sha256": file_sha256(checkpoint),
        "history": history,
    }
    atomic_json(round_dir / "training.json", metadata)
    return model, metadata, backbone_parameter_vector(model)


def extract_hidden(model, normalized):
    """Apply model input normalization and extract model.network[:-1] only."""
    n = normalized.shape[1]
    output = np.empty((NBLK, n, HIDDEN), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for block in range(NBLK):
            for start in range(0, n, 512):
                stop = min(start + 512, n)
                batch = torch.from_numpy(normalized[block, start:stop]).to(DEVICE)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    batch = (batch - model.feature_mean) / model.feature_scale
                    hidden = model.network[:-1](batch)
                output[block, start:stop] = hidden.float().cpu().numpy()
    # Match experiment 98's single-bank hidden normalization before its readout.
    flat = output.reshape(-1, HIDDEN)
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0) + 1e-6
    output -= mean
    output /= scale
    return output


def z0(array):
    return (array - array.mean()) / (array.std() + 1e-12)


def round_scores(features, held_repeat):
    """Experiment 98 shrinkage-LDA soup for one backbone and one held repeat."""
    train_blocks = [block for block in range(NBLK) if block != held_repeat]
    n = features.shape[1]
    X = features[train_blocks].reshape(-1, HIDDEN)
    y = np.tile(np.arange(n), len(train_blocks))
    cent = X.reshape(len(train_blocks), n, HIDDEN).mean(axis=0).astype(np.float32)
    residual = X - cent[y]
    covariance = (residual.T @ residual) / max(len(X) - n, 1)
    trace = np.trace(covariance) / covariance.shape[0]
    probe = features[held_repeat]
    accumulated = np.zeros((n, n), dtype=np.float64)
    for shrinkage in LAMS:
        shrunk = (1 - shrinkage) * covariance + shrinkage * trace * np.eye(HIDDEN, dtype=np.float32)
        eigenvalues, eigenvectors = np.linalg.eigh(shrunk.astype(np.float64))
        whitening = (
            eigenvectors / np.sqrt(np.clip(eigenvalues, 1e-8, None))
        ) @ eigenvectors.T
        class_centres = (cent @ whitening).astype(np.float32)
        probes = (probe @ whitening).astype(np.float32)
        distances = (
            (probes ** 2).sum(axis=1)[:, None]
            - 2 * (probes @ class_centres.T)
            + (class_centres ** 2).sum(axis=1)[None]
        )
        accumulated += z0(-distances) / len(LAMS)
    return z0(accumulated)


def hungarian(score):
    from scipy.optimize import linear_sum_assignment

    rows, columns = linear_sum_assignment(-score)
    prediction = np.empty(score.shape[0], dtype=np.int64)
    prediction[rows] = columns
    return prediction


def make_report(state):
    solved_at = np.asarray(state["solved_at"], dtype=np.int64)
    return {
        "schema": STATE_SCHEMA,
        "experiment": 99,
        "run_id": state["run_id"],
        "status": state["status"],
        "protocol": state["protocol"],
        "rounds": state["rounds"],
        "glyphs_covered": int(np.count_nonzero(solved_at > 0)),
        "glyphs_left": int(np.count_nonzero(solved_at < 0)),
        "rounds_used": len(state["rounds"]),
        "solved_at": state["solved_at"],
        "remaining_ids": state["remaining"],
        "error": state.get("error"),
    }


def persist(state):
    # Each file is atomically replaced. A crash between them is repaired from the
    # same-round checkpoint/metadata on the next --resume invocation.
    atomic_json(RESULTS_PATH, make_report(state))
    atomic_json(STATE_PATH, state)


def new_state():
    run_id = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z") + "-" + uuid.uuid4().hex[:8]
    return {
        "schema": STATE_SCHEMA,
        "experiment": 99,
        "run_id": run_id,
        "status": "running",
        "protocol": PROTOCOL,
        "next_round": 1,
        "solved_at": [-1] * K,
        "remaining": list(range(K)),
        "rounds": [],
        "error": None,
    }


def validate_state(state):
    if state["schema"] != STATE_SCHEMA or state["experiment"] != 99:
        raise ValueError("Unsupported resume state")
    if state["protocol"] != PROTOCOL:
        raise ValueError("Resume protocol differs from the saved protocol")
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


def previous_backbone(state):
    if not state["rounds"]:
        return None, None
    round_number = state["rounds"][-1]["round"]
    vector, digest = saved_backbone_vector(WORK / f"round_{round_number:03d}/backbone.pt")
    expected = state["rounds"][-1]["backbone_parameter_sha256"]
    if digest != expected:
        raise ValueError("Previous backbone does not match its saved parameter hash")
    return vector, digest


def run(resume=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 99 requires CUDA")
    if resume and STATE_PATH.is_file():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        validate_state(state)
        print(f"resuming run {state['run_id']} at round {state['next_round']}", flush=True)
    else:
        if not resume and (
            STATE_PATH.exists()
            or RESULTS_PATH.exists()
            or any(WORK.glob("round_*"))
        ):
            raise FileExistsError("Formal artifacts already exist; use --resume instead of overwriting them")
        state = new_state()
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
        previous_parameters, previous_sha = previous_backbone(state)
        remaining = np.asarray(state["remaining"], dtype=np.int64)
        solved_at = np.asarray(state["solved_at"], dtype=np.int64)
        while len(remaining):
            round_number = state["next_round"]
            round_dir = WORK / f"round_{round_number:03d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            print(f"ROUND {round_number}: {len(remaining)} remaining", flush=True)
            normalized, train_x, train_y = prepare_round(counts, remaining, round_dir)
            model, training, current_parameters = train_round(
                round_dir, remaining, train_x, train_y, round_number, resume
            )
            del train_x, train_y
            features = extract_hidden(model, normalized)
            del normalized, model
            torch.cuda.empty_cache()

            identity = np.arange(len(remaining))
            solved_mask = np.ones(len(remaining), dtype=bool)
            per_repeat_identity = []
            for held in range(4):
                prediction = hungarian(round_scores(features, held))
                correct = prediction == identity
                per_repeat_identity.append(int(correct.sum()))
                solved_mask &= correct
                print(
                    f"round {round_number} held m1s1r{held + 1}: identity={per_repeat_identity[-1]}",
                    flush=True,
                )
            del features
            solved_ids = remaining[solved_mask]
            if np.any(solved_at[solved_ids] >= 0):
                raise AssertionError("A previously solved class was solved again")
            solved_at[solved_ids] = round_number
            next_remaining = remaining[~solved_mask]
            cumulative = int(np.count_nonzero(solved_at > 0))
            comparison = (
                compare_backbones(current_parameters, previous_parameters)
                if previous_parameters is not None else None
            )
            entry = {
                "round": round_number,
                "candidate_pool": int(len(remaining)),
                "backbone_training_rows": training["train_rows"],
                "backbone_training_blocks": list(BACKBONE_BLOCKS),
                "per_repeat_identity": per_repeat_identity,
                "solved_this_round": int(len(solved_ids)),
                "solved_ids": solved_ids.tolist(),
                "cumulative": cumulative,
                "remaining": int(len(next_remaining)),
                "checkpoint": str(round_dir / "classifier.pt"),
                "checkpoint_sha256": training["checkpoint_sha256"],
                "initial_backbone_parameter_sha256": training["initial_backbone_parameter_sha256"],
                "backbone_parameter_sha256": training["backbone_parameter_sha256"],
                "previous_backbone_parameter_sha256": previous_sha,
                "backbone_change_vs_previous": comparison,
                "final_train_loss": training["history"][-1]["train_loss"],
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
                f"remaining={len(next_remaining)}, status={state['status']}, "
                f"backbone_change={comparison}",
                flush=True,
            )
            if state["status"] in {"stalled", "covered"}:
                break
            previous_parameters, previous_sha = current_parameters, training["backbone_parameter_sha256"]
            remaining = next_remaining
            # Only completed rounds are skipped. An interrupted round can reload
            # its own checkpoint, while every subsequent round is trained afresh.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(resume=args.resume)


if __name__ == "__main__":
    main()
