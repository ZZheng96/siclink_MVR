"""运行实验103冻结的全数据拟合开放提取器搜索与逐轮剥离链。"""

import argparse
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import DATA, K, WORK, atomic_json, direct_coverage, load_counts  # noqa: E402
from kaggle_task3 import run_kaggle_task3  # noqa: E402
from nonlinear import NONLINEAR_SPECS, run_nonlinear  # noqa: E402
from statistical import STATS_SPECS, run_statistical  # noqa: E402
from src.dataloader import load_images  # noqa: E402

OUT = Path(__file__).resolve().parent
PREREG = OUT / "preregistration.json"
RESULTS = OUT / "RESULTS.json"
FORMAL = WORK / "formal"
STATE_PATH = FORMAL / "state.json"
CODE_FILES = (
    OUT / "core.py", OUT / "statistical.py", OUT / "nonlinear.py",
    OUT / "kaggle_task3.py", Path(__file__),
)
STATE_SCHEMA = 1
N_CANDIDATES = 26


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_hashes():
    return {path.name: file_sha256(path) for path in CODE_FILES}


def atomic_npy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)
    os.replace(temporary, path)


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    with np.load(path, allow_pickle=False) as check:
        if set(check.files) != set(arrays):
            raise ValueError(f"State verification failed: {path}")
        for key in check.files:
            if check[key].dtype.hasobject:
                raise ValueError(f"Object arrays are not reproducible model states: {key}")


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def spec_name(spec):
    return spec["name"] if isinstance(spec, dict) else str(spec)


def all_specs(protocol):
    entries = []
    for spec in STATS_SPECS:
        entries.append((spec_name(spec), "statistical", spec))
    for spec in NONLINEAR_SPECS:
        entries.append((spec_name(spec), "nonlinear", spec))
    for name in protocol["candidate_grid"]["kaggle"]:
        entries.append((name, "kaggle", name))
    expected = (
        protocol["candidate_grid"]["statistical"]
        + protocol["candidate_grid"]["nonlinear"]
        + protocol["candidate_grid"]["kaggle"]
    )
    names = [name for name, _, _ in entries]
    if (
        protocol["candidate_grid"]["count"] != N_CANDIDATES
        or names != expected
        or len(names) != len(set(names))
        or len(names) != N_CANDIDATES
    ):
        raise ValueError(f"Candidate implementations differ from the frozen grid: {names}")
    return entries


def rank_summary(summary):
    return (
        -int(summary["covered_count"]),
        -int(summary["consistent_count"]),
        -float(summary["confidence_sum"]),
        summary["name"],
    )


def make_report(state):
    solved_at = np.asarray(state["solved_at"], dtype=np.int64)
    return {
        "schema": STATE_SCHEMA,
        "experiment": 103,
        "run_id": state["run_id"],
        "status": state["status"],
        "preregistration_sha256": state["preregistration_sha256"],
        "implementation_sha256": state["implementation_sha256"],
        "glyphs_covered": int(np.count_nonzero(solved_at > 0)),
        "glyphs_left": int(np.count_nonzero(solved_at < 0)),
        "rounds_used": len(state["rounds"]),
        "remaining_ids": state["remaining"],
        "solved_at": state["solved_at"],
        "rounds": state["rounds"],
        "current_round": state.get("current_round"),
        "error": state.get("error"),
    }


def persist(state):
    FORMAL.mkdir(parents=True, exist_ok=True)
    atomic_json(STATE_PATH, state)
    atomic_json(RESULTS, make_report(state))


def new_state(run_id, protocol, prereg_sha, code_sha):
    if run_id is None:
        run_id = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z") + "-" + uuid.uuid4().hex[:8]
    if not run_id or any(character.isspace() for character in run_id):
        raise ValueError("run_id must be non-empty and contain no whitespace")
    return {
        "schema": STATE_SCHEMA,
        "experiment": 103,
        "run_id": run_id,
        "status": "running",
        "preregistration": protocol,
        "preregistration_sha256": prereg_sha,
        "implementation_sha256": code_sha,
        "next_round": 1,
        "remaining": list(range(K)),
        "solved_at": [-1] * K,
        "rounds": [],
        "current_round": None,
        "error": None,
    }


def validate_state(state, protocol, prereg_sha, code_sha):
    if state["schema"] != STATE_SCHEMA or state["experiment"] != 103:
        raise ValueError("Unsupported resume state")
    if state["preregistration"] != protocol or state["preregistration_sha256"] != prereg_sha:
        raise ValueError("The frozen protocol differs from the resume state")
    if state["implementation_sha256"] != code_sha:
        raise ValueError("Implementation files changed after the formal run started")
    solved_at = np.asarray(state["solved_at"], dtype=np.int64)
    remaining = np.asarray(state["remaining"], dtype=np.int64)
    if solved_at.shape != (K,) or not np.array_equal(remaining, np.flatnonzero(solved_at < 0)):
        raise ValueError("remaining and solved_at disagree")
    reconstructed = np.full(K, -1, dtype=np.int64)
    for expected_round, entry in enumerate(state["rounds"], start=1):
        if entry["round"] != expected_round or not entry["candidate_grid_complete"]:
            raise ValueError("Invalid completed round sequence")
        solved = np.asarray(entry["solved_ids"], dtype=np.int64)
        if np.any(reconstructed[solved] >= 0):
            raise ValueError("A glyph was covered more than once")
        reconstructed[solved] = expected_round
        if len(entry["candidates"]) != N_CANDIDATES:
            raise ValueError("A completed round does not contain all 26 candidates")
    if not np.array_equal(reconstructed, solved_at):
        raise ValueError("solved_at does not match completed rounds")
    if state["next_round"] != len(state["rounds"]) + 1:
        raise ValueError("next_round is inconsistent")
    current = state.get("current_round")
    if current is not None:
        expected_remaining = remaining.tolist()
        if current["round"] != state["next_round"] or current["remaining_ids"] != expected_remaining:
            raise ValueError("The interrupted round does not match the remaining set")
        names = [entry["name"] for entry in current["candidates"]]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate interrupted candidate results")
        for name in current["top3"]:
            candidate_dir = FORMAL / f"round_{current['round']:03d}" / "candidates" / name
            if not (candidate_dir / "scores.npy").is_file() or not (candidate_dir / "state.npz").is_file():
                raise ValueError(f"Missing retained top3 artifacts for {name}")


def retain_top3(current):
    """更新前三名元数据；文件清理必须在新状态持久化之后执行。"""
    ranked = sorted(current["candidates"], key=rank_summary)
    top3 = [entry["name"] for entry in ranked[:3]]
    round_dir = FORMAL / f"round_{current['round']:03d}"
    for entry in current["candidates"]:
        candidate_dir = round_dir / "candidates" / entry["name"]
        retained = entry["name"] in top3
        entry["scores_retained"] = retained
        entry["scores_path"] = relative(candidate_dir / "scores.npy") if retained else None
        entry["state_path"] = relative(candidate_dir / "state.npz") if retained else None
    current["top3"] = top3


def prune_evicted(round_dir, current):
    """新状态已可恢复后，再删除不再需要的旧前三名文件。"""
    retained_names = set(current["top3"])
    for entry in current["candidates"]:
        if entry["name"] in retained_names:
            continue
        candidate_dir = round_dir / "candidates" / entry["name"]
        for filename in ("scores.npy", "state.npz"):
            path = candidate_dir / filename
            if path.exists():
                path.unlink()


def evaluate_candidate(name, family, spec, counts, remaining, images, round_dir, device):
    candidate_dir = round_dir / "candidates" / name
    candidate_dir.mkdir(parents=True, exist_ok=True)
    if family == "statistical":
        scores, extractor_state = run_statistical(spec, counts, remaining, images, device=device)
    elif family == "nonlinear":
        scores, extractor_state = run_nonlinear(
            spec, counts, remaining, images, candidate_dir / "training", device=device
        )
    else:
        scores, extractor_state = run_kaggle_task3(
            spec, counts, remaining, images, candidate_dir, device=device
        )
    scores = np.asarray(scores, dtype=np.float32)
    expected = (4, len(remaining), len(remaining))
    if scores.shape != expected or not np.isfinite(scores).all():
        raise ValueError(f"{name} returned invalid scores {scores.shape}; expected {expected}")
    coverage = direct_coverage(scores, remaining)
    consistent = coverage["consistent_before_collision"]
    confidence_sum = float(coverage["confidence"][consistent].sum(dtype=np.float64))
    summary = {
        "name": name,
        "family": family,
        "spec": spec,
        "covered_count": int(len(coverage["covered_ids"])),
        "covered_ids": coverage["covered_ids"].tolist(),
        "consistent_count": int(consistent.sum()),
        "collision_discards": int(coverage["collision_discards"]),
        "confidence_sum": confidence_sum,
        "codes_path": relative(candidate_dir / "codes.npy"),
        "confidence_path": relative(candidate_dir / "confidence.npy"),
        "scores_retained": False,
        "scores_path": None,
        "state_path": None,
    }
    atomic_npy(candidate_dir / "codes.npy", coverage["codes"])
    atomic_npy(candidate_dir / "confidence.npy", coverage["confidence"])
    return summary, scores, extractor_state


def run(resume=False, run_id=None):
    protocol = json.loads(PREREG.read_text(encoding="utf-8"))
    prereg_sha = file_sha256(PREREG)
    code_sha = implementation_hashes()
    entries = all_specs(protocol)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 103 requires CUDA")
    if resume:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        validate_state(state, protocol, prereg_sha, code_sha)
        if run_id is not None and state["run_id"] != run_id:
            raise ValueError("run_id differs from the resume state")
        if state["status"] in {"covered", "grid_saturated", "round_budget_exhausted"}:
            print(json.dumps(make_report(state), indent=2), flush=True)
            return
        state["status"] = "running"
        state["error"] = None
        print(f"resuming {state['run_id']} at round {state['next_round']}", flush=True)
    else:
        if STATE_PATH.exists() or RESULTS.exists() or any(FORMAL.glob("round_*")):
            raise FileExistsError("Formal artifacts exist; use --resume rather than overwrite")
        state = new_state(run_id, protocol, prereg_sha, code_sha)
        print(f"starting {state['run_id']}", flush=True)
    persist(state)

    counts = load_counts()
    images = (load_images(DATA) >= 128).astype(np.float32)
    if images.shape != (K, 64, 64):
        raise ValueError(f"Unexpected glyph bank: {images.shape}")
    device = "cuda"

    try:
        while state["remaining"] and len(state["rounds"]) < protocol["rounds"]["maximum"]:
            round_number = state["next_round"]
            round_dir = FORMAL / f"round_{round_number:03d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            remaining = np.asarray(state["remaining"], dtype=np.int64)
            current = state.get("current_round")
            if current is None:
                current = {
                    "round": round_number,
                    "remaining_ids": remaining.tolist(),
                    "candidates": [],
                    "top3": [],
                }
                state["current_round"] = current
                persist(state)
            completed = {entry["name"] for entry in current["candidates"]}
            print(f"ROUND {round_number}: remaining={len(remaining)}", flush=True)
            for name, family, spec in entries:
                if name in completed:
                    continue
                print(f"START round={round_number} candidate={name}", flush=True)
                scores = None
                extractor_state = None
                try:
                    summary, scores, extractor_state = evaluate_candidate(
                        name, family, spec, counts, remaining, images, round_dir, device
                    )
                    next_top3 = [
                        entry["name"] for entry in sorted(current["candidates"] + [summary], key=rank_summary)[:3]
                    ]
                    if name in next_top3:
                        atomic_npy(round_dir / "candidates" / name / "scores.npy", scores)
                        atomic_npz(round_dir / "candidates" / name / "state.npz", extractor_state)
                    current["candidates"].append(summary)
                    current["top3"] = next_top3
                    retain_top3(current)
                    persist(state)
                    prune_evicted(round_dir, current)
                    print(
                        f"DONE round={round_number} candidate={name} "
                        f"covered={summary['covered_count']} consistent={summary['consistent_count']}",
                        flush=True,
                    )
                except Exception as error:
                    state["status"] = "failed"
                    state["error"] = {"round": round_number, "candidate": name, "message": str(error)}
                    persist(state)
                    raise
                finally:
                    scores = None
                    extractor_state = None
                    if device == "cuda":
                        torch.cuda.empty_cache()
            if len(current["candidates"]) != N_CANDIDATES:
                raise AssertionError("Round ended without the complete frozen grid")
            ranked = sorted(current["candidates"], key=rank_summary)
            if [entry["name"] for entry in ranked[:3]] != current["top3"]:
                raise AssertionError("Top3 artifacts do not match the frozen ranking")
            winner = ranked[0]
            solved_ids = np.asarray(winner["covered_ids"], dtype=np.int64)
            solved_at = np.asarray(state["solved_at"], dtype=np.int64)
            if np.any(solved_at[solved_ids] >= 0):
                raise AssertionError("A previous glyph was covered again")
            solved_at[solved_ids] = round_number
            solved_mask = np.isin(remaining, solved_ids)
            next_remaining = remaining[~solved_mask]
            completed_round = {
                "round": round_number,
                "remaining_before": len(remaining),
                "remaining_ids": remaining.tolist(),
                "candidate_grid_complete": True,
                "candidate_count": len(current["candidates"]),
                "candidates": current["candidates"],
                "top3": current["top3"],
                "winner": winner["name"],
                "winner_scores_path": winner["scores_path"],
                "winner_state_path": winner["state_path"],
                "solved_this_round": int(len(solved_ids)),
                "solved_ids": solved_ids.tolist(),
                "cumulative": int(np.count_nonzero(solved_at > 0)),
                "remaining_after": int(len(next_remaining)),
            }
            state["rounds"].append(completed_round)
            state["solved_at"] = solved_at.tolist()
            state["remaining"] = next_remaining.tolist()
            state["next_round"] = round_number + 1
            state["current_round"] = None
            if not len(next_remaining):
                state["status"] = "covered"
            elif not len(solved_ids):
                state["status"] = "grid_saturated"
            persist(state)
            print(
                f"ROUND_DONE {round_number}: winner={winner['name']} new={len(solved_ids)} "
                f"cumulative={completed_round['cumulative']} remaining={len(next_remaining)}",
                flush=True,
            )
            if state["status"] in {"covered", "grid_saturated"}:
                break
        if state["remaining"] and state["status"] == "running":
            state["status"] = "round_budget_exhausted"
            persist(state)
    except Exception as error:
        if state["status"] != "failed":
            state["status"] = "failed"
            state["error"] = {"message": str(error)}
            persist(state)
        raise

    print(json.dumps({
        "run_id": state["run_id"], "status": state["status"],
        "glyphs_covered": int(np.count_nonzero(np.asarray(state["solved_at"]) > 0)),
        "glyphs_left": len(state["remaining"]), "rounds_used": len(state["rounds"]),
    }, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run(resume=args.resume, run_id=args.run_id)


if __name__ == "__main__":
    main()
