"""从已保存的离散码和分数独立重放实验103覆盖。"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RESULTS = OUT / "RESULTS.json"
AUDIT = OUT / "AUDIT.json"
FORMAL = ROOT / "data/derived/full_data_direct_cover_v1/formal"
PREREG = OUT / "preregistration.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank_key(entry):
    return (
        -entry["covered_count"], -entry["consistent_count"],
        -entry["confidence_sum"], entry["name"],
    )


def replay_codes(codes, confidence, glyph_ids):
    codes = np.asarray(codes, dtype=np.int64)
    confidence = np.asarray(confidence)
    glyph_ids = np.asarray(glyph_ids, dtype=np.int64)
    if codes.ndim != 2 or codes.shape[0] != 4 or codes.shape[1] != len(glyph_ids):
        raise ValueError("Invalid saved code shape")
    if confidence.shape != (len(glyph_ids),) or not np.isfinite(confidence).all():
        raise ValueError("Invalid saved confidence")
    consistent = np.all(codes == codes[:1], axis=0)
    consensus = codes[0]
    selected = np.zeros(len(glyph_ids), dtype=bool)
    for code in np.unique(consensus[consistent]):
        candidates = np.flatnonzero(consistent & (consensus == code))
        best = confidence[candidates].max()
        tied = candidates[confidence[candidates] == best]
        winner = tied[np.argmin(glyph_ids[tied])]
        selected[winner] = True
    return {
        "consistent": consistent,
        "covered_ids": glyph_ids[selected],
        "collision_discards": int(consistent.sum() - selected.sum()),
        "confidence_sum": float(confidence[consistent].sum(dtype=np.float64)),
    }


def replay_scores(path, remaining):
    scores = np.load(path, allow_pickle=False)
    expected = (4, len(remaining), len(remaining))
    if scores.shape != expected or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise ValueError(f"Invalid winner/top3 scores: {path}: {scores.shape}")
    codes = scores.argmax(axis=-1).astype(np.int64)
    n_codes = scores.shape[2]
    partitioned = np.partition(scores, kth=max(0, n_codes - 2), axis=-1)
    top1 = partitioned[..., -1]
    top2 = partitioned[..., -2] if n_codes > 1 else top1
    confidence = ((top1 - top2) / (scores.std(axis=-1) + 1e-6)).min(axis=0)
    return codes, confidence


def main():
    result = json.loads(RESULTS.read_text(encoding="utf-8"))
    state = json.loads((FORMAL / "state.json").read_text(encoding="utf-8"))
    protocol = json.loads(PREREG.read_text(encoding="utf-8"))
    if result["preregistration_sha256"] != sha256(PREREG):
        raise ValueError("Preregistration hash mismatch")
    if state["preregistration"] != protocol:
        raise ValueError("Protocol changed")
    if result["status"] not in {"covered", "grid_saturated", "round_budget_exhausted"}:
        raise ValueError("Audit requires a terminal completed status")
    if state.get("current_round") is not None or state.get("error") is not None:
        raise ValueError("Audit rejects an interrupted or failed state")
    if not result["rounds"]:
        raise ValueError("Audit requires at least one completed round")
    if result["status"] == "round_budget_exhausted" and len(result["rounds"]) != 40:
        raise ValueError("Round-budget exhaustion requires exactly 40 completed rounds")
    if state.get("next_round") != len(result["rounds"]) + 1:
        raise ValueError("next_round is inconsistent with completed rounds")
    if result["status"] != state["status"] or result["rounds"] != state["rounds"]:
        raise ValueError("RESULTS and formal state disagree")
    solved_at = np.full(2748, -1, dtype=np.int64)
    previous_remaining = np.arange(2748, dtype=np.int64)
    checked_candidates = 0
    checked_scores = 0
    for expected_round, entry in enumerate(result["rounds"], start=1):
        remaining = np.asarray(entry["remaining_ids"], dtype=np.int64)
        if entry["round"] != expected_round or not np.array_equal(remaining, previous_remaining):
            raise ValueError(f"Round {expected_round} remaining sequence mismatch")
        if not entry["candidate_grid_complete"] or len(entry["candidates"]) != 26:
            raise ValueError(f"Round {expected_round} did not complete the full grid")
        ranked = sorted(entry["candidates"], key=rank_key)
        if entry["winner"] != ranked[0]["name"] or entry["top3"] != [x["name"] for x in ranked[:3]]:
            raise ValueError(f"Round {expected_round} winner/top3 ranking mismatch")
        for candidate in entry["candidates"]:
            codes = np.load(ROOT / candidate["codes_path"], allow_pickle=False)
            confidence = np.load(ROOT / candidate["confidence_path"], allow_pickle=False)
            replay = replay_codes(codes, confidence, remaining)
            if codes.min(initial=0) < 0 or codes.max(initial=0) >= len(remaining):
                raise ValueError(f"Out-of-range direct code in {candidate['name']}")
            if not np.array_equal(replay["covered_ids"], np.asarray(candidate["covered_ids"])):
                raise ValueError(f"Covered IDs mismatch in round {expected_round}/{candidate['name']}")
            if candidate["covered_count"] != len(replay["covered_ids"]):
                raise ValueError("Candidate covered count mismatch")
            if candidate["consistent_count"] != int(replay["consistent"].sum()):
                raise ValueError("Candidate consistency count mismatch")
            if candidate["collision_discards"] != replay["collision_discards"]:
                raise ValueError("Candidate collision discard count mismatch")
            if not np.isclose(candidate["confidence_sum"], replay["confidence_sum"], rtol=1e-6, atol=1e-5):
                raise ValueError("Candidate confidence sum mismatch")
            if candidate["scores_retained"] != (candidate["name"] in entry["top3"]):
                raise ValueError("Top3 retention flag mismatch")
            if candidate["scores_retained"]:
                score_codes, score_confidence = replay_scores(ROOT / candidate["scores_path"], remaining)
                np.testing.assert_array_equal(score_codes, codes)
                np.testing.assert_allclose(score_confidence, confidence, rtol=2e-6, atol=2e-6)
                with np.load(ROOT / candidate["state_path"], allow_pickle=False) as model_state:
                    if not model_state.files:
                        raise ValueError("Empty model state")
                    for key in model_state.files:
                        if model_state[key].dtype.hasobject:
                            raise ValueError(f"Object array in model state: {key}")
                checked_scores += 1
            checked_candidates += 1
        winner = ranked[0]
        solved = np.asarray(entry["solved_ids"], dtype=np.int64)
        if not np.array_equal(solved, np.asarray(winner["covered_ids"])):
            raise ValueError("Winner and peeled IDs differ")
        if np.any(solved_at[solved] >= 0):
            raise ValueError("A glyph was covered in multiple rounds")
        solved_at[solved] = expected_round
        next_remaining = remaining[~np.isin(remaining, solved)]
        if entry["solved_this_round"] != len(solved) or entry["remaining_after"] != len(next_remaining):
            raise ValueError("Round totals mismatch")
        if entry["cumulative"] != int(np.count_nonzero(solved_at > 0)):
            raise ValueError("Cumulative coverage mismatch")
        previous_remaining = next_remaining
    if not np.array_equal(previous_remaining, np.asarray(result["remaining_ids"], dtype=np.int64)):
        raise ValueError("Final remaining IDs mismatch")
    if not np.array_equal(solved_at, np.asarray(result["solved_at"], dtype=np.int64)):
        raise ValueError("Final solved_at mismatch")
    covered = int(np.count_nonzero(solved_at > 0))
    if covered != result["glyphs_covered"] or len(previous_remaining) != result["glyphs_left"]:
        raise ValueError("Final totals mismatch")
    if result["status"] == "covered" and len(previous_remaining):
        raise ValueError("Covered status with remaining glyphs")
    if result["status"] in {"grid_saturated", "round_budget_exhausted"} and not len(previous_remaining):
        raise ValueError("Incomplete-terminal status with no remaining glyphs")
    if result["status"] == "grid_saturated":
        if not result["rounds"] or result["rounds"][-1]["solved_this_round"] != 0:
            raise ValueError("Grid saturation requires a complete zero-new round")
    report = {
        "schema": 1,
        "experiment": 103,
        "run_id": result["run_id"],
        "status": result["status"],
        "passed": True,
        "rounds_checked": len(result["rounds"]),
        "candidate_results_checked": checked_candidates,
        "full_score_states_replayed": checked_scores,
        "glyphs_covered": covered,
        "glyphs_left": len(previous_remaining),
        "checks": [
            "preregistration and state hashes",
            "all completed rounds contain all 26 candidates",
            "winner and top3 follow the frozen ranking",
            "4/4 consistency and unique-code collision resolution replayed for every candidate",
            "direct argmax and confidence recomputed from every retained score matrix",
            "model states load with allow_pickle=False",
            "disjoint peeling, cumulative coverage and final status",
        ],
    }
    AUDIT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
