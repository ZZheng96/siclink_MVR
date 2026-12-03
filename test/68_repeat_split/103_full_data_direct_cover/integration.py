"""分析功能共性，并重放预注册的前三名提取器融合。"""

import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from core import WORK, atomic_json, direct_coverage

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RESULTS = OUT / "RESULTS.json"
INTEGRATION = OUT / "INTEGRATION.json"
INTEGRATION_WORK = WORK / "integration"


def row_z(scores):
    scores = np.asarray(scores, dtype=np.float32)
    return (scores - scores.mean(axis=-1, keepdims=True)) / (scores.std(axis=-1, keepdims=True) + 1e-6)


def rank_key(entry):
    return (
        -entry["covered_count"], -entry["consistent_count"],
        -entry["confidence_sum"], entry["name"],
    )


def summarize_scores(name, scores, glyph_ids):
    coverage = direct_coverage(scores, glyph_ids)
    consistent = coverage["consistent_before_collision"]
    return {
        "name": name,
        "covered_count": int(len(coverage["covered_ids"])),
        "covered_ids": coverage["covered_ids"].tolist(),
        "consistent_count": int(consistent.sum()),
        "confidence_sum": float(coverage["confidence"][consistent].sum(dtype=np.float64)),
        "collision_discards": int(coverage["collision_discards"]),
        "codes": coverage["codes"],
        "confidence": coverage["confidence"],
    }


def repeat_pattern(codes):
    relations = []
    for first in range(4):
        for second in range(first + 1, 4):
            relations.append(codes[first] == codes[second])
    return np.stack(relations).astype(np.float32)


def jaccard(first, second):
    first = set(first)
    second = set(second)
    union = first | second
    return len(first & second) / len(union) if union else None


def score_correlation(first, second):
    first = row_z(first).ravel()
    second = row_z(second).ravel()
    if first.size < 2 or first.std() == 0 or second.std() == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def commonality(rounds):
    reports = []
    for entry in rounds:
        remaining = np.asarray(entry["remaining_ids"], dtype=np.int64)
        candidates = entry["candidates"]
        names = [candidate["name"] for candidate in candidates]
        patterns = {}
        for candidate in candidates:
            codes = np.load(ROOT / candidate["codes_path"], allow_pickle=False)
            patterns[candidate["name"]] = repeat_pattern(codes)
        n_candidates = len(candidates)
        coverage_jaccard = np.eye(n_candidates, dtype=np.float64)
        pattern_agreement = np.eye(n_candidates, dtype=np.float64)
        pairs = []
        for i, j in itertools.combinations(range(n_candidates), 2):
            first, second = candidates[i], candidates[j]
            value = jaccard(first["covered_ids"], second["covered_ids"])
            agreement = float(np.mean(patterns[first["name"]] == patterns[second["name"]]))
            if value is not None:
                coverage_jaccard[i, j] = coverage_jaccard[j, i] = value
                pairs.append({
                    "first": first["name"], "second": second["name"],
                    "coverage_jaccard": value, "repeat_pattern_agreement": agreement,
                })
            pattern_agreement[i, j] = pattern_agreement[j, i] = agreement
        top3_scores = {
            name: np.load(ROOT / next(c for c in candidates if c["name"] == name)["scores_path"], allow_pickle=False)
            for name in entry["top3"]
        }
        correlations = []
        for first, second in itertools.combinations(entry["top3"], 2):
            correlations.append({
                "first": first, "second": second,
                "row_z_score_pearson": score_correlation(top3_scores[first], top3_scores[second]),
            })
        del top3_scores
        nonempty_jaccards = [pair["coverage_jaccard"] for pair in pairs]
        reports.append({
            "round": entry["round"],
            "remaining": len(remaining),
            "candidate_names": names,
            "coverage_jaccard_matrix": coverage_jaccard.tolist(),
            "repeat_pattern_agreement_matrix": pattern_agreement.tolist(),
            "mean_nonempty_coverage_jaccard": float(np.mean(nonempty_jaccards)) if nonempty_jaccards else None,
            "top_functional_pairs": sorted(pairs, key=lambda pair: (-pair["coverage_jaccard"], pair["first"], pair["second"]))[:5],
            "top3_score_correlations": correlations,
        })
        print(f"commonality round {entry['round']} complete", flush=True)
    return reports


def integration_round(entry, current_remaining, replay):
    original_remaining = np.asarray(entry["remaining_ids"], dtype=np.int64)
    glyph_ids = original_remaining if current_remaining is None else np.asarray(current_remaining, dtype=np.int64)
    if not np.all(np.isin(glyph_ids, original_remaining)):
        raise ValueError(f"Integration replay is incompatible at original round {entry['round']}")
    row_indices = np.searchsorted(original_remaining, glyph_ids)
    candidates = {candidate["name"]: candidate for candidate in entry["candidates"]}
    scores = {}
    for name in entry["top3"]:
        full = np.load(ROOT / candidates[name]["scores_path"], allow_pickle=False)
        scores[name] = full[:, row_indices, :]
    combinations = [(name,) for name in entry["top3"]]
    combinations += list(itertools.combinations(entry["top3"], 2))
    combinations += [tuple(entry["top3"])]
    evaluated = []
    for combo in combinations:
        if len(combo) == 1:
            fused = scores[combo[0]]
        else:
            fused = np.stack([row_z(scores[name]) for name in combo]).mean(axis=0)
        evaluated.append(summarize_scores("+".join(combo), fused, glyph_ids))
    winner_name = entry["winner"]
    fallback = next(item for item in evaluated if item["name"] == winner_name)
    required = set(fallback["covered_ids"])
    for item in evaluated:
        covered = set(item["covered_ids"])
        item["eligible"] = required.issubset(covered)
        item["missing_required_count"] = len(required - covered)
    eligible = [item for item in evaluated if item["eligible"]]
    chosen = sorted(eligible, key=rank_key)[0]
    serializable = []
    for item in sorted(evaluated, key=rank_key):
        serializable.append({key: value for key, value in item.items() if key not in {"codes", "confidence"}})
    if replay:
        replay_dir = INTEGRATION_WORK / f"round_{entry['round']:03d}"
        replay_dir.mkdir(parents=True, exist_ok=True)
        np.save(replay_dir / "codes.npy", chosen["codes"], allow_pickle=False)
        np.save(replay_dir / "confidence.npy", chosen["confidence"], allow_pickle=False)
    return chosen, {
        "original_round": entry["round"],
        "current_remaining": len(glyph_ids),
        "fallback": winner_name,
        "fallback_required_count": len(required),
        "chosen": chosen["name"],
        "is_fused": "+" in chosen["name"],
        "solved_this_round": chosen["covered_count"],
        "solved_ids": chosen["covered_ids"],
        "remaining_after": len(glyph_ids) - chosen["covered_count"],
        "candidates": serializable,
    }


def main():
    result = json.loads(RESULTS.read_text(encoding="utf-8"))
    if not result["rounds"]:
        raise ValueError("Commonality and integration require at least one completed round")
    rounds = result["rounds"]
    common = commonality(rounds)
    original_comparisons = []
    for entry in rounds:
        chosen, report = integration_round(entry, None, False)
        original_comparisons.append(report)
        print(
            f"integration original round {entry['round']}: chosen={chosen['name']} "
            f"covered={chosen['covered_count']}", flush=True
        )
    current = np.arange(2748, dtype=np.int64)
    replay_rounds = []
    for entry in rounds:
        chosen, report = integration_round(entry, current, True)
        current = current[~np.isin(current, np.asarray(chosen["covered_ids"], dtype=np.int64))]
        report["cumulative"] = 2748 - len(current)
        report["remaining_ids"] = current.tolist()
        replay_rounds.append(report)
        print(
            f"integration replay round {entry['round']}: chosen={chosen['name']} "
            f"new={chosen['covered_count']} remaining={len(current)}", flush=True
        )
        if not len(current) or chosen["covered_count"] == 0:
            break
    if not len(current):
        status = "covered"
    elif replay_rounds and replay_rounds[-1]["solved_this_round"] == 0:
        status = "integration_grid_saturated"
    else:
        status = "integration_replay_exhausted"
    family_counts = Counter()
    view_counts = Counter()
    for entry in rounds:
        winner = next(c for c in entry["candidates"] if c["name"] == entry["winner"])
        family_counts[winner["family"]] += 1
        name = winner["name"]
        if name == "kaggle_task3_seed3_fusion":
            view_counts["task3_seed3_fusion"] += 1
            continue
        match = re.search(r"(?:sqrt|log|rate|binary|mlp|temporal)(10|25|50|125|250)", name)
        if match:
            view_counts[match.group(1)] += 1
        else:
            for token in ("dct8", "dct16", "ecc128", "ecc256"):
                if token in name:
                    view_counts[token] += 1
                    break
    fused_rounds = sum(report["is_fused"] for report in replay_rounds)
    report = {
        "schema": 1,
        "experiment": 103,
        "run_id": result["run_id"],
        "primary_status": result["status"],
        "primary_covered": result["glyphs_covered"],
        "primary_remaining": result["glyphs_left"],
        "winner_family_counts": dict(family_counts),
        "winner_view_counts": dict(view_counts),
        "commonality": common,
        "original_round_integration_comparisons": original_comparisons,
        "integration_replay_status": status,
        "integration_replay_rounds": replay_rounds,
        "integration_covered": 2748 - len(current),
        "integration_remaining": len(current),
        "integration_remaining_ids": current.tolist(),
        "integration_fused_rounds": fused_rounds,
        "warning": "多提取器并集不是一个单提取器成绩；融合仅按冻结的row-z等权规则计算。",
    }
    atomic_json(INTEGRATION, report)
    print(json.dumps({
        "integration_replay_status": status,
        "integration_covered": report["integration_covered"],
        "integration_remaining": len(current),
        "integration_fused_rounds": fused_rounds,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
