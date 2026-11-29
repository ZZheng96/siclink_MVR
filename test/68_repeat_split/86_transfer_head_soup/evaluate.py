"""Canonical experiment 86 evaluator.

Protocol (frozen before target evaluation):
  * clean development: m1 session2-4 R4 only; m1s1 R4 never used to fit or select.
  * base: class-z(csls)+class-z(column)+b0*class-z(c0 logits)
          +b4*class-z(c4 logits)+bm*class-z(mean6 logits).
  * head: transfer linear 512->100 heads, 18 production banks x 12 seeds,
          trained with all m1 R1-3, m1 s2-s4 R4, and all m2 repeats.
  * select base variant by mean/min robust 4/4 on clean m1 dev; base
    variants within 1.0 point of both maxima are averaged (variant soup).
  * per variant, weights within 1.0 dev point of its best are averaged.
  * robust assignment = average of Hungarian solutions under scale-relative
    Gaussian tie-breaks (eps=1e-3); final J=100.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
K = 100
EPS = 1e-3
DEV_J = 20
FINAL_J = 100
SEED = 20261129
VARIANT_BAND = 1.0
WEIGHT_BAND = 1.0
WEIGHTS = np.arange(0.0, 2.5001, 0.125)

base_arrays = np.load(HERE / "base_scores.npz")
logit_arrays = np.load(HERE / "config_logits.npz")
head_arrays = np.load(HERE / "transfer_linear_allm1_scores.npz")
DEV_HEADS = head_arrays["R4"][:, 3]       # fold x K x K; folds 1-3 are dev
TARGET_HEADS = head_arrays["TGT"]         # repeat x K x K


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def zscore(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=0, keepdims=True)) / np.maximum(
        a.std(axis=0, keepdims=True), 1e-9)


def base_score(session, repeat, b0, b4, bm):
    return (zscore(base_arrays["csls"][session, repeat])
            + zscore(base_arrays["column"][session, repeat])
            + b0 * zscore(logit_arrays["c0"][session, repeat])
            + b4 * zscore(logit_arrays["c4"][session, repeat])
            + bm * zscore(logit_arrays["mean6"][session, repeat]))


def robust_assignment(score, draws, rng):
    freq = np.zeros((K, K), dtype=np.float64)
    scale = float(np.std(score))
    if scale == 0.0:
        scale = 1.0
    for _ in range(draws):
        perturbed = score + EPS * scale * rng.standard_normal((K, K))
        rows, cols = linear_sum_assignment(-perturbed)
        freq[rows, cols] += 1.0
    rows, cols = linear_sum_assignment(-freq)
    pred = np.empty(K, dtype=np.int64)
    pred[rows] = cols
    return pred


def accuracy(score, rng):
    return int((robust_assignment(score, DEV_J, rng) == np.arange(K)).sum())


def tally(pred):
    agree = np.all(pred == pred[0:1], axis=0)
    values, counts = np.unique(pred[0], return_counts=True)
    unique = np.isin(pred[0], values[counts == 1])
    both = agree & unique
    return {
        "same_code_all_four": int(agree.sum()),
        "same_and_mutually_unique": int(both.sum()),
        "correct_and_same_and_unique": int(
            ((pred[0] == np.arange(K)) & both).sum()),
    }


def main():
    variants = []
    for b0 in (0.0, 0.1, 0.2, 0.3, 0.4):
        for b4 in (0.0, 0.1, 0.2, 0.3):
            for bm in (0.0, 0.1, 0.2):
                rng = np.random.default_rng(SEED)
                candidates = []
                for w in WEIGHTS:
                    acc = [accuracy(base_score(s, 3, b0, b4, bm)
                                    + w * DEV_HEADS[s], rng)
                           for s in (1, 2, 3)]
                    candidates.append((float(w), float(np.mean(acc)), int(min(acc))))
                best = max(candidates, key=lambda x: (x[1], x[2]))
                weights = [x[0] for x in candidates
                           if x[1] >= best[1] - WEIGHT_BAND]
                variants.append({
                    "b0": b0, "b4": b4, "bm": bm,
                    "best_dev_mean": best[1],
                    "best_dev_min": best[2],
                    "weight_soup": weights,
                })

    max_mean = max(v["best_dev_mean"] for v in variants)
    max_min = max(v["best_dev_min"] for v in variants)
    selected = [v for v in variants
                if v["best_dev_mean"] >= max_mean - VARIANT_BAND
                and v["best_dev_min"] >= max_min - VARIANT_BAND]

    target_variant_scores = []
    for v in selected:
        repeats = []
        for repeat in range(4):
            mat = np.mean([
                base_score(0, repeat, v["b0"], v["b4"], v["bm"])
                + w * TARGET_HEADS[repeat] for w in v["weight_soup"]
            ], axis=0)
            repeats.append(zscore(mat))
        target_variant_scores.append(np.stack(repeats))
    target_scores = np.mean(target_variant_scores, axis=0)

    rng = np.random.default_rng(SEED)
    pred = np.stack([
        robust_assignment(target_scores[r], FINAL_J, rng) for r in range(4)
    ])
    final = tally(pred)

    baseline_pred = np.stack([
        robust_assignment(base_score(0, r, 0.0, 0.0, 0.0),
                          FINAL_J, np.random.default_rng(SEED + 1))
        for r in range(4)
    ])
    baseline = tally(baseline_pred)

    jitter_values = []
    for seed in range(20):
        rng_j = np.random.default_rng(seed)
        p = np.stack([
            robust_assignment(target_scores[r], FINAL_J, rng_j)
            for r in range(4)
        ])
        jitter_values.append(tally(p)["same_and_mutually_unique"])

    result = {
        "protocol": "fixed c1-c100, transfer-head variant soup",
        "target": "mice1/session1/repeat4",
        "kpi": "same code R1-R4 and 100 mutually unique codes",
        "selection_data": "clean mice1 session2-4 repeat4 only",
        "target_r4_excluded_from_head_training_and_selection": True,
        "target_r4_previously_inspected_exploratory": True,
        "head": "18 production hidden-feature banks x 12 seeds; linear 512->100",
        "dev_max_mean": max_mean,
        "dev_max_min": max_min,
        "selected_variant_count": len(selected),
        "selected_variants": selected,
        "target_result": final,
        "target_repeat_identity": [
            int((pred[r] == np.arange(K)).sum()) for r in range(4)
        ],
        "target_jitter_20x": {
            "mean": float(np.mean(jitter_values)),
            "min": int(min(jitter_values)),
            "max": int(max(jitter_values)),
            "values": [int(v) for v in jitter_values],
        },
        "baseline_csls_plus_column": baseline,
        "handoff_best_before": 19,
        "delta_vs_handoff": final["same_and_mutually_unique"] - 19,
        "comparable_to_hidden_leaderboard": False,
        "production_v5_changed": False,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "artifact_sha256": {
            name: sha_file(HERE / name) for name in (
                "base_scores.npz", "config_logits.npz",
                "transfer_linear_allm1_scores.npz")
        },
    }
    (HERE / "RESULTS.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    np.savez_compressed(HERE / "predictions.npz",
                        pred=pred, baseline_pred=baseline_pred,
                        target_scores=target_scores)
    print(json.dumps({
        "variants": len(selected),
        "target": final,
        "baseline": baseline,
        "jitter": result["target_jitter_20x"]["mean"],
        "script_sha256": result["script_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
