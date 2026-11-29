"""Frozen robust protocol for fixed c1-c100, target = m1s1 repeat4.

Frozen before the final target evaluation:
  * 7 clean development blocks: m1 s2-s4 R4 and m2 s1-s4 R4.  The target
    block (m1s1 R4) is excluded from every head-training set.
  * base = z(csls) + z(column) + b0*z(c0 logits) + b4*z(c4 logits)
           + bm*z(mean6 logits)
  * head = 12-seed mean linear transfer head trained on held-session R1-3
           + other m1/m2 R4 blocks + cross-mouse repeats, never target R4.
  * selection uses only dev blocks; no target-derived choice.
  * robust assignment: epsilon=1e-3*std(score), J=20 (dev), J=100 (target)
    Gaussian tie-break assignments, then Hungarian on the assignment counts.
  * variant soup: all base variants whose best dev mean is within 1.0 point
    of the maximum and whose dev minimum is within 1.0 point of the maximum.
  * weight soup: per variant, all w within 1.0 dev point of that variant's
    best dev mean.
  * final variant scores are per-block class-z normalised before averaging.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
K = 100
EPS = 1e-3
DEV_J = 20
SOUP_DEV_J = 30
FINAL_J = 100
DEV_VARIANT_BAND = 1.0
DEV_MIN_BAND = 1.0
WEIGHT_BAND = 1.0
WEIGHTS = np.arange(0.0, 2.5001, 0.125)
B0 = (0.0, 0.1, 0.2, 0.3, 0.4)
B4 = (0.0, 0.1, 0.2, 0.3)
BM = (0.0, 0.1, 0.2)
RNG_SEED = 20261129


def zscore(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=0, keepdims=True)) / np.maximum(
        a.std(axis=0, keepdims=True), 1e-9)


def assignment(score):
    rows, cols = linear_sum_assignment(-zscore(score))
    pred = np.empty(K, dtype=np.int64)
    pred[rows] = cols
    return pred


def robust_assignment(score, j, rng):
    """Average Hungarian solutions under tiny scale-relative perturbations."""
    freq = np.zeros((K, K), dtype=np.float64)
    scale = float(np.std(score))
    if scale == 0.0:
        scale = 1.0
    for _ in range(j):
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
    t0 = time.time()
    m1_base = np.load(HERE / "base_scores.npz")
    m2_base = np.load(HERE / "base_scores_m2.npz")
    m1_logits = np.load(HERE / "config_logits.npz")
    m2_logits = np.load(HERE / "config_logits_m2.npz")
    target_head = np.load(HERE / "transfer_linear_scores.npz")["TGT_12"]
    dev_heads = np.load(HERE / "clean_dev_heads.npz")
    # dev order: m1 s2,s3,s4 R4 then m2 s1..s4 R4
    dev_specs = []
    for s in (1, 2, 3):
        dev_specs.append((m1_base, m1_logits, dev_heads["m1_R4"][s, 3], s))
    for s in range(4):
        dev_specs.append((m2_base, m2_logits, dev_heads["m2_R4"][s, 3], s))

    def base_score(base, logits, session, repeat, b0, b4, bm):
        return (zscore(base["csls"][session, repeat])
                + zscore(base["column"][session, repeat])
                + b0 * zscore(logits["c0"][session, repeat])
                + b4 * zscore(logits["c4"][session, repeat])
                + bm * zscore(logits["mean6"][session, repeat]))

    variant_records = []
    for b0 in B0:
        for b4 in B4:
            for bm in BM:
                rng = np.random.default_rng(RNG_SEED)
                candidates = []
                for w in WEIGHTS:
                    block_acc = []
                    for base, logits, head, session in dev_specs:
                        score = (base_score(base, logits, session, 3,
                                            b0, b4, bm) + w * head)
                        block_acc.append(accuracy(score, rng))
                    candidates.append({
                        "w": float(w),
                        "block_acc": block_acc,
                        "mean": float(np.mean(block_acc)),
                        "min": int(min(block_acc)),
                    })
                best_mean = max(c["mean"] for c in candidates)
                weight_soup = [c for c in candidates
                               if c["mean"] >= best_mean - WEIGHT_BAND]
                variant_records.append({
                    "b0": b0, "b4": b4, "bm": bm,
                    "best_mean": best_mean,
                    "best_min": max(c["min"] for c in candidates),
                    "weight_soup": [c["w"] for c in weight_soup],
                    "weights": candidates,
                })

    max_mean = max(v["best_mean"] for v in variant_records)
    max_min = max(v["best_min"] for v in variant_records)
    selected_variants = [v for v in variant_records
                         if v["best_mean"] >= max_mean - DEV_VARIANT_BAND
                         and v["best_min"] >= max_min - DEV_MIN_BAND]

    # Development diagnostics of the selected variant soup.
    dev_variant_scores = []
    for v in selected_variants:
        mats = []
        for base, logits, head, session in dev_specs:
            m = np.mean([
                base_score(base, logits, session, 3, v["b0"], v["b4"], v["bm"])
                + w * head for w in v["weight_soup"]
            ], axis=0)
            mats.append(zscore(m))
        dev_variant_scores.append(np.stack(mats))
    dev_soup = np.mean(dev_variant_scores, axis=0)
    dev_rng = np.random.default_rng(RNG_SEED + 1)
    dev_acc = [accuracy(dev_soup[i], dev_rng)
               for i in range(len(dev_specs))]

    # Frozen final target evaluation: executed once below.
    target_mats = []
    for r in range(4):
        m = np.mean([
            base_score(m1_base, m1_logits, 0, r, v["b0"], v["b4"], v["bm"])
            + w * target_head[r] for w in v["weight_soup"]
        ], axis=0)
        target_mats.append(zscore(m))
    target_score = np.stack(target_mats, axis=0)  # 4 repeats x K x K
    final_rng = np.random.default_rng(RNG_SEED + 2)
    pred = np.stack([robust_assignment(target_score[r], FINAL_J, final_rng)
                     for r in range(4)])
    final = tally(pred)

    baseline_pred = np.stack([
        robust_assignment(base_score(m1_base, m1_logits, 0, r,
                                     0.0, 0.0, 0.0),
                          FINAL_J, np.random.default_rng(RNG_SEED + 3))
        for r in range(4)
    ])
    baseline = tally(baseline_pred)

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {
        "protocol": "frozen fixed-c100 transfer head + robust model soup",
        "target": "mice1/session1/repeat4",
        "kpi": "same code R1-R4 and 100 mutually unique codes",
        "frozen_selector": {
            "dev_blocks": ["m1s2R4", "m1s3R4", "m1s4R4",
                           "m2s1R4", "m2s2R4", "m2s3R4", "m2s4R4"],
            "target_r4_excluded_from_all_dev_head_training": True,
            "target_used_for_selection": False,
            "epsilon_relative": EPS,
            "dev_jitter_draws": DEV_J,
            "final_jitter_draws": FINAL_J,
            "weight_grid_step": 0.125,
            "weight_band": WEIGHT_BAND,
            "variant_mean_band": DEV_VARIANT_BAND,
            "variant_min_band": DEV_MIN_BAND,
            "rng_seed": RNG_SEED,
        },
        "head": "18 production hidden-feature banks x 12 seeds; linear 512->100",
        "selected_variant_count": len(selected_variants),
        "selected_variants": [
            {"b0": v["b0"], "b4": v["b4"], "bm": v["bm"],
             "best_dev_mean": v["best_mean"],
             "best_dev_min": v["best_min"],
             "weight_soup": v["weight_soup"]}
            for v in selected_variants
        ],
        "dev_soup_per_block": dev_acc,
        "dev_soup_mean": float(np.mean(dev_acc)),
        "dev_soup_min": int(min(dev_acc)),
        "target": final,
        "target_repeat_identity": [
            int((pred[r] == np.arange(K)).sum()) for r in range(4)
        ],
        "baseline_csls_plus_column": baseline,
        "handoff_best_before": 19,
        "delta_vs_handoff": final["same_and_mutually_unique"] - 19,
        "target_r4_previously_inspected_exploratory": True,
        "comparable_to_hidden_leaderboard": False,
        "production_v5_changed": False,
        "script_sha256": script_sha,
        "seconds": round(time.time() - t0, 1),
    }
    (HERE / "ROBUST_RESULTS.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    np.savez_compressed(HERE / "final_target_scores.npz",
                        score=target_score, pred=pred,
                        baseline_pred=baseline_pred)
    print(json.dumps({
        "selected_variant_count": len(selected_variants),
        "dev_soup_mean": result["dev_soup_mean"],
        "dev_soup_min": result["dev_soup_min"],
        "target": final,
        "baseline": baseline,
        "script_sha256": script_sha,
    }, indent=2))


if __name__ == "__main__":
    main()


