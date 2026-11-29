"""Evaluate the fixed-c100 transfer-head model soup on m1s1.

Selection uses only m1 session2-4 repeat4.  The target block (m1 session1
repeat4) is used once for the final report and never for fitting or weight
selection.  Rows are target-sorted only for scoring; no row index/order feature
is used by any model.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
K = 100
DEV_SESSIONS = (1, 2, 3)       # zero-based: m1 s2, s3, s4 R4
TARGET_SESSION = 0             # m1 s1
WEIGHTS = np.arange(0.0, 2.5001, 0.125)
SOUP_BAND = 1.5
BETAS_C0 = (0.0, 0.1, 0.2, 0.3, 0.4)
BETAS_C4 = (0.0, 0.1, 0.2, 0.3)
BETAS_MEAN6 = (0.0, 0.1, 0.2)


def zscore(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=0, keepdims=True)) / np.maximum(
        a.std(axis=0, keepdims=True), 1e-9)


def assignment(score):
    rows, cols = linear_sum_assignment(-zscore(score))
    pred = np.empty(K, dtype=np.int64)
    pred[rows] = cols
    return pred


def accuracy(score):
    return int((assignment(score) == np.arange(K)).sum())


def tally(pred):
    """Exact requested metric: same code in all four repeats and unique code."""
    agree = np.all(pred == pred[0:1], axis=0)
    values, counts = np.unique(pred[0], return_counts=True)
    unique = np.isin(pred[0], values[counts == 1])
    both = agree & unique
    correct = (pred[0] == np.arange(K)) & both
    return {
        "same_code_all_four": int(agree.sum()),
        "same_and_mutually_unique": int(both.sum()),
        "correct_and_same_and_unique": int(correct.sum()),
    }


def main():
    base = np.load(HERE / "base_scores.npz")
    logits = np.load(HERE / "config_logits.npz")
    transfer = np.load(HERE / "transfer_linear_scores.npz")
    csls, column = base["csls"], base["column"]
    c0, c4, mean6 = logits["c0"], logits["c4"], logits["mean6"]
    head_dev = transfer["R4_12"][:, 3]       # dev R4 score, fold x K x K
    head_target = transfer["TGT_12"]         # target R1-R4 score

    def base_score(session, repeat, b0, b4, bm):
        return (zscore(csls[session, repeat])
                + zscore(column[session, repeat])
                + b0 * zscore(c0[session, repeat])
                + b4 * zscore(c4[session, repeat])
                + bm * zscore(mean6[session, repeat]))

    def evaluate_variant(b0, b4, bm):
        candidates = []
        for w in WEIGHTS:
            mats = np.stack([
                base_score(s, 3, b0, b4, bm) + w * head_dev[s]
                for s in range(4)
            ])
            values = [accuracy(mats[s]) for s in range(4)]
            candidates.append({
                "w": float(w),
                "dev": values,
                "dev_mean": float(np.mean(values[1:])),
                "dev_min": int(min(values[1:])),
                "mats": mats,
            })
        best_mean = max(c["dev_mean"] for c in candidates)
        soup = [c for c in candidates if c["dev_mean"] >= best_mean - SOUP_BAND]
        dev_soup = np.stack([zscore(np.mean([c["mats"][s] for c in soup], axis=0)) for s in range(4)])
        dev_acc = [accuracy(dev_soup[s]) for s in range(4)]

        pred = np.zeros((4, K), dtype=np.int64)
        for repeat in range(4):
            mat = np.mean([
                base_score(TARGET_SESSION, repeat, b0, b4, bm)
                + c["w"] * head_target[repeat]
                for c in soup
            ], axis=0)
            pred[repeat] = assignment(mat)
        return {
            "betas": {"c0": b0, "c4": b4, "mean6": bm},
            "best_single_dev_mean": float(best_mean),
            "soup_band": SOUP_BAND,
            "soup_weights": [c["w"] for c in soup],
            "dev_soup_per_session": dev_acc,
            "dev_soup_mean": float(np.mean(dev_acc[1:])),
            "dev_soup_min": int(min(dev_acc[1:])),
            "target": tally(pred),
            "target_repeat_identity": [int((pred[r] == np.arange(K)).sum())
                                       for r in range(4)],
        }, pred

    variants = []
    for b0 in BETAS_C0:
        for b4 in BETAS_C4:
            for bm in BETAS_MEAN6:
                record, _ = evaluate_variant(b0, b4, bm)
                variants.append(record)

    # Maximise dev mean, then dev worst-session, then prefer the simplest
    # (fewer nonzero logit coefficients; mean6 before c0/c4).
    def key(r):
        b = r["betas"]
        nonzero = sum(v != 0.0 for v in b.values())
        return (r["dev_soup_mean"], r["dev_soup_min"], -nonzero,
                -b["mean6"], -b["c4"], -b["c0"])
    selected = max(variants, key=key)
    final, pred = evaluate_variant(selected["betas"]["c0"], selected["betas"]["c4"], selected["betas"]["mean6"])

    # Baseline for the same local scoring path (csls + column only).
    baseline_pred = np.zeros((4, K), dtype=np.int64)
    for repeat in range(4):
        baseline_pred[repeat] = assignment(base_score(
            TARGET_SESSION, repeat, 0.0, 0.0, 0.0))
    baseline_exact = tally(baseline_pred)

    result = {
        "protocol": "fixed c1-c100 repeat consistency, transfer-head model soup",
        "kpi": "same code across R1-R4 and mutually unique among 100 chars",
        "target_block": "mice1/session1/repeat4",
        "development_blocks": ["mice1/session2/repeat4",
                               "mice1/session3/repeat4",
                               "mice1/session4/repeat4"],
        "target_used_for_fit": False,
        "target_used_for_weight_selection": False,
        "target_r4_previously_inspected_exploratory": True,
        "head_training_data": [
            "mice1/session1/repeats1-3",
            "mice1/session2-4/repeat4",
            "mice2/session1-4/repeat4",
            "mice2/session1-4/repeats1-3",
        ],
        "head_training_uses_m1s1_r4": False,
        "head": "linear 512->100 per production hidden-feature bank, 18 banks x 12 seeds",
        "head_seeds": transfer["seeds"].tolist(),
        "soup_band_dev_points": SOUP_BAND,
        "selected": final,
        "baseline_csls_plus_column": baseline_exact,
        "handoff_best_before": {"same_and_mutually_unique": 19,
                                "source": "HANDOFF.md section 6.6"},
        "delta_vs_handoff": final["target"]["same_and_mutually_unique"] - 19,
        "comparable_to_hidden_leaderboard": False,
        "production_v5_changed": False,
        "variants": variants,
    }
    (HERE / "RESULTS.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(HERE / "target_predictions.npz", pred=pred,
                        baseline_pred=baseline_pred)
    print(json.dumps({
        "selected": selected["betas"],
        "soup_n": len(selected["soup_weights"]),
        "dev": selected["dev_soup_per_session"],
        "target": final["target"],
        "baseline": baseline_exact,
    }, indent=2))


if __name__ == "__main__":
    main()


