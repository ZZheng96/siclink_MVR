"""Canonical experiment 86 evaluator: clean three-branch transfer ensemble.

Selection is greedy maximin on the three clean m1 dev blocks (s2-s4 R4).
Target m1s1 R4 is not used to fit any head or choose any weight.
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
RNG_SEED = 20261129
WEIGHT_GRID = np.arange(-2.0, 2.0001, 0.125)
DEV_SESSIONS = (1, 2, 3)

base_arrays = np.load(HERE / "base_scores.npz")
logit_arrays = np.load(HERE / "config_logits.npz")
linear_all = np.load(HERE / "transfer_linear_allm1_scores.npz")
linear_m1 = np.load(HERE / "transfer_linear_m1only_scores.npz")
mlp_all = np.load(HERE / "transfer_mlp_allm1_scores.npz")
variant_spec = json.loads((HERE / "base_variant_soup.json").read_text(
    encoding="utf-8"))
VARIANTS = variant_spec["selected_variants"]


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


def linear_soup(session, repeat, head_scores):
    mats = []
    for v in VARIANTS:
        m = np.mean([
            base_score(session, repeat, v["b0"], v["b4"], v["bm"])
            + w * head_scores for w in v["weight_soup"]
        ], axis=0)
        mats.append(zscore(m))
    return np.mean(mats, axis=0)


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


def select_weight(score_fn, label):
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for w in WEIGHT_GRID:
        acc = [accuracy(score_fn(s, float(w)), rng) for s in DEV_SESSIONS]
        rows.append({
            "weight": float(w),
            "dev": acc,
            "dev_mean": float(np.mean(acc)),
            "dev_min": int(min(acc)),
        })
    # Maximin, then mean, then smallest absolute weight; deterministic.
    chosen = max(rows, key=lambda r: (r["dev_min"], r["dev_mean"],
                                      -abs(r["weight"])))
    return chosen, rows


def main():
    # Development branch scores.
    d_dev = np.stack([zscore(linear_soup(s, 3, linear_all["R4"][s, 3]))
                      for s in DEV_SESSIONS])
    m_dev = np.stack([zscore(linear_m1["R4"][s, 3])
                      for s in DEV_SESSIONS])
    n_dev = np.stack([zscore(mlp_all["R4"][s, 3])
                      for s in DEV_SESSIONS])

    chosen_m, table_m = select_weight(
        lambda s, w: zscore(d_dev[s - 1] + w * m_dev[s - 1]),
        "m1-only linear")
    wm = chosen_m["weight"]
    chosen_n, table_n = select_weight(
        lambda s, w: zscore(d_dev[s - 1] + wm * m_dev[s - 1]
                            + w * n_dev[s - 1]),
        "all-m1 MLP")
    wn = chosen_n["weight"]

    # Target branch scores, using the same frozen weights.
    d_target = np.stack([
        zscore(linear_soup(0, r, linear_all["TGT"][r])) for r in range(4)
    ])
    m_target = np.stack([zscore(linear_m1["TGT"][r]) for r in range(4)])
    n_target = np.stack([zscore(mlp_all["TGT"][r]) for r in range(4)])
    target_scores = np.stack([
        zscore(d_target[r] + wm * m_target[r] + wn * n_target[r])
        for r in range(4)
    ])

    rng = np.random.default_rng(RNG_SEED)
    pred = np.stack([robust_assignment(target_scores[r], FINAL_J, rng)
                     for r in range(4)])
    final = tally(pred)

    baseline_pred = np.stack([
        robust_assignment(base_score(0, r, 0.0, 0.0, 0.0),
                          FINAL_J, np.random.default_rng(RNG_SEED + 1))
        for r in range(4)
    ])
    baseline = tally(baseline_pred)

    jitter_values = []
    for seed in range(50):
        rng_j = np.random.default_rng(seed)
        p = np.stack([
            robust_assignment(target_scores[r], FINAL_J, rng_j)
            for r in range(4)
        ])
        jitter_values.append(tally(p)["same_and_mutually_unique"])

    def sha(name):
        digest = hashlib.sha256()
        with (HERE / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    result = {
        "protocol": "fixed c1-c100 clean three-branch transfer ensemble",
        "target": "mice1/session1/repeat4",
        "kpi": "same code R1-R4 and 100 mutually unique codes",
        "selection_data": ["m1s2R4", "m1s3R4", "m1s4R4"],
        "target_r4_used_for_fit_or_selection": False,
        "target_r4_previously_inspected_exploratory": True,
        "branches": {
            "linear_m2_allm1": "m2-trained 18-bank x 12-seed linear soup",
            "linear_m1only": "m1-only 18-bank x 12-seed linear branch",
            "mlp_allm1": "all-m1 6-config x 3-seed MLP branch",
        },
        "selected_weights": {
            "linear_m1only": wm,
            "mlp_allm1": wn,
            "selection_rule": "maximize dev minimum, then dev mean, then smaller |w|",
        },
        "selected_m1only_dev": chosen_m,
        "selected_mlp_dev": chosen_n,
        "target_result": final,
        "target_repeat_identity": [
            int((pred[r] == np.arange(K)).sum()) for r in range(4)
        ],
        "target_jitter_50x": {
            "mean": float(np.mean(jitter_values)),
            "min": int(min(jitter_values)),
            "max": int(max(jitter_values)),
            "all_equal": bool(len(set(jitter_values)) == 1),
        },
        "baseline_csls_plus_column": baseline,
        "handoff_best_before": 19,
        "delta_vs_handoff": final["same_and_mutually_unique"] - 19,
        "comparable_to_hidden_leaderboard": False,
        "production_v5_changed": False,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "artifact_sha256": {
            name: sha(name) for name in (
                "base_scores.npz", "config_logits.npz",
                "transfer_linear_allm1_scores.npz",
                "transfer_linear_m1only_scores.npz",
                "transfer_mlp_allm1_scores.npz",
                "base_variant_soup.json")
        },
        "dev_table_m1only": table_m,
        "dev_table_mlp": table_n,
    }
    (HERE / "RESULTS.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    np.savez_compressed(HERE / "predictions.npz", pred=pred,
                        baseline_pred=baseline_pred,
                        target_scores=target_scores)
    print(json.dumps({
        "weights": {"m1only_linear": wm, "allm1_mlp": wn},
        "dev_m1only": chosen_m["dev"],
        "dev_final": chosen_n["dev"],
        "target": final,
        "baseline": baseline,
        "jitter_mean": result["target_jitter_50x"]["mean"],
        "script_sha256": result["script_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
