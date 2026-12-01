"""Fast c100 panel-suite evaluator for full-gallery score matrices.

Input `a`: (8, 2748, 2748) pre-CSLS Task3 ensemble scores. Blocks 1..7 are
the seven clean R4 dev blocks; block 0 is m1s1 R4 and is reserved for an
optional target sanity check only.

For every panel, CSLS100 and column blending are recomputed inside that
candidate set.  Accuracy is the R4 Hungarian accuracy; under the fixed-c100
protocol R1-R3 are identity, hence same_code_all_four == same_and_unique ==
R4 accuracy.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
FULL_K = 2748
CSLS_K = 100
DEFAULT_PANELS = ROOT / "test/68_repeat_split/panel_v2/panels_v1.json"
DEFAULT_BASE_A = ROOT / "siclink_research_tmp/panel_base_a_r4.npz"
BLOCKS = (
    ("mice1/session2", "mice1", 1),
    ("mice1/session3", "mice1", 2),
    ("mice1/session4", "mice1", 3),
    ("mice2/session1", "mice2", 4),
    ("mice2/session2", "mice2", 5),
    ("mice2/session3", "mice2", 6),
    ("mice2/session4", "mice2", 7),
)
KS = (100, 300, 1200)


def class_z(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=0, keepdims=True)) / np.maximum(
        a.std(axis=0, keepdims=True), 1e-9
    )


def row_z(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=1, keepdims=True)) / np.maximum(
        a.std(axis=1, keepdims=True), 1e-9
    )


def column_blend(scores):
    """Same column-rank blend as sync_oracle.blend (row-wise z)."""
    scores = np.asarray(scores, dtype=np.float64)
    g = np.empty_like(scores)
    for start in range(0, scores.shape[1], 128):
        cols = slice(start, start + 128)
        ranks = rankdata(scores[:, cols], axis=0, method="average")
        g[:, cols] = ndtri((ranks - 0.5) / len(scores))
    return 0.5 * row_z(scores) + 0.5 * row_z(g)


def panel_score(a_block, classes):
    """Recompute CSLS100 + column baseline inside one candidate panel."""
    idx = np.asarray(classes, dtype=np.int64)
    if idx.ndim != 1 or len(idx) < 2 or len(np.unique(idx)) != len(idx):
        raise ValueError("classes must be a unique 1-D candidate list")
    matrix = np.asarray(a_block, dtype=np.float64)[np.ix_(idx, idx)]
    k = min(CSLS_K, len(idx))
    row = np.partition(matrix, -k, axis=1)[:, -k:].mean(axis=1, keepdims=True)
    col = np.partition(matrix, -k, axis=0)[-k:, :].mean(axis=0, keepdims=True)
    csls = 2.0 * matrix - row - col
    column = column_blend(csls)
    return class_z(csls) + class_z(column)


def robust_assignment(score, draws, rng):
    score = np.asarray(score, dtype=np.float64)
    n = len(score)
    scale = float(score.std())
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0
    freq = np.zeros((n, n), dtype=np.float64)
    for _ in range(draws):
        perturbed = score + 1e-3 * scale * rng.standard_normal((n, n))
        rows, cols = linear_sum_assignment(-perturbed)
        freq[rows, cols] += 1.0
    rows, cols = linear_sum_assignment(-freq)
    pred = np.empty(n, dtype=np.int64)
    pred[rows] = cols
    return pred


def unit_definitions(panels, pool):
    """Return {k: {unit_id: sorted class list}} for dev/confirm."""
    panel_ids = list(range(12)) if pool == "dev" else list(range(12, 24))
    out = {100: {}, 300: {}, 1200: {}}
    for j, pid in enumerate(panel_ids):
        out[100][f"p{pid}"] = sorted(int(x) for x in panels["dev_panels" if pool == "dev" else "confirm_panels"][j])
    group_key = "dev_k300" if pool == "dev" else "confirm_k300"
    for gi, group in enumerate(panels["scale_groups"][group_key]):
        cls = sorted({int(x) for pid in group for x in panels["dev_panels" if pool == "dev" else "confirm_panels"][pid - (0 if pool == "dev" else 12)]})
        if len(cls) != 300:
            raise ValueError("invalid k300 group")
        out[300][f"g{gi}"] = cls
    all_key = "dev_k1200" if pool == "dev" else "confirm_k1200"
    all_panel_ids = panels["scale_groups"][all_key][0]
    cls = sorted({int(x) for pid in all_panel_ids for x in panels["dev_panels" if pool == "dev" else "confirm_panels"][pid - (0 if pool == "dev" else 12)]})
    if len(cls) != 1200:
        raise ValueError("invalid k1200 group")
    out[1200]["all"] = cls
    return out


def score_unit_hits(a, classes, unit_id, block_id, draws, seed):
    n = len(classes)
    score = panel_score(a[block_id], classes)
    exact_rows, exact_cols = linear_sum_assignment(-score)
    exact = np.empty(n, dtype=np.int64)
    exact[exact_rows] = exact_cols
    rng = np.random.default_rng(seed)
    robust = robust_assignment(score, draws, rng)
    return {
        "n": n,
        "exact_correct": int((exact == np.arange(n)).sum()),
        "robust_correct": int((robust == np.arange(n)).sum()),
        "exact_fraction": float((exact == np.arange(n)).mean()),
        "robust_fraction": float((robust == np.arange(n)).mean()),
        "changed_by_assignment": int((robust != exact).sum()),
    }


def evaluate_all(a, panels, draws):
    results = {}
    for pool in ("dev", "confirm"):
        defs = unit_definitions(panels, pool)
        results[pool] = {}
        for k in KS:
            results[pool][str(k)] = {}
            for ui, (unit_id, classes) in enumerate(defs[k].items()):
                results[pool][str(k)][unit_id] = {}
                for bi, (block_id, mouse, block_index) in enumerate(BLOCKS):
                    seed = int(hashlib.sha256(f"{pool}:{k}:{unit_id}:{block_id}".encode()).hexdigest()[:16], 16)
                    results[pool][str(k)][unit_id][block_id] = score_unit_hits(
                        a, classes, unit_id, block_index, draws, seed
                    )
    return results


def aggregate_unit_results(unit_results):
    unit_ids = list(unit_results)
    block_ids = [b[0] for b in BLOCKS]
    per_block = {}
    for block_id, mouse, _ in BLOCKS:
        vals = [unit_results[u][block_id]["robust_fraction"] for u in unit_ids]
        per_block[block_id] = {
            "mean_fraction": float(np.mean(vals)),
            "mouse": mouse,
        }
    per_mouse = {}
    for mouse in ("mice1", "mice2"):
        ids = [b[0] for b in BLOCKS if b[1] == mouse]
        vals = [per_block[b]["mean_fraction"] for b in ids]
        per_mouse[mouse] = float(np.mean(vals))
    per_unit = {
        u: float(np.mean([unit_results[u][b]["robust_fraction"] for b in block_ids]))
        for u in unit_ids
    }
    all_vals = [unit_results[u][b]["robust_fraction"] for u in unit_ids for b in block_ids]
    return {
        "n_units": len(unit_ids),
        "overall_fraction": float(np.mean(all_vals)),
        "min_block_fraction": float(min(v["mean_fraction"] for v in per_block.values())),
        "per_block": per_block,
        "per_mouse": per_mouse,
        "per_unit": per_unit,
    }


def paired_bootstrap(base, cand, n_boot, seed=20261201):
    unit_ids = list(base)
    block_ids = [b[0] for b in BLOCKS]
    b = np.asarray([[base[u][bid]["robust_fraction"] for bid in block_ids] for u in unit_ids])
    c = np.asarray([[cand[u][bid]["robust_fraction"] for bid in block_ids] for u in unit_ids])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        ui = rng.integers(0, len(unit_ids), len(unit_ids))
        bi = rng.integers(0, len(block_ids), len(block_ids))
        values.append(float(c[np.ix_(ui, bi)].mean() - b[np.ix_(ui, bi)].mean()))
    values = np.asarray(values)
    return {
        "mean_delta": float((c - b).mean()),
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "n_boot": n_boot,
    }


def gates(base_results, cand_results, n_boot=2000):
    out = {}
    for pool in ("dev", "confirm"):
        out[pool] = {}
        for k in KS:
            b = base_results[pool][str(k)]
            c = cand_results[pool][str(k)]
            bs = aggregate_unit_results(b)
            cs = aggregate_unit_results(c)
            boot = paired_bootstrap(b, c, n_boot)
            block_delta = {
                bid: cs["per_block"][bid]["mean_fraction"] - bs["per_block"][bid]["mean_fraction"]
                for bid in bs["per_block"]
            }
            mouse_delta = {
                mouse: cs["per_mouse"][mouse] - bs["per_mouse"][mouse]
                for mouse in ("mice1", "mice2")
            }
            pass_rule = (
                boot["mean_delta"] >= 0.02
                and boot["ci95"][0] > 0.0
                and sum(v > 0 for v in block_delta.values()) >= 5
                and all(v > 0 for v in mouse_delta.values())
            )
            if k == 1200:
                pass_rule = pass_rule and boot["mean_delta"] >= 0.0
            out[pool][str(k)] = {
                "baseline": bs,
                "candidate": cs,
                "delta": boot,
                "block_delta": block_delta,
                "mouse_delta": mouse_delta,
                "pass": bool(pass_rule),
            }
        out[pool]["summary"] = {
            "k100_pass": out[pool]["100"]["pass"],
            "k300_nonnegative": out[pool]["300"]["delta"]["mean_delta"] >= 0.0,
            "k1200_nonnegative": out[pool]["1200"]["delta"]["mean_delta"] >= 0.0,
            "stage_pass": (
                out[pool]["100"]["pass"]
                and out[pool]["300"]["delta"]["mean_delta"] >= 0.0
                and out[pool]["1200"]["delta"]["mean_delta"] >= 0.0
            ),
        }
    return out


def target_sanity(a, panels, draws):
    classes = list(range(100))
    out = score_unit_hits(a, classes, "target", 0, draws, 20261201)
    out.update({"block": "mice1/session1", "purpose": "sanity only; not used for panel selection"})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("baseline", "evaluate"))
    ap.add_argument("--panels", type=Path, default=DEFAULT_PANELS)
    ap.add_argument("--base-a", type=Path, default=DEFAULT_BASE_A)
    ap.add_argument("--candidate-a", type=Path, default=None)
    ap.add_argument("--key", default="a")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--target-check", action="store_true")
    args = ap.parse_args()

    panels = json.loads(args.panels.read_text(encoding="utf-8"))
    base_a = np.load(args.base_a)
    a = base_a[args.key]
    if a.shape != (8, FULL_K, FULL_K):
        raise ValueError(f"base a must be (8,{FULL_K},{FULL_K}), got {a.shape}")
    base_results = evaluate_all(a, panels, args.draws)
    output = {
        "mode": args.mode,
        "panels": str(args.panels),
        "panels_sha256": panels["sha256"],
        "base_a": str(args.base_a),
        "blocks": [b[0] for b in BLOCKS],
        "draws": args.draws,
        "baseline": {
            pool: {str(k): aggregate_unit_results(base_results[pool][str(k)]) for k in KS}
            for pool in ("dev", "confirm")
        },
    }
    if args.target_check:
        output["target_sanity"] = target_sanity(a, panels, args.draws)
    if args.mode == "evaluate":
        if args.candidate_a is None:
            raise ValueError("--candidate-a is required for evaluate mode")
        cand_a = np.load(args.candidate_a)[args.key]
        if cand_a.shape != a.shape:
            raise ValueError(f"candidate a must match {a.shape}")
        cand_results = evaluate_all(cand_a, panels, args.draws)
        output["candidate_a"] = str(args.candidate_a)
        output["candidate"] = {
            pool: {str(k): aggregate_unit_results(cand_results[pool][str(k)]) for k in KS}
            for pool in ("dev", "confirm")
        }
        output["comparison"] = gates(base_results, cand_results, args.bootstrap)
        output["candidate_sha256"] = hashlib.sha256(args.candidate_a.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "baseline"}, indent=2)[:6000])
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
