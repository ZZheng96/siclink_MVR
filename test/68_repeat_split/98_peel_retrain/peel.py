"""Experiment 98: iterative peel-and-retrain ("chain") over the full 2748 glyphs.

User protocol:
  1. train an extractor, keep the glyphs that reach 4/4 (all four repeats of
     m1s1 give the SAME code);
  2. remove those glyphs, retrain on the remaining ones;
  3. repeat until every glyph is covered;
  4. analyse the relation between the round extractors and ask whether one
     extractor can make all 2748 reach 4/4.

Implementation notes (one line each):
  * backbone retraining per round is infeasible and already null (exp 95), so
    "new extractor" = new readout (class centres + shrinkage LDA) fitted on
    the surviving candidate set, on the frozen 6-config hidden banks;
  * assignment is a restricted Hungarian over the surviving set, so "4/4"
    means: code equal in all four repeats AND equal to the glyph's own class;
  * every round is cross-fitted per held repeat (train excludes that repeat of
    m1s1), matching experiment 97.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/WORK/siclink")
TMP = ROOT / "siclink_research_tmp"
OUT = ROOT / "test/68_repeat_split/98_peel_retrain"
K = 2748
NBLK = 16
LAMS = (0.7, 0.85, 0.95)
BANKS = tuple(range(6))  # 6 configs, seed 42
MAX_ROUNDS = 60


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def hungarian(score):
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    pred = np.empty(score.shape[0], dtype=np.int64)
    pred[rows] = cols
    return pred


def load_banks():
    F = np.load(TMP / "full2748_F_m1.npz")["F"]
    out = []
    for ci in BANKS:
        A = F[ci, 0].reshape(NBLK, K, 512).astype(np.float32)
        flat = A.reshape(-1, 512)
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        out.append((((A - mu) / sd)).astype(np.float32))
    del F
    return out


def round_scores(xn, idx, held_repeat):
    """Score matrix (|idx| x |idx|) for one held repeat of m1s1."""
    held = held_repeat  # block = 0*4 + timed_repeat
    train_blocks = [b for b in range(NBLK) if b != held]
    n = len(idx)
    acc = np.zeros((n, n), np.float64)
    for A in xn:
        X = A[np.ix_(train_blocks, idx)].reshape(-1, 512)
        y = np.tile(np.arange(n), len(train_blocks))
        cent = np.stack([X[y == c].mean(0) for c in range(n)]).astype(np.float32)
        resid = X - cent[y]
        W = (resid.T @ resid) / max(len(X) - n, 1)
        tr = np.trace(W) / W.shape[0]
        probe = A[held][idx]
        per = np.zeros((n, n), np.float64)
        for lam in LAMS:
            Ws = (1 - lam) * W + lam * tr * np.eye(512, dtype=np.float32)
            ev, evec = np.linalg.eigh(Ws.astype(np.float64))
            Wh = (evec / np.sqrt(np.clip(ev, 1e-8, None))) @ evec.T
            pc = (cent @ Wh).astype(np.float32)
            pr = (probe @ Wh).astype(np.float32)
            d = (pr ** 2).sum(1)[:, None] - 2 * (pr @ pc.T) + (pc ** 2).sum(1)[None]
            per += z0(-d)
        acc += per / len(LAMS)
        del X, cent, resid, W
    return z0(acc / len(xn))


def main():
    xn = load_banks()
    print("banks ready", flush=True)
    remaining = np.arange(K)
    rounds = []
    solved_at = np.full(K, -1, dtype=np.int64)
    r = 0
    while len(remaining) > 3 and r < MAX_ROUNDS:
        r += 1
        n = len(remaining)
        same = np.ones(n, dtype=bool)
        per_rep_id = []
        for held in range(4):
            sc = round_scores(xn, remaining, held)
            pred = hungarian(sc)
            per_rep_id.append(int((pred == np.arange(n)).sum()))
            same &= (pred == np.arange(n))
        solved = remaining[same]
        solved_at[solved] = r
        rounds.append({"round": r, "candidate_pool": int(n), "solved_this_round": int(len(solved)),
                       "per_repeat_identity": per_rep_id,
                       "cumulative": int((solved_at > 0).sum())})
        print(f"round {r}: pool {n} -> solved {len(solved)} "
              f"(per-repeat {per_rep_id}), cumulative {(solved_at > 0).sum()}", flush=True)
        if len(solved) == 0:
            break
        remaining = remaining[~same]

    report = {
        "protocol": "peel solved glyphs, refit readout on the surviving candidate set, "
                    "restricted Hungarian per held repeat, cross-fitted",
        "banks": list(BANKS),
        "rounds": rounds,
        "glyphs_covered": int((solved_at > 0).sum()),
        "glyphs_left": int((solved_at < 0).sum()),
        "rounds_used": r,
        "solved_at": [int(v) for v in solved_at],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PEEL.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("glyphs_covered", "glyphs_left", "rounds_used")}, indent=1))


if __name__ == "__main__":
    main()
