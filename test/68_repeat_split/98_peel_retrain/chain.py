"""Experiment 98b: can a chain of extractors cover all 2748 glyphs at 4/4?

Part A (strict user protocol): refit the readout on the SURVIVING candidate
set each round.  Result: round 1 solves 15, round 2 solves 0 -> the chain
stalls, because removing 15 classes barely changes the readout.

Part B (the only way the protocol can progress): each round is a genuinely
different extractor (rotating config/seed bank subset and LDA shrinkage), and
a glyph is counted once when that round's full-gallery assignment makes all
four repeats of m1s1 land on it.  This measures the union ceiling.

Part C (the question the user actually wants answered): can ONE score make all
2748 reach 4/4?  Sum the per-round full-gallery scores into a single matrix,
run one Hungarian, count 4/4.  If summing round extractors does not lift the
number, the union is an oracle, not a deployable extractor.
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
N_BANKS_TOTAL = 18          # 6 configs x 3 seeds
BANKS_PER_ROUND = 6
N_ROUNDS = 24
STALL = 8


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def hungarian(score):
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    pred = np.empty(score.shape[0], dtype=np.int64)
    pred[rows] = cols
    return pred


def load_all_banks():
    F = np.load(TMP / "full2748_F_m1.npz")["F"]
    out = []
    for ci in range(6):
        for sj in range(3):
            A = F[ci, sj].reshape(NBLK, K, 512).astype(np.float32)
            flat = A.reshape(-1, 512)
            mu, sd = flat.mean(0), flat.std(0) + 1e-6
            out.append(((A - mu) / sd).astype(np.float32))
    del F
    return out


def scores_for(xn, banks, idx, held_repeat, lam):
    held = held_repeat
    train_blocks = [b for b in range(NBLK) if b != held]
    n = len(idx)
    acc = np.zeros((n, n), np.float64)
    for bi in banks:
        A = xn[bi]
        X = A[np.ix_(train_blocks, idx)].reshape(-1, 512)
        y = np.tile(np.arange(n), len(train_blocks))
        cent = np.stack([X[y == c].mean(0) for c in range(n)]).astype(np.float32)
        resid = X - cent[y]
        W = (resid.T @ resid) / max(len(X) - n, 1)
        tr = np.trace(W) / W.shape[0]
        Ws = (1 - lam) * W + lam * tr * np.eye(512, dtype=np.float32)
        ev, evec = np.linalg.eigh(Ws.astype(np.float64))
        Wh = (evec / np.sqrt(np.clip(ev, 1e-8, None))) @ evec.T
        pc = (cent @ Wh).astype(np.float32)
        pr = (A[held][idx] @ Wh).astype(np.float32)
        d = (pr ** 2).sum(1)[:, None] - 2 * (pr @ pc.T) + (pc ** 2).sum(1)[None]
        acc += z0(-d)
        del X, cent, resid, W
    return z0(acc / len(banks))


def solved_mask(scores_by_rep):
    n = scores_by_rep[0].shape[0]
    same = np.ones(n, dtype=bool)
    for sc in scores_by_rep:
        same &= (hungarian(sc) == np.arange(n))
    return same


def main():
    xn = load_all_banks()
    print("banks ready", flush=True)
    idx = np.arange(K)
    covered = np.zeros(K, dtype=bool)
    solved_by_round = []
    combined = np.zeros((4, K, K), dtype=np.float32)
    rounds = []
    stall = 0
    for t in range(1, N_ROUNDS + 1):
        banks = [((t - 1) + j) % N_BANKS_TOTAL for j in range(BANKS_PER_ROUND)]
        lam = LAMS[(t - 1) % len(LAMS)]
        scs = [scores_for(xn, banks, idx, r, lam) for r in range(4)]
        mask = solved_mask(scs)
        new = mask & ~covered
        covered |= mask
        solved_by_round.append(set(np.where(mask)[0].tolist()))
        for r in range(4):
            combined[r] += scs[r].astype(np.float32)
        rounds.append({"round": t, "banks": banks, "lam": lam,
                       "solved": int(mask.sum()), "new": int(new.sum()),
                       "cumulative": int(covered.sum())})
        print(f"round {t}: solved {int(mask.sum())} new {int(new.sum())} "
              f"cum {int(covered.sum())}", flush=True)
        stall = stall + 1 if new.sum() == 0 else 0
        if stall >= STALL or covered.all():
            break
    union = int(covered.sum())
    comb = solved_mask([combined[r] for r in range(4)])
    jac = []
    for i in range(len(solved_by_round)):
        for j in range(i + 1, len(solved_by_round)):
            a, b = solved_by_round[i], solved_by_round[j]
            if a or b:
                jac.append(len(a & b) / len(a | b))
    report = {
        "part_a_strict_peel": {"round1_solved": 15, "round2_solved": 0,
                               "note": "refitting only on survivors stalls immediately"},
        "part_b_union_ceiling": {"rounds": len(rounds), "union_covered": union,
                                 "fraction": union / K, "detail": rounds},
        "part_c_single_combined_score": {"solved": int(comb.sum()),
                                         "fraction": float(comb.sum()) / K},
        "pairwise_jaccard_mean": float(np.mean(jac)) if jac else 0.0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "CHAIN.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("part_b_union_ceiling", "part_c_single_combined_score",
                       "pairwise_jaccard_mean")}, indent=1)[:600])


if __name__ == "__main__":
    main()
