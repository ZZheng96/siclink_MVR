"""Shared core for the fixed c100 protocol (m1s1 R4 target).

Replicates the canonical experiment-86 scorer so that every new experiment can
be scored on the same 3 clean m1 dev blocks (s2-s4 R4) and, only once at the
end, on the target block (s1 R4).  Nothing here selects anything on the target
block.

Conventions
-----------
Every score matrix is (K=100, K=100): rows are R4 trials sorted by target class
ID (row i == class i), columns are the 100 candidate classes c0-c99.
Target score = rows 0..99 of m1 session1 R4.
Dev blocks   = m1 session2/3/4 R4 (indices 1,2,3 of the 4-session axis).
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(r"D:/WORK/siclink")
HERE = ROOT / "test/68_repeat_split/86_transfer_head_soup"
CACHE = ROOT / "data/derived/transfer_head_v1"
K = 100
TARGET_SESSION = 0
DEV_SESSIONS = (1, 2, 3)

_base = np.load(HERE / "base_scores.npz")
_logit = np.load(HERE / "config_logits.npz")
_lin_all = np.load(HERE / "transfer_linear_allm1_scores.npz")
_lin_m1 = np.load(HERE / "transfer_linear_m1only_scores.npz")
_mlp_all = np.load(HERE / "transfer_mlp_allm1_scores.npz")
VARIANTS = json.loads((HERE / "base_variant_soup.json").read_text(encoding="utf-8"))[
    "selected_variants"
]
# frozen weights from RESULTS.json (selected on m1 dev only)
_RES = json.loads((HERE / "RESULTS.json").read_text(encoding="utf-8"))
WM = float(_RES["selected_weights"]["linear_m1only"])
WN = float(_RES["selected_weights"]["mlp_allm1"])


def zscore(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=0, keepdims=True)) / np.maximum(a.std(axis=0, keepdims=True), 1e-9)


def row_z(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=1, keepdims=True)) / np.maximum(a.std(axis=1, keepdims=True), 1e-9)


def base_score(session, repeat, b0, b4, bm):
    return (
        zscore(_base["csls"][session, repeat])
        + zscore(_base["column"][session, repeat])
        + b0 * zscore(_logit["c0"][session, repeat])
        + b4 * zscore(_logit["c4"][session, repeat])
        + bm * zscore(_logit["mean6"][session, repeat])
    )


def linear_soup(session, repeat, head_scores):
    mats = []
    for v in VARIANTS:
        mats.append(
            np.mean(
                [
                    base_score(session, repeat, v["b0"], v["b4"], v["bm"]) + w * head_scores
                    for w in v["weight_soup"]
                ],
                axis=0,
            )
        )
    return np.mean(mats, axis=0)


def canonical_block_score(session, repeat):
    """Experiment-86 canonical score for m1 session `session`, repeat `repeat`."""
    if session == TARGET_SESSION:
        d = linear_soup(0, repeat, _lin_all["TGT"][repeat])
        m = _lin_m1["TGT"][repeat]
        n = _mlp_all["TGT"][repeat]
    else:
        d = linear_soup(session, repeat, _lin_all["R4"][session, repeat])
        m = _lin_m1["R4"][session, repeat]
        n = _mlp_all["R4"][session, repeat]
    return zscore(zscore(d) + WM * zscore(m) + WN * zscore(n))


def hungarian(score):
    r, c = linear_sum_assignment(-np.asarray(score, dtype=np.float64))
    pred = np.empty(len(r), np.int64)
    pred[r] = c
    return pred


def acc_exact(score):
    return int((hungarian(score) == np.arange(K)).sum())


def acc_robust(score, draws=20, seed=0, eps=1e-3):
    """Assignment-frequency Hungarian under scale-relative Gaussian jitter."""
    s = np.asarray(score, dtype=np.float64)
    scale = float(s.std()) or 1.0
    rng = np.random.default_rng(seed)
    freq = np.zeros((K, K))
    for _ in range(draws):
        rows, cols = linear_sum_assignment(-(s + eps * scale * rng.standard_normal((K, K))))
        freq[rows, cols] += 1.0
    return int((hungarian(freq) == np.arange(K)).sum())


def evaluate(score_by_block, draws=20, tag=""):
    """score_by_block: dict session -> (100,100) score.  Returns dev/target table."""
    out = {"dev": [], "target": None, "tag": tag}
    for s in DEV_SESSIONS:
        out["dev"].append(
            {
                "session": s,
                "exact": acc_exact(score_by_block[s]),
                "robust": acc_robust(score_by_block[s], draws=draws, seed=1000 + s),
            }
        )
    if TARGET_SESSION in score_by_block:
        out["target"] = {
            "exact": acc_exact(score_by_block[TARGET_SESSION]),
            "robust": acc_robust(score_by_block[TARGET_SESSION], draws=max(draws, 100), seed=77),
        }
    vals = [d["robust"] for d in out["dev"]]
    out["dev_mean"] = float(np.mean(vals))
    out["dev_min"] = int(min(vals))
    return out


def hidden(mouse="m1"):
    """(6 configs, 3 seeds, 4 sessions, 4 repeats, 100 rows, 512) hidden features."""
    with np.load(CACHE / f"{mouse}_hidden.npz") as z:
        return z["F"], z["logits"]


def cached_banks():
    """18 banks of hidden features / logits for m1, shape (18,4,4,100,512|100)."""
    F, L = hidden("m1")
    return F.reshape(18, *F.shape[2:]), L.reshape(18, *L.shape[2:])
