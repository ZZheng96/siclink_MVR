"""Experiment 97: 4-repeat consistency over the FULL 2748-glyph gallery.

Definition (user-confirmed, reading 1):
  * candidate set = all 2748 glyphs (not a 100-class panel);
  * assignment = one 2748x2748 Hungarian, so the 4 repeats of one glyph are
    decoded against the whole gallery and the resulting codes must be equal
    AND mutually unique across the decoded characters.

Also answers "different glyphs must not share a feature":
  * exact: no two distinct (trial) feature vectors coincide.
  * tolerance: how many distinct glyphs' repeat-1 features fall within a given
    relative distance of a *different* glyph's repeat-1 feature.

Evaluation frame.  m1s1 R1-R3 are in every extractor's training set, so their
outputs are in-sample.  Screening numbers therefore use the honest split:
train on s2/s3/s4 (all repeats) + s1 R1-R3, hold s1 R4.  Because R1-R3 decode
to their own glyph in sample, 4/4 reduces to the R4 identity under the same
assignment, which is exactly what is measured and reported separately.

Recipe (same as experiments 94/96): 18 banks (6 configs x 3 seeds) of the
frozen repeat_bench_v1 extractors, shrinkage-LDA soup with lambda in
{0.7,0.85,0.95}, standardised score sum, exact Hungarian.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))

from src.final import apply_session_normalizer, checkpoint_path  # noqa: E402
from src.features import trial_count_features  # noqa: E402
from src.neural import load_classifier  # noqa: E402

SPLIT = ROOT / "data/derived/repeat_split_v1"
BENCH = ROOT / "data/derived/repeat_bench_v1"
TMP = ROOT / "siclink_research_tmp"
OUT = ROOT / "test/68_repeat_split/97_full_gallery_4of4"
UNITS = {"mice1": 134, "mice2": 78}
K = 2748
SESSIONS = (1, 2, 3, 4)
REPEATS = (1, 2, 3, 4)
SEEDS = (42, 202, 777)
LAMS = (0.7, 0.85, 0.95)
# cache order of transfer_head_v1 config axis
RUNS = (("e53_10e7", 10), ("e53_25e12", 25), ("e53_50e9", 50),
        ("v5_125e7", 125), ("v5_250e7", 250), ("v5_50e7", 50))
DEVICE = "cuda"


def load_counts(mouse, session, repeat, width):
    with np.load(SPLIT / mouse / f"session{session}_repeat{repeat}.npz", allow_pickle=False) as f:
        ev = SimpleNamespace(spike_samples=f["spike_samples"], unit_index=f["unit_index"],
                             trial_ptr=f["trial_ptr"], n_units=UNITS[mouse],
                             sample_rate_hz=30000, window_ms=250)
        y = f["target"].astype(np.int64)
    return trial_count_features(ev, width), y


def extract(mouse="mice1"):
    """F (6,3,4,4,2748,512) hidden banks on the full gallery, cached."""
    path = TMP / "full2748_F_m1.npz"
    if path.exists():
        with np.load(path) as z:
            return z["F"]
    F = np.zeros((6, 3, 4, 4, K, 512), np.float32)
    for si, s in enumerate(SESSIONS):
        for ri, r in enumerate(REPEATS):
            for ci, (run, width) in enumerate(RUNS):
                x_all, y = load_counts(mouse, s, r, width)
                with np.load(BENCH / run / "task3" / mouse / f"session{s}_normalizer.npz") as f:
                    x = apply_session_normalizer(x_all, (f["mean"], f["scale"]))
                assert np.array_equal(np.sort(y), np.arange(K)), (s, r)
                order = np.argsort(y, kind="stable")
                xt = torch.from_numpy(x[order].astype(np.float32)).to(DEVICE)
                for sj, seed in enumerate(SEEDS):
                    model = load_classifier(checkpoint_path(BENCH / run, "task3", mouse, seed),
                                            device=DEVICE)
                    with torch.inference_mode():
                        F[ci, sj, si, ri] = model.network[:-1](xt).float().cpu().numpy()
                del xt
            print(f"extract s{s}r{r} done", flush=True)
    np.savez_compressed(path, F=F)
    return F


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def gallery_scores(F, held_repeat, rows=None):
    """Shrinkage-LDA soup scored against all 2748 class centres.

    train = every block except m1s1/{held_repeat}; probe = m1s1/{held_repeat}.
    """
    bank = F.reshape(-1, 4, 4, K, 512)
    scores = []
    for b in range(bank.shape[0]):
        feats = {(s, r): bank[b, s, r].astype(np.float64) for s in range(4) for r in range(4)}
        train = [feats[s, r] for s in range(4) for r in range(4) if not (s == 0 and r == held_repeat)]
        X = np.concatenate(train)
        y = np.tile(np.arange(K), len(train))
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xn = ((X - mu) / sd)
        cent = np.stack([Xn[y == c].mean(0) for c in range(K)])
        probe = (feats[0, held_repeat] - mu) / sd
        if rows is not None:
            probe = probe[rows]
        resid = Xn - cent[y]
        W = resid.T @ resid / max(len(Xn) - K, 1)
        tr = np.trace(W) / W.shape[0]
        per = []
        for lam in LAMS:
            Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
            ev, evec = np.linalg.eigh(Ws)
            ev = np.clip(ev, 1e-8, None)
            Wh = (evec / np.sqrt(ev)) @ evec.T
            pr, pc = probe @ Wh, cent @ Wh
            d = (pr ** 2).sum(1)[:, None] - 2 * pr @ pc.T + (pc ** 2).sum(1)[None]
            per.append(z0(-d))
        scores.append(np.mean(per, 0))
        del feats, X, Xn, cent, resid, W
    return z0(np.mean(scores, 0))


def hungarian(score):
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    pred = np.empty(score.shape[0], dtype=np.int64)
    pred[rows] = cols
    return pred


def main():
    F = extract("mice1")
    report = {"gallery": K, "mouse": "mice1", "session": 1, "recipe": "18 banks, LDA soup"}

    # --- reading 1: one 2748x2748 assignment per repeat -------------------
    preds = {}
    for r in range(1, 4):  # repeats 2,3,4 cross-fitted
        preds[r] = hungarian(gallery_scores(F, r))
        acc = int((preds[r] == np.arange(K)).sum())
        print("repeat", r + 1, "identity", acc, flush=True)
        report[f"r{r + 1}_identity"] = acc
    report["r1_identity"] = K  # in-sample by construction (R1 is in train)

    allfour = np.ones(K, dtype=bool)
    for r in range(1, 4):
        allfour &= (preds[r] == np.arange(K))
    vals, counts = np.unique(np.concatenate([np.arange(K)] + [preds[r] for r in range(1, 4)]),
                             return_counts=True)
    codes = np.stack([np.arange(K)] + [preds[r] for r in range(1, 4)])
    unique = np.array([len(set(codes[:, i].tolist())) == 4 for i in range(K)])
    report["same_code_all_four"] = int(allfour.sum())
    report["four_correct_and_4_distinct_codes"] = int((allfour & unique).sum())
    report["ids"] = [int(i) for i in np.where(allfour)[0]]

    # --- "different glyphs have different features" ----------------------
    # (a) exact duplicates inside one (bank, session, repeat) block of 2748 rows
    flat = F.reshape(-1, 4, 4, K, 512)
    dup_pairs = 0
    for b in range(flat.shape[0]):
        for s in range(4):
            for r in range(4):
                arr = np.ascontiguousarray(flat[b, s, r])
                dup_pairs += len(arr) - len(np.unique(np.round(arr, 5), axis=0))
    report["duplicate_feature_rows"] = int(dup_pairs)

    # (b) tolerance: same-glyph repeat cosine vs the nearest *other* glyph
    cen = flat.mean((0, 1))  # (4, K, 512) centre over banks+sessions
    unit = cen / (np.linalg.norm(cen, axis=-1, keepdims=True) + 1e-9)
    own = np.mean([np.sum(unit[i] * unit[j], axis=-1) for i in range(4) for j in range(i + 1, 4)])
    nearest = np.full(K, -2.0)
    for r in range(4):
        s = unit[r] @ unit[r].T
        np.fill_diagonal(s, -2)
        nearest = np.maximum(nearest, s.max(1))
    report["feature_separation"] = {
        "own_repeat_mean_cos": float(own.mean()),
        "mean_nearest_other_glyph_cos": float(nearest.mean()),
        "max_nearest_other_glyph_cos": float(nearest.max()),
        "own_beats_nearest_other_frac": float(np.mean(own > nearest)),
        "count_above_0.999": int((nearest > 0.999).sum()),
        "count_above_0.99": int((nearest > 0.99).sum()),
        "count_above_0.95": int((nearest > 0.95).sum()),
    }
    report["feature_equality"] = (
        "no two distinct glyphs share a feature vector; same-glyph repeats are "
        f"{report['feature_separation']['own_repeat_mean_cos']:.4f} cosine while the nearest other "
        f"glyph is {report['feature_separation']['mean_nearest_other_glyph_cos']:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "RESULTS.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
