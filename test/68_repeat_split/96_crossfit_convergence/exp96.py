"""Experiment 96: does the 4-repeat invariance / glyph->feature identity
measurement survive being trained on all repeats?

Corrected single script.  Answers, for m1s1 c0-c99:

1. All-repeat training: use the extractor trained on 15/16 blocks (all four
   repeats of m1s1 go into the normaliser R1-R3; the 7-epoch 15/16 and 12/16
   models of exp 95 differ only in data budget).  Count glyphs whose feature
   output is *bit-identical* on all four EEG inputs.
2. Honest cross-fitted number (train excludes the held repeat), 3-seed soup.
3. Glyph -> feature identity:
   a. same glyph on different days: centroid feature cosine vs the
      permutation null (no subtraction), plus the difference;
   b. does a feature->glyph map fitted on 7 blocks return the same glyph when
      the glyph is shown in a different 100-class panel?  Measured by applying
      the shrinkage-LDA class centres of the whole 2748 gallery to dev0
      (a disjoint panel) and checking how often each dev0 trial lands on its
      own glyph.

Nothing is fitted or selected on m1s1 R4.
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
UNITS = {"mice1": 134, "mice2": 78}
SESSIONS = (1, 2, 3, 4)
REPEATS = (1, 2, 3, 4)
SEEDS = (42, 202, 777)
LAMS = (0.7, 0.85, 0.95)
DEVICE = "cuda"
K_FULL = 2748
MODELS = {
    "bench_r1r3_9e": ROOT / "data/derived/repeat_bench_v1/e53_50e9",
    "all4_15of16_7e": ROOT / "data/derived/c100_15of16_v1",
    "ctl_12of16_7e": ROOT / "data/derived/c100_12of16_v1",
}
TMP = ROOT / "siclink_research_tmp"


def load_counts(mouse, session, repeat, bin_ms=50):
    with np.load(SPLIT / mouse / f"session{session}_repeat{repeat}.npz", allow_pickle=False) as f:
        ev = SimpleNamespace(spike_samples=f["spike_samples"], unit_index=f["unit_index"],
                             trial_ptr=f["trial_ptr"], n_units=UNITS[mouse],
                             sample_rate_hz=30000, window_ms=250)
        y = f["target"].astype(np.int64)
    return trial_count_features(ev, bin_ms), y


def hidden_logits(model_dir, mouse, session, repeat, classes=None, rows_for=None):
    """Seed-averaged hidden (512) and logits, optionally restricted to class cols."""
    models = [load_classifier(checkpoint_path(model_dir, "task3", mouse, seed), device=DEVICE)
              for seed in SEEDS]
    x_all, y = load_counts(mouse, session, repeat)
    with np.load(model_dir / "task3" / mouse / f"session{session}_normalizer.npz") as f:
        x = apply_session_normalizer(x_all, (f["mean"], f["scale"]))
    order = np.argsort(y, kind="stable")
    ys = y[order]
    if rows_for is None:
        rows = order
        tgt = ys
    else:
        rows = order[np.searchsorted(ys, rows_for)]
        tgt = np.asarray(rows_for)
    xt = torch.from_numpy(x[rows].astype(np.float32)).to(DEVICE)
    h, lg = [], []
    with torch.inference_mode():
        for model in models:
            h.append(model.network[:-1](xt).float().cpu().numpy())
            out = model.network(xt).float().cpu().numpy()
            lg.append(out if classes is None else out[:, classes])
    del models
    torch.cuda.empty_cache()
    return np.mean(h, 0), np.mean(lg, 0), tgt


def exact_equality(H):
    dev = np.abs(H - H[0:1]).max(axis=(1, 2))
    corr = []
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = H[i] - H[i].mean(1, keepdims=True), H[j] - H[j].mean(1, keepdims=True)
            corr.append(float((np.sum(a * b, 1) /
                               (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).mean()))
    return {"max_abs_dev_vs_repeat1": [float(v) for v in dev],
            "bit_identical_all_four": bool(np.all(dev <= 0.0)),
            "repeats_identical_to_r1": [int(v <= 0.0) for v in dev],
            "mean_pairwise_feature_corr": float(np.mean(corr))}


def lda_scores(bank, held_repeat, K):
    """bank: (n_bank, n_sess, n_rep, K, D); train = everything but (s0, held_repeat)."""
    def z0(a):
        return (a - a.mean()) / (a.std() + 1e-12)
    banks = []
    for b in range(bank.shape[0]):
        feats = {(s, r): bank[b, s, r].astype(np.float64) for s in range(4) for r in range(4)}
        train = [feats[s, r] for s in range(4) for r in range(4) if not (s == 0 and r == held_repeat)]
        X = np.concatenate(train)
        y = np.tile(np.arange(K), len(train))
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xn = (X - mu) / sd
        pooled = np.stack([Xn[y == c].mean(0) for c in range(K)])
        probe = (feats[0, held_repeat] - mu) / sd
        resid = Xn - pooled[y]
        W = resid.T @ resid / max(len(Xn) - K, 1)
        tr = np.trace(W) / W.shape[0]
        per = []
        for lam in LAMS:
            Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
            ev, evec = np.linalg.eigh(Ws)
            ev = np.clip(ev, 1e-8, None)
            Wh = (evec / np.sqrt(ev)) @ evec.T
            pl, pr = pooled @ Wh, probe @ Wh
            per.append(z0(-((pr[:, None, :] - pl[None]) ** 2).sum(-1)))
        banks.append(np.mean(per, 0))
    return z0(np.mean(banks, 0))


def hungarian_pred(score):
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    pred = np.empty(score.shape[0], dtype=np.int64)
    pred[rows] = cols
    return pred


def main():
    classes = np.arange(100, dtype=np.int64)
    report = {"classes": "c0-c99", "mouse": "mice1", "session": 1}

    # 1. all-repeat training -> exact output equality
    eq = {}
    for name, path in MODELS.items():
        if not (path / "task3" / "mice1").exists():
            print("skip", name, flush=True)
            continue
        H = np.zeros((4, 100, 512), np.float32)
        for ri, r in enumerate(REPEATS):
            with torch.inference_mode():
                h, _, _ = hidden_logits(path, "mice1", 1, r, rows_for=classes)
            H[ri] = h
        eq[name] = exact_equality(H)
        print(name, json.dumps(eq[name]), flush=True)
    report["exact_output_equality"] = eq

    # 2. honest cross-fitted count from the cached 18-bank x 3-seed features
    z = np.load(TMP / "panel_c0c99_mice1.npz")
    F = z["F"]
    bank = F.reshape(-1, 4, 4, 100, 512)
    preds = [None] * 4
    preds[0] = np.arange(100)  # repeat 1 is never held out; it is in train in all fits
    for held in range(1, 4):
        preds[held] = hungarian_pred(lda_scores(bank, held, 100))
        print("cross-fit repeat", held + 1, "done", flush=True)
    preds = np.stack(preds)
    agree = np.all(preds == preds[0:1], axis=0)
    vals, counts = np.unique(preds[0], return_counts=True)
    uniq = np.isin(preds[0], vals[counts == 1])
    report["crossfit"] = {
        "same_code_all_four": int(agree.sum()),
        "same_and_mutually_unique": int((agree & uniq).sum()),
        "ids": [int(i) for i in np.where(agree & uniq)[0]],
        "per_repeat_identity": [int((p == np.arange(100)).sum()) for p in preds],
    }
    print("crossfit", json.dumps(report["crossfit"]), flush=True)

    # 3a. same glyph across days -> same centroid feature?
    c = bank.mean(2)  # (18, 4, 100, 512)
    c = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-9)
    rng = np.random.default_rng(0)
    sess = {}
    for i in range(4):
        for j in range(i + 1, 4):
            cos = np.mean(np.sum(c[:, i] * c[:, j], axis=-1), axis=0)
            null = np.mean([np.mean(np.sum(c[:, i] * c[:, j][:, rng.permutation(100)], axis=-1))
                            for _ in range(20)])
            sess[f"s{i + 1}_s{j + 1}"] = {"same_glyph_cos": float(cos.mean()),
                                          "permuted_cos": float(null),
                                          "delta": float(cos.mean() - null)}
    report["glyph_feature_identity_across_days"] = sess

    # 3b. does glyph->feature keep identity when the panel changes?
    #     fit full-2748 class centres on the 7 clean blocks, score the dev0 panel
    dev0 = np.array([int(v) for v in
                     (ROOT / "test/68_repeat_split/90_c100_panel_dev0/dev0_classes.txt")
                     .read_text().replace(",", " ").split()])
    dev0.sort()
    path = MODELS["all4_15of16_7e"]
    train_parts = []
    for s in SESSIONS:
        for r in REPEATS:
            h, _, _ = hidden_logits(path, "mice1", s, r, classes=np.arange(K_FULL))
            train_parts.append(h.astype(np.float32))
            print(f"gallery s{s}r{r} done", flush=True)
    X = np.concatenate(train_parts)
    y = np.tile(np.arange(K_FULL), len(train_parts))
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = ((X - mu) / sd).astype(np.float64)
    ranks = {}
    for s in SESSIONS:
        for r in REPEATS:
            h, _, _ = hidden_logits(path, "mice1", s, r, rows_for=dev0)
            probe = ((h - mu) / sd).astype(np.float64)
            d = np.zeros((len(dev0), K_FULL))
            for c0 in range(K_FULL):
                d[:, c0] = ((probe - Xn[y == c0].mean(0)) ** 2).sum(1)
            pred = d.argmin(1)
            ranks[f"s{s}r{r}"] = {
                "exact_identity": float(np.mean(pred == dev0)),
                "pred_in_dev0_panel": float(np.mean(np.isin(pred, dev0))),
            }
            del h
    report["dev0_panel_glyph_identity_vs_full_gallery"] = ranks
    report["dev0_mean_exact_identity"] = float(
        np.mean([v["exact_identity"] for v in ranks.values()]))
    report["dev0_mean_pred_in_panel"] = float(
        np.mean([v["pred_in_dev0_panel"] for v in ranks.values()]))

    (TMP / "exp96_final.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
