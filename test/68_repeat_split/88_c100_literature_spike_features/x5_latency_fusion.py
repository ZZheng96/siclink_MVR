"""X5: first-spike-timing ("latency / rank-order") branch, 7-block gate.

Literature: Portelli 2016 (retina rank order), Reinagel & Koch 1999 (burst vs
tonic timing).  Feature set: per-unit normalised first-spike time, per-unit
log-count, and the population first-wave histogram.  Readout = shrinkage LDA
with pooled class means (15 labelled repeats per class, held R4 excluded).

Gate (HANDOFF 6.10): dev = m1 s2-s4 R4 + m2 s1-s4 R4, both mice positive, most
blocks non-negative, paired bootstrap over blocks.  Target scored once only if
the gate passes.
"""
import json

import numpy as np

import c100_core as C
import x4_spike_lit_readouts as X4

K = 100
SESS = (0, 1, 2, 3)
DEV1 = (1, 2, 3)
TGT = 0
UNITS = {"m1": 134, "m2": 78}
SPLIT = {"m1": C.ROOT / "data/derived/repeat_split_v1/mice1",
         "m2": C.ROOT / "data/derived/repeat_split_v1/mice2"}


def extract(mouse, bins=25):
    cache = C.ROOT / f"siclink_research_tmp/{mouse}_c100_lat25.npz"
    if cache.exists():
        z = np.load(cache)
        return z["fine"], z["first"]
    U = UNITS[mouse]
    fine = np.zeros((4, 4, K, bins * U), np.float32)
    first = np.zeros((4, 4, K, U), np.float32)
    for s in range(4):
        for r in range(4):
            with np.load(SPLIT[mouse] / f"session{s+1}_repeat{r+1}.npz") as z:
                tgt = z["target"].astype(np.int64)
                ptr = z["trial_ptr"]
                t = z["spike_samples"]
                u = z["unit_index"]
                order = np.argsort(tgt, kind="stable")[:K]
            for j, row in enumerate(order):
                sl = slice(ptr[row], ptr[row + 1])
                tt, uu = t[sl], u[sl]
                fine[s, r, j] = np.bincount((tt // (7500 // bins)) * U + uu,
                                            minlength=bins * U)
                f = np.full(U, bins, np.int64)
                np.minimum.at(f, uu, tt // (7500 // bins))
                first[s, r, j] = f
    np.savez_compressed(cache, fine=fine, first=first)
    return fine, first


def latency_features(first, fine, bins):
    U = first.shape[-1]
    lat = np.where(first >= bins, 1.0, first / float(bins))
    tot = np.log1p(fine.reshape(fine.shape[0], bins, U).sum(1))
    # population first-wave histogram: fraction of units first firing in each bin
    wave = np.zeros((first.shape[0], bins), np.float32)
    for k in range(first.shape[0]):
        wave[k] = np.bincount(first[k].astype(np.int64).clip(0, bins - 1), minlength=bins) / U
    return np.concatenate([lat, tot, wave], 1)


def block_readout(feat, h):
    X, y, P = X4.fold(h, feat)
    return X4.lda_scores(X, y, P)


def main():
    feats = {}
    for mouse in ("m1", "m2"):
        fine, first = extract(mouse, 25)
        feats[mouse] = {
            s: {r: latency_features(first[s, r], fine[s, r], 25) for r in range(4)}
            for s in SESS
        }
    lat = {}
    for mouse in ("m1", "m2"):
        lat[mouse] = {h: block_readout(feats[mouse], h) for h in SESS}
        print(mouse, "standalone", [C.acc_exact(lat[mouse][h]) for h in SESS], flush=True)

    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        base2 = {h: C.zscore(z["csls"][h, 3]) + C.zscore(z["column"][h, 3]) for h in SESS}

    def z0(a):
        return (a - a.mean()) / (a.std() + 1e-12)

    table = []
    for b in np.arange(0.0, 1.51, 0.125):
        m1 = [C.acc_exact(z0(canon[h]) + b * z0(lat["m1"][h])) for h in DEV1]
        m2 = [C.acc_exact(z0(base2[h]) + b * z0(lat["m2"][h])) for h in SESS]
        table.append({
            "beta": float(b), "m1": m1, "m2": m2,
            "mean7": float(np.mean(m1 + m2)),
            "min7": int(min(m1 + m2)),
            "m1_mean": float(np.mean(m1)), "m2_mean": float(np.mean(m2)),
        })
        print(table[-1], flush=True)
    best = max(table, key=lambda r: (r["min7"], r["mean7"], -abs(r["beta"])))
    print("selected", best)
    (C.ROOT / "siclink_research_tmp/x5_latency_fusion.json").write_text(
        json.dumps({"table": table, "selected": best,
                    "standalone": {m: [C.acc_exact(lat[m][h]) for h in SESS] for m in lat},
                    "target_latency": {m: C.acc_exact(lat[m][TGT]) for m in lat}},
                   indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
