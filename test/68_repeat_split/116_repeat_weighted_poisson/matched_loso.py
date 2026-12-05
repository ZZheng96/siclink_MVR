"""Locked exp116 LOSO: public train only, no session adaptation."""
import json
import numpy as np
from matched_s1_extra import (ARMS, IDS, K, OUT, ROOT, SAMPLE, SEED, SUB,
                              linear_sum_assignment, load_counts, score_predictions, summarize, torch)


def evaluate(mouse, images, device, draws):
    raw, bin_counts = load_counts(mouse)
    blocks = [bin_counts(v, 25).astype(np.float64) for v in raw]
    assert len(blocks) == 16 and all(v.shape[0] == K for v in blocks)
    sessions, means = [], []
    for held in range(4):
        train = [s for s in range(4) if s != held]
        sums, iccs = [], []
        for s in train:
            fit = np.stack(blocks[4*s:4*s+4])
            between = 4 * fit.mean(0).var(0, ddof=1)
            within = fit.var(0, ddof=1).mean(0)
            iccs.append(np.clip((between-within)/np.maximum(between+3*within, 1e-12), 0, 1))
            sums.append(fit.sum(0))
        lam = (sum(sums) + 0.5) / 12
        icc = np.mean(iccs, axis=0)
        w = 0.5 + 0.5 * icc / max(icc.mean(), 1e-12)
        repeats = []
        for b in range(4):
            rng = np.random.default_rng(11500+b)
            rows, cols = rng.permutation(K), rng.permutation(K)
            x, templates = blocks[4*held+b][rows], lam[cols]
            loglam = np.log(templates).T
            record = {}
            for arm in ARMS:
                if arm != 'icc_profile':
                    weight = np.ones_like(w) if arm == 'fixed' else w
                    dot, total = (x*weight) @ loglam, templates @ weight
                    score = dot - total
                else:
                    score = dot - (x @ w)[:, None] * np.log(total)
                rr, cc = linear_sum_assignment(score, maximize=True)
                pred = np.empty_like(IDS)
                pred[rows[rr]] = cols[cc]
                assert np.array_equal(np.sort(pred), IDS)
                v = np.asarray(score_predictions(images[pred[SAMPLE]], images[SAMPLE], device=device, batch_size=16), dtype=float)
                assert v.shape == SAMPLE.shape and np.isfinite(v).all()
                record[arm] = dict(ocf=float(v.mean()), correct_all=int((pred == IDS).sum()), paired_ocf=v.tolist())
            repeats.append(record)
        values = np.array([[r[a]['paired_ocf'] for r in repeats] for a in ARMS]).mean(1)
        means.append(values)
        sessions.append(dict(test=held+1, train=[s+1 for s in train], repeats=repeats, summary=summarize(values, draws)))
        print(mouse, held+1, values.mean(1).round(5), flush=True)
    return sessions, np.mean(means, axis=0)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    images = np.load(ROOT/'test/.cache/shared_preprocessing_v1/pictures.npy') >= 128
    reference = json.loads((OUT/'matched_s1_extra_results.json').read_text())
    assert images.shape == (K,64,64) and SAMPLE.tolist() == reference['ocf_ids']
    draws = np.random.default_rng(1161).integers(len(SAMPLE), size=(5000,len(SAMPLE)))
    report = dict(protocol='Public train LOSO; 25 ms counts; (sum of 12 training blocks + 0.5)/12; ICC(1,1) by feature within each of 3 train sessions using 4 repeats, clip then average then exp116 weight. All 2748 candidates assigned per repeat before scoring locked 512 glyphs. No exploratory arm.', interval=reference['interval'], sample_seed=SEED, ocf_ids=SAMPLE.tolist(), device=device, sessions={}, summary={})
    means = []
    for m in ('mice1','mice2'):
        report['sessions'][m], values = evaluate(m, images, device, draws)
        report['summary'][m] = summarize(values, draws)
        means.append(values)
    report['summary']['two_mouse_mean'] = summarize(np.mean(means,axis=0), draws)
    (OUT/'matched_loso_results.json').write_text(json.dumps(report, allow_nan=False)+'\n',encoding='utf-8')
