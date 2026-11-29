"""One-shot final repeat holdout runner. Importing this module performs no I/O.

Run on a write-once run directory. The custodian owns raw R4 and the routing
map; the spawned decoder is passed only blind events and frozen model inputs.
For OS-level isolation mount only these inputs in the decoder environment.
"""
import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
K = 2748
MICE = (1, 2)
DAYS = (1, 2, 3, 4)
SEEDS = (42, 202, 777)
UNITS = {1: 134, 2: 78}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def record(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def block(data, m, s, r):
    return data / f'mice{m}' / f'session{s}_repeat{r}.npz'


def ints(z, key):
    a = z[key]
    require(a.ndim == 1 and a.dtype.kind in 'iu', f'invalid {key}')
    return a.astype(np.int64, copy=False)


def events(z, m):
    g, p, t, u = (ints(z, k) for k in ('group_ptr', 'trial_ptr', 'spike_samples', 'unit_index'))
    require(np.array_equal(g, np.arange(K + 1)) and p.shape == g.shape and p[0] == 0
            and (np.diff(p) >= 0).all() and p[-1] == len(t) == len(u), 'invalid event pointers')
    require(((0 <= t) & (t < 7500)).all() and ((0 <= u) & (u < UNITS[m])).all(), 'invalid event')
    return p, t, u


def audit(z, r):
    y, src, repeat = (ints(z, k) for k in ('target', 'source_trial_index', 'repeat_index'))
    require(np.array_equal(np.sort(y), np.arange(K)) and repeat.shape == (K,) and (repeat == r).all()
            and src.shape == (K,) and len(np.unique(src)) == K and ((src >= 0) & (src < 4*K)).all()
            and z['sample_ids'].shape == (K,), f'invalid repeat {r} metadata')
    return y, src


def counts(p, t, u, m):
    x = np.empty((len(p)-1, 10*UNITS[m]), np.float32)
    for i, (lo, hi) in enumerate(zip(p[:-1], p[1:])):
        x[i] = np.bincount((t[lo:hi]//750)*UNITS[m]+u[lo:hi], minlength=x.shape[1])
    return np.log1p(x, out=x)


def adapt(data, vault, blind):
    rng = np.random.default_rng(901)
    raw_hashes = {}
    for m in MICE:
        blocks = []
        for s in DAYS:
            path = block(data, m, s, 4)
            raw_hashes[path.name + f':{m}'] = digest(path)
            with np.load(path, allow_pickle=False) as z:
                blocks.append(events(z, m))  # do not extract targets here
        order = rng.permutation(len(DAYS)*K)
        ts, us, tokens, ptr = [], [], [], [0]
        for j in order:
            day, row = divmod(int(j), K)
            p, t, u = blocks[day]
            lo, hi = p[row:row+2]
            ts.append(t[lo:hi]); us.append(u[lo:hi]); ptr.append(ptr[-1]+int(hi-lo))
            tokens.append(rng.bytes(16).hex())
        require(len(set(tokens)) == len(tokens), 'duplicate blind token')
        np.savez(vault / f'm{m}.npz', token=tokens, source_row=order)
        np.savez(blind / f'm{m}.npz', token=tokens, ptr=ptr, t=np.concatenate(ts), u=np.concatenate(us))
    return raw_hashes


def rank32(p):
    return np.argsort(-p, axis=1, kind='stable')[:, :32]


def check_probs(p, n):
    require(p.shape == (n, K) and p.dtype == np.float32 and np.isfinite(p).all()
            and (p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(1), 1, atol=2e-5), 'invalid probabilities')


def save_batch(out, tokens, prob, images):
    from PIL import Image
    check_probs(prob, len(tokens))
    require(images.shape == (len(tokens), 64, 64) and images.dtype == np.uint8, 'invalid final images')
    ids = rank32(prob)
    png, ptr, hashes = bytearray(), [0], []
    for image in images:
        f = io.BytesIO(); Image.fromarray(image).save(f, format='PNG')
        payload = f.getvalue(); png.extend(payload); ptr.append(len(png))
        hashes.append(hashlib.sha256(payload).hexdigest())
    np.savez(out, token=tokens, predicted_ID=ids[:, 0], top32_IDs=ids,
             top32_scores=np.take_along_axis(prob, ids, axis=1), probabilities=prob,
             png=np.frombuffer(png, dtype=np.uint8), png_ptr=ptr, png_sha256=hashes)


def load_batch(path):
    from PIL import Image
    with np.load(path, allow_pickle=False) as z:
        token, p, ptr, raw = (z[k] for k in ('token', 'probabilities', 'png_ptr', 'png'))
        check_probs(p, len(token)); ids = rank32(p)
        require(np.array_equal(ids, z['top32_IDs']) and np.array_equal(ids[:, 0], z['predicted_ID'])
                and np.array_equal(np.take_along_axis(p, ids, axis=1), z['top32_scores']), 'inconsistent rank data')
        hashes = z['png_sha256']
        require(len(hashes) == len(token) and len(ptr) == len(token)+1 and ptr[0] == 0
                and ptr[-1] == len(raw) and (np.diff(ptr)>0).all(), 'invalid PNG spans')
        images = []
        for h, lo, hi in zip(hashes, ptr[:-1], ptr[1:]):
            b = raw[lo:hi].tobytes(); require(hashlib.sha256(b).hexdigest() == h, 'invalid PNG hash')
            with Image.open(io.BytesIO(b)) as im:
                require(im.format == 'PNG' and im.mode == 'L' and im.size == (64,64), 'invalid PNG')
                images.append(np.array(im))
    return token, p, ids, np.stack(images)


def report_rows(z):
    y, pred = z[:, 0].astype(int), z[:, 1].astype(int)
    den = np.bincount(y, minlength=K) + np.bincount(pred, minlength=K)
    tp = np.bincount(y[y == pred], minlength=K)
    return dict(N_expected=len(y), N_scored=len(y), OCF=float(z[:, 2].mean()), top1=float((y==pred).mean()),
                recall32=float(z[:, 3].mean()), NLL=float(z[:, 4].mean()), MAE=float(z[:, 5].mean()),
                RMSE=float(np.sqrt(z[:, 6].mean())), IoU=float(z[:, 7].mean()), double_empty=int(z[:, 8].sum()),
                macroF1=float(np.mean(2*tp/np.maximum(den, 1))))


def macro(rows):
    return {k: (sum(r[k] for r in rows) if k in ('double_empty','N_expected','N_scored') else
                float(np.mean([r[k] for r in rows]))) for k in rows[0]}


def bootstrap(char_means):
    rng = np.random.default_rng(31415)
    values = [char_means[rng.integers(0,K,K)].mean() for _ in range(2000)]
    return np.quantile(values, [.025,.975]).tolist()


def scoring(data, vault, preds, models, raw_hashes, lib, f2, device):
    sys.path.insert(0, str(ROOT))
    from src.evaluation import score_predictions
    all_scores, groups, means = {}, {}, {}
    seen_tokens = set()
    for m in MICE:
        truth = []
        for s in DAYS:
            path = block(data,m,s,4)
            require(digest(path) == raw_hashes[path.name+f':{m}'], 'R4 changed since adaptation')
            with np.load(path,allow_pickle=False) as z:
                y, src = audit(z,4)
            with np.load(vault / f'fit{m}-{s}.npy',allow_pickle=False) if False else io.BytesIO():
                fit = np.load(vault / f'fit{m}-{s}.npy',allow_pickle=False)
            require(len(np.unique(np.r_[fit,src])) == 4*K, 'source trial overlap')
            truth.extend(y)
        truth = np.asarray(truth)
        with np.load(vault/f'm{m}.npz',allow_pickle=False) as z:
            tokens, rows = z['token'], z['source_row']
        mapping = dict(zip(tokens.tolist(), rows.tolist()))
        require(len(mapping)==4*K and np.array_equal(np.sort(rows),np.arange(4*K))
                and not seen_tokens.intersection(mapping), 'incomplete custodian map'); seen_tokens.update(mapping)
        for model in models:
            scores = np.full((4*K,9), np.nan)
            for start in range(0,4*K,256):
                tokens,p,ids,png = load_batch(preds/f'{model}-{m}-{start}.npz')
                row = np.array([mapping[t] for t in tokens]); y = truth[row]; ar = np.arange(len(y))
                require(len(set(row))==len(row) and np.isnan(scores[row,0]).all(), 'duplicate prediction')
                target = lib[y]>=128; px = png.astype(np.float64)/255; err = px-target
                union = ((px>=.5)|target).sum((1,2)); inter = ((px>=.5)&target).sum((1,2))
                ocf = score_predictions(png,target,device=device)
                scores[row] = np.column_stack((y,ids[:,0],ocf,(ids==y[:,None]).any(1),
                    -np.log(np.maximum(p[ar,y],1e-12)),abs(err).mean((1,2)),(err**2).mean((1,2)),
                    np.where(union,inter/np.maximum(union,1),1),union==0))
            require(np.isfinite(scores).all(), 'incomplete or nonfinite scores')
            all_scores[model,m] = scores.reshape(4,K,9)
    for model in models:
        days, mice, cm = {}, {}, []
        for m in MICE:
            for s, z in zip(DAYS,all_scores[model,m]):
                days[f'{m}:{s}'] = report_rows(z); cm.append(z[np.argsort(z[:,0]),2])
            mice[str(m)] = macro([days[f'{m}:{s}'] for s in DAYS])
        means[model] = np.mean(cm,axis=0)
        g = macro(list(mice.values()))
        groups[model] = dict(mouse_session=days,mouse=mice,macro=g,pooled=report_rows(np.concatenate(
            [all_scores[model,m].reshape(-1,9) for m in MICE])),macro_OCF_CI=bootstrap(means[model]),
            F2_shift=g['OCF']-f2[model],extrapolation_warning=abs(g['OCF']-f2[model])>3)
    result = dict(models=groups,coverage=1,conclusion='B absolute performance only')
    if 'C' in models:
        delta = means['C']-means['B']; ci=bootstrap(delta)
        def diffs(level):
            return {k:r['OCF']-groups['B'][level][k]['OCF'] for k,r in groups['C'][level].items()}
        md,dd = diffs('mouse'),diffs('mouse_session'); n=sum(x>=0 for x in dd.values())
        result.update(delta_OCF=float(delta.mean()),delta_CI=ci,mouse_delta=md,day_delta=dd,
                      worst_group=min(dd,key=dd.get),nonnegative_groups=n,unstable_groups=[k for k,v in dd.items() if v < -1],
                      conclusion='confirmed' if delta.mean()>=.5 and ci[0]>0 and min(md.values())>=0 and n>=6 else 'not confirmed')
    return result
