"""Ceiling of label-free readout selection on the 21 frozen readouts.

For every trial we keep the top1 of each readout, how many readouts agree on it,
and the csls row-z at that candidate.  Then:
  * oracle union (best-of-21) = selector upper bound;
  * oracle restricted to candidates with agreement >= k;
  * a label-free max-vote selector (tie-break by csls z).
Nothing uses truth except the scoring of already-made predictions.
"""
import sys
import time

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
CACHE = R.HERE.parents[1] / 'siclink_research_tmp' / 'vote_cache'
CACHE.mkdir(parents=True, exist_ok=True)


def collect(r, out, banks):
    path = CACHE / f'votes_r{r}.npz'
    if path.exists():
        return dict(np.load(path))
    data = {'top': [], 'cz': [], 'y': [], 'base': []}
    models = {m: R.prepare(out, r, banks, m, skip_train=(r == 3)) for m in B.MICE}
    for m in B.MICE:
        wg, norm, fits, wave = models[m]
        for s in B.SESSIONS:
            sc = R.build_scores(out, m, s, r, banks, wg, norm, fits, wave)
            stack = np.stack([sc[k].argmax(1) for k in R.NAMES]).astype(np.int16).T   # (K,21)
            cz = np.take_along_axis(R.rowz(sc['csls']), stack.astype(np.int64), 1).astype(np.float16)
            data['top'].append(stack)
            data['cz'].append(cz)
            data['y'].append(F.labels(m, s, r).astype(np.int16))
            data['base'].append(sc['csls'].argmax(1).astype(np.int16))
            del sc
            print(f'  votes R{r} {m} s{s}', flush=True)
    out = {k: np.stack(v) for k, v in data.items()}
    np.savez(path, **out)
    return out


def report(r, data):
    top = data['top'].reshape(-1, data['top'].shape[-1])
    cz = data['cz'].reshape(-1, data['cz'].shape[-1])
    y = data['y'].reshape(-1)
    base = data['base'].reshape(-1)
    n = len(y)
    K = B.K
    print(f'--- R{r} ({len(data["y"])} blocks x {top.shape[0] // len(data["y"])} trials) ---',
          flush=True)
    ok = base == y
    print(f'{"csls":22s} hits {ok.sum():5d} unique {len(set(y[ok].tolist())):4d}', flush=True)
    ok = (top == y[:, None]).any(1)
    print(f'{"oracle best-of-21":22s} hits {ok.sum():5d} unique {len(set(y[ok].tolist())):4d}',
          flush=True)
    votes = np.zeros((n, K), dtype=np.int8)
    np.add.at(votes, (np.repeat(np.arange(n), top.shape[1]), top.reshape(-1)), 1)
    agree = np.take_along_axis(votes, top, axis=1)          # (n,21)
    same = top == y[:, None]
    for level in (1, 2, 3, 4, 5, 6, 8, 10):
        ok = (same & (agree >= level)).any(1)
        print(f'oracle agree>={level:2d}        hits {ok.sum():5d} '
              f'unique {len(set(y[ok].tolist())):4d}', flush=True)
    zmax = np.full((n, K), -1e4, dtype=np.float32)
    np.maximum.at(zmax, (np.repeat(np.arange(n), top.shape[1]), top.reshape(-1)),
                  cz.astype(np.float32).reshape(-1))
    best = np.empty(n, dtype=np.int64)
    for i in range(n):
        cand = np.unique(top[i])
        order = np.lexsort((cand, -zmax[i, cand], -votes[i, cand].astype(np.int64)))
        best[i] = cand[order[0]]
    ok = best == y
    print(f'{"max-vote(cz tie)":22s} hits {ok.sum():5d} unique {len(set(y[ok].tolist())):4d}',
          flush=True)
    cnt = same.sum(1)
    print('truth in union', int((cnt > 0).sum()), 'agree histogram',
          {int(v): int((cnt == v).sum()) for v in range(1, 8)}, flush=True)


def main():
    banks = E.build_banks()
    for r, out in ((4, B.OUT), (3, R.DEV)):
        t0 = time.time()
        data = collect(r, out, banks)
        report(r, data)
        print(f'R{r} seconds {time.time() - t0:.0f}', flush=True)


if __name__ == '__main__':
    main()
