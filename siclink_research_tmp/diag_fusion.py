import json
import sys
import time

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
banks = E.build_banks()
m, s = 'mice1', 1
t0 = time.time()
wg, norm, fits, wave = R.prepare(R.DEV, 3, banks, m, skip_train=True)
print('models', round(time.time() - t0, 1), flush=True)
sc = R.build_scores(R.DEV, m, s, 3, banks, wg, norm, fits, wave)
print('scores', round(time.time() - t0, 1), flush=True)
y = F.labels(m, s, 3)
ii = np.arange(len(y))
base = sc['csls']
print('csls hits', int((base.argmax(1) == y).sum()), flush=True)
w0 = np.zeros(21)
w0[0] = 1
f0 = R.fused_full(sc, w0)
print('onehot same argmax', bool((f0.argmax(1) == base.argmax(1)).all()), flush=True)
wj = np.asarray(json.loads(R.STAGE.read_text())['weights'])
fj = R.fused_full(sc, wj)
print('fitted hits', int((fj.argmax(1) == y).sum()), flush=True)

ids, valid = R.make_pool(sc, y)
X = R.gather(sc, ids)
for name, ww in (('csls', w0), ('fit', wj)):
    zz = X @ ww.astype(np.float32)
    zz[~valid] = -np.inf
    pred = ids[ii, zz.argmax(1)]
    print('pool acc', name, round(float((pred == y).mean()), 4),
          'pool hits', int((pred == y).sum()), flush=True)
print('w', [round(v, 2) for v in wj])
ranks = {k: float((sc[k] > sc[k][ii, y][:, None]).sum(1).mean()) for k in R.NAMES}
print('mean rank of truth', {k: round(v, 1) for k, v in ranks.items()})
print('mean z at truth', {k: round(float(R.rowz(sc[k])[ii, y].mean()), 2) for k in R.NAMES})
print('fused-csls row corr',
      round(float(np.mean([np.corrcoef(fj[i], sc['csls'][i])[0, 1] for i in range(0, 2748, 50)])), 3))
