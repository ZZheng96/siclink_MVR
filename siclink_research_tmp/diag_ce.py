import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
banks = E.build_banks()
m, s = 'mice1', 1
wg, norm, fits, wave = R.prepare(R.DEV, 3, banks, m, skip_train=True)
sc = R.build_scores(R.DEV, m, s, 3, banks, wg, norm, fits, wave)
y = F.labels(m, s, 3)
z = np.empty((len(R.NAMES), B.K, B.K), dtype=np.float32)
for i, k in enumerate(R.NAMES):
    z[i] = R.rowz(sc[k])
print('baseline hits', int((z[0].argmax(1) == y).sum()), flush=True)
zs = [(m, s, z, y)]
w, info = R.ce_fit(zs, maxiter=40)
print('fit', info, flush=True)
print('in-sample', R.hit_table(zs, w), flush=True)
print('w', np.round(w, 3).tolist(), flush=True)
