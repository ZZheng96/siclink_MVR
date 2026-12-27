import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

w = Path(r"E:\siclink_work\task4_v5")
splits = json.loads((w / "t4_subset_splits.json").read_text(encoding="utf-8"))["scr0"]
pos = np.array(splits["0"])

common = sorted(set(p.name[len("mice1__"):-4] for p in (w / "sims_fold1").glob("mice1__*.npy")) &
                set(p.name[len("mice2__"):-4] for p in (w / "sims_fold1").glob("mice2__*.npy")) &
                set(p.name[len("mice1__"):-4] for p in (w / "sims_test").glob("mice1__*.npy")))
print(f"common keys: {len(common)}")

B = {"fwdvar_rcw10_aux_llw_dn192_a15": 0.35, "fwdvar_fg_llw_a15": 0.35, "mlpkt_rcw10_v1": 0.3}
rs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)

res = {}
for m in ("mice1", "mice2"):
    G = np.load(w / f"ceiling_diag_G_f0_{m}.npy")
    tk = np.load(w / f"ceiling_diag_topk_f0_{m}.npy")
    base_f = rs(sum(v * rs(np.load(w / f"sims_fold0/{m}__{k}.npy")) for k, v in B.items()))
    rows = []
    for k in common:
        s = np.load(w / f"sims_fold0/{m}__{k}.npy")[pos]
        st = np.take_along_axis(s, tk, axis=1)
        sp = float(np.mean([spearmanr(st[i], G[i]).statistic for i in range(len(st))]))
        # top1 OCF approximated from G if top1 in tk (it is in tk if top1 in r3b top64 else need lookup)
        # compute exact top1 OCF of this sim separately below
        corr_b = float(np.mean([np.corrcoef(s[i], base_f[pos][i])[0, 1] for i in range(len(pos))]))
        top1_idx = s.argmax(1)
        # find where top1_idx sits in tk (or -1)
        pos_in_tk = np.array([np.where(tk[i] == top1_idx[i])[0][0] if top1_idx[i] in tk[i] else -1 for i in range(len(tk))])
        t1_ocf = float(np.mean([G[i, pos_in_tk[i]] if pos_in_tk[i] >= 0 else np.nan for i in range(len(tk))]))
        rows.append((k, round(sp, 4), round(corr_b, 4), round(t1_ocf, 3), int(np.sum(pos_in_tk < 0))))
    res[m] = rows

for i, k in enumerate(common):
    r1, r2 = res["mice1"][i], res["mice2"][i]
    print(f"{k:38s} | m1 sp={r1[1]:.3f} corrB={r1[2]:.3f} t1OCF={r1[3]:5.2f} | m2 sp={r2[1]:.3f} corrB={r2[2]:.3f} t1OCF={r2[3]:5.2f}")
