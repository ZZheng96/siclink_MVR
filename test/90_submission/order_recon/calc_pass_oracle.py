import itertools
import numpy as np

rng = np.random.default_rng(0)
C = 200000
mA = rng.integers(0, 5, C)
mB = rng.integers(0, 5, C)
mC = rng.integers(0, 5, C)
PA = np.array([[p for p in range(5) if p != m] for m in mA])
PB = np.array([[p for p in range(5) if p != m] for m in mB])
PC = np.array([[p for p in range(5) if p != m] for m in mC])

perms = np.array(list(itertools.permutations(range(4))))  # (24,4)


def oracle_P(PX, PY):
    # S[c, i, j] = 1 if pass of row i in X == pass of col j in Y
    S = (PX[:, :, None] == PY[:, None, :]).astype(np.float32)
    # candidate perm p maps row i -> col p[i]
    sc = np.stack([S[:, np.arange(4), p].sum(1) for p in perms], axis=1)  # (C, 24)
    return perms[sc.argmax(1)]


P12 = oracle_P(PA, PB)
P23 = oracle_P(PB, PC)
P13 = oracle_P(PA, PC)
comp = P23[np.arange(C)[:, None], P12]
print(f"Oracle pass-matcher: elem={ (comp==P13).mean():.4f}, exact={(comp==P13).all(1).mean():.4f}")
ident = np.broadcast_to(np.arange(4), (C, 4))
comp_id = ident  # identity matching in sorted-trial-index space
print(f"If sorted by pass and identity matched: elem={(ident==ident).mean():.4f}")

# What if match is by trial index 0..3 in arbitrary shuffled row order (null)?
# Already computed ~0.25, exact ~0.0417

# What if we match by TIME ORDER (rank in session time = rank of pass among present passes, which is PA column index i)?
# Then matching by time rank is identity on sorted-by-pass arrays! So time-rank matching == oracle pass matching for shared passes?
# NO! PA[:, i] is the i-th smallest present pass in A. PB[:, i] is the i-th smallest present pass in B.
# Identity on column index = time-rank matching!
comp_tr = P23[np.arange(C)[:, None], np.broadcast_to(np.arange(4), (C, 4))]
print(f"Time-rank identity: elem={(comp_tr==np.broadcast_to(np.arange(4),(C,4))).mean():.4f} (sanity 1.0, transitivity of identity is 1)")
# Cross-session time-rank correspondence vs TRUE pass correspondence:
# In session A trial at rank i has pass PA[i]; in session B trial at rank i has pass PB[i].
# Fraction of trials where PA[c, i] == PB[c, i] (i.e. time-rank matching hits true same pass):
tr_hit = (PA == PB).mean()
print(f"Time-rank matching same-pass fraction: {tr_hit:.4f}")
# Given time-rank matching, what is tri_trans elem? compose identity = identity -> always 1! Not informative.
# Instead: what if matching is noisy with accuracy q per shared-pass element?
