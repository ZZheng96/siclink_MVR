"""按冻结协议拟合两个码本，各自独立推理两个 session。"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / '103_full_data_direct_cover'))
from core import ROOT, atomic_json, direct_coverage, load_counts
from unified import fit, features

WORK = ROOT / 'data/derived/unified_direct_cover_v1'
PROTOCOL = OUT / 'preregistration.json'


def evaluate(counts, blocks, state, folder):
    folder.mkdir(parents=True, exist_ok=True)
    k, dim = state['D'].shape
    mapped = {}
    for key, width in [('features', dim), ('scores', k)]:
        mapped[key] = np.lib.format.open_memmap(folder / (key + '.npy'), mode='w+', dtype='float32', shape=(4, k, width))
    for i, block in enumerate(blocks):
        f = features(counts[block], state)
        mapped['features'][i] = f
        mapped['scores'][i] = f @ state['D'].T
    cov = direct_coverage(mapped['scores'])
    np.save(folder / 'codes.npy', cov['codes'])
    result = {}
    for key, n in [('full2748', k), ('c100', min(100, k))]:
        consistent = cov['consistent_before_collision'][:n]
        covered = int(cov['selected'][:n].sum())
        result[key] = dict(total=n, covered=covered, consistent=int(consistent.sum()), collision_discards=int(consistent.sum())-covered,
                           unique_consensus=int(np.unique(cov['codes'][0,:n][consistent]).size))
    return result


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    counts = load_counts()
    results = {'protocol_sha256': hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), 'models': {}}
    for name, blocks in protocol['fit_blocks'].items():
        folder = WORK / name
        folder.mkdir(parents=True, exist_ok=True)
        state = fit(counts, blocks)
        np.savez(folder / 'state.npz', **state)
        results['models'][name] = {}
        for session, evaluation in protocol['eval_blocks'].items():
            record = evaluate(counts, evaluation, state, folder / session)
            results['models'][name][session] = record
            print(name, session, record, flush=True)
        del state
    atomic_json(OUT / 'RESULTS.json', results)


if __name__ == '__main__':
    main()
