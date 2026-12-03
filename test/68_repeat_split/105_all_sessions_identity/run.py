"""实验105：四个会话全部拟合后，检验 16 次重复的同码与互异。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / '104_unified_direct_cover'))
from unified import core, features, fit

K = core.K
WORK = core.ROOT / 'data/derived/all_sessions_identity_v1'
PROTOCOL = OUT / 'preregistration.json'


def codes_for(counts, state, block):
    scores = features(counts[block], state) @ state['D'].T
    return scores.argmax(axis=1).astype(np.int64)


def summary(codes, total):
    consistent = np.all(codes == codes[:1], axis=0)
    metrics = {}
    for key, n in [('full2748', min(total, K)), ('c100', min(100, K))]:
        mask = consistent[:n]
        covered = int(np.unique(codes[0, :n][mask]).size)
        metrics[key] = dict(
            total=n, consistent=int(mask.sum()), unique_consensus=covered,
            repeats=codes.shape[0],
        )
    return metrics


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    counts = core.load_counts()
    state = fit(counts, protocol['fit_blocks'])
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / 'state.npz', **state)
    blocks = [block for session in protocol['sessions'].values() for block in session]
    codes = np.stack([codes_for(counts, state, block) for block in blocks])
    np.save(WORK / 'codes.npy', codes)
    results = {
        'protocol_sha256': hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        'fit_blocks': protocol['fit_blocks'],
        'sessions': {}, 'all16': summary(codes, K),
    }
    offset = 0
    for name, session_blocks in protocol['sessions'].items():
        part = codes[offset:offset + len(session_blocks)]
        results['sessions'][name] = summary(part, K)
        results['sessions'][name]['min_unique_codes_per_repeat'] = int(
            min(len(np.unique(row)) for row in part))
        offset += len(session_blocks)
    core.atomic_json(OUT / 'RESULTS.json', results)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
