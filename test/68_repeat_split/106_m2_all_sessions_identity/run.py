"""实验106：mice2 四会话全部拟合后，检验 16 次重复的同码与互异。"""
import hashlib
import json
from pathlib import Path

import numpy as np

import data
import unified

OUT = Path(__file__).resolve().parent
PROTOCOL = OUT / 'preregistration.json'
K = data.K


def codes_for(counts, state, block):
    return (unified.features(counts[block], state) @ state['D'].T).argmax(axis=1).astype(np.int64)


def summary(codes, total):
    consistent = np.all(codes == codes[:1], axis=0)
    metrics = {}
    for key, n in [('full2748', min(total, K)), ('c100', min(100, K))]:
        mask = consistent[:n]
        metrics[key] = dict(
            total=n, consistent=int(mask.sum()),
            unique_consensus=int(np.unique(codes[0, :n][mask]).size),
            repeats=codes.shape[0],
        )
    return metrics


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    counts = data.load_counts()
    state = unified.fit(counts, protocol['fit_blocks'])
    data.WORK.mkdir(parents=True, exist_ok=True)
    np.savez(data.WORK / 'state.npz', **state)
    blocks = [block for session in protocol['sessions'].values() for block in session]
    codes = np.stack([codes_for(counts, state, block) for block in blocks])
    np.save(data.WORK / 'codes.npy', codes)
    results = {
        'protocol_sha256': hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        'mouse': protocol['mouse'],
        'fit_blocks': protocol['fit_blocks'],
        'sessions': {},
        'all16': summary(codes, K),
    }
    offset = 0
    for name, session_blocks in protocol['sessions'].items():
        part = codes[offset:offset + len(session_blocks)]
        results['sessions'][name] = summary(part, K)
        results['sessions'][name]['min_unique_codes_per_repeat'] = int(
            min(len(np.unique(row)) for row in part))
        offset += len(session_blocks)
    data.atomic_json(OUT / 'RESULTS.json', results)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
