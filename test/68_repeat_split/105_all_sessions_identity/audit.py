"""独立重放实验105：重拟合状态、重算离散码并复核指标。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent

# 先导入本实验的 run，避免 104 目录中的同名 run 抢先命中。
import run

sys.path.insert(0, str(OUT.parent / '104_unified_direct_cover'))
from unified import core, features, fit

K = core.K


def main():
    protocol_bytes = (OUT / 'preregistration.json').read_bytes()
    protocol = json.loads(protocol_bytes)
    results = json.loads((OUT / 'RESULTS.json').read_text(encoding='utf-8'))
    assert results['protocol_sha256'] == hashlib.sha256(protocol_bytes).hexdigest()

    counts = core.load_counts()
    state = fit(counts, protocol['fit_blocks'])
    with np.load(run.WORK / 'state.npz', allow_pickle=False) as archive:
        saved = dict(archive)
    assert saved.keys() == state.keys()
    for key in state:
        np.testing.assert_array_equal(saved[key], state[key], err_msg=f'Refit differs: {key}')

    # 与实验104的 sample_in 状态交叉核对（同一拟合块，应逐值一致）。
    with np.load(core.ROOT / 'data/derived/unified_direct_cover_v1/sample_in/state.npz',
                 allow_pickle=False) as old:
        for key in state:
            np.testing.assert_array_equal(old[key], state[key], err_msg=f'104 mismatch: {key}')

    blocks = [block for session in protocol['sessions'].values() for block in session]
    codes = np.stack([run.codes_for(counts, state, block) for block in blocks])
    np.testing.assert_array_equal(np.load(run.WORK / 'codes.npy'), codes)

    report = {'protocol_sha256': results['protocol_sha256'], 'sessions': {}, 'all16': run.summary(codes, K)}
    offset = 0
    for name, session_blocks in protocol['sessions'].items():
        part = codes[offset:offset + len(session_blocks)]
        entry = run.summary(part, K)
        entry['min_unique_codes_per_repeat'] = int(min(len(np.unique(row)) for row in part))
        assert entry == results['sessions'][name], f'{name}: metric mismatch'
        report['sessions'][name] = entry
        offset += len(session_blocks)
    assert report['all16'] == results['all16'], 'all16 metric mismatch'
    core.atomic_json(OUT / 'AUDIT.json', dict(experiment=105, passed=True, **report))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
