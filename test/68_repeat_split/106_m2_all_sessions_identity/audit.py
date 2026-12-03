"""独立重放实验106：重拟合状态、重算离散码、复核指标与逐行独立性。"""
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

import data
import run
import unified

K = data.K


def main():
    protocol_bytes = (Path(__file__).resolve().parent / 'preregistration.json').read_bytes()
    protocol = json.loads(protocol_bytes)
    results = json.loads((Path(__file__).resolve().parent / 'RESULTS.json').read_text(encoding='utf-8'))
    assert results['protocol_sha256'] == hashlib.sha256(protocol_bytes).hexdigest()

    counts = data.load_counts()
    state = unified.fit(counts, protocol['fit_blocks'])
    with np.load(data.WORK / 'state.npz', allow_pickle=False) as archive:
        saved = dict(archive)
    assert saved.keys() == state.keys()
    for key in state:
        np.testing.assert_array_equal(saved[key], state[key], err_msg=f'Refit differs: {key}')

    blocks = [block for session in protocol['sessions'].values() for block in session]
    codes = np.stack([run.codes_for(counts, state, block) for block in blocks])
    np.testing.assert_array_equal(np.load(data.WORK / 'codes.npy'), codes)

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

    # 输入独立性：提取器只接收单个脑电块与固定状态；其余行变化不影响本行。
    assert list(inspect.signature(unified.features).parameters) == ['block', 'state']
    block = np.asarray(counts[4])
    baseline = unified.features(block, state)
    modified = block.copy()
    rng = np.random.default_rng(106)
    modified[:10] = rng.random((10, modified.shape[1])).astype(np.float32) * 50
    assert np.array_equal(unified.features(modified, state)[10:], baseline[10:])
    perm = rng.permutation(K)
    permuted = unified.features(block[perm], state)
    np.testing.assert_allclose(permuted, baseline[perm], atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal((permuted @ state['D'].T).argmax(1),
                                  (baseline @ state['D'].T).argmax(1)[perm])
    report['row_independence'] = True
    report['input_fields'] = 'spike counts only; target used only for cache row ordering and evaluation grouping'

    data.atomic_json(Path(__file__).resolve().parent / 'AUDIT.json',
                     dict(experiment=106, passed=True, **report))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
