"""独立重放实验104的两个固定码本；不运行搜索或改写模型产物。"""
import hashlib
import json
from pathlib import Path

import numpy as np

from unified import core, fit

OUT = Path(__file__).resolve().parent
WORK = core.ROOT / 'data/derived/unified_direct_cover_v1'
OLD = core.WORK / 'formal/round_001/candidates'
BRANCHES = ((10, 'sqrt'), (25, 'rate'), (25, 'binary'))
N = 2748
DIM = 6030
TOL = 1e-5
FROZEN = '5ffa98c4bcb7363a0f033618c2edd9a99f503ba4ae0e6a33a448c14da9d659eb'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, label):
    require(actual.shape == expected.shape, f'{label}: shape mismatch')
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), f'{label}: nonfinite')
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=TOL, err_msg=label)
    return float(np.max(np.abs(actual - expected)))


def mapped(path, shape, dtype):
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    require(x.shape == shape and x.dtype == dtype, f'Invalid array: {path}')
    return x


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class FitOnly:
    """保留原始块编号，但不允许拟合器读取任何留出块或物化全部数据。"""
    def __init__(self, counts, blocks):
        self._counts = counts
        self.shape, self.ndim = counts.shape, counts.ndim
        self.allowed = set(blocks)

    def __getitem__(self, key):
        require(isinstance(key, (int, np.integer)) and key in self.allowed,
                f'Strict refit requested prohibited block: {key}')
        return self._counts[key]


def check_state(model, state, counts, blocks):
    np.testing.assert_array_equal(state['fit_blocks'], blocks)
    require(state['D'].shape == (N, DIM), 'Invalid D shape')
    if model == 'strict_m1s2':
        replay = fit(FitOnly(counts, blocks), blocks)
        require(replay.keys() == state.keys(), 'Strict state fields differ')
        for key in replay:
            np.testing.assert_array_equal(state[key], replay[key], err_msg=f'Strict refit: {key}')
        del replay
    offset = 0
    for i, (ms, transform) in enumerate(BRANCHES):
        width = 134 * (250 // ms)
        c, mean, scale = (state[f'{key}{i}'] for key in ('C', 'mean', 'scale'))
        require(c.shape == (N, width) and mean.shape == scale.shape == (width,), 'Branch shape mismatch')
        require(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid scaler')
        close(state['D'][:, offset:offset + width], c - c.mean(0, dtype=np.float64).astype(np.float32), f'D branch {i}')
        offset += width
        if model == 'sample_in':
            name = f'prototype_{transform}{ms}_cosine'
            with np.load(OLD / name / 'state.npz', allow_pickle=False) as old:
                np.testing.assert_array_equal(old['remaining'], np.arange(N))
                np.testing.assert_array_equal(old['support_blocks'], blocks)
                close(mean, old['feature_mean'], name + '/mean')
                close(scale, old['feature_scale'], name + '/scale')
                close(c, unit(old['codebook']), name + '/C')


def decode(scores):
    codes = scores.argmax(axis=-1)
    top = np.partition(scores, -2, axis=-1)[..., -2:]
    margin = (top[..., 1] - top[..., 0]) / (scores.std(axis=-1) + 1e-6)
    return codes, margin


def coverage(codes, margins):
    consistent = np.all(codes == codes[0], axis=0)
    ids = np.flatnonzero(consistent)
    # 按码、最小 repeat margin 降序、原始 ID 升序，保留每组首项。
    order = ids[np.lexsort((ids, -margins.min(axis=0)[ids], codes[0, ids]))]
    _, first = np.unique(codes[0, order], return_index=True)
    selected = np.zeros(consistent.size, dtype=bool)
    selected[order[first]] = True
    metrics = {}
    for key, n in [('full2748', N), ('c100', 100)]:
        mask = consistent[:n]
        count, kept = int(mask.sum()), int(selected[:n].sum())
        metrics[key] = dict(total=n, covered=kept, consistent=count, collision_discards=count-kept,
                            unique_consensus=int(np.unique(codes[0, :n][mask]).size))
    return metrics, selected


def check_session(folder, state, counts, blocks, legacy):
    f = mapped(folder / 'features.npy', (4, N, DIM), np.float32)
    s = mapped(folder / 'scores.npy', (4, N, N), np.float32)
    codes = mapped(folder / 'codes.npy', (4, N), np.int64)
    margins = np.empty((4, N), np.float32)
    old_margins = np.empty_like(margins)
    old_scores = [mapped(OLD / f'prototype_{t}{ms}_cosine/scores.npy', s.shape, np.float32)
                  for ms, t in BRANCHES] if legacy else []
    errors = {'features': 0., 'dot': 0.}
    for r, block in enumerate(blocks):
        for start in range(0, N, 256):
            rows = slice(start, min(start + 256, N))
            raw = counts[block, rows]
            parts = []
            for i, (ms, transform) in enumerate(BRANCHES):
                x = core.transform_counts(core.bin_counts(raw, ms), transform)
                q = unit((x - state[f'mean{i}']) / state[f'scale{i}'])
                tau = (q @ state[f'C{i}'].T).std(axis=1, keepdims=True) + 1e-6
                parts.append(q / (3 * tau))
            features = f[r, rows]
            scores = s[r, rows]
            errors['features'] = max(errors['features'], close(features, np.concatenate(parts, axis=1), 'features'))
            dot = features @ state['D'].T
            errors['dot'] = max(errors['dot'], close(dot, scores, 'dot'))
            labels, margins[r, rows] = decode(scores)
            np.testing.assert_array_equal(labels, codes[r, rows])
            np.testing.assert_array_equal(dot.argmax(axis=1), labels)
            if legacy:
                parts = [a[r, rows] for a in old_scores]
                fused = np.stack([(a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
                                  for a in parts]).mean(axis=0)
                error = close(dot, fused, '103 row-z vs unified dot')
                close(scores, fused, '103 row-z vs saved scores')
                errors['103_row_z'] = max(errors.get('103_row_z', 0.), error)
                old_labels, old_margins[r, rows] = decode(fused)
                np.testing.assert_array_equal(old_labels, labels)
    metrics, selected = coverage(codes, margins)
    if legacy:
        np.testing.assert_array_equal(coverage(codes, old_margins)[1], selected)
    return metrics, errors


def audit():
    protocol = (OUT / 'preregistration.json').read_bytes()
    digest = hashlib.sha256(protocol).hexdigest()
    require(hashlib.sha256(protocol.replace(b'\r\n', b'\n')).hexdigest() == FROZEN, 'Frozen protocol changed')
    plan = json.loads(protocol)
    result = json.loads((OUT / 'RESULTS.json').read_text(encoding='utf-8'))
    require(result['protocol_sha256'] == digest, 'RESULTS protocol hash mismatch')
    require(set(result['models']) == set(plan['fit_blocks']), 'Unexpected model roster')
    counts = core.load_counts()
    report = {}
    for model, blocks in plan['fit_blocks'].items():
        folder = WORK / model
        with np.load(folder / 'state.npz', allow_pickle=False) as archive:
            state = dict(archive)
        check_state(model, state, counts, blocks)
        sessions = result['models'][model]
        require(set(sessions) == set(plan['eval_blocks']), 'Unexpected session roster')
        report[model] = {}
        for session, evaluation in plan['eval_blocks'].items():
            legacy = model == 'sample_in' and session == 'm1s1'
            metrics, errors = check_session(folder / session, state, counts, evaluation, legacy)
            require(metrics == sessions[session], f'{model}/{session}: RESULTS mismatch; replay={metrics}')
            report[model][session] = {**metrics, 'max_abs_error': errors}
    return dict(experiment=104, passed=True, protocol_sha256=digest, models=report,
                strict_fit_only_refit=True, round_001_state_scores_codes_coverage_replayed=True)


def main():
    try:
        report = audit()
    except Exception as exc:
        core.atomic_json(OUT / 'AUDIT.json', dict(experiment=104, passed=False, error=f'{type(exc).__name__}: {exc}'))
        raise
    core.atomic_json(OUT / 'AUDIT.json', report)


if __name__ == '__main__':
    main()
