"""实验107：定位重复不稳定的原因，比较标准化与分箱方案在留一块协议下的表现。

诊断协议：同一会话内留出 1 块，用其余 3 块估计标准化参数和逐字原型，
再对被留出块做最近原型分类。该协议不含测试块自含，能直接衡量重复稳定性。
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

BRANCHES = (('sqrt', 10), ('rate', 25), ('binary', 25))
K = 2748
SESSIONS = 4
BLOCKS_PER_SESSION = 4


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_counts(mouse):
    if mouse == 'mice1':
        core = _module(ROOT / 'test/68_repeat_split/101_open_feature_cover/core.py', 'exp101_core')
        return np.asarray(core.load_counts()), core.bin_counts
    data = _module(ROOT / 'test/68_repeat_split/106_m2_all_sessions_identity/data.py', 'exp106_data')
    return np.asarray(data.load_counts()), data.bin_counts


def transform(x, name):
    if name == 'sqrt':
        return np.sqrt(x)
    if name == 'rate':
        return x / np.maximum(x.sum(axis=-1, keepdims=True), 1.0)
    return (x > 0).astype(np.float32)


def prepare(raw, variant):
    """返回标准化后的块矩阵；variant 控制逐特征缩放的强度。"""
    flat = np.concatenate([x.reshape(-1, x.shape[-1]) for x in raw], axis=0)
    mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
    if variant == 'center':
        scale = None
    else:
        variance = flat.var(axis=0, dtype=np.float64)
        if variant == 'z':
            scale = np.maximum(np.sqrt(variance).astype(np.float32), 1e-6)
        elif variant == 'shrink':
            shrunk = 0.5 * variance + 0.5 * variance.mean()
            scale = np.maximum(np.sqrt(shrunk).astype(np.float32), 1e-6)
        else:
            raise ValueError(variant)
    prepared = []
    for x in raw:
        x = x - mean
        if scale is not None:
            x = x / scale
        prepared.append(x)
    return prepared


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def session_diagnostic(raw, variant, branches):
    blocks = list(range(4))
    codes = np.zeros((4, K), dtype=np.int64)
    top1 = []
    for held in range(4):
        fit_blocks = [b for i, b in enumerate(blocks) if i != held]
        fused = np.zeros((K, K), dtype=np.float64)
        for branch in branches:
            prepared = prepare([raw[branch][b] for b in fit_blocks + [blocks[held]]], variant)
            centroid = unit(np.mean(prepared[:3], axis=0).astype(np.float32))
            scores = unit(prepared[3]) @ centroid.T
            fused += (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-6)
        codes[held] = (fused / len(branches)).argmax(axis=1)
        top1.append(float((codes[held] == np.arange(K)).mean()))
    consistent = int(np.all(codes == codes[:1], axis=0).sum())
    return {
        'top1': [round(x, 4) for x in top1],
        'consistent': consistent,
        'min_unique': int(min(len(np.unique(row)) for row in codes)),
    }


def raw_branch(counts, bin_counts, blocks, branch):
    name, ms = branch
    return [transform(bin_counts(counts[b], ms), name).astype(np.float32) for b in blocks]


def main():
    mouse = sys.argv[1] if len(sys.argv) > 1 else 'mice2'
    counts, bin_counts = load_counts(mouse)
    sessions = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0, 1, 2, 3]
    report = {'mouse': mouse, 'protocol': 'leave-one-block-out within session', 'results': {}}
    for variant in ('z', 'center', 'shrink'):
        for branch_set in (('sqrt', 10), ('rate', 25), ('binary', 25), None):
            key = variant + '/' + ('concat' if branch_set is None else f'{branch_set[0]}{branch_set[1]}')
            branches = BRANCHES if branch_set is None else (branch_set,)
            report['results'][key] = {}
            for session in sessions:
                start = session * 4
                raw = {branch: raw_branch(counts, bin_counts, range(start, start + 4), branch)
                       for branch in branches}
                entry = session_diagnostic(raw, variant, branches)
                del raw
                report['results'][key][f's{session + 1}'] = entry
                print(mouse, key, f's{session + 1}', entry, flush=True)
    (OUT / f'DIAG_{mouse}.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
