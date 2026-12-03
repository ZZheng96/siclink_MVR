"""实验107补充：在四会话全拟合口径下扫描特征配置，寻找同码率更高的提取器。

这是样本内诊断扫描；选择结果随后用留一块协议复核，避免只凭自含指标下结论。
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
K = 2748


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def load(mouse):
    if mouse == 'mice1':
        return np.asarray(module(ROOT / 'test/68_repeat_split/101_open_feature_cover/core.py', 'c101').load_counts())
    return np.asarray(module(ROOT / 'test/68_repeat_split/106_m2_all_sessions_identity/data.py', 'd106').load_counts())


def transform(x, name):
    if name == 'sqrt':
        return np.sqrt(x)
    if name == 'rate':
        return x / np.maximum(x.sum(axis=-1, keepdims=True), 1.0)
    return (x > 0).astype(np.float32)


def binned(counts, block, bin_ms):
    shape = counts.shape
    n_units = shape[-1] // 50
    factor = bin_ms // 5
    x = np.asarray(counts[block], dtype=np.float32).reshape(K, n_units, 50 // factor, factor)
    return x.sum(-1).reshape(K, n_units * (50 // factor))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_stats(counts, blocks, branches, variant):
    stats = []
    for bin_ms, name in branches:
        flat = np.stack([transform(binned(counts, b, bin_ms), name) for b in blocks])
        mean = flat.reshape(-1, flat.shape[-1]).mean(0, dtype=np.float64).astype(np.float32)
        if variant == 'center':
            scale = np.ones_like(mean)
        else:
            variance = flat.reshape(-1, flat.shape[-1]).var(0, dtype=np.float64)
            if variant == 'shrink':
                variance = 0.5 * variance + 0.5 * variance.mean()
            scale = np.maximum(np.sqrt(variance).astype(np.float32), 1e-6)
        stats.append((bin_ms, name, mean, scale))
    return stats


def evaluate(counts, branches, variant):
    blocks = list(range(16))
    stats = fit_stats(counts, blocks, branches, variant)
    # 逐分支求质心后中心化再拼接，等价于104的D构造。
    parts = []
    for bin_ms, name, mean, scale in stats:
        acc = np.zeros((K, counts.shape[-1] // 50 * (50 // (bin_ms // 5))), np.float64)
        for b in blocks:
            acc += (transform(binned(counts, b, bin_ms), name) - mean) / scale
        acc /= len(blocks)
        C = unit(acc.astype(np.float32))
        # 用一个块的 query 需要同样的行归一化；这里把质心中心化后作为码本。
        parts.append(C - C.mean(0, dtype=np.float64).astype(np.float32))
    D = np.concatenate(parts, axis=1)
    codes = np.zeros((16, K), dtype=np.int64)
    for i, b in enumerate(blocks):
        # 复用与104相同的分支级行标准化：逐分支算分数后做行z平均。
        scores = 0
        offset = 0
        for bin_ms, name, mean, scale in stats:
            width = counts.shape[-1] // 50 * (50 // (bin_ms // 5))
            q = unit((transform(binned(counts, b, bin_ms), name) - mean) / scale)
            C = D[:, offset:offset + width]
            s = q @ C.T
            scores = scores + (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)
            offset += width
        codes[i] = (scores / len(stats)).argmax(1)
    sessions = {}
    for s in range(4):
        part = codes[s * 4:(s + 1) * 4]
        sessions[f's{s + 1}'] = int(np.all(part == part[:1], axis=0).sum())
    return {'all16': int(np.all(codes == codes[:1], axis=0).sum()), 'sessions': sessions,
            'min_unique': int(min(len(np.unique(row)) for row in codes))}


def main():
    mouse = sys.argv[1] if len(sys.argv) > 1 else 'mice2'
    counts = load(mouse)
    configs = {
        'concat10/25/25-z': (((10, 'sqrt'), (25, 'rate'), (25, 'binary')), 'z'),
        'concat10/25/25-shrink': (((10, 'sqrt'), (25, 'rate'), (25, 'binary')), 'shrink'),
        'concat10/25/25-center': (((10, 'sqrt'), (25, 'rate'), (25, 'binary')), 'center'),
        'sqrt10-z': (((10, 'sqrt'),), 'z'),
        'rate25-z': (((25, 'rate'),), 'z'),
        'binary25-z': (((25, 'binary'),), 'z'),
        'concat25/25/25-z': (((25, 'sqrt'), (25, 'rate'), (25, 'binary')), 'z'),
        'concat50/50/50-z': (((50, 'sqrt'), (50, 'rate'), (50, 'binary')), 'z'),
        'concat125/125/125-z': (((125, 'sqrt'), (125, 'rate'), (125, 'binary')), 'z'),
    }
    report = {'mouse': mouse, 'results': {}}
    for key, (branches, variant) in configs.items():
        report['results'][key] = evaluate(counts, branches, variant)
        print(mouse, key, report['results'][key], flush=True)
    (OUT / f'SWEEP_{mouse}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
