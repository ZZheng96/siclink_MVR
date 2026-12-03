"""实验106的数据层：从 mice2 划分构建只读的 5ms 脉冲计数缓存。"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.features import trial_count_features

SPLIT = ROOT / 'data/derived/repeat_split_v1/mice2'
WORK = ROOT / 'data/derived/m2_all_sessions_identity_v1'
CACHE = WORK / 'counts5.npy'
CACHE_META = WORK / 'counts5.json'
K = 2748
N_BLOCKS = 16
BASE_BIN_MS = 5
N_BASE_BINS = 50


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    os.replace(temporary, path)


def _build_count_cache():
    first = SPLIT / 'session1_repeat1.npz'
    with np.load(first, allow_pickle=False) as data:
        n_units = int(data['unit_index'].max()) + 1
    shape = (N_BLOCKS, K, n_units * N_BASE_BINS)
    WORK.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(CACHE, mode='w+', dtype=np.float32, shape=shape)
    sources = []
    for session in range(1, 5):
        for repeat in range(1, 5):
            block = (session - 1) * 4 + repeat - 1
            path = SPLIT / f'session{session}_repeat{repeat}.npz'
            with np.load(path, allow_pickle=False) as data:
                target = data['target'].astype(np.int64)
                if not np.array_equal(np.sort(target), np.arange(K)):
                    raise ValueError(f'Invalid target coverage: {path}')
                if not np.array_equal(data['group_ptr'], np.arange(K + 1)):
                    raise ValueError(f'Expected one trial per glyph: {path}')
                if not np.all(data['repeat_index'] == repeat):
                    raise ValueError(f'Invalid repeat index: {path}')
                if int(data['unit_index'].max()) + 1 != n_units:
                    raise ValueError(f'Inconsistent unit count: {path}')
                events = SimpleNamespace(
                    spike_samples=data['spike_samples'],
                    unit_index=data['unit_index'],
                    trial_ptr=data['trial_ptr'],
                    n_units=n_units,
                    sample_rate_hz=30000,
                    window_ms=250,
                )
                counts = trial_count_features(events, BASE_BIN_MS)
            output[block] = counts[np.argsort(target, kind='stable')]
            output.flush()
            sources.append({
                'block': block, 'session': session, 'repeat': repeat,
                'path': str(path), 'bytes': path.stat().st_size,
            })
            print(f'cached block {block}: session{session} repeat{repeat}', flush=True)
    del output
    atomic_json(CACHE_META, {
        'schema': 1, 'shape': list(shape), 'dtype': 'float32',
        'base_bin_ms': BASE_BIN_MS, 'n_units': n_units,
        'ordering': 'ascending target ID in every block', 'sources': sources,
    })


def load_counts():
    if CACHE.is_file() and CACHE_META.is_file():
        metadata = json.loads(CACHE_META.read_text(encoding='utf-8'))
        counts = np.load(CACHE, mmap_mode='r', allow_pickle=False)
        if (metadata.get('schema') == 1 and metadata.get('shape') == list(counts.shape)
                and counts.shape[0] == N_BLOCKS and counts.shape[1] == K
                and counts.dtype == np.float32):
            return counts
    _build_count_cache()
    counts = np.load(CACHE, mmap_mode='r', allow_pickle=False)
    if counts.shape[:2] != (N_BLOCKS, K) or counts.dtype != np.float32:
        raise ValueError(f'Unexpected count cache shape or dtype: {counts.shape}/{counts.dtype}')
    return counts


def bin_counts(counts, bin_ms):
    """把不可变的 5ms 计数合并为更粗的 unit×time 特征。"""
    if bin_ms == 5:
        return np.asarray(counts)
    if bin_ms not in (10, 25, 50, 125, 250):
        raise ValueError('bin_ms must be one of 5, 10, 25, 50, 125, 250')
    factor = bin_ms // BASE_BIN_MS
    shape = counts.shape
    n_units = shape[-1] // N_BASE_BINS
    return counts.reshape(*shape[:-1], n_units, N_BASE_BINS // factor, factor).sum(axis=-1).reshape(
        *shape[:-1], n_units * (N_BASE_BINS // factor)
    )


def transform_counts(counts, transform):
    counts = np.asarray(counts, dtype=np.float32)
    if transform == 'sqrt':
        return np.sqrt(counts)
    if transform == 'rate':
        return counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1.0)
    if transform == 'binary':
        return (counts > 0).astype(np.float32)
    raise ValueError(f'Unknown transform: {transform}')
