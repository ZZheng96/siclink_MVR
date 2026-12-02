"""实验101的数据层与固定码本直接覆盖原语。

目标session不参与预处理、提取器或码本拟合。
每个repeat独立产生离散码，禁止跨repeat指派或按真实身份重标码。
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.features import trial_count_features

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset"
SPLIT = ROOT / "data/derived/repeat_split_v1/mice1"
WORK = ROOT / "data/derived/open_feature_cover_v1"
CACHE = WORK / "counts5.npy"
CACHE_META = WORK / "counts5.json"
K = 2748
N_UNITS = 134
N_BLOCKS = 16
BASE_BIN_MS = 5
N_BASE_BINS = 50
EVAL_BLOCKS = (0, 1, 2, 3)
SUPPORT_BLOCKS = tuple(range(4, 16))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _build_count_cache():
    WORK.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        CACHE, mode="w+", dtype=np.float32,
        shape=(N_BLOCKS, K, N_UNITS * N_BASE_BINS),
    )
    sources = []
    for session in range(1, 5):
        for repeat in range(1, 5):
            block = (session - 1) * 4 + repeat - 1
            path = SPLIT / f"session{session}_repeat{repeat}.npz"
            with np.load(path, allow_pickle=False) as data:
                target = data["target"].astype(np.int64)
                if not np.array_equal(np.sort(target), np.arange(K)):
                    raise ValueError(f"Invalid target coverage: {path}")
                if not np.array_equal(data["group_ptr"], np.arange(K + 1)):
                    raise ValueError(f"Expected one trial per glyph: {path}")
                if not np.all(data["repeat_index"] == repeat):
                    raise ValueError(f"Invalid repeat index: {path}")
                events = SimpleNamespace(
                    spike_samples=data["spike_samples"],
                    unit_index=data["unit_index"],
                    trial_ptr=data["trial_ptr"],
                    n_units=N_UNITS,
                    sample_rate_hz=30000,
                    window_ms=250,
                )
                counts = trial_count_features(events, BASE_BIN_MS)
            order = np.argsort(target, kind="stable")
            output[block] = counts[order]
            output.flush()
            sources.append({
                "block": block, "session": session, "repeat": repeat,
                "path": str(path), "bytes": path.stat().st_size,
            })
            print(f"cached block {block}: session{session} repeat{repeat}", flush=True)
    del output
    atomic_json(CACHE_META, {
        "schema": 1, "shape": [N_BLOCKS, K, N_UNITS * N_BASE_BINS],
        "dtype": "float32", "base_bin_ms": BASE_BIN_MS,
        "ordering": "ascending target ID in every block", "sources": sources,
    })


def load_counts():
    expected_shape = (N_BLOCKS, K, N_UNITS * N_BASE_BINS)
    if CACHE.is_file() and CACHE_META.is_file():
        metadata = json.loads(CACHE_META.read_text(encoding="utf-8"))
        if metadata.get("schema") == 1 and metadata.get("shape") == list(expected_shape):
            counts = np.load(CACHE, mmap_mode="r", allow_pickle=False)
            if counts.shape == expected_shape and counts.dtype == np.float32:
                return counts
    _build_count_cache()
    counts = np.load(CACHE, mmap_mode="r", allow_pickle=False)
    if counts.shape != expected_shape:
        raise ValueError(f"Unexpected count cache shape: {counts.shape}")
    return counts


def bin_counts(counts, bin_ms):
    """把不可变的5ms计数合并为更粗的unit×time特征。"""
    if bin_ms not in (5, 10, 25, 50, 125, 250):
        raise ValueError("bin_ms must be one of 5, 10, 25, 50, 125, 250")
    if bin_ms == 5:
        return np.asarray(counts)
    factor = bin_ms // BASE_BIN_MS
    if N_BASE_BINS % factor:
        raise ValueError("Requested bins do not align with the 250 ms window")
    shape = counts.shape
    return counts.reshape(*shape[:-1], N_UNITS, N_BASE_BINS // factor, factor).sum(axis=-1).reshape(
        *shape[:-1], N_UNITS * (N_BASE_BINS // factor)
    )


def transform_counts(counts, transform):
    """应用无拟合参数的逐点/计数变换。"""
    counts = np.asarray(counts, dtype=np.float32)
    if transform == "raw":
        return counts.copy()
    if transform == "log":
        return np.log1p(counts)
    if transform == "sqrt":
        return np.sqrt(counts)
    if transform == "binary":
        return (counts > 0).astype(np.float32)
    if transform == "rate":
        return counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1.0)
    raise ValueError(f"Unknown transform: {transform}")


def support_training_blocks():
    """返回支持块索引；目标session刻意不在其中。"""
    assert not set(SUPPORT_BLOCKS).intersection(EVAL_BLOCKS)
    return SUPPORT_BLOCKS


def direct_codes(scores):
    """对每个repeat的固定分数/码本矩阵独立取argmax。

    scores形状为(4, n_glyphs, n_codes)。匈牙利、行顺序、真实身份和
    跨repeat信息均不参与此操作。
    """
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 3 or scores.shape[0] != 4 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores with shape (4, n_glyphs, n_codes)")
    return scores.argmax(axis=-1).astype(np.int64)


def direct_coverage(scores, glyph_ids=None):
    """选择4/4同码且共识码互不重复的字。

    同码冲突使用预注册置信度：四次中(top1-top2)/(行标准差+eps)的最小值。
    并列保留较小原始glyph ID；每个码最多保留一个字。
    """
    scores = np.asarray(scores, dtype=np.float32)
    codes = direct_codes(scores)
    n = scores.shape[1]
    if glyph_ids is None:
        glyph_ids = np.arange(n, dtype=np.int64)
    glyph_ids = np.asarray(glyph_ids, dtype=np.int64)
    if glyph_ids.shape != (n,) or len(np.unique(glyph_ids)) != n:
        raise ValueError("glyph_ids must be unique and match scores")
    n_codes = scores.shape[2]
    if n_codes < 1:
        raise ValueError("The fixed codebook cannot be empty")
    partitioned = np.partition(scores, kth=max(0, n_codes - 2), axis=-1)
    top1 = partitioned[..., -1]
    top2 = partitioned[..., -2] if n_codes > 1 else top1
    margins = (top1 - top2) / (scores.std(axis=-1) + 1e-6)
    confidence = margins.min(axis=0)
    consistent = np.all(codes == codes[:1], axis=0)
    selected = np.zeros(n, dtype=bool)
    consensus = codes[0]
    for code in np.unique(consensus[consistent]):
        candidates = np.flatnonzero(consistent & (consensus == code))
        best_confidence = confidence[candidates].max()
        tied = candidates[confidence[candidates] == best_confidence]
        winner = tied[np.argmin(glyph_ids[tied])]
        selected[winner] = True
    return {
        "selected": selected,
        "covered_ids": glyph_ids[selected],
        "codes": codes,
        "consensus_codes": consensus,
        "confidence": confidence,
        "consistent_before_collision": consistent,
        "collision_discards": int(np.count_nonzero(consistent) - np.count_nonzero(selected)),
    }


def check_support_only_design(design_matrix, remaining):
    """校验候选拟合器使用的标准支持张量布局。"""
    remaining = np.asarray(remaining, dtype=np.int64)
    expected = (len(SUPPORT_BLOCKS), len(remaining))
    if tuple(design_matrix.shape[:2]) != expected:
        raise ValueError(f"Support design must begin with {expected}")
    if remaining.min(initial=0) < 0 or remaining.max(initial=-1) >= K:
        raise ValueError("Invalid remaining glyph IDs")
