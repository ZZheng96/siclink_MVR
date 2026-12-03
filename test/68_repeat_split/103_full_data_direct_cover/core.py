"""实验103的数据层与固定码本直接覆盖原语。

16个块全部参与预处理、提取器或码本拟合，其中块0-3同时用于四次推理。
这是样本内target-guided诊断；每个repeat独立产生离散码，禁止跨repeat指派或按真实身份重标码。
"""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset"
WORK = ROOT / "data/derived/full_data_direct_cover_v1"
SOURCE_CACHE = ROOT / "data/derived/open_feature_cover_v1"
CACHE = SOURCE_CACHE / "counts5.npy"
CACHE_META = SOURCE_CACHE / "counts5.json"
K = 2748
N_UNITS = 134
N_BLOCKS = 16
BASE_BIN_MS = 5
N_BASE_BINS = 50
EVAL_BLOCKS = (0, 1, 2, 3)
SUPPORT_BLOCKS = tuple(range(16))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_counts():
    """只读加载实验101已验证缓存；缺失或失效时停止而非改写来源。"""
    expected_shape = (N_BLOCKS, K, N_UNITS * N_BASE_BINS)
    if not CACHE.is_file() or not CACHE_META.is_file():
        raise FileNotFoundError("The validated read-only experiment 101 count cache is required")
    metadata = json.loads(CACHE_META.read_text(encoding="utf-8"))
    if (
        metadata.get("schema") != 1
        or metadata.get("shape") != list(expected_shape)
        or metadata.get("dtype") != "float32"
        or metadata.get("base_bin_ms") != BASE_BIN_MS
    ):
        raise ValueError("Read-only count cache metadata mismatch")
    counts = np.load(CACHE, mmap_mode="r", allow_pickle=False)
    if counts.shape != expected_shape or counts.dtype != np.float32:
        raise ValueError(f"Unexpected count cache shape or dtype: {counts.shape}/{counts.dtype}")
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
    """返回全部16个拟合块；其中0-3同时是四次推理输入。"""
    assert SUPPORT_BLOCKS == tuple(range(N_BLOCKS))
    assert set(EVAL_BLOCKS).issubset(SUPPORT_BLOCKS)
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
    """校验候选拟合器使用全部16块的标准支持张量布局。"""
    remaining = np.asarray(remaining, dtype=np.int64)
    expected = (len(SUPPORT_BLOCKS), len(remaining))
    if tuple(design_matrix.shape[:2]) != expected:
        raise ValueError(f"Support design must begin with {expected}")
    if remaining.min(initial=0) < 0 or remaining.max(initial=-1) >= K:
        raise ValueError("Invalid remaining glyph IDs")
