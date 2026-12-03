"""实验103的Kaggle Task3三种子直接固定码本候选。"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for path in (str(ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from core import EVAL_BLOCKS, SUPPORT_BLOCKS, bin_counts  # noqa: E402
from src.encoding import response_scores  # noqa: E402
from src.final import (  # noqa: E402
    apply_session_normalizer,
    fit_full,
    fit_session_normalizer,
    row_zscore,
)
from src.neural import SpikeClassifier, predict_logits  # noqa: E402
from src.retrieval import softmax_dct_similarity  # noqa: E402
from src.ridge import RidgePath, dct_encode  # noqa: E402

CANDIDATE_NAME = "kaggle_task3_seed3_fusion"
N_BLOCKS = 16
N_UNITS = 134
N_BASE_BINS = 50
N_FEATURES = 670
DCT_CUTOFF = 16
HIDDEN = 512
EPOCHS = 7
SEEDS = (42, 202, 777)
ENCODING_ALPHA = 0.01
CONFIG = {
    "name": CANDIDATE_NAME,
    "bin_ms": 50,
    "input_dim": N_FEATURES,
    "fit_blocks": list(SUPPORT_BLOCKS),
    "inference_blocks": list(EVAL_BLOCKS),
    "normalizer": "one log1p normalizer fitted on all blocks 0-15",
    "session1_normalizer_fitted": True,
    "architecture": "SpikeClassifier",
    "hidden": HIDDEN,
    "dropout": 0.2,
    "apply_log": False,
    "epochs": EPOCHS,
    "seeds": list(SEEDS),
    "optimizer": "AdamW",
    "learning_rate": 3e-4,
    "weight_decay": 1e-3,
    "batch_size": 256,
    "label_smoothing": 0.05,
    "fresh_initialization_per_call": True,
    "resume_policy": "ignored; never load checkpoints or previous-round state",
    "mlp_ensemble": "arithmetic mean of logits in seed order 42/202/777",
    "encoding": "sessions1-4 per-class repeat means; log1p; DCT16 RidgePath",
    "encoding_alpha": ENCODING_ALPHA,
    "continuous": "temperature-1 softmax-DCT of mean logits",
    "continuous_centering": "full image-bank column mean before remaining subset",
    "fusion": "equal mean of independent row-z MLP/encoding/continuous scores",
    "code_columns": "sorted remaining-array positions; direct argmax only",
}


def _remaining_array(remaining, upper_bound):
    remaining = np.asarray(remaining, dtype=np.int64)
    if remaining.ndim != 1 or not len(remaining):
        raise ValueError("remaining must be a nonempty 1-D array")
    if not np.all(remaining[1:] > remaining[:-1]):
        raise ValueError("remaining must be strictly increasing and unique")
    if remaining[0] < 0 or remaining[-1] >= upper_bound:
        raise ValueError("remaining contains an out-of-range glyph ID")
    return remaining


def prepare_round(counts5, remaining):
    """用全部16块拟合共享log1p标准化器，并准备分类与编码数据。"""
    counts5 = np.asarray(counts5)
    if counts5.ndim != 3 or counts5.shape[0] != N_BLOCKS or counts5.shape[2] != N_UNITS * N_BASE_BINS:
        raise ValueError("counts5 must have shape (16, n_glyphs, 6700)")
    remaining = _remaining_array(remaining, counts5.shape[1])
    binned = bin_counts(counts5, 50)
    selected = binned[:, remaining, :].astype(np.float32, copy=False)
    del binned
    support = selected[list(SUPPORT_BLOCKS)].copy()
    evaluation = selected[list(EVAL_BLOCKS)].copy()
    del selected
    n = len(remaining)
    if support.shape != (len(SUPPORT_BLOCKS), n, N_FEATURES):
        raise ValueError(f"Unexpected support shape: {support.shape}")

    normalizer = fit_session_normalizer(support.reshape(-1, N_FEATURES))
    train_x = apply_session_normalizer(support, normalizer).reshape(-1, N_FEATURES)
    train_y = np.tile(np.arange(n, dtype=np.int64), len(SUPPORT_BLOCKS))
    normalized_evaluation = apply_session_normalizer(evaluation, normalizer).astype(
        np.float32, copy=False
    )
    if not np.isfinite(train_x).all() or not np.isfinite(normalized_evaluation).all():
        raise ValueError("Non-finite normalized features")
    return support, evaluation, train_x, train_y, normalized_evaluation, normalizer


def train_round_seed(round_dir, remaining, train_x, train_y, seed, device="cuda", resume=False):
    """构造并训练一个全新的种子模型；resume刻意不触发任何加载。"""
    del resume
    if seed not in SEEDS:
        raise ValueError(f"Unsupported frozen seed: {seed}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = SpikeClassifier(
        N_FEATURES,
        n_classes=len(remaining),
        hidden=HIDDEN,
        dropout=0.2,
        apply_log=False,
    )
    history = fit_full(
        model,
        train_x,
        train_y,
        Path(round_dir) / f"classifier_seed{seed}.pt",
        epochs=EPOCHS,
        regression=False,
        learning_rate=3e-4,
        weight_decay=1e-3,
        batch_size=256,
        device=device,
        seed=seed,
    )
    model.eval()
    return model, history


def fit_round_encoding(support, remaining, bank_coefficients):
    """在sessions1-4各自的四次repeat均值上拟合固定DCT16 Ridge。"""
    n = len(remaining)
    support = np.asarray(support, dtype=np.float32)
    if support.shape != (len(SUPPORT_BLOCKS), n, N_FEATURES):
        raise ValueError("Encoding support must contain all blocks 0-15")
    n_sessions = len(SUPPORT_BLOCKS) // len(EVAL_BLOCKS)
    session_means = support.reshape(n_sessions, 4, n, N_FEATURES).mean(axis=1, dtype=np.float32)
    neural = np.log1p(session_means).reshape(n_sessions * n, N_FEATURES)
    glyph_targets = np.tile(bank_coefficients[remaining], (n_sessions, 1, 1)).reshape(n_sessions * n, -1)
    ridge = RidgePath().fit(glyph_targets, neural)
    model = ridge.model(ENCODING_ALPHA)
    prototypes = model.predict(bank_coefficients[remaining]).astype(np.float32, copy=False)
    if prototypes.shape != (n, N_FEATURES) or not np.isfinite(prototypes).all():
        raise ValueError("Invalid encoding prototypes")
    return prototypes, model


def average_seed_logits(seed_logits):
    """按固定配方对三个种子的logits做float32算术平均。"""
    logits = np.asarray(seed_logits, dtype=np.float32)
    if logits.ndim != 3 or logits.shape[0] != len(SEEDS) or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits with shape (3, n_glyphs, n_classes)")
    averaged = np.zeros(logits.shape[1:], dtype=np.float32)
    for item in logits:
        averaged += item / len(SEEDS)
    return averaged


def fuse_task3_scores(mlp_scores, encoding_scores, continuous_scores):
    """三路分别沿码列做row-z，再等权平均。"""
    scores = (
        row_zscore(mlp_scores)
        + row_zscore(encoding_scores)
        + row_zscore(continuous_scores)
    ) / 3.0
    return scores.astype(np.float32, copy=False)


def _model_state(seed, model):
    return {
        f"model_seed{seed}__{name.replace('.', '__')}": value.detach().cpu().numpy().copy()
        for name, value in model.state_dict().items()
    }


def run_kaggle_task3(
    spec, counts5, remaining, images, round_dir, device="cuda", resume=False
):
    """训练本轮三种子候选，返回(4,n,n)直接分数及纯NumPy可恢复状态。"""
    name = spec["name"] if isinstance(spec, dict) else str(spec)
    if name != CANDIDATE_NAME:
        raise ValueError(f"Unknown Kaggle Task3 candidate: {name}")
    del resume  # 每次调用均全新训练；绝不加载本轮或跨轮检查点。
    device = str(device)
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    counts5 = np.asarray(counts5)
    if counts5.ndim != 3:
        raise ValueError("counts5 must be a 3-D array")
    remaining = _remaining_array(remaining, counts5.shape[1])
    images = np.asarray(images, dtype=np.float32)
    if (
        images.ndim != 3
        or images.shape[1:] != (64, 64)
        or images.shape[0] < counts5.shape[1]
    ):
        raise ValueError("images must contain the complete glyph bank")
    round_dir = Path(round_dir)
    round_dir.mkdir(parents=True, exist_ok=True)

    support, evaluation, train_x, train_y, normalized_evaluation, normalizer = prepare_round(
        counts5, remaining
    )
    bank_coefficients = dct_encode(images, DCT_CUTOFF).astype(np.float32, copy=False)
    bank_mean = bank_coefficients.mean(axis=0, keepdims=True).astype(np.float32, copy=False)
    centered_full = bank_coefficients - bank_mean

    models = []
    histories = {}
    for seed in SEEDS:
        model, history = train_round_seed(
            round_dir, remaining, train_x, train_y, seed, device=device, resume=False
        )
        models.append(model)
        histories[seed] = history
    prototypes, encoding_model = fit_round_encoding(support, remaining, bank_coefficients)

    state = {
        "name": np.asarray(CANDIDATE_NAME),
        "schema": np.asarray(1, dtype=np.int64),
        "config_json": np.asarray(json.dumps(
            {**CONFIG, "device": device}, ensure_ascii=False, sort_keys=True, allow_nan=False
        )),
        "remaining": remaining.copy(),
        "support_blocks": np.asarray(SUPPORT_BLOCKS, dtype=np.int64),
        "eval_blocks": np.asarray(EVAL_BLOCKS, dtype=np.int64),
        "seeds": np.asarray(SEEDS, dtype=np.int64),
        "normalizer_mean": np.asarray(normalizer[0], dtype=np.float32),
        "normalizer_scale": np.asarray(normalizer[1], dtype=np.float32),
        "encoding_prototypes": prototypes.copy(),
        "encoding_alpha": np.asarray(ENCODING_ALPHA, dtype=np.float32),
        "encoding_x_mean": encoding_model.x_mean.copy(),
        "encoding_x_scale": encoding_model.x_scale.copy(),
        "encoding_weights": encoding_model.weights.copy(),
        "encoding_bias": encoding_model.bias.copy(),
        "bank_coefficients": bank_coefficients.copy(),
        "bank_column_mean": bank_mean.copy(),
        "fresh_initialization": np.asarray(True),
    }
    for seed, model in zip(SEEDS, models):
        state.update(_model_state(seed, model))
        state[f"history_seed{seed}_epoch"] = np.asarray(
            [row["epoch"] for row in histories[seed]], dtype=np.int64
        )
        state[f"history_seed{seed}_train_loss"] = np.asarray(
            [row["train_loss"] for row in histories[seed]], dtype=np.float32
        )

    n = len(remaining)
    repeats = []
    for repeat in range(len(EVAL_BLOCKS)):
        mlp_scores = average_seed_logits([
            predict_logits(model, normalized_evaluation[repeat], device=device)
            for model in models
        ])
        encoding_scores = response_scores(
            np.log1p(evaluation[repeat]), prototypes, metric="mse", device=device
        )
        continuous_scores = softmax_dct_similarity(
            mlp_scores, centered_full[remaining], device=device
        )
        repeats.append(fuse_task3_scores(mlp_scores, encoding_scores, continuous_scores))
    scores = np.stack(repeats).astype(np.float32, copy=False)
    if scores.shape != (4, n, n) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid fused scores: {scores.shape}")

    for key, value in state.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"Object arrays are not valid model state: {key}")
        state[key] = array
    del models
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return scores, state
