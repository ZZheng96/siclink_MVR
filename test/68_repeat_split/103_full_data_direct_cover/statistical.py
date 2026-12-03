"""实验103的统计、线性和固定字形码本候选。"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import dctn

from core import (
    EVAL_BLOCKS, SUPPORT_BLOCKS, bin_counts, transform_counts,
)

STATS_SPECS = [
    "prototype_sqrt10_cosine",
    "prototype_sqrt25_cosine",
    "prototype_sqrt50_cosine",
    "prototype_sqrt125_cosine",
    "prototype_sqrt250_cosine",
    "prototype_log25_cosine",
    "prototype_rate25_cosine",
    "prototype_binary25_cosine",
    "prototype_sqrt25_euclidean",
    "prototype_sqrt50_euclidean",
    "prototype_sqrt25_diag03",
    "prototype_sqrt25_diag07",
    "prototype_sqrt50_diag05",
    "eb_sqrt25_pca64",
    "eb_sqrt25_pca128",
    "ridge_glyph_dct8_alpha1",
    "ridge_glyph_dct16_alpha10",
    "ridge_glyph_dct16_alpha100",
    "ridge_ecc128_alpha10",
    "ridge_ecc256_alpha100",
]


def _base_state(name, remaining):
    return {
        "name": np.asarray(name),
        "remaining": np.asarray(remaining, dtype=np.int64),
        "support_blocks": np.asarray(SUPPORT_BLOCKS, dtype=np.int64),
        "eval_blocks": np.asarray(EVAL_BLOCKS, dtype=np.int64),
    }


def _prepare(counts, remaining, bin_ms, transform):
    """用全部16块估计标准化参数；块0-3的副本用于四次推理。"""
    binned = bin_counts(counts, bin_ms)
    transformed = transform_counts(binned, transform)
    support = transformed[list(SUPPORT_BLOCKS)][:, remaining, :].copy()
    evaluation = transformed[list(EVAL_BLOCKS)][:, remaining, :].copy()
    del transformed, binned
    flat = support.reshape(-1, support.shape[-1])
    mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = flat.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    support -= mean
    support /= scale
    evaluation -= mean
    evaluation /= scale
    if not np.isfinite(support).all() or not np.isfinite(evaluation).all():
        raise ValueError("Non-finite standardized features")
    return support, evaluation, mean, scale


def _score_embeddings(evaluation, codebook, metric, device):
    evaluation = np.asarray(evaluation, dtype=np.float32)
    codebook = np.asarray(codebook, dtype=np.float32)
    if evaluation.ndim != 3 or evaluation.shape[0] != 4 or codebook.ndim != 2:
        raise ValueError("Expected evaluation (4,n,d) and codebook (n,d)")
    if evaluation.shape[-1] != codebook.shape[1]:
        raise ValueError("Embedding/codebook dimension mismatch")
    codes = torch.from_numpy(codebook).to(device)
    if metric == "cosine":
        codes = F.normalize(codes, dim=1, eps=1e-12)
    elif metric == "euclidean":
        code_square = codes.square().sum(dim=1)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    repeats = []
    for repeat in range(4):
        rows = []
        for start in range(0, evaluation.shape[1], 256):
            query = torch.from_numpy(evaluation[repeat, start:start + 256]).to(device)
            if metric == "cosine":
                query = F.normalize(query, dim=1, eps=1e-12)
                score = query @ codes.T
            else:
                # 查询自身平方范数是行常数，不影响argmax、margin或码冲突裁决。
                score = 2 * query @ codes.T - code_square
            rows.append(score.float().cpu().numpy())
        repeats.append(np.concatenate(rows, axis=0).astype(np.float32, copy=False))
    return np.stack(repeats).astype(np.float32, copy=False)


def _prototype(name, support, evaluation, mean, scale, remaining, metric, device):
    centroids = support.mean(axis=0, dtype=np.float64).astype(np.float32)
    scores = _score_embeddings(evaluation, centroids, metric, device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "codebook": centroids, "metric": np.asarray(metric),
    })
    return scores, state


def _diag_prototype(name, support, evaluation, mean, scale, remaining, shrinkage, device):
    centroids = support.mean(axis=0, dtype=np.float64).astype(np.float32)
    within_ss = np.zeros(support.shape[-1], dtype=np.float64)
    for block in support:
        residual = block - centroids
        within_ss += np.square(residual).sum(axis=0, dtype=np.float64)
    within_var = within_ss / (support.shape[0] * support.shape[1])
    average = max(float(within_var.mean()), 1e-12)
    shrunk = (1 - shrinkage) * within_var + shrinkage * average
    shrunk = np.maximum(shrunk, max(average * 1e-8, 1e-12)).astype(np.float32)
    inverse_scale = 1 / np.sqrt(shrunk)
    centroids *= inverse_scale
    evaluation *= inverse_scale
    scores = _score_embeddings(evaluation, centroids, "euclidean", device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "within_variance": within_var.astype(np.float32),
        "shrunk_variance": shrunk, "codebook": centroids,
        "shrinkage": np.asarray(shrinkage, dtype=np.float32),
        "metric": np.asarray("euclidean"),
    })
    return scores, state


def _project(array, mean, basis, device):
    flat = np.asarray(array, dtype=np.float32).reshape(-1, array.shape[-1])
    basis_tensor = torch.from_numpy(basis).to(device)
    mean_tensor = torch.from_numpy(mean).to(device)
    output = []
    for start in range(0, len(flat), 1024):
        batch = torch.from_numpy(flat[start:start + 1024]).to(device)
        output.append(((batch - mean_tensor) @ basis_tensor).float().cpu().numpy())
    return np.concatenate(output).reshape(*array.shape[:-1], basis.shape[1]).astype(np.float32)


def _eb_prototype(name, support, evaluation, mean, scale, remaining, rank, device):
    # 四个session的类均值等权拟合PCA，避免某一日更多的重复支配基底。
    n_sessions = len(SUPPORT_BLOCKS) // len(EVAL_BLOCKS)
    session_means = support.reshape(n_sessions, 4, len(remaining), -1).mean(axis=1)
    fit = session_means.reshape(-1, support.shape[-1])
    q = max(1, min(rank, len(fit), fit.shape[1]))
    fit_tensor = torch.from_numpy(fit).to(device)
    pca_mean = fit_tensor.mean(dim=0)
    torch.manual_seed(101)
    _, _, components = torch.pca_lowrank(fit_tensor, q=q, center=True, niter=4)
    basis = components[:, :q].float().cpu().numpy()
    pca_mean_np = pca_mean.float().cpu().numpy()
    support_low = _project(support, pca_mean_np, basis, device)
    evaluation_low = _project(evaluation, pca_mean_np, basis, device)
    centroids = support_low.mean(axis=0, dtype=np.float64).astype(np.float32)
    grand = centroids.mean(axis=0, dtype=np.float64).astype(np.float32)
    noise_ss = np.zeros(q, dtype=np.float64)
    for block in support_low:
        residual = block - centroids
        noise_ss += np.square(residual).sum(axis=0, dtype=np.float64)
    sigma2 = noise_ss / (support_low.shape[0] * support_low.shape[1])
    if len(remaining) > 1:
        observed = centroids.var(axis=0, ddof=1, dtype=np.float64)
    else:
        observed = np.zeros(q, dtype=np.float64)
    tau2 = np.maximum(observed - sigma2 / support_low.shape[0], 0)
    weights = (tau2 / (tau2 + sigma2 / support_low.shape[0] + 1e-12)).astype(np.float32)
    codebook = grand + (centroids - grand) * weights
    scores = _score_embeddings(evaluation_low, codebook, "cosine", device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "pca_mean": pca_mean_np, "pca_basis": basis,
        "raw_centroids": centroids, "grand_centroid": grand,
        "sigma2": sigma2.astype(np.float32), "tau2": tau2.astype(np.float32),
        "eb_weights": weights, "codebook": codebook,
        "requested_rank": np.asarray(rank, dtype=np.int64),
        "metric": np.asarray("cosine"),
    })
    return scores, state


def _dct(images, cutoff):
    coefficients = dctn(np.asarray(images, dtype=np.float32), axes=(-2, -1), norm="ortho")
    return coefficients[:, :cutoff, :cutoff].reshape(len(images), -1).astype(np.float32)


def _ecc_codebook(images, bits):
    coefficients = _dct(images, 16)
    rng = np.random.default_rng(101)
    projection = rng.normal(size=(coefficients.shape[1], bits)).astype(np.float32)
    projection /= np.sqrt(coefficients.shape[1])
    codes = np.where(coefficients @ projection >= 0, 1.0, -1.0).astype(np.float32)
    packed = np.packbits(codes > 0, axis=1)
    if len(np.unique(packed, axis=0)) != len(images):
        raise ValueError(f"The frozen {bits}-bit glyph codebook is not unique")
    return codes, projection


def _fit_ridge(session_means, targets, alpha, device):
    x = np.asarray(session_means, dtype=np.float32).reshape(-1, session_means.shape[-1])
    y = np.asarray(targets, dtype=np.float32).reshape(-1, targets.shape[-1])
    x_mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    y_mean = y.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_tensor = torch.from_numpy(x - x_mean).to(device)
    y_tensor = torch.from_numpy(y - y_mean).to(device)
    gram = x_tensor.T @ x_tensor
    cross = x_tensor.T @ y_tensor
    regularizer = torch.eye(x.shape[1], dtype=torch.float32, device=device) * float(alpha)
    weights = torch.linalg.solve(gram + regularizer, cross).float().cpu().numpy()
    return weights, x_mean, y_mean


def _ridge_predict(evaluation, weights, x_mean, y_mean, device):
    weight_tensor = torch.from_numpy(weights).to(device)
    mean_tensor = torch.from_numpy(x_mean).to(device)
    bias_tensor = torch.from_numpy(y_mean).to(device)
    output = []
    for repeat in range(4):
        rows = []
        for start in range(0, evaluation.shape[1], 1024):
            batch = torch.from_numpy(evaluation[repeat, start:start + 1024]).to(device)
            rows.append(((batch - mean_tensor) @ weight_tensor + bias_tensor).float().cpu().numpy())
        output.append(np.concatenate(rows).astype(np.float32))
    return np.stack(output)


def _ridge_candidate(name, support, evaluation, mean, scale, remaining, images, device):
    n_sessions = len(SUPPORT_BLOCKS) // len(EVAL_BLOCKS)
    if name.startswith("ridge_glyph"):
        parts = name.split("_")
        dct_name = parts[2]
        cutoff = int(dct_name.replace("dct", ""))
        alpha = float(parts[3].replace("alpha", ""))
        full_codes = _dct(images, cutoff)
        codebook = full_codes[remaining]
        code_mean = codebook.mean(axis=0, dtype=np.float64).astype(np.float32)
        code_scale = codebook.std(axis=0, dtype=np.float64).astype(np.float32)
        code_scale = np.maximum(code_scale, 1e-6)
        normalized_codes = (codebook - code_mean) / code_scale
        targets = np.tile(normalized_codes, (n_sessions, 1))
        kind = "glyph_dct"
        extra = {"dct_cutoff": np.asarray(cutoff, dtype=np.int64)}
    else:
        bits = int(name.split("_")[1].replace("ecc", ""))
        alpha = float(name.split("_")[2].replace("alpha", ""))
        full_codes, projection = _ecc_codebook(images, bits)
        normalized_codes = full_codes[remaining]
        code_mean = np.zeros(normalized_codes.shape[1], dtype=np.float32)
        code_scale = np.ones(normalized_codes.shape[1], dtype=np.float32)
        targets = np.tile(normalized_codes, (n_sessions, 1))
        kind = "glyph_ecc"
        extra = {"ecc_projection": projection, "ecc_bits": np.asarray(bits, dtype=np.int64)}
    session_means = support.reshape(n_sessions, 4, len(remaining), -1).mean(axis=1)
    weights, x_mean, y_mean = _fit_ridge(session_means, targets, alpha, device)
    predicted = _ridge_predict(evaluation, weights, x_mean, y_mean, device)
    if kind == "glyph_ecc":
        predicted = np.where(predicted >= 0, 1.0, -1.0).astype(np.float32)
        scores = _score_embeddings(predicted, normalized_codes, "cosine", device)
    else:
        scores = _score_embeddings(predicted, normalized_codes, "cosine", device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "fit_x_mean": x_mean, "fit_y_mean": y_mean,
        "ridge_weights": weights, "alpha": np.asarray(alpha, dtype=np.float32),
        "codebook": normalized_codes, "code_mean": code_mean, "code_scale": code_scale,
        "codebook_kind": np.asarray(kind), "metric": np.asarray("cosine"),
        **extra,
    })
    return scores, state


def run_statistical(spec, counts, remaining, images, device="cuda"):
    """拟合一个冻结统计候选，并返回四次直接码分数和无pickle状态。"""
    name = spec["name"] if isinstance(spec, dict) else str(spec)
    if name not in STATS_SPECS:
        raise ValueError(f"Unknown statistical candidate: {name}")
    remaining = np.asarray(remaining, dtype=np.int64)
    if remaining.ndim != 1 or not len(remaining) or len(np.unique(remaining)) != len(remaining):
        raise ValueError("remaining must be a nonempty unique 1-D array")
    if name.startswith("prototype_sqrt") or name.startswith("eb_sqrt"):
        transform = "sqrt"
    elif "_log" in name:
        transform = "log"
    elif "_rate" in name:
        transform = "rate"
    elif "_binary" in name:
        transform = "binary"
    else:
        transform = "sqrt"
    if name.startswith("eb_"):
        bin_ms = 25
    elif name.startswith("ridge_"):
        bin_ms = 50
    else:
        digits = "".join(character for character in name.split("_")[1] if character.isdigit())
        bin_ms = int(digits)
    support, evaluation, mean, scale = _prepare(counts, remaining, bin_ms, transform)
    if name.startswith("prototype_"):
        if "_diag" in name:
            shrinkage = {"03": 0.3, "07": 0.7, "05": 0.5}[name.rsplit("diag", 1)[1]]
            return _diag_prototype(
                name, support, evaluation, mean, scale, remaining, shrinkage, device
            )
        metric = "euclidean" if name.endswith("euclidean") else "cosine"
        return _prototype(name, support, evaluation, mean, scale, remaining, metric, device)
    if name.startswith("eb_"):
        rank = int(name.rsplit("pca", 1)[1])
        return _eb_prototype(name, support, evaluation, mean, scale, remaining, rank, device)
    return _ridge_candidate(name, support, evaluation, mean, scale, remaining, images, device)
