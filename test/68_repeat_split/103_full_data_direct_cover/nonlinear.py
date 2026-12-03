"""实验103的非线性重复不变表征与固定字形码候选。"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from core import atomic_json
from statistical import (
    _base_state, _dct, _ecc_codebook, _prepare, _score_embeddings,
)

NONLINEAR_SPECS = [
    "supcon_mlp25",
    "supcon_mlp50",
    "supcon_temporal25",
    "glyph_dct_mlp50",
    "glyph_ecc_mlp50",
]


class RepresentationNet(nn.Module):
    def __init__(self, n_features, output_dim, temporal=False):
        super().__init__()
        self.n_features = n_features
        self.output_dim = output_dim
        self.temporal = temporal
        if temporal:
            if n_features != 134 * 10:
                raise ValueError("Temporal25 expects 134 units and 10 time bins")
            self.temporal_conv = nn.Conv1d(
                134, 268, kernel_size=3, padding=1, groups=134
            )
            head_input = 268 * 10
        else:
            head_input = n_features
        self.head = nn.Sequential(
            nn.LayerNorm(head_input),
            nn.Linear(head_input, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, output_dim),
        )

    def forward(self, features):
        if self.temporal:
            features = features.reshape(-1, 134, 10)
            features = F.silu(self.temporal_conv(features)).flatten(1)
        return self.head(features)


def _seed():
    np.random.seed(101)
    torch.manual_seed(101)
    torch.cuda.manual_seed_all(101)


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)


def _model_state(model):
    return {
        "model_" + name.replace(".", "__"): value.detach().cpu().numpy().copy()
        for name, value in model.state_dict().items()
    }


def _supcon_loss(embeddings, labels, temperature=0.1):
    embeddings = F.normalize(embeddings, dim=1, eps=1e-12)
    similarities = embeddings @ embeddings.T / temperature
    self_mask = torch.eye(len(embeddings), dtype=torch.bool, device=embeddings.device)
    similarities = similarities.masked_fill(self_mask, -1e4)
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    positive_count = positives.sum(dim=1)
    if not torch.all(positive_count > 0):
        raise ValueError("Every SupCon query must have a same-glyph positive")
    log_probability = similarities - torch.logsumexp(similarities, dim=1, keepdim=True)
    mean_log_positive = (log_probability * positives).sum(dim=1) / positive_count
    return -mean_log_positive.mean()


def _fit_supcon(model, support, epochs, round_dir, device):
    support_tensor = torch.from_numpy(support).to(device)
    n_repeats, n_classes, n_features = support.shape
    optimizer = _optimizer(model)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(n_classes, device=device)
        total_loss = 0.0
        batches = 0
        for start in range(0, n_classes, 32):
            classes = permutation[start:start + 32]
            p = len(classes)
            repeats = torch.randint(0, n_repeats, (p, 4), device=device)
            batch = support_tensor[repeats, classes[:, None]].reshape(-1, n_features)
            labels = classes[:, None].expand(-1, 4).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = _supcon_loss(model(batch), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        row = {"epoch": epoch, "train_loss": total_loss / batches, "batches": batches}
        history.append(row)
        print(f"SupCon epoch={epoch}/{epochs} loss={row['train_loss']:.8f}", flush=True)
    atomic_json(round_dir / "history.json", history)
    return history


@torch.inference_mode()
def _predict(model, features, device):
    flat = np.asarray(features, dtype=np.float32).reshape(-1, features.shape[-1])
    output = []
    for start in range(0, len(flat), 512):
        batch = torch.from_numpy(flat[start:start + 512]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            prediction = model(batch)
        output.append(prediction.float().cpu().numpy())
    return np.concatenate(output).reshape(*features.shape[:-1], model.output_dim).astype(np.float32)


def _supcon_candidate(name, support, evaluation, mean, scale, remaining, round_dir, device):
    temporal = name == "supcon_temporal25"
    model = RepresentationNet(support.shape[-1], 128, temporal=temporal).to(device)
    history = _fit_supcon(model, support, 30, round_dir, device)
    model.eval()
    support_embedding = _predict(model, support, device)
    evaluation_embedding = _predict(model, evaluation, device)
    centroids = support_embedding.mean(axis=0, dtype=np.float64).astype(np.float32)
    scores = _score_embeddings(evaluation_embedding, centroids, "cosine", device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "codebook": centroids, "metric": np.asarray("cosine"),
        "architecture": np.asarray("temporal" if temporal else "mlp"),
        "n_features": np.asarray(support.shape[-1], dtype=np.int64),
        "output_dim": np.asarray(128, dtype=np.int64),
        "epochs": np.asarray(30, dtype=np.int64),
        "final_train_loss": np.asarray(history[-1]["train_loss"], dtype=np.float32),
        **_model_state(model),
    })
    return scores, state


def _fit_code_model(model, support, targets, epochs, loss_kind, round_dir, device):
    n_repeats, n_classes, n_features = support.shape
    x = torch.from_numpy(support.reshape(-1, n_features)).to(device)
    labels = torch.from_numpy(np.tile(np.arange(n_classes), n_repeats)).to(device)
    codebook = torch.from_numpy(targets).to(device)
    optimizer = _optimizer(model)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x), device=device)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(x), 256):
            indices = permutation[start:start + 256]
            batch = x[indices]
            target = codebook[labels[indices]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                prediction = model(batch)
                if loss_kind == "bce":
                    target = (target + 1) / 2
                    loss = F.binary_cross_entropy_with_logits(prediction.float(), target.float())
                else:
                    mse = F.mse_loss(prediction.float(), target.float())
                    cosine = 1 - F.cosine_similarity(prediction.float(), target.float(), dim=1).mean()
                    loss = mse + 0.1 * cosine
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        row = {"epoch": epoch, "train_loss": total_loss / batches, "batches": batches}
        history.append(row)
        print(f"{loss_kind} epoch={epoch}/{epochs} loss={row['train_loss']:.8f}", flush=True)
    atomic_json(round_dir / "history.json", history)
    model.eval()
    return history


def _glyph_dct_candidate(name, support, evaluation, mean, scale, remaining, images, round_dir, device):
    codebook = _dct(images, 8)[remaining]
    code_mean = codebook.mean(axis=0, dtype=np.float64).astype(np.float32)
    code_scale = codebook.std(axis=0, dtype=np.float64).astype(np.float32)
    code_scale = np.maximum(code_scale, 1e-6)
    normalized_codes = (codebook - code_mean) / code_scale
    model = RepresentationNet(support.shape[-1], 64).to(device)
    history = _fit_code_model(
        model, support, normalized_codes, 30, "dct", round_dir, device
    )
    predicted = _predict(model, evaluation, device)
    scores = _score_embeddings(predicted, normalized_codes, "cosine", device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "codebook": normalized_codes, "code_mean": code_mean, "code_scale": code_scale,
        "metric": np.asarray("cosine"), "architecture": np.asarray("mlp"),
        "n_features": np.asarray(support.shape[-1], dtype=np.int64),
        "output_dim": np.asarray(64, dtype=np.int64),
        "epochs": np.asarray(30, dtype=np.int64),
        "final_train_loss": np.asarray(history[-1]["train_loss"], dtype=np.float32),
        **_model_state(model),
    })
    return scores, state


def _glyph_ecc_candidate(name, support, evaluation, mean, scale, remaining, images, round_dir, device):
    full_codes, projection = _ecc_codebook(images, 128)
    codebook = full_codes[remaining]
    model = RepresentationNet(support.shape[-1], 128).to(device)
    history = _fit_code_model(model, support, codebook, 20, "bce", round_dir, device)
    predicted = _predict(model, evaluation, device)
    predicted = np.where(predicted >= 0, 1.0, -1.0).astype(np.float32)
    scores = _score_embeddings(predicted, codebook, "cosine", device)
    state = _base_state(name, remaining)
    state.update({
        "feature_mean": mean, "feature_scale": scale,
        "codebook": codebook, "ecc_projection": projection,
        "ecc_bits": np.asarray(128, dtype=np.int64),
        "metric": np.asarray("cosine_hamming"), "architecture": np.asarray("mlp"),
        "n_features": np.asarray(support.shape[-1], dtype=np.int64),
        "output_dim": np.asarray(128, dtype=np.int64),
        "epochs": np.asarray(20, dtype=np.int64),
        "final_train_loss": np.asarray(history[-1]["train_loss"], dtype=np.float32),
        **_model_state(model),
    })
    return scores, state


def run_nonlinear(spec, counts, remaining, images, round_dir, device="cuda"):
    """从零训练一个冻结非线性候选；全部16块拟合，块0-3同时推理。"""
    name = spec["name"] if isinstance(spec, dict) else str(spec)
    if name not in NONLINEAR_SPECS:
        raise ValueError(f"Unknown nonlinear candidate: {name}")
    remaining = np.asarray(remaining, dtype=np.int64)
    if remaining.ndim != 1 or not len(remaining) or len(np.unique(remaining)) != len(remaining):
        raise ValueError("remaining must be a nonempty unique 1-D array")
    _seed()
    bin_ms = 25 if name.endswith("25") or "temporal25" in name else 50
    support, evaluation, mean, scale = _prepare(counts, remaining, bin_ms, "sqrt")
    round_dir.mkdir(parents=True, exist_ok=True)
    if name.startswith("supcon_"):
        return _supcon_candidate(
            name, support, evaluation, mean, scale, remaining, round_dir, device
        )
    if name == "glyph_dct_mlp50":
        return _glyph_dct_candidate(
            name, support, evaluation, mean, scale, remaining, images, round_dir, device
        )
    return _glyph_ecc_candidate(
        name, support, evaluation, mean, scale, remaining, images, round_dir, device
    )
