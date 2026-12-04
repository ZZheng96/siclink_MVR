"""Task2 期望官方 OCF 结构候选：公开单折、冻结门和完整官方相似度矩阵。"""

import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

import src.final as prod
import src.reranker as reranker_module
from src.dataloader import load_images
from src.evaluation import score_predictions
from src.features import load_feature_blocks
from src.splits import make_split

CACHE = ROOT / "test/.cache/112_expected_ocf_decode"
SOURCE = ROOT / "test/.cache/evaluate_final_task23_v1"
MODELS = SOURCE / "models"
CONFIG_PATH = ROOT / "src/final_config_v5.json"
PREREGISTRATION = OUT / "preregistration.json"
RESULTS_PATH = OUT / "RESULTS.json"
MATRIX_PATH = CACHE / "official_ocf_similarity.npy"
MATRIX_METADATA = CACHE / "matrix_metadata.json"
MATRIX_PROGRESS = CACHE / "matrix_progress.json"
SPLIT_SEED = 42
PICTURE_SEED = 123
REPLAY_TOLERANCE = 1e-5
HELDOUT_GATE = 1.0
CONTINUATION_THRESHOLD = 0.3
MATRIX_BATCH_SIZE = 4096
MATRIX_TARGET_BLOCK = 8
MATRIX_CANDIDATE_BLOCK = 1024
SYMMETRY_TOLERANCE = 1e-4


def file_sha256(path):
    """分块计算文件哈希，避免一次性读入大型模型或矩阵。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(values, dtype=None):
    """对连续数组的精确字节计算哈希。"""
    array = np.asarray(values, dtype=dtype)
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, value):
    """以禁止 NaN 的 JSON 保存可审计结果。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def verify_record(relative_path, expected):
    """核对一个只读输入的大小与 SHA256。"""
    path = ROOT / relative_path
    actual = {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}
    if "size_bytes" in expected and actual["size_bytes"] != expected["size_bytes"]:
        raise RuntimeError(f"只读输入大小改变: {relative_path}")
    if actual["sha256"] != expected["sha256"]:
        raise RuntimeError(f"只读输入 SHA256 改变: {relative_path}")
    return actual


def verify_prediction_sources(preregistration, include_heldout_baseline=False):
    """预测前后用同一函数核对配置与全部源模型。"""
    frozen = preregistration["frozen_sources"]
    records = {
        frozen["config"]["path"]: verify_record(
            frozen["config"]["path"], frozen["config"]
        )
    }
    for relative_path, expected in frozen["models"].items():
        records[relative_path] = verify_record(relative_path, expected)
    verify_record(
        frozen["baseline_results"]["path"], frozen["baseline_results"]
    )
    baseline_paths = ["test/.cache/evaluate_final_task23_v1/task2/tune_final.npz"]
    if include_heldout_baseline:
        baseline_paths.append("test/.cache/evaluate_final_task23_v1/task2/heldout_final.npz")
    for relative_path in baseline_paths:
        verify_record(relative_path, frozen["baseline_predictions"][relative_path])
    return records


def public_protocol(blocks, n_images):
    """重建公开 session4 及固定 RNG123 图片划分。"""
    split = make_split(blocks, "task2", seed=SPLIT_SEED, validation_session="session4")
    order = np.random.default_rng(PICTURE_SEED).permutation(n_images)
    partitions = {"tune": np.sort(order[:256]), "heldout": np.sort(order[256:768])}
    assert n_images == 2748
    assert len(partitions["tune"]) == 256 and len(partitions["heldout"]) == 512
    assert not np.intersect1d(partitions["tune"], partitions["heldout"]).size
    return split, partitions


def stable_top(scores, top_n=32):
    """统一使用稳定降序排名，平分时较小 glyph ID 优先。"""
    return np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :top_n].astype(np.int64)


def expected_utility(raw_logits, similarity):
    """由未标准化 logits 计算 p=softmax(L,1) 与 U=p@S/100。"""
    logits = np.asarray(raw_logits, dtype=np.float64)
    matrix = np.asarray(similarity, dtype=np.float64)
    if logits.ndim != 2 or matrix.ndim != 2:
        raise ValueError("logits 与 similarity 必须为二维")
    if matrix.shape != (logits.shape[1], logits.shape[1]):
        raise ValueError("相似度矩阵必须是类别数对应的方阵")
    if not np.isfinite(logits).all() or not np.isfinite(matrix).all():
        raise ValueError("期望效用输入必须全部有限")
    shifted = logits - logits.max(axis=1, keepdims=True)
    unnormalized = np.exp(shifted)
    probabilities = unnormalized / unnormalized.sum(axis=1, keepdims=True)
    return probabilities @ matrix / 100.0


def symmetry_pairs(n_images, count):
    """固定生成不重复的非对角无向字对，用于两个方向的官方核验。"""
    rng = np.random.default_rng(20261204)
    pairs = set()
    while len(pairs) < count:
        y, c = sorted(rng.choice(n_images, size=2, replace=False).tolist())
        pairs.add((y, c))
    return np.asarray(sorted(pairs), dtype=np.int64)


def official_pair_scores(images, pairs, device, batch_size):
    """分别计算 OCF(images[c],images[y]) 及其反方向。"""
    forward = score_predictions(
        images[pairs[:, 1]], images[pairs[:, 0]], device=device, batch_size=batch_size
    )
    reverse = score_predictions(
        images[pairs[:, 0]], images[pairs[:, 1]], device=device, batch_size=batch_size
    )
    return forward, reverse


def check_symmetry_samples(images, device, batch_size, count=8):
    """小规模记录官方两个方向的原生差异，不做对称化或近似替代。"""
    pairs = symmetry_pairs(len(images), count)
    forward, reverse = official_pair_scores(images, pairs, device, batch_size)
    error = np.abs(forward - reverse)
    if not np.isfinite(error).all():
        raise RuntimeError("官方 OCF 随机对称对含非有限值")
    return {
        "pairs": count,
        "official_directional_asymmetry_max_absolute": float(error.max(initial=0)),
        "note": "official implementation is directional; both directions will be computed independently",
    }


def matrix_source_manifest(images):
    """记录矩阵唯一依赖的公开字图和官方实现版本。"""
    source_paths = [
        "src/evaluation.py", "src/ocf/score.py", "src/ocf/ocf_cuda.py", "src/ocf/ocf_native.py"
    ]
    return {
        "binary_images_sha256": array_sha256(images, dtype=np.float32),
        "official_source_sha256": {path: file_sha256(ROOT / path) for path in source_paths},
        "definition": "S[y,c]=score_predictions(images[c],images[y]); full directed pairs",
        "shape": [len(images), len(images)],
        "dtype": "float32",
    }


def build_or_load_similarity(images, device):
    """完整计算官方矩阵；target block 可断点重算，绝不以对称复制填充。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    expected_manifest = matrix_source_manifest(images)
    if MATRIX_PATH.exists() and MATRIX_METADATA.exists():
        metadata = json.loads(MATRIX_METADATA.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete" or metadata.get("provenance") != expected_manifest:
            raise RuntimeError("已有矩阵元数据与当前公开字图/官方源码不一致")
        matrix = np.load(MATRIX_PATH, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(images), len(images)) or matrix.dtype != np.float32:
            raise RuntimeError("已有官方矩阵 shape/dtype 不符")
        if file_sha256(MATRIX_PATH) != metadata.get("npy_sha256"):
            raise RuntimeError("已有官方矩阵 SHA256 不符")
        print("加载已完成的官方 OCF 矩阵", flush=True)
        return matrix, metadata

    preflight = check_symmetry_samples(images, device, MATRIX_BATCH_SIZE, count=8)
    diagonal = score_predictions(images, images, device=device, batch_size=MATRIX_BATCH_SIZE)
    if not np.array_equal(diagonal, np.full(len(images), 100.0)):
        raise RuntimeError("官方 OCF 对角线并非全部精确等于100")
    print(f"矩阵预检通过: {preflight}", flush=True)

    if MATRIX_PATH.exists():
        matrix = np.lib.format.open_memmap(MATRIX_PATH, mode="r+", dtype=np.float32)
        if matrix.shape != (len(images), len(images)):
            raise RuntimeError("未完成矩阵 shape 不符，拒绝混用")
        progress = json.loads(MATRIX_PROGRESS.read_text(encoding="utf-8"))
        if progress["provenance"] != expected_manifest:
            raise RuntimeError("未完成矩阵来源不一致，拒绝续算")
        completed = set(progress.get("completed_target_starts", []))
    else:
        matrix = np.lib.format.open_memmap(
            MATRIX_PATH, mode="w+", dtype=np.float32, shape=(len(images), len(images))
        )
        matrix[:] = np.nan
        matrix.flush()
        completed = set()
        write_json(MATRIX_PROGRESS, {
            "status": "running", "provenance": expected_manifest, "completed_target_starts": []
        })

    started = time.perf_counter()
    n = len(images)
    total_blocks = (n + MATRIX_TARGET_BLOCK - 1) // MATRIX_TARGET_BLOCK
    for block_index, y_start in enumerate(range(0, n, MATRIX_TARGET_BLOCK)):
        if y_start in completed:
            continue
        y_stop = min(y_start + MATRIX_TARGET_BLOCK, n)
        for c_start in range(0, n, MATRIX_CANDIDATE_BLOCK):
            c_stop = min(c_start + MATRIX_CANDIDATE_BLOCK, n)
            width = c_stop - c_start
            # C-order 展平后先固定 y、再遍历 c，与下面的 (y,c) 写入完全一致。
            predictions = np.tile(images[c_start:c_stop], (y_stop - y_start, 1, 1))
            targets = np.repeat(images[y_start:y_stop], width, axis=0)
            values = score_predictions(
                predictions, targets, device=device, batch_size=MATRIX_BATCH_SIZE
            )
            matrix[y_start:y_stop, c_start:c_stop] = values.reshape(y_stop - y_start, width).astype(
                np.float32
            )
            del predictions, targets, values
        matrix.flush()
        completed.add(y_start)
        write_json(MATRIX_PROGRESS, {
            "status": "running",
            "provenance": expected_manifest,
            "completed_target_starts": sorted(completed),
            "completed_blocks": len(completed),
            "total_blocks": total_blocks,
            "elapsed_seconds_this_process": time.perf_counter() - started,
        })
        if block_index % 8 == 0 or len(completed) == total_blocks:
            print(f"官方 OCF 矩阵进度 {len(completed)}/{total_blocks}", flush=True)

    if len(completed) != total_blocks or not np.isfinite(matrix).all():
        raise RuntimeError("官方 OCF 矩阵未完整或包含非有限值")
    if float(matrix.min()) < 0 or float(matrix.max()) > 100:
        raise RuntimeError("官方 OCF 矩阵超出 [0,100]")
    if not np.array_equal(np.diag(matrix), np.full(n, 100, dtype=np.float32)):
        raise RuntimeError("缓存矩阵对角线校验失败")
    pairs = symmetry_pairs(n, 64)
    forward, reverse = official_pair_scores(images, pairs, device, MATRIX_BATCH_SIZE)
    forward_error = np.abs(matrix[pairs[:, 0], pairs[:, 1]] - forward)
    reverse_error = np.abs(matrix[pairs[:, 1], pairs[:, 0]] - reverse)
    direction_difference = np.abs(forward - reverse)
    if max(forward_error.max(initial=0), reverse_error.max(initial=0)) > SYMMETRY_TOLERANCE:
        raise RuntimeError("完整矩阵随机对称对与官方直接双向重算不一致")
    metadata = {
        "status": "complete",
        "provenance": expected_manifest,
        "npy_sha256": file_sha256(MATRIX_PATH),
        "size_bytes": MATRIX_PATH.stat().st_size,
        "diagonal_all_exact_100": True,
        "finite": True,
        "range": [float(matrix.min()), float(matrix.max())],
        "random_symmetry": {
            "pairs": 64,
            "cached_vs_direct_two_direction_max_absolute_error": float(max(
                forward_error.max(initial=0), reverse_error.max(initial=0)
            )),
            "official_directional_asymmetry_max_absolute": float(direction_difference.max(initial=0)),
            "direct_recompute_tolerance": SYMMETRY_TOLERANCE,
            "symmetric_fill_used": False,
        },
        "preflight": preflight,
        "matrix_pair_batch_size": MATRIX_BATCH_SIZE,
        "target_block": MATRIX_TARGET_BLOCK,
        "candidate_block": MATRIX_CANDIDATE_BLOCK,
        "coverage": "all 7545504 directed pairs computed; no symmetric fill or approximation",
    }
    write_json(MATRIX_METADATA, metadata)
    write_json(MATRIX_PROGRESS, {"status": "complete", "npy_sha256": metadata["npy_sha256"]})
    print(f"官方 OCF 矩阵完成: SHA256={metadata['npy_sha256']}", flush=True)
    return matrix, metadata


def preassignment_outputs(scores, top_n=32, assignment_function=None):
    """主排名取 Hungarian 前的最终 scores；分配结果取原 Hungarian 输出。"""
    assignment_function = assignment_function or prod.unique_assignment
    top = stable_top(scores, top_n)
    assigned = np.asarray(assignment_function(scores), dtype=np.int64)
    return top, assigned


def capture_final_assignment():
    """生成 predict_task 补丁所需的最终 scores/assignment 捕获器。"""
    original = prod.unique_assignment
    state = {"scores": [], "assigned": []}

    def capture(scores):
        state["scores"].append(np.array(scores, dtype=np.float32, copy=True))
        assigned = original(scores)
        state["assigned"].append(np.asarray(assigned, dtype=np.int64).copy())
        return assigned

    return state, capture


def final_assignment_arrays(state):
    """将每块捕获结果转换为与 predict_task 相同的拼接行序。"""
    if len(state["scores"]) != 2 or len(state["assigned"]) != 2:
        raise RuntimeError("双鼠 session4 应各产生一个最终 assignment")
    top32 = np.concatenate([stable_top(scores, 32) for scores in state["scores"]])
    assigned = np.concatenate(state["assigned"])
    return top32, assigned


def run_baseline(config, images, blocks, split, device):
    """直接运行生产入口，只观察实际传入 Hungarian 的 scores。"""
    assignment_state, capture_assignment = capture_final_assignment()
    with patch.object(prod, "unique_assignment", capture_assignment):
        prediction = prod.predict_task(
            config,
            "task2",
            MODELS,
            images=images,
            blocks=blocks,
            split=split,
            device=device,
            reranker_checkpoint=MODELS / "listwise_cnn.pt",
        )
    top32, assigned = final_assignment_arrays(assignment_state)
    np.testing.assert_array_equal(prediction["predictions"], images[assigned])
    return {
        "targets": prediction["targets"],
        "groups": prediction["groups"],
        "top32": top32,
        "raw_top1": top32[:, 0],
        "assigned_prediction": assigned,
        "reranker": prediction["reranker"],
    }


class CandidateInterceptor:
    """只截获生产三块调用所需信息，并在 reranker 前替换 base。"""

    def __init__(self, config, images, similarity, original_aggregate, original_predict, original_reranker):
        self.config = config
        self.images = images
        self.similarity = similarity
        self.original_aggregate = original_aggregate
        self.original_predict = original_predict
        self.original_reranker = original_reranker
        self.current = None
        self.completed = []
        self.expected_mice = ["mice1", "mice2"]

    def aggregate(self, features, targets, method="mean"):
        """保留生产聚合原函数，同时记录公开行与 targets 供配对断言。"""
        if self.current is not None:
            raise RuntimeError("上一 candidate block 尚未清空")
        unique_targets, counts = self.original_aggregate(features, targets, method=method)
        self.current = {
            "raw_validation": np.asarray(features),
            "targets": np.asarray(unique_targets, dtype=np.int64).copy(),
            "counts": np.asarray(counts, dtype=np.float32).copy(),
            "calls": [],
        }
        return unique_targets, counts

    def predict(self, model, features, *, device):
        """逐 seed 调用原 predictor，保存 raw logits 而非 row-z 后结果。"""
        if self.current is None:
            raise RuntimeError("candidate predict_logits 缺少对应 aggregate")
        expected_seeds = self.config["task2"]["seeds"]
        if len(self.current["calls"]) >= len(expected_seeds):
            raise RuntimeError("candidate 单块 predict_logits 超过三个 seed")
        output = self.original_predict(model, features, device=device)
        output = np.asarray(output, dtype=np.float32)
        if output.ndim != 2 or not np.isfinite(output).all():
            raise RuntimeError("candidate raw logits shape/有限值异常")
        self.current["calls"].append({
            "features": np.array(features, dtype=np.float32, copy=True),
            "logits": output.copy(),
        })
        return output

    def rerank(self, model, base_scores, mlp_z, encoding_z, mouse, images, device,
               *, top_n=32, k=8, batch_size=128):
        """断言行与分支配对后，以固定三等权 candidate base 调原 reranker。"""
        if self.current is None:
            raise RuntimeError("candidate reranker 缺少 raw logits")
        record = self.current
        seeds = self.config["task2"]["seeds"]
        if len(record["calls"]) != len(seeds):
            raise RuntimeError(f"candidate {mouse} 并非恰好三个 seed")
        block_index = len(self.completed)
        if mouse != self.expected_mice[block_index]:
            raise RuntimeError("candidate 双鼠 block 顺序异常")
        np.testing.assert_array_equal(images, self.images)
        np.testing.assert_array_equal(record["targets"], np.arange(len(images)))
        normalizer = prod.fit_session_normalizer(record["raw_validation"])
        expected_features = prod.apply_session_normalizer(record["counts"], normalizer)
        first_features = record["calls"][0]["features"]
        for call in record["calls"]:
            # 三个 seed 必须共享逐元素相同的行；独立重算仅允许浮点舍入差。
            np.testing.assert_array_equal(call["features"], first_features)
            np.testing.assert_allclose(call["features"], expected_features, rtol=1e-6, atol=1e-6)
            if call["logits"].shape != (len(images), len(images)):
                raise RuntimeError("candidate raw logits 不是 2748x2748")
        raw_mean = np.mean(
            np.stack([call["logits"] for call in record["calls"]]), axis=0, dtype=np.float32
        )
        np.testing.assert_array_equal(mlp_z, prod.row_zscore(raw_mean))
        weight = self.config["task2"]["mlp_weight"]
        np.testing.assert_array_equal(
            base_scores, weight * mlp_z + (1 - weight) * encoding_z
        )
        utility = expected_utility(raw_mean, self.similarity).astype(np.float32)
        if not np.isfinite(utility).all():
            raise RuntimeError("candidate U 含非有限值")
        utility_z = prod.row_zscore(utility)
        candidate_base = ((mlp_z + encoding_z + utility_z) / 3.0).astype(np.float32)
        scores = self.original_reranker(
            model, candidate_base, mlp_z, encoding_z, mouse, images, device,
            top_n=top_n, k=k, batch_size=batch_size,
        )
        self.completed.append({
            "mouse": mouse,
            "targets": record["targets"].copy(),
            "utility_top32": stable_top(utility, 32),
        })
        self.current = None  # 每块完成后立即释放三次原始 logits 与输入。
        return scores


def run_candidate(config, images, blocks, split, device, similarity):
    """复用完整生产 predict_task，仅通过补丁注入固定 candidate base。"""
    assignment_state, capture_assignment = capture_final_assignment()
    interceptor = CandidateInterceptor(
        config,
        images,
        similarity,
        prod.aggregate_by_target,
        prod.predict_logits,
        prod.apply_listwise_reranker,
    )
    with (
        patch.object(prod, "aggregate_by_target", interceptor.aggregate),
        patch.object(prod, "predict_logits", interceptor.predict),
        patch.object(prod, "apply_listwise_reranker", interceptor.rerank),
        patch.object(prod, "unique_assignment", capture_assignment),
    ):
        prediction = prod.predict_task(
            config,
            "task2",
            MODELS,
            images=images,
            blocks=blocks,
            split=split,
            device=device,
            reranker_checkpoint=MODELS / "listwise_cnn.pt",
        )
    if interceptor.current is not None or len(interceptor.completed) != 2:
        raise RuntimeError("candidate 未完整完成并清空双鼠收集状态")
    top32, assigned = final_assignment_arrays(assignment_state)
    np.testing.assert_array_equal(prediction["predictions"], images[assigned])
    for block_index, record in enumerate(interceptor.completed):
        mask = prediction["groups"] == f"{record['mouse']}/session4"
        if mask.sum() != len(images):
            raise RuntimeError("candidate block 行数异常")
        np.testing.assert_array_equal(prediction["targets"][mask], record["targets"])
    utility_top32 = np.concatenate([row["utility_top32"] for row in interceptor.completed])
    return {
        "targets": prediction["targets"],
        "groups": prediction["groups"],
        "top32": top32,
        "raw_top1": top32[:, 0],
        "assigned_prediction": assigned,
        "utility_top32": utility_top32,
        "reranker": prediction["reranker"],
    }


def replay_baseline_partition(partition, baseline, images, device, ocf_batch_size=64):
    """先逐字节重放缓存 PNG，再以既有容差核对历史官方 OCF。"""
    preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    relative_path = f"test/.cache/evaluate_final_task23_v1/task2/{partition}_final.npz"
    verify_record(relative_path, preregistration["frozen_sources"]["baseline_predictions"][relative_path])
    historical_results = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))
    expected = historical_results["tasks"]["task2"][partition]["final"]
    order = np.random.default_rng(PICTURE_SEED).permutation(len(images))
    pictures = np.sort(order[:256] if partition == "tune" else order[256:768])
    mask = np.isin(baseline["targets"], pictures)
    current_predictions = np.rint(images[baseline["assigned_prediction"][mask]]).astype(np.uint8) * 255
    current_targets = np.rint(images[baseline["targets"][mask]]).astype(np.uint8) * 255
    with np.load(SOURCE / "task2" / f"{partition}_final.npz", allow_pickle=False) as cached:
        np.testing.assert_array_equal(current_predictions, cached["predictions"])
        np.testing.assert_array_equal(current_targets, cached["targets"])
        np.testing.assert_array_equal(baseline["groups"][mask], cached["group_ids"])
        np.testing.assert_array_equal(baseline["targets"][mask], cached["target_indices"])
    ocf = score_predictions(
        images[baseline["assigned_prediction"][mask]],
        images[baseline["targets"][mask]],
        device=device,
        batch_size=ocf_batch_size,
    )
    groups = baseline["groups"][mask]
    actual_overall = float(np.mean(ocf, dtype=np.float64))
    errors = {"overall": abs(actual_overall - expected["ocf_mean"])}
    group_details = {}
    for group, historical in expected["groups"].items():
        actual = float(np.mean(ocf[groups == group], dtype=np.float64))
        error = abs(actual - historical["ocf_mean"])
        errors[group] = error
        group_details[group] = {
            "actual_ocf_mean": actual,
            "cached_ocf_mean": historical["ocf_mean"],
            "absolute_error": error,
        }
    if max(errors.values()) > REPLAY_TOLERANCE:
        raise RuntimeError(f"{partition} baseline OCF 重放超容差: {errors}")
    return {
        "status": "passed",
        "exact_arrays": ["predictions", "targets", "group_ids", "target_indices"],
        "rows": int(mask.sum()),
        "actual_ocf_mean": actual_overall,
        "cached_ocf_mean": expected["ocf_mean"],
        "overall_absolute_error": errors["overall"],
        "tolerance": REPLAY_TOLERANCE,
        "groups": group_details,
    }, ocf


def evaluate_arm(arm, partition, pictures, images, device, arm_name, ocf=None):
    """保存轻量逐行数组，并汇总 assignment 前排名与 assignment 后官方 OCF。"""
    mask = np.isin(arm["targets"], pictures)
    targets = arm["targets"][mask]
    groups = arm["groups"][mask]
    top32 = arm["top32"][mask]
    raw_top1 = top32[:, 0]
    assigned = arm["assigned_prediction"][mask]
    raw_correct = raw_top1 == targets
    hit32 = np.any(top32 == targets[:, None], axis=1)
    if ocf is None:
        ocf = score_predictions(
            images[assigned], images[targets], device=device, batch_size=64
        )
    arrays = {
        "target": targets.astype(np.int64),
        "raw_top1": raw_top1.astype(np.int64),
        "raw_top1_correct": raw_correct,
        "top32": top32.astype(np.int16),
        "hit32": hit32,
        "assigned_prediction": assigned.astype(np.int64),
        "group": groups,
        "ocf": np.asarray(ocf, dtype=np.float64),
    }
    if arm_name == "candidate":
        utility_top32 = arm["utility_top32"][mask]
        arrays["utility_top1"] = utility_top32[:, 0].astype(np.int64)
        arrays["utility_top32"] = utility_top32.astype(np.int16)
    row_path = CACHE / f"{partition}_{arm_name}_rows.npz"
    np.savez_compressed(row_path, **arrays)

    def values(selection):
        return {
            "n": int(selection.sum()),
            "ocf_mean": float(np.mean(ocf[selection], dtype=np.float64)),
            "raw_top1": float(np.mean(raw_correct[selection], dtype=np.float64)),
            "recall_at_32": float(np.mean(hit32[selection], dtype=np.float64)),
        }

    overall = values(np.ones(len(targets), dtype=bool))
    group_metrics = {group: values(groups == group) for group in sorted(set(groups.tolist()))}
    overall.update({
        "ocf_macro_mean": float(np.mean([row["ocf_mean"] for row in group_metrics.values()])),
        "raw_top1_macro_mean": float(np.mean([row["raw_top1"] for row in group_metrics.values()])),
        "recall_at_32_macro_mean": float(np.mean([
            row["recall_at_32"] for row in group_metrics.values()
        ])),
    })
    result = {
        "overall": overall,
        "groups": group_metrics,
        "row_file": row_path.relative_to(ROOT).as_posix(),
        "row_file_sha256": file_sha256(row_path),
    }
    if arm_name == "candidate":
        utility_top32 = arrays["utility_top32"].astype(np.int64)
        utility_hit = np.any(utility_top32 == targets[:, None], axis=1)
        utility_correct = utility_top32[:, 0] == targets
        result["utility_diagnostic"] = {
            "overall": {
                "raw_top1": float(utility_correct.mean()),
                "recall_at_32": float(utility_hit.mean()),
            },
            "groups": {
                group: {
                    "raw_top1": float(utility_correct[groups == group].mean()),
                    "recall_at_32": float(utility_hit[groups == group].mean()),
                }
                for group in sorted(set(groups.tolist()))
            },
            "not_an_arm_and_not_used_for_selection": True,
        }
    return result


def evaluate_partition(partition, baseline, candidate, pictures, images, device, replay_ocf=None):
    """两臂严格共用 target/group 行序，并直接配对求差。"""
    for key in ("targets", "groups"):
        np.testing.assert_array_equal(baseline[key], candidate[key])
    baseline_metrics = evaluate_arm(
        baseline, partition, pictures, images, device, "baseline", ocf=replay_ocf
    )
    candidate_metrics = evaluate_arm(
        candidate, partition, pictures, images, device, "candidate"
    )
    delta = {"overall": {}, "groups": {}}
    for key in ("ocf_mean", "raw_top1", "recall_at_32", "ocf_macro_mean"):
        delta["overall"][key] = (
            candidate_metrics["overall"][key] - baseline_metrics["overall"][key]
        )
    for group in baseline_metrics["groups"]:
        delta["groups"][group] = {
            key: candidate_metrics["groups"][group][key] - baseline_metrics["groups"][group][key]
            for key in ("ocf_mean", "raw_top1", "recall_at_32")
        }
    return {"baseline": baseline_metrics, "candidate": candidate_metrics, "delta": delta}


def heldout_gate_passed(tune_delta):
    """冻结门只看双鼠 OCF 严格正及 macro>=+1，不另加排名条件。"""
    groups = tune_delta["groups"]
    macro = tune_delta["overall"]["ocf_macro_mean"]
    return set(groups) == {"mice1/session4", "mice2/session4"} and all(
        row["ocf_mean"] > 0 for row in groups.values()
    ) and macro >= HELDOUT_GATE


def decision_conclusion(macro_gain, gate_passed):
    """按冻结阈值给出不夸大证据强度的中文结论。"""
    if macro_gain < CONTINUATION_THRESHOLD:
        return "tune 双鼠宏平均 OCF 增益低于 +0.3；该结构不值得继续多折或 session1/2/3 交叉复核。"
    if not gate_passed:
        return "tune 未达到双鼠严格正且宏平均至少 +1.0 的 heldout 门；candidate heldout 不评价，不支持直接推进或接生产。"
    return "tune 达到冻结门；heldout 仅作历史复用诊断。即使通过也不能直接接生产，下一步只能是 session1/2/3 独立交叉复核。"


def initial_result(preregistration_sha256):
    """初始化轻量结果并显式披露历史 heldout 复用。"""
    return {
        "experiment_id": "112_expected_ocf_decode",
        "status": "running",
        "preregistration_sha256": preregistration_sha256,
        "preregistration_status": json.loads(PREREGISTRATION.read_text(encoding="utf-8"))["status"],
        "preregistration_revision_history": json.loads(
            PREREGISTRATION.read_text(encoding="utf-8")
        ).get("revision_history"),
        "protocol": {
            "data": "public train only; Task2 session4 validation",
            "split_seed": SPLIT_SEED,
            "picture_seed": PICTURE_SEED,
            "historical_heldout_reused": True,
            "heldout_is_pristine_confirmatory": False,
            "assignment": "full 2748-row per-mouse Hungarian before picture subsetting",
            "candidate_arms": ["expected_official_ocf_equal_thirds"],
            "temperature": 1.0,
            "fusion_weights": [1 / 3, 1 / 3, 1 / 3],
        },
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "partitions": {},
    }


def execute(result):
    """按 baseline 重放、完整矩阵、tune candidate、条件 heldout 的顺序执行。"""
    preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    result["source_integrity_before"] = verify_prediction_sources(preregistration)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["task2"]["seeds"] != [42, 202, 777]:
        raise RuntimeError("生产 Task2 三种子配置改变")
    if config["task2"]["reranker"]["top_n"] != 32 or config["task2"]["reranker"]["k"] != 8:
        raise RuntimeError("生产 Task2 reranker top32/k8 配置改变")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("本实验要求官方 CUDA OCF 实现")
    images = (load_images(prod.DATA) >= 128).astype(np.float32)
    blocks = load_feature_blocks(prod.DATA, "train", bin_ms=config["task2"]["bin_ms"])
    split, partitions = public_protocol(blocks, len(images))
    validation_blocks = [block for block in blocks if len(split.blocks[block.key].validation_trials)]
    if [block.key for block in validation_blocks] != ["mice1/session4", "mice2/session4"]:
        raise RuntimeError("Task2 验证块不是预期的双鼠 session4")
    result["protocol"]["tune_pictures_sha256"] = array_sha256(partitions["tune"], dtype="<i8")
    result["protocol"]["heldout_pictures_sha256"] = array_sha256(partitions["heldout"], dtype="<i8")

    print("开始生产 baseline 推断与 tune 精确重放", flush=True)
    baseline = run_baseline(config, images, blocks, split, device)
    result["baseline"] = {
        "entrypoint": "src.final.predict_task",
        "rows": len(baseline["targets"]),
        "reranker": baseline["reranker"],
    }
    tune_replay, tune_baseline_ocf = replay_baseline_partition("tune", baseline, images, device)
    result["partitions"]["tune"] = {"baseline_replay": tune_replay}
    write_json(RESULTS_PATH, result)
    print(f"baseline tune replay passed: OCF={tune_replay['actual_ocf_mean']:.12f}", flush=True)

    print("开始完整 2748x2748 官方 OCF 相似度矩阵", flush=True)
    similarity, matrix_metadata = build_or_load_similarity(images, device)
    result["similarity_matrix"] = matrix_metadata
    result["similarity_matrix"]["path"] = MATRIX_PATH.relative_to(ROOT).as_posix()
    write_json(RESULTS_PATH, result)

    result["source_integrity_before_candidate"] = verify_prediction_sources(preregistration)
    if result["source_integrity_before_candidate"] != result["source_integrity_before"]:
        raise RuntimeError("candidate 前源模型哈希与 baseline 前不一致")
    print("开始唯一 candidate：期望官方 OCF 三等权融合", flush=True)
    candidate = run_candidate(config, images, blocks, split, device, similarity)
    if candidate["reranker"] != baseline["reranker"]:
        raise RuntimeError("baseline/candidate reranker 加载清单不一致")
    tune = evaluate_partition(
        "tune", baseline, candidate, partitions["tune"], images, device,
        replay_ocf=tune_baseline_ocf,
    )
    tune["baseline_replay"] = tune_replay
    result["partitions"]["tune"] = tune
    macro_gain = tune["delta"]["overall"]["ocf_macro_mean"]
    gate_passed = heldout_gate_passed(tune["delta"])
    result["decision"] = {
        "tune_macro_ocf_delta": macro_gain,
        "tune_mouse_ocf_delta_strictly_positive": all(
            row["ocf_mean"] > 0 for row in tune["delta"]["groups"].values()
        ),
        "heldout_gate_passed": gate_passed,
        "heldout_gate_macro_threshold": HELDOUT_GATE,
        "continuation_threshold": CONTINUATION_THRESHOLD,
        "direct_adoption": False,
        "conclusion_zh": decision_conclusion(macro_gain, gate_passed),
    }
    write_json(RESULTS_PATH, result)
    print(json.dumps({"tune_delta": tune["delta"], "decision": result["decision"]},
                     ensure_ascii=False, indent=2), flush=True)

    if gate_passed:
        heldout_replay, heldout_baseline_ocf = replay_baseline_partition(
            "heldout", baseline, images, device
        )
        heldout = evaluate_partition(
            "heldout", baseline, candidate, partitions["heldout"], images, device,
            replay_ocf=heldout_baseline_ocf,
        )
        heldout["baseline_replay"] = heldout_replay
        heldout["historical_reuse_not_pristine"] = True
        result["partitions"]["heldout"] = heldout
        result["decision"]["heldout_status"] = "evaluated_after_frozen_tune_gate"
        result["status"] = "complete_heldout_evaluated"
    else:
        result["partitions"]["heldout"] = {
            "status": "not_evaluated",
            "reason": "frozen tune gate failed: both mouse deltas must be >0 and macro delta >=+1.0",
        }
        result["decision"]["heldout_status"] = "not_evaluated"
        result["status"] = "complete_tune_gate_failed"

    result["source_integrity_after"] = verify_prediction_sources(
        preregistration, include_heldout_baseline=gate_passed
    )
    after_core = {
        path: value for path, value in result["source_integrity_after"].items()
        if path in result["source_integrity_before"]
    }
    result["source_models_unchanged"] = after_core == result["source_integrity_before"]
    if not result["source_models_unchanged"]:
        raise RuntimeError("运行前后源模型哈希记录不一致")
    return result


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    preregistration_sha256 = file_sha256(PREREGISTRATION)
    result = initial_result(preregistration_sha256)
    error = None
    try:
        execute(result)
    except Exception as exc:  # 保留失败证据，并以非零状态退出。
        error = exc
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        try:
            preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
            result["source_integrity_after"] = verify_prediction_sources(preregistration)
            if "source_integrity_before" in result:
                result["source_models_unchanged"] = (
                    result["source_integrity_after"] == result["source_integrity_before"]
                )
        except Exception as integrity_error:
            result["source_integrity_after_error"] = str(integrity_error)
    finally:
        result["preregistration_unchanged_during_this_run"] = (
            file_sha256(PREREGISTRATION) == preregistration_sha256
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        write_json(RESULTS_PATH, result)
        print(json.dumps(result.get("decision", {}), ensure_ascii=False, indent=2), flush=True)
    if error is not None:
        raise error


if __name__ == "__main__":
    main()
