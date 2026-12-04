"""运行已预注册的 Task2 四 repeat MLP 后验融合诊断。"""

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
from src.dataloader import load_images
from src.encoding import response_scores
from src.evaluation import score_predictions
from src.features import aggregate_by_target, load_feature_blocks
from src.neural import load_classifier, predict_logits
from src.reranker import apply_listwise_reranker, load_listwise_reranker
from src.splits import make_split

CACHE = ROOT / "test/.cache/111_structural_evidence_fusion"
SOURCE = ROOT / "test/.cache/evaluate_final_task23_v1"
MODELS = SOURCE / "models"
CONFIG_PATH = ROOT / "src/final_config_v5.json"
PREREGISTRATION = OUT / "preregistration.json"
RESULTS_PATH = OUT / "RESULTS.json"
SPLIT_SEED = 42
PICTURE_SEED = 123
REPLAY_TOLERANCE = 1e-5
CONTINUATION_THRESHOLD = 0.30


def file_sha256(path):
    """分块计算文件哈希，避免一次性读入模型。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(values):
    """固定 dtype 后计算数组哈希，便于审计划分。"""
    array = np.ascontiguousarray(values, dtype="<i8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def verify_record(relative_path, expected):
    """核对单个只读输入的路径、大小与 SHA256。"""
    path = ROOT / relative_path
    actual = {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}
    if "size_bytes" in expected and actual["size_bytes"] != expected["size_bytes"]:
        raise RuntimeError(f"只读输入大小改变: {relative_path}")
    if actual["sha256"] != expected["sha256"]:
        raise RuntimeError(f"只读输入 SHA256 改变: {relative_path}")
    return actual


def verify_prediction_sources(preregistration):
    """在预测前后使用同一函数核对全部配置与模型。"""
    frozen = preregistration["frozen_sources"]
    records = {frozen["config"]["path"]: verify_record(frozen["config"]["path"], frozen["config"])}
    for relative_path, expected in frozen["models"].items():
        records[relative_path] = verify_record(relative_path, expected)
    return records


def public_protocol(blocks, n_images):
    """重建公开 session4 及历史 tune/heldout 图片划分。"""
    split = make_split(blocks, "task2", seed=SPLIT_SEED, validation_session="session4")
    order = np.random.default_rng(PICTURE_SEED).permutation(n_images)
    partitions = {"tune": np.sort(order[:256]), "heldout": np.sort(order[256:768])}
    assert len(partitions["tune"]) == 256 and len(partitions["heldout"]) == 512
    assert not np.intersect1d(partitions["tune"], partitions["heldout"]).size
    return split, partitions


def preassignment_outputs(scores, top_n=32):
    """先提取 assignment 前排名，再对完整块执行原生产 Hungarian。"""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :top_n].astype(np.int64)
    assigned = prod.unique_assignment(scores)
    return top, np.asarray(assigned, dtype=np.int64)


def prepare_repeat_arrays(block, trial_indices):
    """公开 train 以 target 恢复同字四行；隐藏测试对应分组由官方指针给出。"""
    raw_validation = block.features[trial_indices]
    labels = block.trial_targets[trial_indices]
    targets, raw_counts = aggregate_by_target(raw_validation, labels)
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) != len(targets) or not np.all(counts == 4):
        raise ValueError(f"{block.key} 公开验证中并非每 target 恰好四个 repeat")
    if not np.array_equal(targets, np.unique(labels)):
        raise RuntimeError(f"{block.key} targets 不是完整排序集合")
    grouped = raw_validation[order].reshape(len(targets), 4, block.n_features)
    np.testing.assert_array_equal(
        sorted_labels.reshape(len(targets), 4), np.repeat(targets[:, None], 4, axis=1)
    )
    np.testing.assert_allclose(
        grouped.mean(axis=1, dtype=np.float32), raw_counts, rtol=0, atol=1e-6
    )
    return raw_validation, targets, raw_counts, grouped


def repeat_posterior_scores(raw_validation, grouped, models, device, predictor=None):
    """四次原始 trial 分别推断，再对 4x3 组 logits 求均值。"""
    predictor = predictor or predict_logits
    normalizer = prod.fit_session_normalizer(raw_validation)
    total = None
    count = 0
    for repeat_index in range(grouped.shape[1]):
        normalized = prod.apply_session_normalizer(grouped[:, repeat_index], normalizer)
        for model in models:
            logits = predictor(model, normalized, device=device)
            if total is None:
                total = np.zeros_like(logits, dtype=np.float32)
            total += logits
            count += 1
    expected = grouped.shape[1] * len(models)
    if count != expected:
        raise RuntimeError("repeat/seed logits 数量不完整")
    return total / np.float32(count)


def run_baseline(config, images, blocks, split, device):
    """直接调用生产入口，并仅捕获其原 Hungarian 返回值用于逐行审计。"""
    captured_assignments = []
    captured_scores = []
    original_assignment = prod.unique_assignment

    def capture_assignment(scores):
        # 主排名只认传入 Hungarian 前的最终 scores，不使用诊断 candidate_indices。
        captured_scores.append(np.array(scores, dtype=np.float32, copy=True))
        assigned = original_assignment(scores)
        captured_assignments.append(np.asarray(assigned, dtype=np.int64).copy())
        return assigned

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
            candidate_top_n=32,
        )
    if len(captured_assignments) != 2:
        raise RuntimeError("baseline 未产生双鼠 session4 两个完整 assignment")
    assigned = np.concatenate(captured_assignments)
    np.testing.assert_array_equal(prediction["predictions"], images[assigned])
    top32 = np.concatenate([
        np.argsort(-scores, axis=1, kind="stable")[:, :32].astype(np.int64)
        for scores in captured_scores
    ])
    return {
        "targets": prediction["targets"],
        "groups": prediction["groups"],
        "top32": top32,
        "raw_top1": top32[:, 0],
        "assigned_prediction": assigned,
        "predictions": prediction["predictions"],
        "reranker": prediction["reranker"],
    }


def run_candidate(config, images, blocks, split, device):
    """复用生产组件，仅把 MLP 输入从 counts 均值换成 repeat 后验均值。"""
    task_config = config["task2"]
    reranker_config = task_config["reranker"]
    reranker = load_listwise_reranker(MODELS / "listwise_cnn.pt", device)
    output = {"targets": [], "groups": [], "top32": [], "assigned_prediction": []}
    for block in blocks:
        trial_indices = split.blocks[block.key].validation_trials
        if not len(trial_indices):
            continue
        raw_validation, targets, raw_counts, grouped = prepare_repeat_arrays(block, trial_indices)
        models = [
            load_classifier(prod.checkpoint_path(MODELS, "task2", block.mouse, seed), device)
            for seed in task_config["seeds"]
        ]
        mlp_scores = repeat_posterior_scores(raw_validation, grouped, models, device)
        del models
        prod.release_memory(device)
        prototypes = np.load(
            MODELS / "task2" / block.mouse / "encoding_prototypes.npy", allow_pickle=False
        )
        encoding_scores = response_scores(
            np.log1p(raw_counts), prototypes, metric="mse", device=device
        )
        mlp_z = prod.row_zscore(mlp_scores)
        encoding_z = prod.row_zscore(encoding_scores)
        weight = task_config["mlp_weight"]
        base_scores = weight * mlp_z + (1 - weight) * encoding_z
        scores = apply_listwise_reranker(
            reranker,
            base_scores,
            mlp_z,
            encoding_z,
            block.mouse,
            images,
            device,
            top_n=reranker_config["top_n"],
            k=reranker_config["k"],
            batch_size=reranker_config["inference_batch_size"],
        )
        top32, assigned = preassignment_outputs(scores, reranker_config["top_n"])
        output["targets"].append(targets)
        output["groups"].append(np.asarray([block.key] * len(targets)))
        output["top32"].append(top32)
        output["assigned_prediction"].append(assigned)
        print(f"candidate {block.key}: {len(targets)} rows", flush=True)
        del mlp_scores, encoding_scores, mlp_z, encoding_z, base_scores, scores
        prod.release_memory(device)
    del reranker
    prod.release_memory(device)
    result = {key: np.concatenate(value) for key, value in output.items()}
    result["raw_top1"] = result["top32"][:, 0]
    return result


def replay_baseline_partition(partition, baseline, images, device, ocf_batch_size=16):
    """先精确重放缓存 PNG，再容差核对历史官方 OCF。"""
    preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    relative_path = f"test/.cache/evaluate_final_task23_v1/task2/{partition}_final.npz"
    verify_record(relative_path, preregistration["frozen_sources"]["baseline_predictions"][relative_path])
    verify_record(
        preregistration["frozen_sources"]["baseline_results"]["path"],
        preregistration["frozen_sources"]["baseline_results"],
    )
    historical_results = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))
    expected = historical_results["tasks"]["task2"][partition]["final"]
    pictures = public_protocol_cached(partition)
    mask = np.isin(baseline["targets"], pictures)
    current_predictions = np.rint(baseline["predictions"][mask]).astype(np.uint8) * 255
    current_targets = np.rint(images[baseline["targets"][mask]]).astype(np.uint8) * 255
    with np.load(SOURCE / "task2" / f"{partition}_final.npz", allow_pickle=False) as cached:
        np.testing.assert_array_equal(current_predictions, cached["predictions"])
        np.testing.assert_array_equal(current_targets, cached["targets"])
        np.testing.assert_array_equal(baseline["groups"][mask], cached["group_ids"])
        np.testing.assert_array_equal(baseline["targets"][mask], cached["target_indices"])
    ocf = score_predictions(
        baseline["predictions"][mask],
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
    metadata = {
        "status": "passed",
        "exact_arrays": ["predictions", "targets", "group_ids", "target_indices"],
        "rows": int(mask.sum()),
        "actual_ocf_mean": actual_overall,
        "cached_ocf_mean": expected["ocf_mean"],
        "overall_absolute_error": errors["overall"],
        "tolerance": REPLAY_TOLERANCE,
        "groups": group_details,
    }
    return metadata, ocf


def public_protocol_cached(partition):
    """只重建固定图片 ID，不重新加载任何数据或标签。"""
    order = np.random.default_rng(PICTURE_SEED).permutation(2748)
    return np.sort(order[:256] if partition == "tune" else order[256:768])


def evaluate_arm(arm, partition, pictures, images, device, arm_name, ocf=None):
    """保存轻量逐行结果，并汇总 assignment 前排名与 assignment 后 OCF。"""
    mask = np.isin(arm["targets"], pictures)
    targets = arm["targets"][mask]
    groups = arm["groups"][mask]
    top32 = arm["top32"][mask]
    raw_top1 = arm["raw_top1"][mask]
    assigned = arm["assigned_prediction"][mask]
    raw_correct = raw_top1 == targets
    hit32 = np.any(top32 == targets[:, None], axis=1)
    if ocf is None:
        ocf = score_predictions(
            images[assigned], images[targets], device=device, batch_size=16
        )
    row_path = CACHE / f"{partition}_{arm_name}_rows.npz"
    np.savez_compressed(
        row_path,
        target=targets.astype(np.int64),
        raw_top1=raw_top1.astype(np.int64),
        raw_top1_correct=raw_correct,
        top32=top32.astype(np.int16),
        hit32=hit32,
        assigned_prediction=assigned.astype(np.int64),
        group=groups,
        ocf=np.asarray(ocf, dtype=np.float64),
    )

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
    return {
        "overall": overall,
        "groups": group_metrics,
        "row_file": row_path.relative_to(ROOT).as_posix(),
        "row_file_sha256": file_sha256(row_path),
    }


def evaluate_partition(partition, baseline, candidate, pictures, images, device, replay_ocf=None):
    """对同一 target/group 行顺序评价两个臂并直接配对求差。"""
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


def tune_screen_passed(tune_delta):
    """双鼠分别要求 OCF 严格正增益且 raw top1 不降。"""
    groups = tune_delta["groups"]
    return bool(groups) and all(
        row["ocf_mean"] > 0 and row["raw_top1"] >= 0 for row in groups.values()
    )


def initial_result(preregistration_sha256):
    """初始化轻量结果，明确保留预注册修订时间线。"""
    preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    return {
        "experiment_id": "111_structural_evidence_fusion",
        "status": "running",
        "preregistration_revision": preregistration["revision"],
        "preregistration_sha256": preregistration_sha256,
        "original_preregistration_was_revised": True,
        "preregistration_revision_history": preregistration["revision_history"],
        "cancelled_experiment_b": {
            "status": "excluded_by_official_rule_not_run",
            "rule_source": "ref/siclink_research_and_solution.md:134",
            "reason": "Task3 禁止借助同刺激的其他测试 trial；跨 session 同字测试 trial 聚合即使无标签也不合法。",
            "code_generated": False,
            "metrics_used": False,
        },
        "protocol": {
            "data": "public train only; Task2 session4 validation",
            "split_seed": SPLIT_SEED,
            "picture_seed": PICTURE_SEED,
            "historical_heldout_reused": True,
            "heldout_is_pristine_confirmatory": False,
            "assignment": "full 2748-row per-mouse Hungarian before picture subsetting",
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
    """按预注册顺序执行重放、tune screen 和条件 heldout。"""
    preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    result["source_integrity_before"] = verify_prediction_sources(preregistration)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = (load_images(prod.DATA) >= 128).astype(np.float32)
    blocks = load_feature_blocks(prod.DATA, "train", bin_ms=config["task2"]["bin_ms"])
    split, partitions = public_protocol(blocks, len(images))
    validation_blocks = [block for block in blocks if len(split.blocks[block.key].validation_trials)]
    if [block.key for block in validation_blocks] != ["mice1/session4", "mice2/session4"]:
        raise RuntimeError("Task2 验证块不是预期的双鼠 session4")
    result["protocol"]["tune_pictures_sha256"] = array_sha256(partitions["tune"])
    result["protocol"]["heldout_pictures_sha256"] = array_sha256(partitions["heldout"])

    print("开始生产 baseline 推断", flush=True)
    baseline = run_baseline(config, images, blocks, split, device)
    result["baseline"] = {
        "entrypoint": "src.final.predict_task",
        "rows": len(baseline["targets"]),
        "reranker": baseline["reranker"],
    }
    tune_replay, tune_baseline_ocf = replay_baseline_partition("tune", baseline, images, device)
    result["partitions"]["tune"] = {"baseline_replay": tune_replay}
    write_json(RESULTS_PATH, result)
    print(f"baseline tune replay passed: OCF={tune_replay['actual_ocf_mean']:.9f}", flush=True)

    print("开始 candidate 四 repeat 后验融合推断", flush=True)
    candidate = run_candidate(config, images, blocks, split, device)
    tune = evaluate_partition(
        "tune", baseline, candidate, partitions["tune"], images, device,
        replay_ocf=tune_baseline_ocf,
    )
    tune["baseline_replay"] = tune_replay
    result["partitions"]["tune"] = tune
    screen_passed = tune_screen_passed(tune["delta"])
    macro_gain = tune["delta"]["overall"]["ocf_macro_mean"]
    result["decision"] = {
        "tune_screen_passed": screen_passed,
        "tune_macro_ocf_delta": macro_gain,
        "continuation_threshold": CONTINUATION_THRESHOLD,
        "direct_adoption": False,
        "four_fold_retraining_supported": bool(
            screen_passed and macro_gain >= CONTINUATION_THRESHOLD
        ),
    }
    print(json.dumps({"tune_delta": tune["delta"], "screen_passed": screen_passed},
                     ensure_ascii=False, indent=2), flush=True)

    if screen_passed:
        heldout_replay, heldout_baseline_ocf = replay_baseline_partition(
            "heldout", baseline, images, device
        )
        heldout = evaluate_partition(
            "heldout", baseline, candidate, partitions["heldout"], images, device,
            replay_ocf=heldout_baseline_ocf,
        )
        heldout["baseline_replay"] = heldout_replay
        result["partitions"]["heldout"] = heldout
        result["decision"]["heldout_status"] = "evaluated_after_tune_screen_passed"
        result["status"] = "complete_heldout_evaluated"
    else:
        result["partitions"]["heldout"] = {"status": "skipped_tune_screen_failed"}
        result["decision"]["heldout_status"] = "skipped_tune_screen_failed"
        result["status"] = "complete_tune_screen_failed"

    if not screen_passed:
        conclusion = "tune 未同时满足双鼠 OCF 严格正增益和 raw top1 不降；heldout 未评价，不支持继续四折重训。"
    elif macro_gain < CONTINUATION_THRESHOLD:
        conclusion = "tune screen 通过，但双鼠宏平均 OCF 增益不足 +0.30；不支持继续四折重训，更不可直接采用。"
    else:
        conclusion = "tune screen 通过且宏平均 OCF 增益达到 +0.30；仅值得另做独立四折重训验证，本单折结果不可直接采用。"
    result["decision"]["conclusion_zh"] = conclusion
    result["source_integrity_after"] = verify_prediction_sources(preregistration)
    result["source_models_unchanged"] = result["source_integrity_after"] == result["source_integrity_before"]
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
    except Exception as exc:  # 保留失败证据，同时以非零状态退出。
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
