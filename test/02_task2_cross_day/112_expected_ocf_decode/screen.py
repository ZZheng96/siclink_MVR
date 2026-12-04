"""全矩阵前固定精确官方 OCF 截断后验诊断；不是 candidate 或提交。"""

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
sys.path.insert(0, str(OUT))
import run as full

ROOT = full.ROOT
CACHE = full.CACHE
SCREEN_RESULTS = OUT / "SCREEN_RESULTS.json"
SCREEN_ROWS = CACHE / "screen_rows.npz"
SCREEN_PAIRS = CACHE / "screen_pairs.npz"
POSTERIOR_K = 8
CANDIDATE_K = 32
SCREEN_BATCH_SIZE = 4096
EVAL_BATCH_SIZE = 512
RESUME_GATE = 1.0
STOP_THRESHOLD = 0.3
DIRECT_TOLERANCE = 1e-4


def truncated_posterior(raw_logits):
    """原生平均 logits 的固定 stable top8 截断 softmax，T=1。"""
    logits = np.asarray(raw_logits, dtype=np.float32)
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("诊断 raw logits 必须为有限二维数组")
    hypotheses = full.stable_top(logits, POSTERIOR_K)
    selected = np.take_along_axis(logits, hypotheses, axis=1).astype(np.float64)
    shifted = selected - selected.max(axis=1, keepdims=True)
    unnormalized = np.exp(shifted)
    probabilities = unnormalized / unnormalized.sum(axis=1, keepdims=True)
    return hypotheses, probabilities


def compute_pair_ocf(candidates, hypotheses, images, device, score_function=None, batch_size=SCREEN_BATCH_SIZE):
    """逐行计算全部 top32*top8，严格 prediction=y、target=c。"""
    candidates = np.asarray(candidates, dtype=np.int64)
    hypotheses = np.asarray(hypotheses, dtype=np.int64)
    if candidates.ndim != 2 or candidates.shape[1] != CANDIDATE_K:
        raise ValueError("诊断候选必须为 Nx32")
    if hypotheses.shape != (len(candidates), POSTERIOR_K):
        raise ValueError("诊断后验假设必须为 Nx8")
    scoring = score_function or full.score_predictions
    pair_count = CANDIDATE_K * POSTERIOR_K
    rows_per_call = max(1, batch_size // pair_count)
    result = np.empty((len(candidates), CANDIDATE_K, POSTERIOR_K), dtype=np.float64)
    for row_start in range(0, len(candidates), rows_per_call):
        row_stop = min(row_start + rows_per_call, len(candidates))
        y = np.repeat(candidates[row_start:row_stop], POSTERIOR_K, axis=1).ravel()
        c = np.tile(hypotheses[row_start:row_stop], (1, CANDIDATE_K)).ravel()
        values = scoring(images[y], images[c], device=device, batch_size=batch_size)
        result[row_start:row_stop] = np.asarray(values, dtype=np.float64).reshape(
            row_stop - row_start, CANDIDATE_K, POSTERIOR_K
        )
        print(f"精确 OCF 截断后验诊断进度 {row_stop}/{len(candidates)} 行", flush=True)
    if not np.isfinite(result).all():
        raise RuntimeError("诊断精确 OCF 字对含非有限值")
    return result


def utility_predictions(candidates, probabilities, pair_ocf):
    """U(y)=sum_c p(c)*OCF(y,c)/100，只用固定候选和后验。"""
    candidates = np.asarray(candidates, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    pair_ocf = np.asarray(pair_ocf, dtype=np.float64)
    expected_shape = (len(candidates), CANDIDATE_K, POSTERIOR_K)
    if probabilities.shape != (len(candidates), POSTERIOR_K) or pair_ocf.shape != expected_shape:
        raise ValueError("诊断概率或 OCF 字对 shape 不符")
    if not np.isfinite(probabilities).all() or not np.isfinite(pair_ocf).all():
        raise ValueError("诊断效用输入必须全部有限")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    utilities = np.sum(pair_ocf * probabilities[:, None, :], axis=2, dtype=np.float64) / 100.0
    order = np.argsort(-utilities, axis=1, kind="stable")
    prediction = candidates[np.arange(len(candidates)), order[:, 0]]
    return prediction, utilities


def screen_decision(group_metrics):
    """门只看双鼠官方 OCF，identity 不参与。"""
    expected = {"mice1/session4", "mice2/session4"}
    if set(group_metrics) != expected:
        raise RuntimeError("诊断必须恰好包含双鼠 session4")
    deltas = {group: row["ocf_delta"] for group, row in group_metrics.items()}
    macro = float(np.mean(list(deltas.values()), dtype=np.float64))
    both_positive = all(value > 0 for value in deltas.values())
    passed = both_positive and macro >= RESUME_GATE
    if macro < STOP_THRESHOLD:
        conclusion = "期望OCF结构不值得继续，全矩阵停止；不评价heldout，不接生产。"
        status = "complete_screen_full_matrix_stopped"
    elif not passed:
        conclusion = "未通过全量续算门；不恢复全矩阵，不评价heldout，不接生产。"
        status = "complete_screen_full_matrix_gate_failed"
    else:
        conclusion = "通过全量续算门；仅恢复原预注册全矩阵candidate，本诊断不是最终候选或提交结果。"
        status = "screen_passed_full_matrix_eligible"
    return {
        "mouse_ocf_delta": deltas,
        "macro_ocf_delta": macro,
        "both_mouse_ocf_delta_strictly_positive": both_positive,
        "full_matrix_resume_gate_passed": passed,
        "resume_gate_macro_threshold": RESUME_GATE,
        "stop_threshold": STOP_THRESHOLD,
        "heldout_status": "not_evaluated",
        "direct_adoption": False,
        "status": status,
        "conclusion_zh": conclusion,
    }


def summarize(targets, groups, baseline_prediction, diagnostic_prediction, baseline_ocf, diagnostic_ocf):
    """GT 仅在此处用于固定预测后的最终双鼠评价。"""
    targets = np.asarray(targets, dtype=np.int64)
    groups = np.asarray(groups)
    baseline_prediction = np.asarray(baseline_prediction, dtype=np.int64)
    diagnostic_prediction = np.asarray(diagnostic_prediction, dtype=np.int64)
    baseline_ocf = np.asarray(baseline_ocf, dtype=np.float64)
    diagnostic_ocf = np.asarray(diagnostic_ocf, dtype=np.float64)
    n = len(targets)
    if not all(len(value) == n for value in (
        groups, baseline_prediction, diagnostic_prediction, baseline_ocf, diagnostic_ocf
    )):
        raise ValueError("诊断逐行数组长度不一致")
    changed = baseline_prediction != diagnostic_prediction
    rows = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        base_identity = baseline_prediction[mask] == targets[mask]
        diagnostic_identity = diagnostic_prediction[mask] == targets[mask]
        rows[group] = {
            "n": int(mask.sum()),
            "baseline_top1_ocf_mean": float(baseline_ocf[mask].mean(dtype=np.float64)),
            "diagnostic_ocf_mean": float(diagnostic_ocf[mask].mean(dtype=np.float64)),
            "ocf_delta": float((diagnostic_ocf[mask] - baseline_ocf[mask]).mean(dtype=np.float64)),
            "baseline_identity_top1": float(base_identity.mean(dtype=np.float64)),
            "diagnostic_identity_top1": float(diagnostic_identity.mean(dtype=np.float64)),
            "identity_top1_delta": float(diagnostic_identity.mean(dtype=np.float64) - base_identity.mean(dtype=np.float64)),
            "prediction_changed_fraction": float(changed[mask].mean(dtype=np.float64)),
        }
    base_identity = baseline_prediction == targets
    diagnostic_identity = diagnostic_prediction == targets
    overall = {
        "n": n,
        "baseline_top1_ocf_mean": float(baseline_ocf.mean(dtype=np.float64)),
        "diagnostic_ocf_mean": float(diagnostic_ocf.mean(dtype=np.float64)),
        "ocf_delta": float((diagnostic_ocf - baseline_ocf).mean(dtype=np.float64)),
        "baseline_identity_top1": float(base_identity.mean(dtype=np.float64)),
        "diagnostic_identity_top1": float(diagnostic_identity.mean(dtype=np.float64)),
        "identity_top1_delta": float(diagnostic_identity.mean(dtype=np.float64) - base_identity.mean(dtype=np.float64)),
        "prediction_changed_fraction": float(changed.mean(dtype=np.float64)),
        "baseline_top1_ocf_macro_mean": float(np.mean([
            row["baseline_top1_ocf_mean"] for row in rows.values()
        ])),
        "diagnostic_ocf_macro_mean": float(np.mean([
            row["diagnostic_ocf_mean"] for row in rows.values()
        ])),
        "ocf_macro_delta": float(np.mean([row["ocf_delta"] for row in rows.values()])),
    }
    return {"overall": overall, "groups": rows}


class RawCaptureInterceptor:
    """只观察生产 raw logits 和 reranker，不替换任何生产分数。"""

    def __init__(self, config, images):
        self.config = config
        self.images = images
        self.original_aggregate = full.prod.aggregate_by_target
        self.original_predict = full.prod.predict_logits
        self.original_reranker = full.prod.apply_listwise_reranker
        self.current = None
        self.completed = []

    def aggregate(self, features, targets, method="mean"):
        if self.current is not None:
            raise RuntimeError("上一诊断 block 尚未清空")
        unique_targets, counts = self.original_aggregate(features, targets, method=method)
        self.current = {
            "raw_validation": np.asarray(features),
            "targets": np.asarray(unique_targets, dtype=np.int64).copy(),
            "counts": np.asarray(counts, dtype=np.float32).copy(),
            "calls": [],
        }
        return unique_targets, counts

    def predict(self, model, features, *, device):
        if self.current is None or len(self.current["calls"]) >= 3:
            raise RuntimeError("诊断 raw logits 调用次数或配对异常")
        output = np.asarray(self.original_predict(model, features, device=device), dtype=np.float32)
        if output.ndim != 2 or not np.isfinite(output).all():
            raise RuntimeError("诊断 raw logits shape/有限值异常")
        self.current["calls"].append({
            "features": np.array(features, dtype=np.float32, copy=True),
            "logits": output.copy(),
        })
        return output

    def rerank(self, model, base_scores, mlp_z, encoding_z, mouse, images, device,
               *, top_n=32, k=8, batch_size=128):
        if self.current is None or len(self.current["calls"]) != 3:
            raise RuntimeError("诊断 reranker 前不是恰好三个 seed")
        if self.config["task2"]["seeds"] != [42, 202, 777] or top_n != 32 or k != 8:
            raise RuntimeError("诊断生产 seeds/top32/k8 配置改变")
        expected_mouse = ["mice1", "mice2"][len(self.completed)]
        if mouse != expected_mouse:
            raise RuntimeError("诊断双鼠 block 顺序异常")
        np.testing.assert_array_equal(images, self.images)
        np.testing.assert_array_equal(self.current["targets"], np.arange(len(images)))
        normalizer = full.prod.fit_session_normalizer(self.current["raw_validation"])
        expected_features = full.prod.apply_session_normalizer(self.current["counts"], normalizer)
        first_features = self.current["calls"][0]["features"]
        for call in self.current["calls"]:
            np.testing.assert_array_equal(call["features"], first_features)
            np.testing.assert_allclose(call["features"], expected_features, rtol=1e-6, atol=1e-6)
            if call["logits"].shape != (len(images), len(images)):
                raise RuntimeError("诊断 raw logits 不是 2748x2748")
        raw_mean = np.mean(
            np.stack([call["logits"] for call in self.current["calls"]]), axis=0, dtype=np.float32
        )
        np.testing.assert_array_equal(mlp_z, full.prod.row_zscore(raw_mean))
        weight = self.config["task2"]["mlp_weight"]
        np.testing.assert_array_equal(base_scores, weight * mlp_z + (1 - weight) * encoding_z)
        scores = self.original_reranker(
            model, base_scores, mlp_z, encoding_z, mouse, images, device,
            top_n=top_n, k=k, batch_size=batch_size,
        )
        self.completed.append({
            "mouse": mouse,
            "targets": self.current["targets"].copy(),
            "raw_mean": raw_mean,
        })
        self.current = None
        return scores


def capture_baseline_and_raw(config, images, blocks, split, device, pictures):
    """一次生产入口同时获得 reranker 后 top32 与严格配对的 tune raw mean。"""
    assignment_state, capture_assignment = full.capture_final_assignment()
    interceptor = RawCaptureInterceptor(config, images)
    with (
        patch.object(full.prod, "aggregate_by_target", interceptor.aggregate),
        patch.object(full.prod, "predict_logits", interceptor.predict),
        patch.object(full.prod, "apply_listwise_reranker", interceptor.rerank),
        patch.object(full.prod, "unique_assignment", capture_assignment),
    ):
        prediction = full.prod.predict_task(
            config, "task2", full.MODELS, images=images, blocks=blocks, split=split,
            device=device, reranker_checkpoint=full.MODELS / "listwise_cnn.pt",
        )
    if interceptor.current is not None or len(interceptor.completed) != 2:
        raise RuntimeError("诊断未完整完成双鼠 raw logits 收集")
    top32, assigned = full.final_assignment_arrays(assignment_state)
    np.testing.assert_array_equal(prediction["predictions"], images[assigned])
    baseline = {
        "targets": prediction["targets"],
        "groups": prediction["groups"],
        "top32": top32,
        "raw_top1": top32[:, 0],
        "assigned_prediction": assigned,
        "reranker": prediction["reranker"],
    }
    tune_mask = np.isin(baseline["targets"], pictures)
    if tune_mask.sum() != 512:
        raise RuntimeError("诊断 tune 不是512行")
    raw_parts = []
    target_parts = []
    group_parts = []
    for record in interceptor.completed:
        global_mask = baseline["groups"] == f"{record['mouse']}/session4"
        np.testing.assert_array_equal(baseline["targets"][global_mask], record["targets"])
        local_mask = np.isin(record["targets"], pictures)
        if local_mask.sum() != 256:
            raise RuntimeError("诊断每鼠 tune 不是256行")
        raw_parts.append(record["raw_mean"][local_mask])
        target_parts.append(record["targets"][local_mask])
        group_parts.append(np.full(local_mask.sum(), f"{record['mouse']}/session4"))
    np.testing.assert_array_equal(np.concatenate(target_parts), baseline["targets"][tune_mask])
    np.testing.assert_array_equal(np.concatenate(group_parts), baseline["groups"][tune_mask])
    raw_tune = np.concatenate(raw_parts)
    if raw_tune.shape != (512, len(images)):
        raise RuntimeError("诊断 tune raw mean shape 异常")
    return baseline, raw_tune, tune_mask


def matrix_snapshot(images):
    """诊断只读记录全矩阵缓存，不打开为可写状态。"""
    progress_path = full.MATRIX_PROGRESS
    progress_bytes = progress_path.read_bytes()
    progress = json.loads(progress_bytes)
    if progress["provenance"] != full.matrix_source_manifest(images):
        raise RuntimeError("诊断前全矩阵断点来源校验失败")
    return {
        "path": full.MATRIX_PATH.relative_to(ROOT).as_posix(),
        "npy_sha256": full.file_sha256(full.MATRIX_PATH),
        "progress_sha256": full.hashlib.sha256(progress_bytes).hexdigest(),
        "status": progress["status"],
        "completed_blocks": progress["completed_blocks"],
        "total_blocks": progress["total_blocks"],
        "last_completed_target_start": max(progress["completed_target_starts"]),
    }


def verify_pair_direction(candidates, hypotheses, pair_ocf, images, device):
    """不用真实 target，独立重算固定行位置以核验方向和展平顺序。"""
    row_indices = np.linspace(0, len(candidates) - 1, num=8, dtype=np.int64)
    y_indices = np.tile(np.array([0, 31]), 4)
    c_indices = np.tile(np.array([0, 7, 3, 5]), 2)
    y = candidates[row_indices, y_indices]
    c = hypotheses[row_indices, c_indices]
    direct = full.score_predictions(images[y], images[c], device=device, batch_size=8)
    cached = pair_ocf[row_indices, y_indices, c_indices]
    error = float(np.abs(direct - cached).max(initial=0))
    if error > DIRECT_TOLERANCE:
        raise RuntimeError("诊断字对方向或展平顺序与官方独立重算不一致")
    return {
        "pairs": len(direct),
        "definition": "score_predictions(images[y], images[c]); prediction=y, target=c",
        "cached_vs_direct_max_absolute_error": error,
        "tolerance": DIRECT_TOLERANCE,
        "symmetric_fill_used": False,
    }


def initial_result(preregistration_sha256):
    return {
        "experiment_id": "112_expected_ocf_decode",
        "screen_id": "exact_official_ocf_truncated_posterior_top32_top8",
        "status": "running",
        "preregistration_sha256": preregistration_sha256,
        "preregistration_revision": 3,
        "not_a_candidate": True,
        "not_a_submission": True,
        "protocol": {
            "rows": 512,
            "rows_per_mouse": 256,
            "candidate_k": CANDIDATE_K,
            "posterior_k": POSTERIOR_K,
            "temperature": 1.0,
            "directed_pairs": 512 * CANDIDATE_K * POSTERIOR_K,
            "pair_direction": "score_predictions(images[y],images[c])",
            "utility": "U(y)=sum_c softmax(top8(raw_mean),T=1)[c]*OCF(y,c)/100",
            "baseline_decision": "reranker-final-scores stable top1; no Hungarian",
            "heldout": "not_evaluated",
            "screen_pair_batch_size": SCREEN_BATCH_SIZE,
            "evaluation_batch_size": EVAL_BATCH_SIZE,
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cuda",
        },
    }


def execute(result):
    preregistration = json.loads(full.PREREGISTRATION.read_text(encoding="utf-8"))
    if preregistration["revision"] != 3:
        raise RuntimeError("诊断必须使用已冻结 revision3")
    result["source_integrity_before"] = full.verify_prediction_sources(preregistration)
    config = json.loads(full.CONFIG_PATH.read_text(encoding="utf-8"))
    if config["task2"]["seeds"] != [42, 202, 777]:
        raise RuntimeError("诊断生产三种子配置改变")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("诊断要求官方 CUDA OCF")
    images = (full.load_images(full.prod.DATA) >= 128).astype(np.float32)
    blocks = full.load_feature_blocks(full.prod.DATA, "train", bin_ms=config["task2"]["bin_ms"])
    split, partitions = full.public_protocol(blocks, len(images))
    result["matrix_cache_before"] = matrix_snapshot(images)
    result["source_hashes"] = full.matrix_source_manifest(images)

    print("开始诊断用生产 baseline 与三种子 raw logits 配对", flush=True)
    baseline, raw_tune, tune_mask = capture_baseline_and_raw(
        config, images, blocks, split, device, partitions["tune"]
    )
    replay, production_ocf = full.replay_baseline_partition("tune", baseline, images, device)
    result["production_hungarian_tune_replay"] = replay
    result["production_vs_screen_decision"] = "生产Hungarian OCF仅用于精确重放；诊断baseline为同一最终scores的top1，二者分开报告。"
    candidates = baseline["top32"][tune_mask].astype(np.int64)
    targets = baseline["targets"][tune_mask].astype(np.int64)
    groups = baseline["groups"][tune_mask]
    baseline_prediction = candidates[:, 0]
    hypotheses, probabilities = truncated_posterior(raw_tune)
    del raw_tune
    result["row_alignment"] = {
        "rows": len(targets),
        "three_seed_features_exactly_equal": True,
        "baseline_and_raw_targets_groups_equal": True,
        "tune_pictures_sha256": full.array_sha256(partitions["tune"], dtype="<i8"),
        "candidates_sha256": full.array_sha256(candidates, dtype="<i8"),
        "hypotheses_sha256": full.array_sha256(hypotheses, dtype="<i8"),
    }

    print("开始完整512行、每行32x8精确有向官方 OCF", flush=True)
    pair_ocf = compute_pair_ocf(candidates, hypotheses, images, device)
    result["pair_direction_validation"] = verify_pair_direction(
        candidates, hypotheses, pair_ocf, images, device
    )
    diagnostic_prediction, utilities = utility_predictions(candidates, probabilities, pair_ocf)
    if diagnostic_prediction.shape != (512,) or not np.isfinite(utilities).all():
        raise RuntimeError("诊断预测或效用异常")

    print("诊断预测已固定，开始使用 GT 做最终官方 OCF 评价", flush=True)
    baseline_ocf = full.score_predictions(
        images[baseline_prediction], images[targets], device=device, batch_size=EVAL_BATCH_SIZE
    )
    diagnostic_ocf = full.score_predictions(
        images[diagnostic_prediction], images[targets], device=device, batch_size=EVAL_BATCH_SIZE
    )
    metrics = summarize(
        targets, groups, baseline_prediction, diagnostic_prediction, baseline_ocf, diagnostic_ocf
    )
    result["metrics"] = metrics
    result["decision"] = screen_decision(metrics["groups"])
    if abs(result["decision"]["macro_ocf_delta"] - metrics["overall"]["ocf_macro_delta"]) > 1e-12:
        raise RuntimeError("诊断 macro 汇总不一致")
    np.savez_compressed(
        SCREEN_ROWS,
        target=targets,
        group=groups,
        candidate_top32=candidates.astype(np.int16),
        baseline_top1=baseline_prediction.astype(np.int64),
        posterior_top8=hypotheses.astype(np.int16),
        posterior_probability=probabilities,
        diagnostic_prediction=diagnostic_prediction.astype(np.int64),
        utility=utilities,
        baseline_top1_ocf=baseline_ocf,
        diagnostic_ocf=diagnostic_ocf,
        production_hungarian_prediction=baseline["assigned_prediction"][tune_mask].astype(np.int64),
        production_hungarian_ocf=production_ocf,
    )
    np.savez_compressed(SCREEN_PAIRS, pair_ocf=pair_ocf)
    result["row_file"] = {
        "path": SCREEN_ROWS.relative_to(ROOT).as_posix(),
        "sha256": full.file_sha256(SCREEN_ROWS),
    }
    result["pair_file"] = {
        "path": SCREEN_PAIRS.relative_to(ROOT).as_posix(),
        "sha256": full.file_sha256(SCREEN_PAIRS),
        "shape": list(pair_ocf.shape),
        "dtype": str(pair_ocf.dtype),
        "finite": True,
        "range": [float(pair_ocf.min()), float(pair_ocf.max())],
    }
    result["matrix_cache_after"] = matrix_snapshot(images)
    if result["matrix_cache_after"] != result["matrix_cache_before"]:
        raise RuntimeError("诊断期间全矩阵缓存或断点发生变化")
    result["source_integrity_after"] = full.verify_prediction_sources(preregistration)
    result["source_models_unchanged"] = (
        result["source_integrity_after"] == result["source_integrity_before"]
    )
    if not result["source_models_unchanged"]:
        raise RuntimeError("诊断前后源模型哈希改变")
    result["status"] = result["decision"]["status"]
    return result


def update_main_results(screen_result, preregistration_sha256):
    """独立诊断回写主结果状态；不伪造原 candidate 指标。"""
    main = json.loads(full.RESULTS_PATH.read_text(encoding="utf-8"))
    main["preregistration_sha256"] = preregistration_sha256
    main["preregistration_status"] = "revision3_frozen_before_any_real_screen_or_candidate_metric"
    main["status"] = screen_result["status"]
    main["truncated_posterior_screen"] = {
        "path": SCREEN_RESULTS.relative_to(ROOT).as_posix(),
        "sha256": full.file_sha256(SCREEN_RESULTS),
        "decision": screen_result.get("decision"),
        "not_a_candidate": True,
        "not_a_submission": True,
    }
    main["full_matrix"] = {
        "status": "preserved_at_checkpoint",
        "completed_blocks": screen_result["matrix_cache_after"]["completed_blocks"],
        "total_blocks": screen_result["matrix_cache_after"]["total_blocks"],
        "resumed_after_screen": False,
    }
    main["partitions"]["heldout"] = {
        "status": "not_evaluated",
        "reason": "revision3 screen only evaluates tune; no screen outcome permits direct heldout evaluation",
    }
    main["source_models_unchanged"] = screen_result.get("source_models_unchanged", False)
    main["preregistration_unchanged_during_this_run"] = screen_result.get(
        "preregistration_unchanged_during_this_run", False
    )
    full.write_json(full.RESULTS_PATH, main)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    preregistration_sha256 = full.file_sha256(full.PREREGISTRATION)
    result = initial_result(preregistration_sha256)
    error = None
    try:
        execute(result)
    except Exception as exc:
        error = exc
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        try:
            preregistration = json.loads(full.PREREGISTRATION.read_text(encoding="utf-8"))
            result["source_integrity_after"] = full.verify_prediction_sources(preregistration)
            if "source_integrity_before" in result:
                result["source_models_unchanged"] = (
                    result["source_integrity_after"] == result["source_integrity_before"]
                )
        except Exception as integrity_error:
            result["source_integrity_after_error"] = str(integrity_error)
    finally:
        result["preregistration_unchanged_during_this_run"] = (
            full.file_sha256(full.PREREGISTRATION) == preregistration_sha256
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        full.write_json(SCREEN_RESULTS, result)
        update_main_results(result, preregistration_sha256)
        print(json.dumps(result.get("decision", {}), ensure_ascii=False, indent=2), flush=True)
    if error is not None:
        raise error


if __name__ == "__main__":
    main()
