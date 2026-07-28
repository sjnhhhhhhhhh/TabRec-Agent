from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKENDS = ("pipeline_v1", "langgraph_v2")


def build_comparison_report(output_dir: Path) -> dict[str, Any]:
    predictions = {
        backend: _by_id(_read_jsonl(output_dir / f"{backend}.jsonl"))
        for backend in BACKENDS
    }
    scores = {
        backend: _by_id(_read_jsonl(output_dir / f"{backend}.scored.jsonl"))
        for backend in BACKENDS
    }
    ids = list(
        dict.fromkeys(
            validation_id
            for backend in BACKENDS
            for validation_id in predictions[backend]
        )
    )
    summaries = {
        backend: _backend_summary(predictions[backend], scores[backend])
        for backend in BACKENDS
    }
    pairwise = _pairwise_text(ids, predictions, scores)
    visualization_pairwise = _visualization_pairwise(ids, predictions, scores)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "mimo_oracle_agent_only",
        "model": "qwen-plus",
        "judge": "qwen-plus",
        "cases": len(ids),
        "backends": summaries,
        "pairwise": pairwise,
        "visualization_pairwise": visualization_pairwise,
        "notes": [
            "Both backends receive benchmark-provided oracle workbooks; global RAG is bypassed.",
            "Generation tokens include qwen-plus calls only and exclude embedding/reranking.",
            "Visualization score is structural and must not be merged into text strict accuracy.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_per_case(output_dir / "comparison.per_case.csv", ids, predictions, scores)
    _write_by_category(output_dir / "comparison.by_category.csv", summaries)
    (output_dir / "benchmark_report.md").write_text(
        _markdown_report(report), encoding="utf-8"
    )
    return report


def _backend_summary(
    predictions: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    records = list(predictions.values())
    completed = [item for item in records if item.get("status") == "completed"]
    performances = [
        item.get("performance") or {}
        for item in records
        if item.get("performance")
    ]
    elapsed = [int(item.get("total_elapsed_ms", 0)) for item in performances]
    token_rows = [(item.get("llm") or {}) for item in performances]
    total_tokens = [int(item.get("total_tokens", 0)) for item in token_rows]
    prompt_tokens = [int(item.get("prompt_tokens", 0)) for item in token_rows]
    completion_tokens = [int(item.get("completion_tokens", 0)) for item in token_rows]
    call_counts = [int(item.get("call_count", 0)) for item in token_rows]

    text_ids = [
        validation_id
        for validation_id, record in predictions.items()
        if record.get("gold_answer") is not None
    ]
    visual_ids = [
        validation_id
        for validation_id, record in predictions.items()
        if record.get("gold_answer") is None
    ]
    text_scores = [scores[item] for item in text_ids if item in scores]
    visual_scores = [scores[item] for item in visual_ids if item in scores]
    strict_correct = sum(bool(item.get("strict_correct")) for item in text_scores)
    correct_denominator = max(len(text_ids), 1)

    by_category: dict[str, Any] = {}
    categories = sorted({str(item.get("category")) for item in records})
    for category in categories:
        category_ids = [
            validation_id
            for validation_id, item in predictions.items()
            if item.get("category") == category
        ]
        category_scores = [scores[item] for item in category_ids if item in scores]
        by_category[category] = {
            "count": len(category_ids),
            "scored": len(category_scores),
            "strict_accuracy": (
                round(
                    sum(bool(item.get("strict_correct")) for item in category_scores)
                    / len(category_ids),
                    4,
                )
                if category != "Visualize" and category_ids
                else None
            ),
            "mean_score": _mean(
                [float(item.get("score", 0)) for item in category_scores]
            ),
        }

    return {
        "records": len(records),
        "completed": len(completed),
        "errors": len(records) - len(completed),
        "error_rate": round((len(records) - len(completed)) / len(records), 4)
        if records
        else 0,
        "modes": dict(Counter(str(item.get("mode") or "unknown") for item in records)),
        "text": {
            "count": len(text_ids),
            "scored": len(text_scores),
            "strict_correct": strict_correct,
            "strict_accuracy": round(strict_correct / correct_denominator, 4),
            "mean_score": _mean(
                [float(item.get("score", 0)) for item in text_scores]
            ),
        },
        "visualization": {
            "count": len(visual_ids),
            "scored": len(visual_scores),
            "mean_structural_score": _mean(
                [float(item.get("score", 0)) for item in visual_scores]
            ),
            "structural_pass_rate": round(
                sum(item.get("label") == "structural_pass" for item in visual_scores)
                / max(len(visual_ids), 1),
                4,
            ),
        },
        "performance": {
            "mean_elapsed_ms": _mean(elapsed),
            "p50_elapsed_ms": _percentile(elapsed, 0.50),
            "p95_elapsed_ms": _percentile(elapsed, 0.95),
            "total_tokens": sum(total_tokens),
            "mean_tokens": _mean(total_tokens),
            "p50_tokens": _percentile(total_tokens, 0.50),
            "p95_tokens": _percentile(total_tokens, 0.95),
            "prompt_tokens": sum(prompt_tokens),
            "completion_tokens": sum(completion_tokens),
            "mean_llm_calls": _mean(call_counts),
            "tokens_per_strict_correct_text_answer": round(
                sum(total_tokens) / strict_correct, 2
            )
            if strict_correct
            else None,
        },
        "by_category": by_category,
    }


def _pairwise_text(
    ids: list[str],
    predictions: dict[str, dict[str, dict[str, Any]]],
    scores: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    matrix = {
        "both_correct": 0,
        "pipeline_v1_only": 0,
        "langgraph_v2_only": 0,
        "both_wrong": 0,
        "not_scored": 0,
    }
    disagreements = []
    for validation_id in ids:
        left = scores["pipeline_v1"].get(validation_id)
        right = scores["langgraph_v2"].get(validation_id)
        record = predictions["pipeline_v1"].get(validation_id) or predictions[
            "langgraph_v2"
        ].get(validation_id, {})
        if left is None or right is None:
            matrix["not_scored"] += 1
            continue
        if record.get("gold_answer") is None:
            continue
        left_ok = bool(left.get("strict_correct"))
        right_ok = bool(right.get("strict_correct"))
        if left_ok and right_ok:
            matrix["both_correct"] += 1
        elif left_ok:
            matrix["pipeline_v1_only"] += 1
            disagreements.append(validation_id)
        elif right_ok:
            matrix["langgraph_v2_only"] += 1
            disagreements.append(validation_id)
        else:
            matrix["both_wrong"] += 1
    return {
        "scope": "text_tasks_only",
        **matrix,
        "disagreement_ids": disagreements,
    }


def _visualization_pairwise(
    ids: list[str],
    predictions: dict[str, dict[str, dict[str, Any]]],
    scores: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    rows = []
    for validation_id in ids:
        record = predictions["pipeline_v1"].get(validation_id) or predictions[
            "langgraph_v2"
        ].get(validation_id, {})
        if record.get("gold_answer") is not None:
            continue
        left = scores["pipeline_v1"].get(validation_id)
        right = scores["langgraph_v2"].get(validation_id)
        if left is None or right is None:
            continue
        rows.append(
            {
                "validation_id": validation_id,
                "pipeline_v1_score": float(left.get("score", 0)),
                "langgraph_v2_score": float(right.get("score", 0)),
                "pipeline_v1_structural_pass": left.get("label")
                == "structural_pass",
                "langgraph_v2_structural_pass": right.get("label")
                == "structural_pass",
            }
        )
    return {
        "scope": "structural_diagnostic_only",
        "count": len(rows),
        "cases": rows,
        "note": "Not included in text correctness pairwise counts.",
    }


def _write_per_case(
    path: Path,
    ids: list[str],
    predictions: dict[str, dict[str, dict[str, Any]]],
    scores: dict[str, dict[str, dict[str, Any]]],
) -> None:
    fields = [
        "validation_id",
        "category",
        "language",
        "backend",
        "status",
        "judge_label",
        "judge_score",
        "strict_correct",
        "elapsed_ms",
        "total_tokens",
        "llm_calls",
        "candidate_answer",
        "error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for validation_id in ids:
            for backend in BACKENDS:
                prediction = predictions[backend].get(validation_id, {})
                score = scores[backend].get(validation_id, {})
                performance = prediction.get("performance") or {}
                llm = performance.get("llm") or {}
                writer.writerow(
                    {
                        "validation_id": validation_id,
                        "category": prediction.get("category"),
                        "language": prediction.get("language"),
                        "backend": backend,
                        "status": prediction.get("status"),
                        "judge_label": score.get("label"),
                        "judge_score": score.get("score"),
                        "strict_correct": score.get("strict_correct"),
                        "elapsed_ms": performance.get("total_elapsed_ms", 0),
                        "total_tokens": llm.get("total_tokens", 0),
                        "llm_calls": llm.get("call_count", 0),
                        "candidate_answer": str(
                            prediction.get("candidate_answer") or ""
                        )[:1000],
                        "error": prediction.get("error") or "",
                    }
                )


def _write_by_category(path: Path, summaries: dict[str, dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "backend",
                "category",
                "count",
                "scored",
                "strict_accuracy",
                "mean_score",
            ],
        )
        writer.writeheader()
        for backend, summary in summaries.items():
            for category, values in summary["by_category"].items():
                writer.writerow(
                    {"backend": backend, "category": category, **values}
                )


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# MiMoTable 双后端 Benchmark",
        "",
        "评测模式：MiMoTable oracle Workbook，跳过全库 RAG。两个后端和 Judge 均使用 `qwen-plus`。",
        "",
        "## 总体结果",
        "",
        "| 后端 | 完成/总数 | 文本严格正确率 | 可视化结构分 | 平均耗时 | P95 耗时 | 平均 Token | 总 Token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for backend in BACKENDS:
        values = report["backends"][backend]
        perf = values["performance"]
        lines.append(
            f"| `{backend}` | {values['completed']}/{values['records']} | "
            f"{values['text']['strict_accuracy']:.1%} | "
            f"{values['visualization']['mean_structural_score']:.3f} | "
            f"{perf['mean_elapsed_ms']:.0f} ms | {perf['p95_elapsed_ms']} ms | "
            f"{perf['mean_tokens']:.0f} | {perf['total_tokens']} |"
        )
    pairwise = report["pairwise"]
    lines.extend(
        [
            "",
            "## 配对结果",
            "",
            f"- 两者都正确：{pairwise['both_correct']}",
            f"- 仅 Pipeline V1 正确：{pairwise['pipeline_v1_only']}",
            f"- 仅 LangGraph V2 正确：{pairwise['langgraph_v2_only']}",
            f"- 两者都错误：{pairwise['both_wrong']}",
            f"- 尚未评分：{pairwise['not_scored']}",
            "",
            "## 分任务结果",
            "",
            "| 后端 | 类型 | 数量 | 严格正确率 | 平均得分 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for backend in BACKENDS:
        for category, values in report["backends"][backend]["by_category"].items():
            accuracy = (
                "-"
                if values["strict_accuracy"] is None
                else f"{values['strict_accuracy']:.1%}"
            )
            lines.append(
                f"| `{backend}` | {category} | {values['count']} | "
                f"{accuracy} | {values['mean_score']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## 口径说明",
            "",
            "- 错误和超时 Case 保留在准确率分母中。",
            "- Token 仅统计 DashScope `qwen-plus` 的生成调用，不含 Embedding 和 Reranker。",
            "- 可视化结构分只检查图表类型、字段和数据，仍需结合参考图人工复核。",
            "- Judge Token 单独记录，不计入后端 Token。",
            "",
        ]
    )
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _by_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(item.get("validation_id")): item for item in records}


def _mean(values: list[float | int]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def _percentile(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return int(ordered[round((len(ordered) - 1) * quantile)])
