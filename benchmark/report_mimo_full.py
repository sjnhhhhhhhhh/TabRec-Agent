from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable


GROUPS = (
    ("Overall", lambda item: True),
    ("English", lambda item: item.get("language") == "english"),
    ("Chinese", lambda item: item.get("language") == "chinese"),
    ("Simple", lambda item: item.get("table_difficulty") == "simple table"),
    ("Medium", lambda item: item.get("table_difficulty") == "medium table"),
    ("Hard", lambda item: item.get("table_difficulty") == "hard table"),
    ("[1, 2)", lambda item: _difficulty(item) < 2),
    ("[2, 3)", lambda item: 2 <= _difficulty(item) < 3),
    ("[3, 4]", lambda item: _difficulty(item) >= 3),
    (
        "Meta: Lookup",
        lambda item: "Lookup" in item.get("meta_operation_list", []),
    ),
    (
        "Meta: Compare",
        lambda item: "Compare" in item.get("meta_operation_list", []),
    ),
    (
        "Meta: Calculate",
        lambda item: "Calculate" in item.get("meta_operation_list", []),
    ),
    (
        "Meta: Reasoning",
        lambda item: "Reasoning" in item.get("meta_operation_list", []),
    ),
    ("Primary: Lookup", lambda item: item.get("category") == "Lookup"),
    ("Primary: Compare", lambda item: item.get("category") == "Compare"),
    ("Primary: Calculate", lambda item: item.get("category") == "Calculate"),
    ("Primary: Reasoning", lambda item: item.get("category") == "Reasoning"),
)


def main() -> None:
    args = _parse_args()
    dataset = _latest(_read_many([args.dataset]))
    predictions = _latest(_read_many(args.predictions))
    scores = _latest(_read_many(args.scores))
    rows = []
    for name, predicate in GROUPS:
        ids = {
            validation_id
            for validation_id, item in dataset.items()
            if predicate(item)
        }
        rows.append(_summarize(name, ids, predictions, scores))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": str(args.dataset),
        "predictions": [str(path) for path in args.predictions],
        "scores": [str(path) for path in args.scores],
        "groups": rows,
    }
    (args.output_dir / "full_benchmark.summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (args.output_dir / "full_benchmark.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "FULL_REPORT.md").write_text(
        _markdown_report(rows, payload),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate full MiMoTable metrics for the paper-style table."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _summarize(
    name: str,
    ids: set[str],
    predictions: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    group_predictions = [
        predictions[item] for item in ids if item in predictions
    ]
    group_scores = [
        scores[item]
        for item in ids
        if item in scores and scores[item].get("status") == "scored"
    ]
    elapsed = [
        float(item.get("performance", {}).get("total_elapsed_ms", 0)) / 1000
        for item in group_predictions
    ]
    tokens = [
        int(
            item.get("performance", {})
            .get("llm", {})
            .get("total_tokens", 0)
        )
        for item in group_predictions
    ]
    return {
        "group": name,
        "count": len(ids),
        "completed": sum(item.get("status") == "completed" for item in group_predictions),
        "scored": len(group_scores),
        "correct": sum(bool(item.get("strict_correct")) for item in group_scores),
        "strict_accuracy": round(
            sum(bool(item.get("strict_correct")) for item in group_scores) / len(ids),
            4,
        ) if ids else 0,
        "mean_score": round(
            statistics.fmean(float(item.get("score", 0)) for item in group_scores),
            4,
        ) if group_scores else 0,
        "avg_elapsed_seconds": _mean(elapsed),
        "p95_elapsed_seconds": _percentile(elapsed, 0.95),
        "avg_agent_tokens": _mean(tokens),
        "total_agent_tokens": sum(tokens),
        "prediction_errors": sum(item.get("status") == "error" for item in group_predictions),
        "judge_labels": dict(Counter(item.get("label") for item in group_scores)),
    }


def _difficulty(item: dict[str, Any]) -> float:
    try:
        return float(item.get("question_difficulty") or 0)
    except (TypeError, ValueError):
        return 0


def _mean(values: list[float | int]) -> float:
    return round(statistics.fmean(values), 2) if values else 0


def _percentile(values: list[float | int], quantile: float) -> float:
    if not values:
        return 0
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return round(ordered[index], 2)


def _read_many(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        if not path.exists():
            continue
        records.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return records


def _latest(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for item in records:
        result[str(item.get("validation_id"))] = item
    return result


def _markdown_report(
    rows: list[dict[str, Any]],
    payload: dict[str, Any],
) -> str:
    by_name = {row["group"]: row for row in rows}
    ordered = [
        "Overall",
        "English",
        "Chinese",
        "Simple",
        "Medium",
        "Hard",
        "[1, 2)",
        "[2, 3)",
        "[3, 4]",
        "Meta: Lookup",
        "Meta: Compare",
        "Meta: Calculate",
        "Meta: Reasoning",
    ]
    lines = [
        "# MiMoTable 真全量文本任务 Benchmark",
        "",
        "## 测试口径",
        "",
        "- 数据：MiMoTable 中工作簿存在的全部非 Edit 文本任务。",
        "- 规模：1,519 条；直接提供 Oracle Workbook，不测试 RAG 召回。",
        "- 模型：Qwen-Plus；统一使用同一 Qwen Judge。",
        "- 正确率：仅 strict_correct=true 计为正确；执行错误保留在分母中。",
        "- 论文 Meta Operations：按原始 meta_operation_list 重叠统计，一题可属于多个操作。",
        "",
        "## 论文表格字段",
        "",
        "| 分组 | 样本数 | 正确数 | 严格正确率 | Judge 平均分 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ordered:
        row = by_name[name]
        label = name.removeprefix("Meta: ")
        lines.append(
            f"| {label} | {row['count']} | {row['correct']} | "
            f"{row['strict_accuracy']:.1%} | {row['mean_score']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 内部互斥主任务分类",
            "",
            "该分类用于工程诊断，不应直接与论文 Meta Operations 栏比较。",
            "",
            "| 主任务 | 样本数 | 正确数 | 严格正确率 | Judge 平均分 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    primary = [
        "Primary: Lookup",
        "Primary: Compare",
        "Primary: Calculate",
        "Primary: Reasoning",
    ]
    for name in primary:
        row = by_name[name]
        lines.append(
            f"| {name.removeprefix('Primary: ')} | {row['count']} | "
            f"{row['correct']} | {row['strict_accuracy']:.1%} | "
            f"{row['mean_score']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 性能指标",
            "",
            "| 分组 | 完成数 | 执行错误 | 平均耗时 | P95 耗时 | 平均 Agent Token | Agent Token 总量 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in [*ordered, *primary]:
        row = by_name[name]
        label = name.replace("Meta: ", "").replace("Primary: ", "主任务 ")
        lines.append(
            f"| {label} | {row['completed']} | {row['prediction_errors']} | "
            f"{row['avg_elapsed_seconds']:.2f}s | {row['p95_elapsed_seconds']:.2f}s | "
            f"{row['avg_agent_tokens']:,.0f} | {row['total_agent_tokens']:,} |"
        )
    lines.extend(
        [
            "",
            "## 文件",
            "",
            f"- Dataset: {payload['dataset']}",
            "- 详细机器可读结果：full_benchmark.summary.json",
            "- 汇总表：full_benchmark.csv",
            "- 全部预测：predictions.all.jsonl",
            "- 全部 Judge 结果：*.scored.jsonl",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
