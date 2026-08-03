from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark" / "results"
OUTPUT = RESULTS / "mimo_four_operations_v4"
CATEGORIES = ["Lookup", "Compare", "Calculate", "Reasoning"]
VERSIONS = [
    {
        "name": "Pipeline 基线",
        "predictions": RESULTS / "mimo_compare_full" / "pipeline_v1.jsonl",
        "scores": RESULTS / "mimo_compare_full" / "pipeline_v1.scored.jsonl",
    },
    {
        "name": "LangGraph 初版",
        "predictions": RESULTS / "mimo_compare_full" / "langgraph_v2.jsonl",
        "scores": RESULTS / "mimo_compare_full" / "langgraph_v2.scored.jsonl",
    },
    {
        "name": "加入分析工具",
        "predictions": RESULTS / "mimo_compare_analysis_tools" / "langgraph_v2.jsonl",
        "scores": RESULTS / "mimo_compare_analysis_tools" / "langgraph_v2.scored.jsonl",
    },
    {
        "name": "当前 V4",
        "predictions": OUTPUT / "full_60.jsonl",
        "scores": OUTPUT / "full_60.scored.jsonl",
    },
]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    charts = OUTPUT / "charts"
    charts.mkdir(parents=True, exist_ok=True)

    all_metrics: list[dict[str, Any]] = []
    current_predictions: dict[str, dict[str, Any]] = {}
    current_scores: dict[str, dict[str, Any]] = {}
    for version_order, version in enumerate(VERSIONS):
        predictions = _latest_records(version["predictions"])
        scores = _latest_records(version["scores"])
        text_records = [
            item for item in predictions.values() if item.get("category") in CATEGORIES
        ]
        all_metrics.append(
            _metric_row(version["name"], version_order, "Overall", text_records, scores)
        )
        for category in CATEGORIES:
            rows = [item for item in text_records if item.get("category") == category]
            all_metrics.append(
                _metric_row(version["name"], version_order, category, rows, scores)
            )
        if version["name"] == "当前 V4":
            current_predictions = predictions
            current_scores = scores

    _write_csv(OUTPUT / "iteration_metrics.csv", all_metrics)
    _write_case_csv(OUTPUT / "current_v4_case_results.csv", current_predictions, current_scores)
    current_summary = _current_summary(all_metrics, current_predictions, current_scores)
    (OUTPUT / "current_v4_metrics.json").write_text(
        json.dumps(current_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_report(OUTPUT / "benchmark_report.md", all_metrics, current_summary)
    _draw_charts(all_metrics, charts)


def _latest_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        records[str(item["validation_id"])] = item
    return records


def _metric_row(
    version: str,
    version_order: int,
    scope: str,
    records: list[dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    completed = [item for item in records if item.get("status") == "completed"]
    elapsed = [
        int(item.get("performance", {}).get("total_elapsed_ms", 0))
        for item in completed
    ]
    tokens = [
        int(item.get("performance", {}).get("llm", {}).get("total_tokens", 0))
        for item in completed
    ]
    calls = [
        int(item.get("performance", {}).get("llm", {}).get("call_count", 0))
        for item in completed
    ]
    correct = sum(
        bool(scores.get(str(item["validation_id"]), {}).get("strict_correct"))
        for item in records
    )
    total_tokens = sum(tokens)
    return {
        "version": version,
        "version_order": version_order,
        "scope": scope,
        "cases": len(records),
        "completed": len(completed),
        "errors": len(records) - len(completed),
        "correct": correct,
        "incorrect": len(records) - correct,
        "strict_accuracy": correct / len(records) if records else 0.0,
        "mean_elapsed_ms": statistics.mean(elapsed) if elapsed else 0.0,
        "p50_elapsed_ms": statistics.median(elapsed) if elapsed else 0.0,
        "p95_elapsed_ms": _nearest_rank(elapsed, 0.95),
        "total_tokens": total_tokens,
        "mean_tokens": statistics.mean(tokens) if tokens else 0.0,
        "p50_tokens": statistics.median(tokens) if tokens else 0.0,
        "llm_calls": sum(calls),
        "mean_llm_calls": statistics.mean(calls) if calls else 0.0,
        "tokens_per_correct": total_tokens / correct if correct else None,
    }


def _nearest_rank(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_case_csv(
    path: Path,
    predictions: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> None:
    fields = [
        "validation_id",
        "category",
        "language",
        "status",
        "strict_correct",
        "elapsed_ms",
        "total_tokens",
        "llm_calls",
        "question",
        "gold_answer",
        "candidate_answer",
        "judge_reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in predictions.values():
            if item.get("category") not in CATEGORIES:
                continue
            score = scores.get(str(item["validation_id"]), {})
            performance = item.get("performance", {})
            writer.writerow(
                {
                    "validation_id": item["validation_id"],
                    "category": item["category"],
                    "language": item["language"],
                    "status": item.get("status"),
                    "strict_correct": bool(score.get("strict_correct")),
                    "elapsed_ms": performance.get("total_elapsed_ms", 0),
                    "total_tokens": performance.get("llm", {}).get("total_tokens", 0),
                    "llm_calls": performance.get("llm", {}).get("call_count", 0),
                    "question": item.get("question", ""),
                    "gold_answer": item.get("gold_answer", ""),
                    "candidate_answer": item.get("candidate_answer", ""),
                    "judge_reason": score.get("reason", item.get("error", "")),
                }
            )


def _current_summary(
    metrics: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    current = [item for item in metrics if item["version"] == "当前 V4"]
    language_rows = []
    text_records = [
        item for item in predictions.values() if item.get("category") in CATEGORIES
    ]
    for language in ("chinese", "english"):
        rows = [item for item in text_records if item.get("language") == language]
        language_rows.append(_metric_row("当前 V4", 3, language, rows, scores))

    purposes: dict[str, dict[str, int]] = defaultdict(
        lambda: {"calls": 0, "tokens": 0, "elapsed_ms": 0}
    )
    for item in text_records:
        for call in item.get("performance", {}).get("llm", {}).get("calls", []):
            purpose = str(call.get("purpose", "unknown"))
            purposes[purpose]["calls"] += 1
            purposes[purpose]["tokens"] += int(call.get("total_tokens", 0))
            purposes[purpose]["elapsed_ms"] += int(call.get("elapsed_ms", 0))

    failures = []
    for item in text_records:
        score = scores.get(str(item["validation_id"]), {})
        if item.get("status") == "completed" and score.get("strict_correct"):
            continue
        failures.append(
            {
                "validation_id": item["validation_id"],
                "category": item["category"],
                "status": item.get("status"),
                "candidate_answer": item.get("candidate_answer", ""),
                "reason": score.get("reason", item.get("error", "")),
            }
        )
    return {
        "evaluation_scope": "60 text cases; 15 per Lookup/Compare/Calculate/Reasoning",
        "versions": [
            {
                "name": item["name"],
                "predictions": str(item["predictions"]),
                "scores": str(item["scores"]),
            }
            for item in VERSIONS
        ],
        "overall": next(item for item in current if item["scope"] == "Overall"),
        "by_category": [item for item in current if item["scope"] != "Overall"],
        "by_language": language_rows,
        "llm_by_purpose": purposes,
        "judge_tokens": sum(
            int(item.get("judge_metrics", {}).get("llm", {}).get("total_tokens", 0))
            for item in scores.values()
        ),
        "failures": failures,
    }


def _write_report(
    path: Path,
    metrics: list[dict[str, Any]],
    current: dict[str, Any],
) -> None:
    overall = [item for item in metrics if item["scope"] == "Overall"]
    lines = [
        "# MiMoTable 四类文本任务迭代报告",
        "",
        "评测使用 oracle workbook，跳过 RAG；四类任务各 15 条，共 60 条。",
        "错误和超时保留在正确率分母中，Token 不含 Judge、Embedding 和 Reranker。",
        "",
        "## 迭代总览",
        "",
        "| 版本 | 正确/总数 | 严格正确率 | 完成数 | 平均耗时 | P95 | 平均 Token | 每个正确答案 Token |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in overall:
        lines.append(
            f"| {item['version']} | {item['correct']}/{item['cases']} | "
            f"{item['strict_accuracy']:.1%} | {item['completed']} | "
            f"{item['mean_elapsed_ms'] / 1000:.2f} 秒 | "
            f"{item['p95_elapsed_ms'] / 1000:.2f} 秒 | "
            f"{item['mean_tokens']:.0f} | {item['tokens_per_correct']:.0f} |"
        )
    lines.extend(
        [
            "",
            "## 当前 V4 分任务结果",
            "",
            "| 类型 | 正确/总数 | 严格正确率 | 完成数 | 平均耗时 | 平均 Token |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in current["by_category"]:
        lines.append(
            f"| {item['scope']} | {item['correct']}/{item['cases']} | "
            f"{item['strict_accuracy']:.1%} | {item['completed']} | "
            f"{item['mean_elapsed_ms'] / 1000:.2f} 秒 | {item['mean_tokens']:.0f} |"
        )
    lines.extend(
        [
            "",
            "## 当前 V4 结论",
            "",
            f"- 总体严格正确率：{current['overall']['correct']}/60（{current['overall']['strict_accuracy']:.1%}）。",
            f"- 运行完成：{current['overall']['completed']}/60；运行错误：{current['overall']['errors']}。",
            f"- Agent Token：{current['overall']['total_tokens']:,}；Judge Token：{current['judge_tokens']:,}。",
            "- Lookup 提升最明显；Compare 与 Reasoning 均为 60%，仍是下一轮重点。",
            "- 当前版本比 Pipeline 基线准确率更高，但平均 Token 和耗时仍明显更高。",
            "",
            "图表位于 `charts/`，绘图数据位于 `iteration_metrics.csv`。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _draw_charts(metrics: list[dict[str, Any]], output: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    versions = [item["name"] for item in VERSIONS]
    font_path = Path("/System/Library/Fonts/PingFang.ttc")
    if not font_path.exists():
        font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    title_font = ImageFont.truetype(str(font_path), 46)
    label_font = ImageFont.truetype(str(font_path), 27)
    small_font = ImageFont.truetype(str(font_path), 23)
    value_font = ImageFont.truetype(str(font_path), 25)

    def values(scope: str, metric: str) -> list[float]:
        lookup = {
            item["version"]: item[metric]
            for item in metrics
            if item["scope"] == scope
        }
        return [float(lookup[name] or 0) for name in versions]

    def draw_chart(
        file_name: str,
        title: str,
        y_label: str,
        series: dict[str, list[float]],
        colors: dict[str, str],
        percent: bool = False,
        annotate: bool = False,
    ) -> None:
        width, height = 1800, 1000
        left, top, right, bottom = 190, 155, 90, 185
        plot_width = width - left - right
        plot_height = height - top - bottom
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text((left, 48), title, font=title_font, fill="#0F172A")
        draw.text((left, 110), y_label, font=small_font, fill="#64748B")

        maximum = max(value for line in series.values() for value in line)
        if percent:
            y_max = 1.0
        else:
            raw_max = maximum * 1.18 if maximum else 1.0
            magnitude = 10 ** max(0, int(math.floor(math.log10(raw_max))) - 1)
            y_max = math.ceil(raw_max / magnitude) * magnitude

        for tick in range(6):
            ratio = tick / 5
            y = top + plot_height - ratio * plot_height
            draw.line((left, y, width - right, y), fill="#E2E8F0", width=2)
            tick_value = y_max * ratio
            tick_label = f"{tick_value:.0%}" if percent else f"{tick_value:,.0f}"
            draw.text(
                (left - 25, y),
                tick_label,
                font=small_font,
                fill="#64748B",
                anchor="rm",
            )

        draw.line((left, top, left, top + plot_height), fill="#94A3B8", width=3)
        draw.line(
            (left, top + plot_height, width - right, top + plot_height),
            fill="#94A3B8",
            width=3,
        )
        x_positions = [
            left + index * plot_width / max(len(versions) - 1, 1)
            for index in range(len(versions))
        ]
        for x, version in zip(x_positions, versions):
            draw.text(
                (x, top + plot_height + 35),
                version,
                font=label_font,
                fill="#334155",
                anchor="ma",
            )

        for name, line in series.items():
            color = colors[name]
            points = [
                (
                    x,
                    top + plot_height - (value / y_max) * plot_height,
                )
                for x, value in zip(x_positions, line)
            ]
            draw.line(points, fill=color, width=7, joint="curve")
            for x, y in points:
                draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill="white", outline=color, width=6)
            if annotate:
                for (x, y), value in zip(points, line):
                    value_label = f"{value:.1%}" if percent else f"{value:,.1f}"
                    draw.text(
                        (x, y - 26),
                        value_label,
                        font=value_font,
                        fill=color,
                        anchor="ms",
                    )

        if len(series) > 1:
            legend_y = height - 55
            total_width = len(series) * 255
            legend_x = (width - total_width) / 2
            for index, (name, color) in enumerate(colors.items()):
                x = legend_x + index * 255
                draw.line((x, legend_y, x + 52, legend_y), fill=color, width=7)
                draw.text((x + 68, legend_y), name, font=small_font, fill="#334155", anchor="lm")
        image.save(output / file_name, format="PNG", optimize=True)

    draw_chart(
        "01_overall_accuracy.png",
        "四类文本任务总体正确率迭代",
        "严格正确率",
        {"总体": values("Overall", "strict_accuracy")},
        {"总体": "#2563EB"},
        percent=True,
        annotate=True,
    )

    colors = {
        "Lookup": "#2563EB",
        "Compare": "#DC2626",
        "Calculate": "#059669",
        "Reasoning": "#D97706",
    }
    draw_chart(
        "02_accuracy_by_task.png",
        "各任务类型正确率迭代",
        "严格正确率",
        {category: values(category, "strict_accuracy") for category in CATEGORIES},
        colors,
        percent=True,
    )
    draw_chart(
        "03_mean_tokens.png",
        "平均 Agent Token 迭代",
        "平均 Token / 题",
        {"平均 Token": values("Overall", "mean_tokens")},
        {"平均 Token": "#059669"},
        annotate=True,
    )
    draw_chart(
        "04_mean_latency.png",
        "平均任务耗时迭代",
        "平均耗时（秒 / 题）",
        {"平均耗时": [value / 1000 for value in values("Overall", "mean_elapsed_ms")]},
        {"平均耗时": "#D97706"},
        annotate=True,
    )
    draw_chart(
        "05_tokens_per_correct.png",
        "每个正确答案的 Token 成本",
        "Agent Token / 正确答案",
        {"单位正确成本": values("Overall", "tokens_per_correct")},
        {"单位正确成本": "#DC2626"},
        annotate=True,
    )


if __name__ == "__main__":
    main()
