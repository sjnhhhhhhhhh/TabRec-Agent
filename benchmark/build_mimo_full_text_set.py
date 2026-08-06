from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.build_mimo_text_test_set import (
    CATEGORIES,
    DEFAULT_DATA_ROOT,
    _load_source_records,
    _workbooks_exist,
    _write_jsonl,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "benchmark" / "validation" / "mimo_full_text_non_edit"
)


def main() -> None:
    args = _parse_args()
    source_records = _load_source_records(args.data_root)
    selected = [
        item
        for item in source_records
        if item["category"] in CATEGORIES
        and "Edit" not in item["meta_operation_list"]
        and _workbooks_exist(item)
    ]
    selected.sort(
        key=lambda item: (
            CATEGORIES.index(item["category"]),
            item["language"],
            item["validation_id"],
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_type_dir = args.output_dir / "by_type"
    by_type_dir.mkdir(parents=True, exist_ok=True)
    all_path = args.output_dir / "all.jsonl"
    _write_jsonl(all_path, selected)
    for category in CATEGORIES:
        _write_jsonl(
            by_type_dir / f"{category.lower()}.jsonl",
            [item for item in selected if item["category"] == category],
        )

    summary = {
        "scope": "All MiMoTable text tasks with existing workbooks, excluding Edit",
        "total": len(selected),
        "sha256": hashlib.sha256(all_path.read_bytes()).hexdigest(),
        "primary_category": _counts(selected, "category"),
        "language": _counts(selected, "language"),
        "table_difficulty": _counts(selected, "table_difficulty"),
        "question_difficulty": _question_difficulty_counts(selected),
        "meta_operation_membership": dict(
            Counter(
                operation
                for item in selected
                for operation in item["meta_operation_list"]
                if operation in CATEGORIES
            )
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the full non-Edit MiMoTable text benchmark set."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _counts(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter(str(item.get(key) or "unknown") for item in records))


def _question_difficulty_counts(
    records: list[dict[str, Any]],
) -> dict[str, int]:
    def bucket(value: Any) -> str:
        number = float(value or 0)
        if number < 2:
            return "[1, 2)"
        if number < 3:
            return "[2, 3)"
        return "[3, 4]"

    return dict(Counter(bucket(item.get("question_difficulty")) for item in records))


if __name__ == "__main__":
    main()
