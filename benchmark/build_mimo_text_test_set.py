from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "benchmark" / "data"
DEFAULT_DEV_SET = (
    PROJECT_ROOT
    / "benchmark"
    / "validation"
    / "mimo_non_edit_15_per_type"
    / "all.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "benchmark"
    / "validation"
    / "mimo_text_test_100_per_type"
)
CATEGORIES = ("Lookup", "Calculate", "Compare", "Reasoning")
CATEGORY_PRIORITY = ("Visualize", "Reasoning", "Compare", "Calculate", "Lookup")
LANGUAGE_TARGETS = {"chinese": 60, "english": 40}


def main() -> None:
    args = _parse_args()
    dev_records = _read_jsonl(args.dev_set)
    dev_ids = {str(item["validation_id"]) for item in dev_records}
    dev_workbooks = {
        (str(item["language"]), Path(workbook).name)
        for item in dev_records
        for workbook in item.get("spreadsheet_list", [])
    }

    source_records = _load_source_records(args.data_root)
    missing_workbook_records = [
        item for item in source_records if not _workbooks_exist(item)
    ]
    eligible = [
        item
        for item in source_records
        if item["category"] in CATEGORIES
        and "Edit" not in item["meta_operation_list"]
        and item["validation_id"] not in dev_ids
        and not _shares_workbook(item, dev_workbooks)
        and _workbooks_exist(item)
    ]

    selected: list[dict[str, Any]] = []
    for category in CATEGORIES:
        category_pool = [item for item in eligible if item["category"] == category]
        for language, base_target in LANGUAGE_TARGETS.items():
            target = round(base_target * args.per_category / 100)
            language_pool = [
                item for item in category_pool if item["language"] == language
            ]
            selected.extend(
                _sample_by_table_difficulty(
                    language_pool,
                    target=target,
                    seed=f"{args.seed}:{category}:{language}",
                )
            )

    selected.sort(
        key=lambda item: (
            CATEGORIES.index(item["category"]),
            item["language"],
            item["validation_id"],
        )
    )
    _validate_selection(selected, args.per_category, dev_ids, dev_workbooks)
    _write_outputs(
        args.output_dir,
        selected,
        args,
        missing_workbook_records=len(missing_workbook_records),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a reproducible, workbook-isolated MiMoTable text test set."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--dev-set", type=Path, default=DEFAULT_DEV_SET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--per-category", type=int, default=100)
    parser.add_argument("--seed", default="20260731")
    args = parser.parse_args()
    if args.per_category < 1:
        parser.error("--per-category must be at least 1")
    if args.per_category != 100:
        parser.error(
            "This split currently fixes a 60/40 Chinese/English allocation and "
            "therefore requires --per-category 100."
        )
    return args


def _load_source_records(data_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for language in ("chinese", "english"):
        source_path = data_root / language / "problems.json"
        for source_line, source in enumerate(_read_jsonl(source_path), start=1):
            spreadsheet_list = list(source.get("spreadsheet_list") or [])
            records.append(
                {
                    "validation_id": f"{language}_{source_line}",
                    "language": language,
                    "category": _primary_category(
                        list(source.get("meta_operation_list") or [])
                    ),
                    "source_line": source_line,
                    "source_problems_path": str(source_path.relative_to(PROJECT_ROOT)),
                    "spreadsheet_list": spreadsheet_list,
                    "resolved_spreadsheet_paths": [
                        str(
                            (
                                data_root
                                / language
                                / str(workbook).removeprefix("./")
                            ).relative_to(PROJECT_ROOT)
                        )
                        for workbook in spreadsheet_list
                    ],
                    "table_type": source.get("table_type"),
                    "table_difficulty": source.get("table_difficulty"),
                    "question": source.get("question"),
                    "meta_operation_list": list(
                        source.get("meta_operation_list") or []
                    ),
                    "question_difficulty": source.get("question_difficulty"),
                    "answer": source.get("answer"),
                    "output_file_list": list(source.get("output_file_list") or []),
                }
            )
    return records


def _primary_category(operations: list[str]) -> str:
    for category in CATEGORY_PRIORITY:
        if category in operations:
            return category
    return "Lookup"


def _shares_workbook(
    item: dict[str, Any],
    dev_workbooks: set[tuple[str, str]],
) -> bool:
    language = str(item["language"])
    return any(
        (language, Path(workbook).name) in dev_workbooks
        for workbook in item["spreadsheet_list"]
    )


def _workbooks_exist(item: dict[str, Any]) -> bool:
    paths = list(item.get("resolved_spreadsheet_paths") or [])
    return bool(paths) and all((PROJECT_ROOT / path).is_file() for path in paths)


def _sample_by_table_difficulty(
    pool: list[dict[str, Any]],
    *,
    target: int,
    seed: str,
) -> list[dict[str, Any]]:
    if len(pool) < target:
        raise ValueError(f"Need {target} records but only {len(pool)} are eligible")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pool:
        groups[str(item.get("table_difficulty") or "unknown")].append(item)

    quotas = _proportional_quotas(
        {name: len(items) for name, items in groups.items()},
        target,
    )
    selected = []
    for name, items in sorted(groups.items()):
        ranked = sorted(
            items,
            key=lambda item: _stable_rank(seed, str(item["validation_id"])),
        )
        selected.extend(ranked[: quotas[name]])
    return selected


def _proportional_quotas(group_sizes: dict[str, int], target: int) -> dict[str, int]:
    total = sum(group_sizes.values())
    exact = {
        name: target * size / total
        for name, size in group_sizes.items()
    }
    quotas = {
        name: min(size, math.floor(exact[name]))
        for name, size in group_sizes.items()
    }
    remaining = target - sum(quotas.values())
    order = sorted(
        group_sizes,
        key=lambda name: (exact[name] - math.floor(exact[name]), group_sizes[name]),
        reverse=True,
    )
    while remaining:
        progressed = False
        for name in order:
            if quotas[name] >= group_sizes[name]:
                continue
            quotas[name] += 1
            remaining -= 1
            progressed = True
            if not remaining:
                break
        if not progressed:
            raise ValueError("Unable to allocate the requested stratified sample")
    return quotas


def _stable_rank(seed: str, validation_id: str) -> str:
    return hashlib.sha256(f"{seed}:{validation_id}".encode()).hexdigest()


def _validate_selection(
    selected: list[dict[str, Any]],
    per_category: int,
    dev_ids: set[str],
    dev_workbooks: set[tuple[str, str]],
) -> None:
    ids = [str(item["validation_id"]) for item in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("The generated test set contains duplicate validation IDs")
    if dev_ids.intersection(ids):
        raise ValueError("The generated test set overlaps the development cases")
    if any(_shares_workbook(item, dev_workbooks) for item in selected):
        raise ValueError("The generated test set overlaps development workbooks")

    counts = Counter(str(item["category"]) for item in selected)
    expected = {category: per_category for category in CATEGORIES}
    if dict(counts) != expected:
        raise ValueError(f"Unexpected category counts: {dict(counts)}")


def _write_outputs(
    output_dir: Path,
    selected: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    missing_workbook_records: int,
) -> None:
    by_type_dir = output_dir / "by_type"
    by_type_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "all.jsonl", selected)
    for category in CATEGORIES:
        _write_jsonl(
            by_type_dir / f"{category.lower()}.jsonl",
            [item for item in selected if item["category"] == category],
        )

    summary = {
        "seed": args.seed,
        "per_category": args.per_category,
        "total": len(selected),
        "development_set": str(args.dev_set),
        "workbook_isolated_from_development_set": True,
        "source_records_with_missing_workbooks_excluded": missing_workbook_records,
        "category_priority": list(CATEGORY_PRIORITY),
        "selection": _selection_summary(selected),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _selection_summary(selected: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for category in CATEGORIES:
        records = [item for item in selected if item["category"] == category]
        result[category] = {
            "count": len(records),
            "languages": dict(Counter(item["language"] for item in records)),
            "table_difficulty": dict(
                Counter(str(item["table_difficulty"]) for item in records)
            ),
        }
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, default=str) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
