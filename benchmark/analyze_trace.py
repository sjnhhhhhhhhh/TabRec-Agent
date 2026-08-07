"""Summarize what an agent did after a tool failure.

Reads prediction records written with --trace and reports, per engine:
  - how often a tool call failed at all;
  - what the agent did next: inspect the workbook, or resubmit code;
  - whether a resubmission was a real edit or a near-duplicate of the failure;
  - how many answers were produced without any data tool running.

This is the evidence for whether a path is really reacting to observations
rather than replaying a plan.
"""

from __future__ import annotations

import argparse
import difflib
import json
from collections import Counter
from pathlib import Path
from typing import Any


INSPECTION_TOOLS = {
    "inspect_table",
    "inspect_column",
    "inspect_raw_region",
    "search_rows",
    "list_tables",
    "explore_spreadsheet_structure",
    "inspect_region",
    "search_cells",
    "profile_grid",
    "render_region",
    "visual_inspect",
}
DATA_TOOLS = {
    "run_pandas_analysis",
    "run_pandas_sandbox",
    "execute_table_plan",
    "run_calculation",
    "analyze_relationships",
    "analyze_relationship",
}
NEAR_DUPLICATE_RATIO = 0.9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    args = parser.parse_args()

    for path in args.records:
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        traced = [r for r in records if r.get("tool_trace")]
        print(f"\n=== {path.name} ===")
        print(f"records={len(records)} traced={len(traced)}")
        if not traced:
            print("  no trace recorded; rerun with --trace")
            continue
        engines = Counter(r.get("react_engine", "unknown") for r in records)
        print(f"  engines: {dict(engines)}")
        _report(traced)


def _report(records: list[dict[str, Any]]) -> None:
    after_failure = Counter()
    resubmission = Counter()
    totals = Counter()

    for record in records:
        steps = _steps(record["tool_trace"])
        totals["runs"] += 1
        if not any(step["name"] in DATA_TOOLS for step in steps):
            totals["answered_without_running_data_tool"] += 1
        failures = [i for i, step in enumerate(steps) if step["failed"]]
        totals["tool_failures"] += len(failures)
        if failures:
            totals["runs_with_a_failure"] += 1

        for index in failures:
            following = steps[index + 1 :]
            if not following:
                after_failure["gave up (no further tool call)"] += 1
                continue
            nxt = following[0]
            if nxt["name"] in INSPECTION_TOOLS:
                after_failure["inspected the workbook"] += 1
            elif nxt["name"] in DATA_TOOLS:
                after_failure["resubmitted a data tool"] += 1
                previous_code = steps[index].get("code") or ""
                new_code = nxt.get("code") or ""
                if previous_code and new_code:
                    ratio = difflib.SequenceMatcher(
                        None, previous_code, new_code
                    ).ratio()
                    resubmission[
                        "near-duplicate of the failed code"
                        if ratio >= NEAR_DUPLICATE_RATIO
                        else "meaningfully edited"
                    ] += 1
            else:
                after_failure[f"other: {nxt['name']}"] += 1

    print(f"  runs                          {totals['runs']}")
    print(f"  runs with >=1 tool failure    {totals['runs_with_a_failure']}")
    print(f"  total tool failures           {totals['tool_failures']}")
    print(f"  answered w/o any data tool    {totals['answered_without_running_data_tool']}")
    if after_failure:
        print("  next action after a failure:")
        for label, count in after_failure.most_common():
            print(f"      {label:<36}{count}")
    if resubmission:
        print("  when it resubmitted code:")
        for label, count in resubmission.most_common():
            print(f"      {label:<36}{count}")


def _steps(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten a trace into one entry per tool use, in order.

    Pro traces pair a tool_call with its tool_result; legacy traces only carry
    results. Both are reduced to name/failed/code so they can be compared.
    """
    steps: list[dict[str, Any]] = []
    pending_args: dict[str, Any] | None = None
    for item in trace:
        if item.get("kind") == "tool_call":
            pending_args = item.get("args") or {}
            steps.append(
                {
                    "name": str(item.get("name") or ""),
                    "failed": False,
                    "code": str(pending_args.get("code") or ""),
                    "resolved": False,
                }
            )
            continue
        content = str(item.get("content") or "")
        failed = _failed(item, content)
        unresolved = next(
            (step for step in reversed(steps) if not step["resolved"]),
            None,
        )
        if unresolved is not None and unresolved["name"] == str(item.get("name") or ""):
            unresolved["failed"] = failed
            unresolved["resolved"] = True
        else:
            steps.append(
                {
                    "name": str(item.get("name") or ""),
                    "failed": failed,
                    "code": "",
                    "resolved": True,
                }
            )
    return steps


def _failed(item: dict[str, Any], content: str) -> bool:
    if item.get("success") is not None:
        return not item["success"]
    normalized = content.replace(" ", "")
    return '"success":false' in normalized or '"error":' in normalized


if __name__ == "__main__":
    main()
