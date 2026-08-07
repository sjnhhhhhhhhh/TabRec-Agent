"""Detect parsed headers that look usable but are not.

A fully broken header (`column_1`, `unnamed_2`) already trips the existing
guards, and those questions score close to the baseline because the agent knows
to go look at the raw cells. The damaging case is a *partially* broken header —
`['项目', '摘要', '4', '5', '6']` — where a second header row collapsed into bare
numbers. It reads as a normal header, so nothing fires, and the planner commits
to a plan built on column names that do not mean what it thinks. On the full
benchmark those questions score 25.3% against a 46.8% baseline.
"""

from __future__ import annotations

import re
from typing import Any


GENERIC_COLUMN = re.compile(r"(?:column|unnamed)_?\d+(?:_\d+)?", re.IGNORECASE)
BARE_NUMBER = re.compile(r"\d+(?:\.\d+)?")
DUPLICATE_SUFFIX = re.compile(r"^(?P<stem>.+?)_(?P<index>\d+)$")
TITLE_PUNCTUATION = ("：", ":", "、")


def column_issues(columns: list[Any]) -> dict[str, list[str]]:
    """Return the suspicious columns, grouped by what is wrong with them."""
    issues: dict[str, list[str]] = {}
    stems: dict[str, int] = {}
    for column in columns:
        name = str(column).strip()
        if not name:
            issues.setdefault("empty", []).append(name)
            continue
        if GENERIC_COLUMN.fullmatch(name):
            issues.setdefault("generic", []).append(name)
            continue
        if BARE_NUMBER.fullmatch(name):
            # A month/year row from a multi-level header lands here.
            issues.setdefault("bare_number", []).append(name)
            continue
        if name.endswith(TITLE_PUNCTUATION):
            # A title or label row was taken as the header.
            issues.setdefault("title_punctuation", []).append(name)
        match = DUPLICATE_SUFFIX.match(name)
        if match:
            # "建筑单位：_2" means one merged title was split across columns.
            stems[match.group("stem")] = stems.get(match.group("stem"), 0) + 1
            issues.setdefault("split_merged_cell", []).append(name)
    return issues


def is_suspicious(columns: list[Any]) -> bool:
    """True when the header cannot be trusted for planning.

    The mixed case is the important one: meaningful names sitting next to bare
    numbers is the fingerprint of a multi-level header, and it is precisely the
    shape the old `(?:column|unnamed)_?\\d+` guard let through.
    """
    issues = column_issues(columns)
    if not issues:
        return False
    # A `_2` suffix is usually just pandas de-duplicating a repeated column
    # name. Flagging it on its own marked 257 benchmark questions whose accuracy
    # (46.7%) matched the ones left alone (46.9%) — pure cost, no signal. It
    # only corroborates one of the decisive shapes below.
    if issues.keys() & {"generic", "empty", "title_punctuation"}:
        return True
    meaningful = [
        str(column).strip()
        for column in columns
        if str(column).strip()
        and not BARE_NUMBER.fullmatch(str(column).strip())
        and not GENERIC_COLUMN.fullmatch(str(column).strip())
    ]
    # All-numeric headers can be a legitimate wide matrix; a *mix* cannot.
    return bool(issues.get("bare_number") and meaningful)


def table_is_suspicious(table: Any) -> bool:
    """True when the parser flagged this table or its header looks damaged."""
    metadata = getattr(table, "metadata", None) or {}
    if metadata.get("parser_issues"):
        return True
    return is_suspicious(getattr(table, "columns", []) or [])


def header_warning(table: Any) -> str:
    """Tell the planner its column names may not mean what they look like.

    Without this the planner has no signal at all that the header is damaged and
    plans confidently on names that are wrong — costing a guaranteed failed
    execution and a repair round.
    """
    columns = getattr(table, "columns", []) or []
    issues = column_issues(columns)
    if not table_is_suspicious(table):
        return ""
    parts: list[str] = []
    if issues.get("bare_number"):
        listed = "、".join(issues["bare_number"][:8])
        parts.append(
            f"列名 {listed} 是纯数字，很可能来自多级表头的第二行（如月份或年份），"
            "其真实语义未知"
        )
    if issues.get("generic"):
        parts.append(f"共 {len(issues['generic'])} 列没有解析出名称")
    if issues.get("split_merged_cell"):
        listed = "、".join(issues["split_merged_cell"][:5])
        parts.append(f"列名 {listed} 带重复后缀，疑似合并单元格被拆开")
    if issues.get("title_punctuation"):
        listed = "、".join(issues["title_punctuation"][:5])
        parts.append(f"列名 {listed} 以标点结尾，疑似把标题行当成了表头")
    metadata = getattr(table, "metadata", None) or {}
    if metadata.get("parser_issues"):
        parts.append("解析器已报告该表存在结构问题")
    if not parts:
        return ""
    return (
        "表头不可信：" + "；".join(parts) + "。"
        "规划前必须先用 inspect_region 查看原始单元格确认真实表头，"
        "不要直接基于这些列名生成筛选或聚合。"
    )
