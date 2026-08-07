"""A partially damaged header must be detected, not planned on.

On the full benchmark, questions whose target table had a partly broken header
scored 25.3% against a 46.8% baseline — worse than a fully broken header
(43.5%), because a fully broken one trips the guards and a partly broken one
looks fine.
"""

from tabrec_agent.header_quality import (
    column_issues,
    header_warning,
    is_suspicious,
    table_is_suspicious,
)
from tabrec_agent.schemas import TableIR


def _table(columns: list[str], **metadata) -> TableIR:
    return TableIR(
        table_id="t",
        workbook_id="/tmp/w.xlsx",
        sheet_id="s",
        sheet_name="s",
        cell_range="A1:B2",
        columns=columns,
        rows=[],
        metadata=metadata,
    )


def test_multi_level_header_collapsed_to_bare_numbers_is_caught():
    # The old guard regex matched neither "4" nor "5", so this shape planned
    # straight through. It is the most common partial-breakage fingerprint.
    assert is_suspicious(["项目", "摘要", "4", "5", "6", "7"]) is True


def test_split_merged_title_is_caught():
    assert is_suspicious(["建筑单位：", "建筑单位：_2", "column_3"]) is True


def test_fully_generic_header_is_still_caught():
    assert is_suspicious(["column_1", "column_2", "unnamed_3"]) is True


def test_clean_header_is_not_flagged():
    assert is_suspicious(["城市", "投资", "竣工年份"]) is False


def test_all_numeric_header_is_allowed():
    # A wide numeric matrix is a legitimate shape; only a *mix* of meaningful
    # names and bare numbers indicates a collapsed second header row.
    assert is_suspicious(["2019", "2020", "2021"]) is False


def test_parser_issues_alone_make_a_table_suspicious():
    assert table_is_suspicious(_table(["城市", "投资"])) is False
    assert table_is_suspicious(_table(["城市", "投资"], parser_issues=["merged"])) is True


def test_issues_are_grouped_by_cause():
    issues = column_issues(["项目", "4", "column_2", "建筑单位：", "投资_2"])

    assert issues["bare_number"] == ["4"]
    assert issues["generic"] == ["column_2"]
    assert issues["title_punctuation"] == ["建筑单位："]
    assert issues["split_merged_cell"] == ["投资_2"]


def test_warning_names_the_columns_and_demands_inspection():
    warning = header_warning(_table(["项目", "摘要", "4", "5"]))

    assert "4、5" in warning
    assert "多级表头" in warning
    assert "inspect_region" in warning


def test_clean_table_gets_no_warning():
    assert header_warning(_table(["城市", "投资"])) == ""
