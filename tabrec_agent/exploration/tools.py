from __future__ import annotations

import base64
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

from tabrec_agent.schemas import (
    ExplorationRequest,
    ExplorerAction,
    ExplorerObservation,
    MainAgentConfig,
    TableIR,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RENDER_CACHE = PROJECT_ROOT / ".tabrec_cache" / "explorer_renders"


def execute_explorer_tool(
    action: ExplorerAction,
    request: ExplorationRequest,
    config: MainAgentConfig,
    observations: list[ExplorerObservation],
    skill_prompt: str,
) -> ExplorerObservation:
    try:
        if action.tool_name == "inspect_region":
            return inspect_region(request, action.args)
        if action.tool_name == "profile_grid":
            return profile_grid(request, action.args)
        if action.tool_name == "search_cells":
            return search_cells(request, action.args)
        if action.tool_name == "render_region":
            return render_region(request, action.args)
        if action.tool_name == "visual_inspect":
            return visual_inspect(
                request,
                action.args,
                observations,
                config,
                skill_prompt,
            )
        return ExplorerObservation(
            tool_name=action.tool_name,
            success=True,
            message="Exploration finished without another tool call.",
        )
    except Exception as error:  # noqa: BLE001
        return ExplorerObservation(
            tool_name=action.tool_name,
            success=False,
            message=str(error),
            data={"error_type": type(error).__name__},
        )


def inspect_region(
    request: ExplorationRequest,
    args: dict[str, Any],
) -> ExplorerObservation:
    table_index, table = _selected_table(request, args)
    path = _workbook_path(table)
    if path is None:
        return ExplorerObservation(
            tool_name="inspect_region",
            success=True,
            message="Inspected the parsed TableIR because the source workbook is unavailable.",
            data={
                "table_index": table_index,
                "source": "table_ir",
                "sheet": table.sheet_name,
                "range": table.cell_range,
                "columns": table.columns,
                "rows": table.rows[:12],
                "parser_issues": table.metadata.get("parser_issues", []),
            },
        )

    from openpyxl import load_workbook

    values_book = load_workbook(path, read_only=False, data_only=True)
    formulas_book = load_workbook(path, read_only=False, data_only=False)
    try:
        sheet = _sheet(values_book, table.sheet_name)
        formula_sheet = _sheet(formulas_book, sheet.title)
        used_bounds = _used_bounds(sheet)
        requested_range = args.get("range")
        bounds = (
            _region_bounds(sheet, requested_range)
            if requested_range
            else used_bounds
        )
        min_col, min_row, max_col, max_row = _bounded_region(*bounds)
        rows: list[dict[str, Any]] = []
        for row_number in range(min_row, max_row + 1):
            cells = []
            for column_number in range(min_col, max_col + 1):
                value_cell = sheet.cell(row_number, column_number)
                formula_value = formula_sheet.cell(row_number, column_number).value
                if value_cell.value in (None, "") and not (
                    isinstance(formula_value, str) and formula_value.startswith("=")
                ):
                    continue
                item = {
                    "coordinate": value_cell.coordinate,
                    "value": value_cell.value,
                }
                if isinstance(formula_value, str) and formula_value.startswith("="):
                    item["formula"] = formula_value
                cells.append(item)
            if cells:
                rows.append({"row": row_number, "cells": cells})
        merged = [
            str(cell_range)
            for cell_range in sheet.merged_cells.ranges
            if _ranges_overlap(
                cell_range.min_col,
                cell_range.min_row,
                cell_range.max_col,
                cell_range.max_row,
                min_col,
                min_row,
                max_col,
                max_row,
            )
        ]
        return ExplorerObservation(
            tool_name="inspect_region",
            success=True,
            message=(
                f"Inspected {path.name}/{sheet.title} "
                f"rows {min_row}-{max_row}, columns {min_col}-{max_col}."
            ),
            data={
                "table_index": table_index,
                "source": "workbook",
                "workbook": str(path),
                "sheet": sheet.title,
                "range": _range_label(min_col, min_row, max_col, max_row),
                "used_range": _range_label(*used_bounds),
                "used_dimensions": {
                    "rows": used_bounds[3] - used_bounds[1] + 1,
                    "columns": used_bounds[2] - used_bounds[0] + 1,
                },
                "sheet_names": list(values_book.sheetnames),
                "axis_snapshot": _axis_snapshot(sheet, used_bounds),
                "table_ir_projection": {
                    "range": table.cell_range,
                    "columns": table.columns,
                    "row_count": len(table.rows),
                    "parser": table.metadata.get("parser"),
                    "parser_source": table.metadata.get("parser_source"),
                },
                "rows": rows,
                "merged_ranges": merged,
                "parser_issues": table.metadata.get("parser_issues", []),
                "truncated": (
                    max_row - min_row + 1 >= 50 or max_col - min_col + 1 >= 30
                ),
            },
        )
    finally:
        values_book.close()
        formulas_book.close()


def profile_grid(
    request: ExplorationRequest,
    args: dict[str, Any],
) -> ExplorerObservation:
    """Enumerate a model-proposed rectangular grid without inferring its layout."""

    table_index, table = _selected_table(request, args)
    path = _workbook_path(table)
    if path is None:
        raise FileNotFoundError("The source workbook is unavailable for grid profiling")

    data_range = str(args.get("data_range") or "").strip()
    header_rows = _positive_int_list(args.get("column_header_rows"))
    label_columns = _column_number_list(args.get("row_label_columns"))
    if not data_range:
        raise ValueError("profile_grid requires an explicit data_range")
    if not header_rows:
        raise ValueError("profile_grid requires column_header_rows")
    if not label_columns:
        raise ValueError("profile_grid requires row_label_columns")

    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    workbook = load_workbook(path, read_only=False, data_only=True)
    try:
        sheet = _sheet(workbook, table.sheet_name)
        min_col, min_row, max_col, max_row = _region_bounds(sheet, data_range)
        if min_row > max_row or min_col > max_col:
            raise ValueError("profile_grid received an invalid data_range")
        if any(row < 1 or row > sheet.max_row for row in header_rows):
            raise ValueError("column_header_rows fall outside the worksheet")
        if any(column < 1 or column > sheet.max_column for column in label_columns):
            raise ValueError("row_label_columns fall outside the worksheet")

        numeric_cells: list[dict[str, Any]] = []
        populated_cells = 0
        for row_number in range(min_row, max_row + 1):
            row_labels = {
                get_column_letter(column_number): sheet.cell(
                    row_number,
                    column_number,
                ).value
                for column_number in label_columns
            }
            for column_number in range(min_col, max_col + 1):
                cell = sheet.cell(row_number, column_number)
                if cell.value not in (None, ""):
                    populated_cells += 1
                if isinstance(cell.value, bool) or not isinstance(cell.value, (int, float)):
                    continue
                column_labels = {
                    str(header_row): sheet.cell(header_row, column_number).value
                    for header_row in header_rows
                }
                numeric_cells.append(
                    {
                        "coordinate": cell.coordinate,
                        "value": cell.value,
                        "row_labels": row_labels,
                        "column_labels": column_labels,
                    }
                )

        descending = sorted(
            numeric_cells,
            key=lambda item: float(item["value"]),
            reverse=True,
        )
        limit = min(max(int(args.get("limit", 5)), 1), 20)
        structure_plan = {
            "sheet": sheet.title,
            "used_range": _range_label(*_used_bounds(sheet)),
            "data_range": _range_label(min_col, min_row, max_col, max_row),
            "row_label_columns": [
                get_column_letter(column_number)
                for column_number in label_columns
            ],
            "column_header_rows": header_rows,
            "orientation": "records_by_rows_and_columns",
        }
        return ExplorerObservation(
            tool_name="profile_grid",
            success=bool(numeric_cells),
            message=(
                f"Profiled {len(numeric_cells)} numeric cells in "
                f"{path.name}/{sheet.title}!{structure_plan['data_range']}."
            ),
            data={
                "table_index": table_index,
                "workbook": str(path),
                "structure_plan": structure_plan,
                "populated_cell_count": populated_cells,
                "numeric_cell_count": len(numeric_cells),
                "maximum": descending[0] if descending else None,
                "minimum": descending[-1] if descending else None,
                "top_values": descending[:limit],
                "bottom_values": list(reversed(descending[-limit:])),
            },
        )
    finally:
        workbook.close()


def search_cells(
    request: ExplorationRequest,
    args: dict[str, Any],
) -> ExplorerObservation:
    terms = [str(value).strip() for value in args.get("terms", []) if str(value).strip()]
    if not terms:
        raise ValueError("search_cells requires at least one non-empty term")
    requested_index = args.get("table_index", -1)
    indices = (
        range(len(request.candidate_tables))
        if requested_index in (None, -1)
        else [_safe_index(requested_index, request)]
    )
    matches: list[dict[str, Any]] = []
    for table_index in indices:
        table = request.candidate_tables[table_index]
        data_start = int(table.metadata.get("data_start_row") or 1)
        for row_offset, row in enumerate(table.rows):
            for column, value in row.items():
                text = str(value)
                matched = [term for term in terms if term.lower() in text.lower()]
                if matched:
                    matches.append(
                        {
                            "table_index": table_index,
                            "workbook": Path(table.workbook_id).name,
                            "sheet": table.sheet_name,
                            "row": data_start + row_offset,
                            "column": column,
                            "value": value,
                            "matched_terms": matched,
                        }
                    )
                if len(matches) >= 40:
                    break
            if len(matches) >= 40:
                break
        if len(matches) >= 40:
            break
    return ExplorerObservation(
        tool_name="search_cells",
        success=bool(matches),
        message=f"Found {len(matches)} matching cells for {terms}.",
        data={"terms": terms, "matches": matches},
    )


def render_region(
    request: ExplorationRequest,
    args: dict[str, Any],
) -> ExplorerObservation:
    table_index, table = _selected_table(request, args)
    path = _workbook_path(table)
    if path is None:
        raise FileNotFoundError("The source workbook is unavailable for rendering")

    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=False, data_only=True)
    try:
        sheet = _sheet(workbook, table.sheet_name)
        requested_range = args.get("range")
        bounds = (
            _region_bounds(sheet, requested_range)
            if requested_range
            else _used_bounds(sheet)
        )
        bounds = _bounded_region(*bounds, max_rows=40, max_columns=24)
        range_label = _range_label(*bounds)
        cache_key = hashlib.sha256(
            f"{path.resolve()}:{path.stat().st_mtime_ns}:{sheet.title}:{range_label}".encode()
        ).hexdigest()[:20]
        RENDER_CACHE.mkdir(parents=True, exist_ok=True)
        output = RENDER_CACHE / f"{cache_key}.png"
        was_cached = output.exists()
        if not was_cached:
            _draw_sheet_region(sheet, bounds, output)
        return ExplorerObservation(
            tool_name="render_region",
            success=True,
            message=f"Rendered {path.name}/{sheet.title}!{range_label}.",
            data={
                "table_index": table_index,
                "workbook": str(path),
                "sheet": sheet.title,
                "range": range_label,
                "image_path": str(output),
                "cached": was_cached,
            },
        )
    finally:
        workbook.close()


def visual_inspect(
    request: ExplorationRequest,
    args: dict[str, Any],
    observations: list[ExplorerObservation],
    config: MainAgentConfig,
    skill_prompt: str,
) -> ExplorerObservation:
    render = next(
        (
            item
            for item in reversed(observations)
            if item.tool_name == "render_region" and item.success
        ),
        None,
    )
    if render is None:
        raise ValueError("visual_inspect requires a successful render_region observation")
    image_path = Path(str(render.data.get("image_path", "")))
    if not image_path.exists():
        raise FileNotFoundError("Rendered worksheet image is missing")

    from tabrec_agent.integrations.qwen_planner import _extract_json, chat_with_qwen

    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    current_spec = (
        request.current_query_spec.model_dump()
        if request.current_query_spec is not None
        else None
    )
    structured_context = [
        {
            "tool": item.tool_name,
            "message": item.message,
            "data": item.data,
        }
        for item in observations
        if item.tool_name in {"inspect_region", "profile_grid"} and item.success
    ]
    prompt = f"""
Inspect this rendered worksheet region only to resolve spreadsheet structure and
business semantics. Do not calculate the final answer and do not copy large
amounts of cell data from the image.

Return JSON only:
{{
  "status": "resolved | clarify | unresolved",
  "recommended_action": "keep_plan | replan | clarify",
  "target_table_indices": [0],
  "suggested_header_plan": null,
  "suggested_query_spec_patch": {{}},
  "premise_conflict": null,
  "evidence": [{{"source": "visual", "range": "A1:C5", "finding": "..."}}],
  "used_visual_inspection": true,
  "confidence": 0.0,
  "reason": "short explanation"
}}

User question: {request.user_query}
Current QuerySpec: {json.dumps(current_spec, ensure_ascii=False, default=str)}
Parser issues: {json.dumps(request.parser_issues, ensure_ascii=False)}
Validation issues: {json.dumps(request.validation_issues, ensure_ascii=False)}
Rendered source: {json.dumps(render.data, ensure_ascii=False, default=str)}
Structured coordinate evidence: {json.dumps(structured_context, ensure_ascii=False, default=str)[:8000]}
Additional focus: {json.dumps(args, ensure_ascii=False, default=str)}
""".strip()
    import os

    model = os.environ.get("TABREC_VISION_MODEL", config.vision_model)
    content = chat_with_qwen(
        [
            {"role": "system", "content": skill_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_data}"},
                    },
                ],
            },
        ],
        config,
        model=model,
        temperature=0,
        purpose="spreadsheet_visual_inspection",
    )
    payload = _extract_json(content)
    payload["used_visual_inspection"] = True
    return ExplorerObservation(
        tool_name="visual_inspect",
        success=True,
        message=str(payload.get("reason") or "Visual inspection completed."),
        data=payload,
    )


def _selected_table(
    request: ExplorationRequest,
    args: dict[str, Any],
) -> tuple[int, TableIR]:
    index = _safe_index(args.get("table_index", 0), request)
    return index, request.candidate_tables[index]


def _safe_index(value: Any, request: ExplorationRequest) -> int:
    if not request.candidate_tables:
        raise ValueError("Spreadsheet explorer received no candidate tables")
    try:
        index = int(value)
    except (TypeError, ValueError):
        index = 0
    return min(max(index, 0), len(request.candidate_tables) - 1)


def _workbook_path(table: TableIR) -> Path | None:
    candidates = [
        table.metadata.get("resolved_path"),
        table.workbook_id,
        table.metadata.get("source_path"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate)).expanduser()
        if path.exists() and path.is_file():
            return path
    return None


def _sheet(workbook: Any, sheet_name: str) -> Any:
    return workbook[sheet_name] if sheet_name in workbook.sheetnames else workbook.worksheets[0]


def _region_bounds(sheet: Any, range_ref: Any) -> tuple[int, int, int, int]:
    from openpyxl.utils.cell import range_boundaries

    text = str(range_ref or "").strip()
    if re.fullmatch(r"\d+:\d+", text):
        start, end = [int(value) for value in text.split(":", 1)]
        return 1, start, max(sheet.max_column, 1), end
    try:
        min_col, min_row, max_col, max_row = range_boundaries(text)
        if None not in (min_col, min_row, max_col, max_row):
            return int(min_col), int(min_row), int(max_col), int(max_row)
    except (TypeError, ValueError):
        pass
    return 1, 1, max(sheet.max_column, 1), max(sheet.max_row, 1)


def _used_bounds(sheet: Any) -> tuple[int, int, int, int]:
    """Return the worksheet's actual used rectangle before applying token bounds."""

    return _region_bounds(sheet, sheet.calculate_dimension())


def _axis_snapshot(
    sheet: Any,
    bounds: tuple[int, int, int, int],
    *,
    max_axis_items: int = 20,
) -> dict[str, Any]:
    from openpyxl.utils import get_column_letter

    min_col, min_row, max_col, max_row = bounds
    top_rows = []
    for row_number in range(min_row, min(max_row, min_row + 2) + 1):
        cells = []
        for column_number in range(min_col, min(max_col, min_col + max_axis_items - 1) + 1):
            cell = sheet.cell(row_number, column_number)
            if cell.value not in (None, ""):
                cells.append({"coordinate": cell.coordinate, "value": cell.value})
        top_rows.append({"row": row_number, "cells": cells})

    left_columns = []
    for column_number in range(min_col, min(max_col, min_col + 2) + 1):
        cells = []
        for row_number in range(min_row, min(max_row, min_row + max_axis_items - 1) + 1):
            cell = sheet.cell(row_number, column_number)
            if cell.value not in (None, ""):
                cells.append({"coordinate": cell.coordinate, "value": cell.value})
        left_columns.append(
            {
                "column": get_column_letter(column_number),
                "cells": cells,
            }
        )
    return {"top_rows": top_rows, "left_columns": left_columns}


def _positive_int_list(value: Any) -> list[int]:
    values = value if isinstance(value, list) else [value]
    result = []
    for item in values:
        try:
            parsed = int(item)
        except (TypeError, ValueError):
            continue
        if parsed > 0 and parsed not in result:
            result.append(parsed)
    return result


def _column_number_list(value: Any) -> list[int]:
    from openpyxl.utils import column_index_from_string

    values = value if isinstance(value, list) else [value]
    result = []
    for item in values:
        try:
            parsed = (
                int(item)
                if isinstance(item, int) or str(item).strip().isdigit()
                else column_index_from_string(str(item).strip().upper())
            )
        except (TypeError, ValueError):
            continue
        if parsed > 0 and parsed not in result:
            result.append(parsed)
    return result


def _bounded_region(
    min_col: int,
    min_row: int,
    max_col: int,
    max_row: int,
    *,
    max_rows: int = 50,
    max_columns: int = 30,
) -> tuple[int, int, int, int]:
    min_col = max(1, min_col)
    min_row = max(1, min_row)
    return (
        min_col,
        min_row,
        min(max_col, min_col + max_columns - 1),
        min(max_row, min_row + max_rows - 1),
    )


def _range_label(min_col: int, min_row: int, max_col: int, max_row: int) -> str:
    from openpyxl.utils import get_column_letter

    return (
        f"{get_column_letter(min_col)}{min_row}:"
        f"{get_column_letter(max_col)}{max_row}"
    )


def _ranges_overlap(*values: int) -> bool:
    a_min_col, a_min_row, a_max_col, a_max_row = values[:4]
    b_min_col, b_min_row, b_max_col, b_max_row = values[4:]
    return not (
        a_max_col < b_min_col
        or b_max_col < a_min_col
        or a_max_row < b_min_row
        or b_max_row < a_min_row
    )


def _draw_sheet_region(
    sheet: Any,
    bounds: tuple[int, int, int, int],
    output: Path,
) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from openpyxl.utils import get_column_letter

    min_col, min_row, max_col, max_row = bounds
    cell_width = 132
    row_height = 34
    row_label_width = 52
    column_label_height = 32
    width = row_label_width + (max_col - min_col + 1) * cell_width
    height = column_label_height + (max_row - min_row + 1) * row_height
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = _load_font(ImageFont, 15)
    bold_font = _load_font(ImageFont, 15, bold=True)

    draw.rectangle((0, 0, width, column_label_height), fill="#eef2f7")
    draw.rectangle((0, 0, row_label_width, height), fill="#eef2f7")
    for column_number in range(min_col, max_col + 1):
        x = row_label_width + (column_number - min_col) * cell_width
        draw.text(
            (x + 8, 7),
            get_column_letter(column_number),
            fill="#344054",
            font=bold_font,
        )
    for row_number in range(min_row, max_row + 1):
        y = column_label_height + (row_number - min_row) * row_height
        draw.text((8, y + 8), str(row_number), fill="#344054", font=font)

    merged_lookup: dict[tuple[int, int], Any] = {}
    for merged in sheet.merged_cells.ranges:
        if not _ranges_overlap(
            merged.min_col,
            merged.min_row,
            merged.max_col,
            merged.max_row,
            *bounds,
        ):
            continue
        for row_number in range(merged.min_row, merged.max_row + 1):
            for column_number in range(merged.min_col, merged.max_col + 1):
                merged_lookup[(row_number, column_number)] = merged

    drawn_merged: set[str] = set()
    for row_number in range(min_row, max_row + 1):
        for column_number in range(min_col, max_col + 1):
            merged = merged_lookup.get((row_number, column_number))
            if merged is not None:
                key = str(merged)
                if key in drawn_merged:
                    continue
                drawn_merged.add(key)
                start_col = max(merged.min_col, min_col)
                end_col = min(merged.max_col, max_col)
                start_row = max(merged.min_row, min_row)
                end_row = min(merged.max_row, max_row)
            else:
                start_col = end_col = column_number
                start_row = end_row = row_number
            x1 = row_label_width + (start_col - min_col) * cell_width
            y1 = column_label_height + (start_row - min_row) * row_height
            x2 = row_label_width + (end_col - min_col + 1) * cell_width
            y2 = column_label_height + (end_row - min_row + 1) * row_height
            cell = sheet.cell(
                merged.min_row if merged is not None else row_number,
                merged.min_col if merged is not None else column_number,
            )
            fill = _cell_fill(cell)
            draw.rectangle((x1, y1, x2, y2), fill=fill, outline="#98a2b3", width=1)
            value = "" if cell.value is None else str(cell.value)
            value = value if len(value) <= 18 else value[:17] + "…"
            draw.text(
                (x1 + 7, y1 + 8),
                value,
                fill="#101828",
                font=bold_font if cell.font and cell.font.bold else font,
            )

    max_width = 2200
    if image.width > max_width:
        ratio = max_width / image.width
        image = image.resize(
            (max_width, max(1, int(image.height * ratio))),
            Image.Resampling.LANCZOS,
        )
    image.save(output, format="PNG", optimize=True)


def _load_font(image_font: Any, size: int, *, bold: bool = False) -> Any:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return image_font.truetype(candidate, size=size, index=1 if bold else 0)
            except (OSError, ValueError):
                continue
    return image_font.load_default()


def _cell_fill(cell: Any) -> str:
    color = getattr(getattr(cell, "fill", None), "fgColor", None)
    rgb = getattr(color, "rgb", None)
    if isinstance(rgb, str) and len(rgb) >= 8 and rgb[:2] == "00":
        return "#ffffff"
    if isinstance(rgb, str) and len(rgb) >= 6:
        return "#" + rgb[-6:]
    return "#ffffff"
