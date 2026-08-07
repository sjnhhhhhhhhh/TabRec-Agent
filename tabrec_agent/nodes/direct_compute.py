from typing import Any

from tabrec_agent.schemas import CellCitation, ComputeResult, QuerySpec
from tabrec_agent.state import AgentState


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").replace("%", ""))
        except ValueError:
            return None
    return None


def direct_compute(state: AgentState) -> dict:
    """Main-agent-owned compute path for the no-subagent baseline."""

    tables = state.get("retrieved_tables", [])
    if not tables:
        return {
            "compute_result": ComputeResult(
                success=False,
                error="No retrieved table is available for direct computation.",
            )
        }

    table = tables[0]
    rows = table.rows
    if len(rows) < 2:
        return {
            "compute_result": ComputeResult(
                success=False,
                error="Direct compute needs at least two rows for growth calculation.",
            )
        }

    baseline_row = rows[0]
    target_row = rows[-1]
    metric_column = "revenue" if "revenue" in table.columns else table.columns[-1]

    baseline = _as_number(baseline_row.get(metric_column))
    target = _as_number(target_row.get(metric_column))
    if baseline is None or target is None or baseline == 0:
        return {
            "query_spec": QuerySpec(
                metric=metric_column,
                operation="direct_growth",
                target_table_ids=[table.table_id],
                output_format="percent",
            ),
            "compute_result": ComputeResult(
                success=False,
                error=f"Cannot compute growth from column {metric_column!r}.",
            ),
        }

    value = (target - baseline) / baseline
    target_period = str(target_row.get("year", "target"))
    baseline_period = str(baseline_row.get("year", "baseline"))

    return {
        "query_spec": QuerySpec(
            metric=metric_column,
            operation="direct_year_over_year_growth",
            target_period=target_period,
            baseline_period=baseline_period,
            output_format="percent",
            target_table_ids=[table.table_id],
        ),
        "compute_result": ComputeResult(
            value=value,
            unit="percent",
            intermediate_steps=[
                f"direct: {target_period} {metric_column} = {target:g}",
                f"direct: {baseline_period} {metric_column} = {baseline:g}",
                f"direct: ({target:g} - {baseline:g}) / {baseline:g} = {value:g}",
            ],
            cited_cells=[
                CellCitation(
                    table_id=table.table_id,
                    row=len(rows) - 1,
                    column=metric_column,
                    value=target_row.get(metric_column),
                ),
                CellCitation(
                    table_id=table.table_id,
                    row=0,
                    column=metric_column,
                    value=baseline_row.get(metric_column),
                ),
            ],
            success=True,
        ),
    }
