from __future__ import annotations

import json
from typing import Any


COLORS = [
    "#2563eb",
    "#16a34a",
    "#f97316",
    "#9333ea",
    "#dc2626",
    "#0891b2",
    "#ca8a04",
    "#4f46e5",
    "#db2777",
    "#059669",
]


def chart_data_is_renderable(chart: dict[str, Any]) -> bool:
    rows = chart.get("rows") or []
    x_column = chart.get("x_column")
    y_column = chart.get("y_column")
    if not rows or not x_column or not y_column or x_column == y_column:
        return False
    for row in rows:
        label = str(row.get(x_column, "")).strip()
        if label.lower() in {"合计", "总计", "total", "sum"}:
            continue
        if label and _as_number(row.get(y_column)) is not None:
            return True
    return False


def render_chart_html(chart: dict[str, Any]) -> str | None:
    if not chart_data_is_renderable(chart):
        return None
    rows = chart.get("rows") or []
    x_column = chart.get("x_column")
    y_column = chart.get("y_column")
    if not rows or not x_column or not y_column:
        return None

    points = []
    for row in rows:
        label = str(row.get(x_column, "")).strip()
        if label.lower() in {"合计", "总计", "total", "sum"}:
            continue
        value = _as_number(row.get(y_column))
        if label and value is not None:
            points.append({"label": label, "value": value})
    points = points[:30]
    if not points:
        return None

    chart_type = chart.get("chart_type", "bar")
    if chart_type not in {"bar", "line", "scatter", "radar", "pie", "doughnut"}:
        chart_type = "bar"
    title = chart.get("title") or f"{y_column}（按{x_column}）"
    x_label = chart.get("x_axis_label") or x_column
    y_label = chart.get("y_axis_label") or y_column
    labels = [point["label"] for point in points]
    values = [point["value"] for point in points]
    scatter_data = [
        {"x": index + 1, "y": point["value"], "label": point["label"]}
        for index, point in enumerate(points)
    ]
    circular = chart_type in {"pie", "doughnut"}
    chart_data = scatter_data if chart_type == "scatter" else values
    background = (
        "rgba(37, 99, 235, 0.22)"
        if chart_type == "radar"
        else [COLORS[index % len(COLORS)] for index in range(len(points))]
    )
    scales = (
        {}
        if circular
        else {
            "x": {
                "title": {"display": True, "text": x_label},
                "ticks": {"maxRotation": 45, "autoSkip": True, "maxTicksLimit": 18},
                "grid": {"color": "#e2e8f0"},
            },
            "y": {
                "title": {"display": True, "text": y_label},
                "grid": {"color": "#e2e8f0"},
            },
        }
    )
    payload = {
        "type": chart_type,
        "labels": [] if chart_type == "scatter" else labels,
        "data": chart_data,
        "background": background,
        "title": title,
        "xLabel": x_label,
        "yLabel": y_label,
        "scales": scales,
        "circular": circular,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    html, body {{ margin: 0; min-height: 100%; background: #fff; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .wrap {{ height: 460px; padding: 18px 22px 14px; box-sizing: border-box; }}
    canvas {{ width: 100% !important; height: 100% !important; }}
  </style>
</head>
<body>
  <div class="wrap"><canvas id="tabrec-chart"></canvas></div>
  <script>
    const spec = {payload_json};
    new Chart(document.getElementById("tabrec-chart"), {{
      type: spec.type,
      data: {{
        labels: spec.labels,
        datasets: [{{
          label: spec.yLabel,
          data: spec.data,
          backgroundColor: spec.background,
          borderColor: "#2563eb",
          borderWidth: 1.5,
          borderRadius: 7,
          tension: 0.32,
          pointRadius: 4,
          fill: spec.type === "radar",
          showLine: spec.type !== "scatter"
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{
          title: {{
            display: true,
            text: spec.title,
            color: "#0f172a",
            font: {{ size: 18, weight: "700" }},
            padding: {{ bottom: 14 }}
          }},
          legend: {{ display: spec.circular, position: "right" }},
          tooltip: {{
            backgroundColor: "#0f172a",
            padding: 12,
            callbacks: {{
              title(items) {{
                if (!items.length) return "";
                return spec.type === "scatter"
                  ? (items[0].raw.label || "")
                  : items[0].label;
              }},
              label(item) {{
                const value = spec.type === "scatter"
                  ? item.raw.y
                  : (spec.circular || spec.type === "radar"
                    ? item.raw
                    : item.parsed.y);
                const total = spec.data.reduce
                  ? spec.data.reduce((sum, current) => sum + Number(current || 0), 0)
                  : 0;
                const percent = spec.circular && total
                  ? " (" + (Number(value || 0) / total * 100).toFixed(1) + "%)"
                  : "";
                return spec.yLabel + ": " + value + percent;
              }}
            }}
          }}
        }},
        scales: spec.scales
      }}
    }});
  </script>
</body>
</html>"""


def _as_number(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None
