from __future__ import annotations

import ast
import math
import multiprocessing as mp
import re
import sys
from dataclasses import dataclass, field
from typing import Any


MAX_CODE_CHARS = 12_000
MAX_OUTPUT_ROWS = 100
MAX_OUTPUT_COLUMNS = 60

_BLOCKED_NAMES = {
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "memoryview",
    "open",
    "setattr",
    "vars",
    "os",
    "pathlib",
    "requests",
    "shutil",
    "socket",
    "subprocess",
    "sys",
}
_BLOCKED_ATTRIBUTES = {
    "ctypeslib",
    "environ",
    "eval",
    "io",
    "os",
    "pathlib",
    "popen",
    "query",
    "read_clipboard",
    "read_csv",
    "read_excel",
    "read_feather",
    "read_fwf",
    "read_gbq",
    "read_hdf",
    "read_html",
    "read_json",
    "read_orc",
    "read_parquet",
    "read_pickle",
    "read_sas",
    "read_spss",
    "read_sql",
    "read_stata",
    "read_table",
    "read_xml",
    "to_clipboard",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_gbq",
    "to_hdf",
    "to_html",
    "to_json",
    "to_latex",
    "to_markdown",
    "to_orc",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "to_stata",
    "to_xml",
    "system",
}


@dataclass
class SandboxResult:
    success: bool
    result_rows: list[dict[str, Any]] = field(default_factory=list)
    evidence_rows: list[dict[str, Any]] = field(default_factory=list)
    evidence_provided: bool = False
    result_type: str = ""
    truncated: bool = False
    error: str | None = None


class SandboxValidationError(ValueError):
    pass


class _SandboxValidator(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        raise SandboxValidationError("Imports are disabled; pandas and numpy are preloaded.")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        raise SandboxValidationError("Imports are disabled; pandas and numpy are preloaded.")

    def visit_Global(self, node: ast.Global) -> None:  # noqa: N802
        raise SandboxValidationError("Global declarations are disabled.")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:  # noqa: N802
        raise SandboxValidationError("Nonlocal declarations are disabled.")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        raise SandboxValidationError("Class definitions are disabled.")

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if node.id in _BLOCKED_NAMES or node.id.startswith("__"):
            raise SandboxValidationError(f"Name is not available in the sandbox: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        name = node.attr
        if name.startswith("_") or name in _BLOCKED_ATTRIBUTES or name.startswith("read_"):
            raise SandboxValidationError(f"Attribute is not available in the sandbox: {name}")
        self.generic_visit(node)


def validate_pandas_code(code: str) -> ast.Module:
    cleaned = str(code or "").strip()
    if not cleaned:
        raise SandboxValidationError("Sandbox code is empty.")
    if len(cleaned) > MAX_CODE_CHARS:
        raise SandboxValidationError(f"Sandbox code exceeds {MAX_CODE_CHARS} characters.")
    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError as error:
        raise SandboxValidationError(f"Invalid Python syntax: {error.msg}") from error
    _SandboxValidator().visit(tree)
    assigned = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (
            node.targets if isinstance(node, ast.Assign) else [node.target]
        )
        if isinstance(target, ast.Name)
    }
    if "result" not in assigned:
        raise SandboxValidationError("Code must assign the final value to `result`.")
    return tree


def run_pandas_code(
    code: str,
    tables: dict[str, list[dict[str, Any]]],
    *,
    aliases: dict[str, str] | None = None,
    timeout_seconds: float = 8.0,
) -> SandboxResult:
    validate_pandas_code(code)
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_sandbox_worker,
        args=(child, code, tables, aliases or {}),
    )
    process.start()
    child.close()
    if not parent.poll(timeout_seconds):
        process.terminate()
        process.join(timeout=1)
        parent.close()
        return SandboxResult(success=False, error="Pandas sandbox timed out.")
    try:
        payload = parent.recv()
    except EOFError:
        payload = {"success": False, "error": "Pandas sandbox exited without a result."}
    finally:
        parent.close()
        process.join(timeout=1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
    return SandboxResult(**payload)


def _sandbox_worker(
    connection: Any,
    code: str,
    table_records: dict[str, list[dict[str, Any]]],
    aliases: dict[str, str],
) -> None:
    try:
        _apply_resource_limits()
        import numpy as np
        import pandas as pd

        tables = {
            str(name): pd.DataFrame.from_records(rows).copy()
            for name, rows in table_records.items()
        }
        for alias, canonical_name in aliases.items():
            if canonical_name in tables:
                tables[str(alias)] = tables[canonical_name]
        first_frame = next(iter(tables.values()), pd.DataFrame()).copy()
        safe_builtins = {
            "Exception": Exception,
            "ValueError": ValueError,
            "TypeError": TypeError,
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "range": range,
            "repr": repr,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
        }
        environment: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "pd": pd,
            "np": np,
            "math": math,
            "re": re,
            "to_number": _to_number,
            "to_numeric_series": _to_numeric_series,
            "tables": tables,
            "df": first_frame,
        }
        compiled = compile(validate_pandas_code(code), "<pandas-sandbox>", "exec")
        exec(compiled, environment, environment)
        result_rows, result_type, result_truncated = _serialize_tabular(
            environment.get("result")
        )
        evidence_provided = "evidence" in environment and environment.get("evidence") is not None
        evidence_value = environment.get("evidence")
        if evidence_provided:
            evidence_rows, _, evidence_truncated = _serialize_tabular(evidence_value)
        else:
            evidence_rows, evidence_truncated = [], False
        connection.send(
            {
                "success": True,
                "result_rows": result_rows,
                "evidence_rows": evidence_rows,
                "evidence_provided": evidence_provided,
                "result_type": result_type,
                "truncated": result_truncated or evidence_truncated,
                "error": None,
            }
        )
    except BaseException as error:  # noqa: BLE001
        connection.send(
            {
                "success": False,
                "result_rows": [],
                "evidence_rows": [],
                "evidence_provided": False,
                "result_type": "",
                "truncated": False,
                "error": f"{type(error).__name__}: {error}",
            }
        )
    finally:
        connection.close()


def _to_number(value: Any) -> float:
    """Coerce common spreadsheet currency, percent and thousands formats."""

    if value is None or isinstance(value, bool):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return float("nan")
    negative = text.startswith("(") and text.endswith(")")
    cleaned = re.sub(r"[^0-9,.\-]", "", text)
    if not cleaned or cleaned in {"-", ".", ",", "-.", "-,"}:
        return float("nan")
    sign = -1.0 if negative or cleaned.startswith("-") else 1.0
    cleaned = cleaned.lstrip("-")
    separators = [index for index, char in enumerate(cleaned) if char in ".,"]
    if separators:
        last = separators[-1]
        fractional_digits = len(cleaned) - last - 1
        if fractional_digits in {1, 2}:
            integer = re.sub(r"[.,]", "", cleaned[:last])
            fraction = re.sub(r"[.,]", "", cleaned[last + 1 :])
            cleaned = f"{integer}.{fraction}"
        else:
            cleaned = re.sub(r"[.,]", "", cleaned)
    try:
        return sign * float(cleaned)
    except ValueError:
        return float("nan")


def _to_numeric_series(series: Any) -> Any:
    return series.map(_to_number)


def _apply_resource_limits() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
        if sys.platform.startswith("linux"):
            memory = 1_500_000_000
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except (ImportError, OSError, ValueError):
        return


def _serialize_tabular(value: Any) -> tuple[list[dict[str, Any]], str, bool]:
    import numpy as np
    import pandas as pd

    result_type = type(value).__name__
    if isinstance(value, pd.DataFrame):
        frame = value.copy()
    elif isinstance(value, pd.Series):
        frame = value.rename(value.name or "value").reset_index()
    elif isinstance(value, dict):
        try:
            frame = pd.DataFrame(value)
        except ValueError:
            frame = pd.DataFrame([value])
    elif isinstance(value, (list, tuple)):
        frame = pd.DataFrame(value)
    else:
        frame = pd.DataFrame([{"value": value}])

    truncated = len(frame) > MAX_OUTPUT_ROWS or len(frame.columns) > MAX_OUTPUT_COLUMNS
    frame = frame.iloc[:MAX_OUTPUT_ROWS, :MAX_OUTPUT_COLUMNS]
    records = []
    for row in frame.replace({np.nan: None}).to_dict(orient="records"):
        records.append({str(key): _json_value(item) for key, item in row.items()})
    return records, result_type, truncated


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)
