"""Renders an audit as one self-contained HTML file that makes no network requests."""

from __future__ import annotations

import json
from datetime import datetime
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from temvian.result import AuditResult

_ROWS_PER_GROUP = 25


def _plain(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds") + "Z"
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def _rows(table: Any) -> list[dict[str, Any]]:
    return [{k: _plain(v) for k, v in row.items()} for row in table.to_pylist()]


def _sampled_findings(result: AuditResult) -> list[dict[str, Any]]:
    """The first findings of every feature and status, each with its evidence."""
    rows: list[dict[str, Any]] = []
    for feature in result.summary["features"]:
        findings = result.findings.filter(pc.equal(result.findings["feature"], feature["name"]))
        evidence = result.evidence.filter(pc.equal(result.evidence["feature"], feature["name"]))
        for status in ("confirmed", "suspicious", "unverifiable"):
            shown = findings.filter(pc.equal(findings["status"], status)).slice(0, _ROWS_PER_GROUP)
            if shown.num_rows == 0:
                continue
            ids = pa.array(shown["prediction_id"].to_pylist(), shown["prediction_id"].type)
            cited: dict[Any, list[dict[str, Any]]] = {}
            for item in _rows(evidence.filter(pc.is_in(evidence["prediction_id"], value_set=ids))):
                cited.setdefault(item["prediction_id"], []).append(item)
            for row in _rows(shown):
                rows.append({**row, "evidence": cited.get(row["prediction_id"], [])})
    return rows


def render(result: AuditResult, model_comparison: dict[str, Any] | None = None) -> str:
    """Return the report. ``model_comparison`` adds the before-and-after performance section."""
    payload = {
        "summary": result.summary,
        "examples": result.examples,
        "findings": _sampled_findings(result),
        "models": model_comparison,
        "timings": {k: round(v, 4) for k, v in result.timings.items()},
    }
    # Escaping "<" keeps dataset values from closing the script element.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = files("temvian.report").joinpath("template.html").read_text(encoding="utf-8")
    return template.replace("__TEMVIAN_DATA__", data)
