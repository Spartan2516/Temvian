"""A deliberately simple reference implementation used to check the engine.

It follows the written rules in ``docs/semantics.md`` with plain Python loops. It shares no code
with Temvian, uses no SQL, and favors being obviously right over being fast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any


@dataclass(frozen=True)
class Record:
    row: int
    entity: Any
    event: datetime
    available: datetime | None
    value: float | None
    record_id: str | None = None
    version: int | None = None
    deleted: bool = False

    @property
    def lenient(self) -> datetime:
        return self.event if self.available is None else self.available


def _none_first(value: Any) -> tuple[bool, Any]:
    return (value is not None, value if value is not None else 0)


def _version_order(r: Record) -> tuple:
    return (
        _none_first(r.version),
        r.lenient,
        r.event,
        r.deleted,
        _none_first(r.value),
        r.entity,
        r.row,
    )


def _pick_order(r: Record) -> tuple:
    return (
        r.event,
        r.lenient,
        _none_first(r.version),
        r.record_id or "",
        _none_first(r.value),
        r.row,
    )


def _groups(records: list[Record]) -> list[list[Record]]:
    """Versions of the same logical record, grouped together."""
    groups: dict[Any, list[Record]] = {}
    for r in records:
        groups.setdefault(r.record_id if r.record_id is not None else ("row", r.row), []).append(r)
    return list(groups.values())


def visible(records: list[Record], entity: Any, moment: datetime, reading: str) -> list[Record]:
    """The record versions a calculation sees at ``moment``."""
    result = []
    for versions in _groups(records):
        if reading == "pit":
            versions = [v for v in versions if v.available is not None and v.available <= moment]
        elif reading == "len":
            versions = [v for v in versions if v.lenient <= moment]
        if not versions:
            continue
        current = max(versions, key=_version_order)
        if current.deleted or current.entity != entity:
            continue
        if reading != "full" and current.event > moment:
            continue
        result.append(current)
    return result


def compute(
    records: list[Record],
    entity: Any,
    moment: datetime,
    agg: str,
    window: timedelta | None,
    reading: str,
) -> Any:
    rows = visible(records, entity, moment, reading)
    if window is not None:
        rows = [r for r in rows if r.event > moment - window]
    if agg == "count":
        return len(rows)
    if agg in ("last", "first", "seconds_since_last"):
        if not rows:
            return None
        chosen = min(rows, key=_pick_order) if agg == "first" else max(rows, key=_pick_order)
        if agg == "seconds_since_last":
            return (moment - chosen.event).total_seconds()
        return chosen.value
    values = [r.value for r in rows if r.value is not None]
    if agg == "count_distinct":
        return len(set(values))
    if not values:
        return None
    return {
        "sum": lambda: math.fsum(values),
        "mean": lambda: math.fsum(values) / len(values),
        "min": lambda: min(values),
        "max": lambda: max(values),
    }[agg]()


def same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
