"""Property-based tests against the independent reference implementation."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pyarrow as pa
import pytest
from hypothesis import given
from hypothesis import strategies as st

import temvian
from tests.reference import Record, compute, same, visible

START = datetime(2024, 1, 1)
AGGREGATIONS = [
    "last",
    "first",
    "count",
    "sum",
    "mean",
    "min",
    "max",
    "count_distinct",
    "seconds_since_last",
]
WINDOW = timedelta(hours=3)

# A narrow clock makes ties and exact boundary hits common instead of rare.
hours = st.integers(0, 9).map(lambda h: START + timedelta(hours=h))
lags = [0, 0, 1, 2, 5, -1, -4]
values = st.one_of(st.none(), st.sampled_from([-2.5, 0.0, 0.1, 0.2, 1.0, 7.25]))


@st.composite
def histories(draw: Any, unknown: bool = True) -> list[Record]:
    rows = draw(
        st.lists(
            st.tuples(
                st.integers(1, 3),
                hours,
                st.sampled_from([*lags, None] if unknown else lags),
                values,
                st.one_of(st.none(), st.sampled_from(["r1", "r2", "r3", "r4"])),
                st.one_of(st.none(), st.integers(1, 3)),
                st.booleans(),
            ),
            max_size=16,
        )
    )
    return [
        Record(i + 1, who, at, None if lag is None else at + timedelta(hours=lag), *rest)
        for i, (who, at, lag, *rest) in enumerate(rows)
    ]


predictions = st.lists(st.tuples(st.integers(1, 3), hours), min_size=1, max_size=5)


def source_table(records: list[Record]) -> pa.Table:
    moment = pa.timestamp("us")
    return pa.table(
        {
            "entity": pa.array([r.entity for r in records], pa.int64()),
            "event": pa.array([r.event for r in records], moment),
            "available": pa.array([r.available for r in records], moment),
            "value": pa.array([r.value for r in records], pa.float64()),
            "rid": pa.array([r.record_id for r in records], pa.string()),
            "version": pa.array([r.version for r in records], pa.int64()),
            "deleted": pa.array([r.deleted for r in records], pa.bool_()),
        }
    )


def prediction_table(rows: list[tuple[int, datetime]]) -> pa.Table:
    return pa.table(
        {
            "id": pa.array(range(len(rows)), pa.int64()),
            "entity": pa.array([e for e, _ in rows], pa.int64()),
            "at": pa.array([t for _, t in rows], pa.timestamp("us")),
        }
    )


def build_config(baseline: str = "full", **extra: Any) -> temvian.AuditConfig:
    features = []
    for agg in AGGREGATIONS:
        column = {} if agg in ("count", "seconds_since_last") else {"column": "value"}
        base = {"source": "events", "agg": agg, **column}
        features.append({"name": agg, **base})
        features.append({"name": f"{agg}_window", "window": "3h", **base})
    return temvian.parse_config(
        {
            "predictions": {"time": "at", "id": "id"},
            "sources": {
                "events": {
                    "entity": ["entity"],
                    "event_time": "event",
                    "available_time": "available",
                    "record_id": "rid",
                    "version": "version",
                    "deleted": "deleted",
                }
            },
            "features": features,
            "audit": {"baseline": baseline, "max_evidence_per_finding": 50},
            "engine": {"threads": 2},
            **extra,
        }
    )


def expected(records: list[Record], entity: int, moment: datetime, name: str, reading: str) -> Any:
    window = WINDOW if name.endswith("_window") else None
    return compute(records, entity, moment, name.removesuffix("_window"), window, reading)


@given(histories(), predictions)
def test_corrected_features_match_reference(
    records: list[Record], rows: list[tuple[int, datetime]]
) -> None:
    tables = {"events": source_table(records), "predictions": prediction_table(rows)}
    table = temvian.reconstruct(build_config(), tables).to_pylist()
    for (entity, moment), got in zip(rows, table, strict=True):
        for feature in build_config().features:
            want = expected(records, entity, moment, feature.name, "pit")
            assert same(got[feature.name], want), (feature.name, got[feature.name], want)


@pytest.mark.parametrize("baseline", ["full", "event_time"])
@given(histories(), predictions)
def test_classification_matches_reference(
    baseline: str, records: list[Record], rows: list[tuple[int, datetime]]
) -> None:
    config = build_config(baseline)
    tables = {"events": source_table(records), "predictions": prediction_table(rows)}
    result = temvian.audit(config, tables)
    found = {(f["prediction_id"], f["feature"]): f for f in result.findings.to_pylist()}
    evidence: dict[tuple[int, str], list[dict]] = {}
    for item in result.evidence.to_pylist():
        evidence.setdefault((item["prediction_id"], item["feature"]), []).append(item)

    reading = "full" if baseline == "full" else "evt"
    for i, (entity, moment) in enumerate(rows):
        for feature in config.features:
            pit, lenient, used = (
                expected(records, entity, moment, feature.name, r) for r in ("pit", "len", reading)
            )
            finding = found.get((i, feature.name))
            status = finding["status"] if finding else "clean"
            if same(used, pit):
                assert status != "confirmed"
                seen = visible(records, entity, moment, reading)
                if same(lenient, pit) and all(
                    r.available is not None and max(r.event, r.available) <= moment for r in seen
                ):
                    assert status == "clean"
            elif same(used, lenient):
                assert status == "unverifiable"
            else:
                assert status in ("confirmed", "unverifiable")
                if all(r.available is not None for r in records):
                    assert status == "confirmed"
            if finding and finding["used_value"] is not None:
                assert same(float(finding["used_value"]), used)
            if status == "confirmed":
                items = evidence[(i, feature.name)]
                assert len(items) == finding["evidence_total"]
                proven = [e for e in items if e["violation"] != "unknown_availability"]
                assert proven
                for item in proven:
                    # Every cited record must exist and must really postdate the prediction.
                    record = records[item["source_row"] - 1]
                    assert item["event_time"] == record.event
                    assert item["available_time"] == record.available
                    assert record.event > moment or record.available > moment
                    assert item["lead_seconds"] > 0


@given(histories(unknown=False), predictions)
def test_corrected_output_passes_its_own_audit(
    records: list[Record], rows: list[tuple[int, datetime]]
) -> None:
    config = build_config(observed={"id": "id", "ignore": ["entity", "at"]})
    tables = {"events": source_table(records), "predictions": prediction_table(rows)}
    corrected = temvian.reconstruct(build_config(), tables)
    result = temvian.audit(config, {**tables, "observed": corrected})
    assert result.findings.num_rows == 0
    assert result.passed


@given(histories(), predictions, st.randoms(use_true_random=False))
def test_input_order_does_not_change_features(
    records: list[Record], rows: list[tuple[int, datetime]], random: Any
) -> None:
    shuffled = records.copy()
    random.shuffle(shuffled)
    spine = prediction_table(rows)
    first = temvian.reconstruct(
        build_config(), {"events": source_table(records), "predictions": spine}
    )
    second = temvian.reconstruct(
        build_config(), {"events": source_table(shuffled), "predictions": spine}
    )
    assert first.equals(second)


@given(histories(), predictions)
def test_future_records_never_change_corrected_features(
    records: list[Record], rows: list[tuple[int, datetime]]
) -> None:
    """Deleting everything that arrived after the last prediction must change nothing."""
    latest = max(moment for _, moment in rows)
    kept = [r for r in records if r.available is not None and r.available <= latest]
    spine = prediction_table(rows)
    before = temvian.reconstruct(
        build_config(), {"events": source_table(records), "predictions": spine}
    )
    after = temvian.reconstruct(
        build_config(), {"events": source_table(kept), "predictions": spine}
    )
    assert before.equals(after)
