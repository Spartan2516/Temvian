"""Audit results: summary, dataset-level findings, CI checks and file export."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from temvian.config import AuditConfig
from temvian.loader import Dataset, family, fetch_row, ident, utc_timestamp

if TYPE_CHECKING:
    import duckdb

    from temvian.engine import Engine

STATUSES = ("confirmed", "suspicious", "unverifiable")
READING_NAMES = {"evt": "event_time", "full": "full", "none": ""}

# Dataset-level heuristics stay quiet on tiny inputs, where such patterns appear by chance.
_MIN_ROWS = 20
_MIN_LABELS = 50
_NEAR_PERFECT_AUC = 0.98


def package_version() -> str:
    try:
        return version("temvian")
    except PackageNotFoundError:  # running from a source tree that was never installed
        return "0+unknown"


def _finding(status: str, code: str, subject: str, count: int, detail: str) -> dict[str, Any]:
    return {"status": status, "code": code, "subject": subject, "count": count, "detail": detail}


def dataset_findings(engine: Engine) -> list[dict[str, Any]]:
    """Observations about whole datasets rather than single feature values."""
    con, data, config = engine.con, engine.data, engine.config
    found: list[dict[str, Any]] = []

    for name, source in sorted(data.sources.items()):
        subject = f"source '{name}'"
        if source.config.available_time is None:
            found.append(
                _finding(
                    "unverifiable",
                    "no_availability_time",
                    subject,
                    source.rows,
                    "no availability column is configured, so late arrivals cannot be checked",
                )
            )
            continue
        if source.config.assumed_delay is not None:
            found.append(
                _finding(
                    "unverifiable",
                    "assumed_availability",
                    subject,
                    source.rows,
                    f"availability is assumed to be {source.config.assumed_delay} after each event",
                )
            )
            continue
        known, equal, early, top = fetch_row(
            con,
            f"SELECT count(_avail), count(*) FILTER (_avail = _event), "
            f"count(*) FILTER (_avail < _event), "
            f"(SELECT max(n) FROM (SELECT count(*) AS n FROM {source.table} "
            f"WHERE _avail IS NOT NULL GROUP BY _avail)) FROM {source.table}",
        ) or (0, 0, 0, 0)
        if source.unknown_availability:
            found.append(
                _finding(
                    "unverifiable",
                    "missing_availability_time",
                    subject,
                    source.unknown_availability,
                    "records have no availability time and are left out of corrected features",
                )
            )
        if early:
            found.append(
                _finding(
                    "suspicious",
                    "available_before_event",
                    subject,
                    early,
                    "records were readable before they occurred; the two columns may be swapped "
                    "or the event time may be a planned date",
                )
            )
        if known >= _MIN_ROWS and equal >= 0.99 * known:
            found.append(
                _finding(
                    "suspicious",
                    "availability_equals_event",
                    subject,
                    equal,
                    "availability equals event time for nearly every record, which often means it "
                    "was copied rather than recorded",
                )
            )
        if known >= _MIN_ROWS and top > 0.5 * known:
            found.append(
                _finding(
                    "suspicious",
                    "bulk_availability",
                    subject,
                    top,
                    "most records share one availability time, which often means the original "
                    "arrival times were lost in a backfill",
                )
            )

    if data.observed is not None and config.observed is not None:
        spec = config.observed
        declared = {spec.id, *spec.ignore}
        declared |= {spec.columns.get(f.name, f.name) for f in config.features}
        for column in data.observed.types:
            if column not in declared:
                found.append(
                    _finding(
                        "unverifiable",
                        "undeclared_feature",
                        f"column '{column}'",
                        data.prediction_count,
                        "the observed dataset holds this column but no feature definition "
                        "describes where it comes from",
                    )
                )
        ids = ident(spec.id)
        extra = fetch_row(
            con,
            f"SELECT count(*) FROM {data.observed.relation} o "
            f"WHERE NOT EXISTS (SELECT 1 FROM p WHERE p._id = o.{ids})",
        )
        if extra and extra[0]:
            found.append(
                _finding(
                    "unverifiable",
                    "unknown_prediction",
                    "observed",
                    extra[0],
                    "observed rows do not match any prediction and were not audited",
                )
            )

    if data.labels is not None:
        found += _label_findings(engine, data.labels)
    order = {status: i for i, status in enumerate(STATUSES)}
    return sorted(found, key=lambda f: (order[f["status"]], f["subject"], f["code"]))


def _label_findings(engine: Engine, labels: Dataset) -> list[dict[str, Any]]:
    con, config = engine.con, engine.config
    spec = config.labels
    assert spec is not None
    found = []
    if spec.time is not None:
        moment = utc_timestamp(labels, spec.time, "label time", spec.timezone)
        row = fetch_row(
            con,
            f"SELECT count(*) FROM (SELECT {ident(spec.id)} AS _id, {moment} AS known "
            f"FROM {labels.relation}) l JOIN p USING (_id) WHERE l.known <= p._t",
        )
        if row and row[0]:
            found.append(
                _finding(
                    "suspicious",
                    "label_known_before_prediction",
                    "labels",
                    row[0],
                    "the outcome was already known when the prediction was made",
                )
            )

    if family(labels.types[spec.column]) not in ("number", "boolean"):
        return found
    label = f"CAST({ident(spec.column)} AS DOUBLE)"
    values = fetch_row(
        con,
        f"SELECT count(*) FILTER ({label} NOT IN (0, 1)), count(*) FILTER ({label} = 0), "
        f"count(*) FILTER ({label} = 1) FROM {labels.relation}",
    ) or (1, 0, 0)
    if values[0] or not values[1] or not values[2] or values[1] + values[2] < _MIN_LABELS:
        return found
    for plan in engine.plans:
        if plan.result_family != "number":
            continue
        i = plan.index
        used = (
            f"u{i}"
            if config.observed is not None
            else f"f{i}_{engine.readings_for(plan, True)[-1]}"
        )
        row = fetch_row(
            con,
            f"WITH j AS (SELECT CAST(w.{used} AS DOUBLE) AS x, l.y FROM w JOIN p USING (_pid) "
            f"JOIN (SELECT {ident(spec.id)} AS _id, {label} AS y FROM {labels.relation}) l "
            f"USING (_id) WHERE w.{used} IS NOT NULL AND l.y IS NOT NULL), "
            # Tied values share the average of their ranks.
            "r AS (SELECT y, rank() OVER (ORDER BY x) "
            "+ (count(*) OVER (PARTITION BY x) - 1) / 2.0 AS k FROM j) "
            "SELECT sum(k) FILTER (y = 1), count(*) FILTER (y = 1), count(*) FILTER (y = 0) FROM r",
        )
        if row is None or not row[1] or not row[2] or row[1] + row[2] < _MIN_LABELS:
            continue
        auc = (float(row[0]) - row[1] * (row[1] + 1) / 2) / (row[1] * row[2])
        strength = max(auc, 1 - auc)
        if strength >= _NEAR_PERFECT_AUC:
            found.append(
                _finding(
                    "suspicious",
                    "near_perfect_feature",
                    f"feature '{plan.feature.name}'",
                    row[1] + row[2],
                    f"this feature alone separates the label with ROC AUC {strength:.3f}",
                )
            )
    return found


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _public_config(config: AuditConfig) -> dict[str, Any]:
    """The configuration with directories removed, so reports do not reveal local paths."""

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [clean(v) for v in value]
        return value.name if isinstance(value, Path) else value

    dumped: dict[str, Any] = clean(config.model_dump(exclude_none=True))
    text = json.dumps(dumped, default=lambda v: f"{int(v.total_seconds())}s")
    result: dict[str, Any] = json.loads(text)
    return result


def summarize(engine: Engine, extra: list[dict[str, Any]]) -> dict[str, Any]:
    """Everything a reader needs to judge the audit, free of timings so it is reproducible."""
    con, data, config = engine.con, engine.data, engine.config
    predictions = data.prediction_count

    counts = {
        (fid, status): (n, lead)
        for fid, status, n, lead in con.execute(
            "SELECT _fid, status, count(*), max(max_lead_seconds) FROM findings GROUP BY ALL"
        ).fetchall()
    }
    kinds = {
        (fid, kind): n
        for fid, kind, n in con.execute(
            "SELECT _fid, kind, count(*) FROM (SELECT _fid, "
            "unnest(string_split(violations, ';')) AS kind FROM findings "
            "WHERE status = 'confirmed') GROUP BY ALL"
        ).fetchall()
    }
    kind_names = ("future_event", "late_arrival", "future_correction")
    features = []
    for plan in engine.plans:
        i, feature = plan.index, plan.feature
        by_status = {s: counts.get((i, s), (0, None))[0] for s in STATUSES}
        features.append(
            {
                "name": feature.name,
                "source": feature.source,
                "aggregation": feature.agg,
                "column": feature.column,
                "window_seconds": int(feature.window.total_seconds()) if feature.window else None,
                "clean": predictions - sum(by_status.values()),
                **by_status,
                "violations": {k: kinds.get((i, k), 0) for k in kind_names},
                "max_lead_seconds": counts.get((i, "confirmed"), (0, None))[1],
            }
        )
    affected = fetch_row(
        con, "SELECT count(DISTINCT _pid) FROM findings WHERE status = 'confirmed'"
    ) or (0,)

    totals = {s: sum(f[s] for f in features) for s in (*STATUSES, "clean")}
    datasets: list[tuple[str, Dataset | None, int | None]] = [
        ("predictions", data.predictions, predictions),
        *((name, s.dataset, s.rows) for name, s in data.sources.items()),
        ("observed", data.observed, None),
        ("labels", data.labels, None),
    ]
    inputs = []
    for name, dataset, rows in datasets:
        if dataset is None:
            continue
        if rows is None:
            counted = fetch_row(con, f"SELECT count(*) FROM {dataset.relation}")
            rows = counted[0] if counted else 0
        inputs.append(
            {
                "dataset": name,
                "file": dataset.path.name if dataset.path else None,
                "rows": rows,
                "sha256": _file_digest(dataset.path) if dataset.path else None,
            }
        )

    checks = []
    for status in STATUSES:
        limit = getattr(config.checks, f"max_{status}")
        found = totals[status] + sum(1 for f in extra if f["status"] == status)
        checks.append(
            {
                "check": f"max_{status}",
                "limit": limit,
                "found": found,
                "passed": limit is None or found <= limit,
            }
        )
    return {
        "temvian_version": package_version(),
        "name": config.name,
        "audited": "observed features" if config.observed else f"{config.audit.baseline} baseline",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "totals": {
            "predictions": predictions,
            "features": len(features),
            "feature_values": predictions * len(features),
            **totals,
            "affected_predictions": affected[0],
        },
        "features": features,
        "dataset_findings": extra,
        "data_issues": [issue.as_dict() for issue in data.issues],
        "inputs": inputs,
        "config": _public_config(config),
    }


def _iso(moment: datetime | None) -> str | None:
    return None if moment is None else moment.isoformat(timespec="microseconds") + "Z"


def timelines(engine: Engine, limit: int = 12, records: int = 14) -> list[dict[str, Any]]:
    """Representative predictions with the records surrounding them, for the visual report."""
    con = engine.con
    picked = con.execute(
        "SELECT p._pid FROM p LEFT JOIN (SELECT _pid, "
        "count(*) FILTER (status = 'confirmed') AS confirmed, "
        "count(DISTINCT violations) FILTER (status = 'confirmed') AS variety, "
        "count(*) AS n FROM findings GROUP BY _pid) f USING (_pid) "
        "ORDER BY coalesce(variety, 0) DESC, coalesce(confirmed, 0) DESC, coalesce(n, 0) DESC, "
        f"_pid LIMIT {limit}"
    ).fetchall()
    pids = [row[0] for row in picked]
    # One untouched prediction, when there is one, shows what a clean row looks like.
    clean = fetch_row(
        con,
        "SELECT _pid FROM p WHERE _pid NOT IN (SELECT _pid FROM findings) ORDER BY _pid LIMIT 1",
    )
    if clean and clean[0] not in pids:
        pids = [*pids[: limit - 1], clean[0]]

    state = (
        "CASE WHEN v._avail > p._cut AND v._prev <= p._cut THEN 'future_correction' "
        "WHEN v._event > p._cut THEN 'future_event' WHEN v._avail > p._cut THEN 'late_arrival' "
        "WHEN v._avail IS NULL THEN 'unknown_availability' "
        "WHEN v._sup <= p._cut THEN 'replaced' ELSE 'known' END"
    )
    examples = []
    for pid in pids:
        head = fetch_row(con, "SELECT CAST(_id AS VARCHAR), _t FROM p WHERE _pid = ?", [pid])
        assert head is not None
        values = []
        for plan in engine.plans:
            i = plan.index
            used = (
                f"u{i}" if engine.config.observed else f"f{i}_{engine.readings_for(plan, True)[-1]}"
            )
            row = fetch_row(
                con,
                f"SELECT CAST(w.{used} AS VARCHAR), CAST(w.f{i}_pit AS VARCHAR), "
                "coalesce(f.status, 'clean') FROM w LEFT JOIN (SELECT * FROM findings "
                f"WHERE _fid = {i}) f USING (_pid) WHERE w._pid = ?",
                [pid],
            )
            assert row is not None
            values.append(
                {
                    "feature": plan.feature.name,
                    "used": row[0],
                    "corrected": row[1],
                    "status": row[2],
                }
            )
        history = []
        for name, source in engine.data.sources.items():
            columns = list(source.columns.items())
            shown = (
                "concat_ws(', ', "
                + ", ".join(
                    f"'{c.replace(chr(39), chr(39) * 2)}=' || CAST(v.{a} AS VARCHAR)"
                    for c, a in columns
                )
                + ")"
                if columns
                else "''"
            )
            rows = con.execute(
                f"SELECT v._row, v._rid, v._event, v._avail, {state}, {shown}, "
                "c._row IS NOT NULL AS cited "
                f"FROM p JOIN {source.table} v ON {source.on()} LEFT JOIN (SELECT DISTINCT _row "
                "FROM evidence JOIN (SELECT unnest($fids) AS _fid) USING (_fid) "
                "WHERE _pid = $pid) c ON c._row = v._row "
                "WHERE p._pid = $pid ORDER BY cited DESC, abs(epoch_us(v._event) - "
                f"epoch_us(p._t)), v._ord LIMIT {records}",
                {
                    "pid": pid,
                    "fids": [p.index for p in engine.plans if p.source.name == name] or [-1],
                },
            ).fetchall()
            history += [
                {
                    "source": name,
                    "row": r[0],
                    "record_id": r[1],
                    "event_time": _iso(r[2]),
                    "available_time": _iso(r[3]),
                    "state": r[4],
                    "values": r[5],
                    "cited": r[6],
                }
                for r in rows
            ]
        history.sort(key=lambda r: (r["event_time"], r["source"], r["row"]))
        examples.append(
            {
                "prediction_id": head[0],
                "prediction_time": _iso(head[1]),
                "features": values,
                "records": history,
            }
        )
    return examples


@dataclass(frozen=True)
class AuditResult:
    """The outcome of :func:`temvian.audit`.

    ``findings``, ``evidence`` and ``corrected`` are PyArrow tables.
    """

    summary: dict[str, Any]
    findings: Any
    evidence: Any
    corrected: Any
    examples: list[dict[str, Any]] = field(repr=False)
    timings: dict[str, float] = field(repr=False)

    @property
    def passed(self) -> bool:
        """Whether every configured check stayed within its limit."""
        return bool(self.summary["passed"])

    @property
    def confirmed(self) -> int:
        """Number of feature values with a confirmed temporal violation."""
        return int(self.summary["totals"]["confirmed"])

    @classmethod
    def collect(
        cls,
        con: duckdb.DuckDBPyConnection,
        config: AuditConfig,
        engine: Engine,
        summary: dict[str, Any],
        extra: list[dict[str, Any]],
        examples: list[dict[str, Any]],
        corrected: Any,
        timings: dict[str, float],
    ) -> AuditResult:
        con.execute("CREATE TEMP TABLE fnames (_fid INTEGER, feature VARCHAR, source VARCHAR)")
        con.executemany(
            "INSERT INTO fnames VALUES (?, ?, ?)",
            [(p.index, p.feature.name, p.feature.source) for p in engine.plans],
        )
        findings = con.sql(
            "SELECT p._id AS prediction_id, p._t AS prediction_time, feature, source, status, "
            "reason, violations, CASE matched WHEN 'evt' THEN 'event_time' WHEN 'full' THEN 'full' "
            "ELSE '' END AS matched_reading, used AS used_value, corrected AS corrected_value, "
            "evidence_total, max_lead_seconds FROM findings JOIN p USING (_pid) "
            "JOIN fnames USING (_fid) ORDER BY _pid, _fid"
        ).to_arrow_table()
        evidence = con.sql(
            "SELECT p._id AS prediction_id, p._t AS prediction_time, feature, source, "
            "_n AS evidence_rank, kind AS violation, _row AS source_row, _rid AS record_id, "
            "_event AS event_time, _avail AS available_time, value AS source_value, lead_seconds "
            "FROM evidence JOIN p USING (_pid) JOIN fnames USING (_fid) ORDER BY _pid, _fid, _n"
        ).to_arrow_table()
        return cls(summary, findings, evidence, corrected, examples, timings)

    def write(
        self,
        directory: str | Path,
        *,
        report: bool = True,
        model_comparison: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        """Write every export and return ``{kind: path}``.

        All files except ``run.json`` and ``report.html`` are identical between runs on the same
        inputs; those two also contain processing times.
        """
        from temvian.report import render

        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "summary": out / "audit.json",
            "findings": out / "findings.csv",
            "evidence": out / "evidence.csv",
            "corrected": out / "corrected_features.parquet",
            "corrected_csv": out / "corrected_features.csv",
            "run": out / "run.json",
        }
        paths["summary"].write_text(
            json.dumps(self.summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        write_csv(self.findings, paths["findings"])
        write_csv(self.evidence, paths["evidence"])
        write_csv(self.corrected, paths["corrected_csv"])
        pq.write_table(self.corrected, paths["corrected"])
        run = {"timings_seconds": {k: round(v, 4) for k, v in self.timings.items()}}
        paths["run"].write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n")
        if report:
            paths["report"] = out / "report.html"
            paths["report"].write_text(
                render(self, model_comparison), encoding="utf-8", newline="\n"
            )
        return paths


def write_csv(table: Any, path: Path) -> None:
    """Write an Arrow table as CSV with ISO 8601 UTC timestamps."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(table.column_names)
        zoned = [pa.types.is_timestamp(column.type) for column in table.columns]
        for batch in table.to_batches(max_chunksize=50_000):
            columns = []
            for is_time, column in zip(zoned, batch.columns, strict=True):
                values = column.to_pylist()
                if is_time:
                    values = [None if v is None else _iso(v.replace(tzinfo=None)) for v in values]
                columns.append(values)
            writer.writerows(zip(*columns, strict=True))
