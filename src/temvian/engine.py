"""Point-in-time reconstruction and leakage classification.

The engine evaluates each feature under several *readings* of the same history:

``pit``   versions that had occurred and were readable at the prediction time
``len``   like ``pit``, but records of unknown availability count as readable when they occurred
``evt``   latest version of every record that occurred by the prediction time (ignores arrival)
``full``  latest version of every record, past or future

A feature value leaks when it differs from ``pit`` and is reproduced by ``evt`` or ``full``.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import duckdb

from temvian.config import AuditConfig, Condition, Feature
from temvian.errors import ConfigError, DataError
from temvian.loader import (
    INTEGER_TYPES,
    Loaded,
    LoadedSource,
    connect,
    family,
    fetch_row,
    ident,
    interval,
    literal,
    load,
)
from temvian.result import AuditResult, dataset_findings, summarize, timelines

_OPERATORS = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}

# Which stored version belongs to each reading, before windows and filters.
READINGS = {
    "pit": (
        "(v._avail <= p._cut AND (v._sup IS NULL OR v._sup > p._cut) "
        "AND v._event <= p._cut AND NOT v._del)"
    ),
    "len": (
        "(v._availl <= p._cut AND (v._supl IS NULL OR v._supl > p._cut) "
        "AND v._event <= p._cut AND NOT v._del)"
    ),
    "evt": "(v._final AND v._event <= p._cut AND NOT v._del)",
    "full": "(v._final AND NOT v._del)",
}

KINDS = (
    "assumed_availability",
    "future_correction",
    "future_event",
    "late_arrival",
    "unknown_availability",
)
# TRUE when the stored version was not provably readable at the prediction time.
_NOT_KNOWN = "(v._avail IS NULL OR v._avail > p._cut OR v._event > p._cut)"


class Timer:
    """Collects wall-clock seconds per stage."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - start


def _condition(condition: Condition, source: LoadedSource) -> str:
    column = f"v.{source.columns[condition.column]}"
    if isinstance(condition.value, list):
        return f"{column} IN ({', '.join(literal(v) for v in condition.value)})"
    return f"{column} {_OPERATORS[condition.op]} {literal(condition.value)}"


class FeaturePlan:
    """SQL fragments for one feature."""

    def __init__(self, index: int, feature: Feature, source: LoadedSource) -> None:
        self.index = index
        self.feature = feature
        self.source = source
        self.x = f"v.{source.columns[feature.column]}" if feature.column is not None else None
        self.type = source.column_types[feature.column] if feature.column is not None else ""
        parts = []
        if feature.window is not None:
            parts.append(f"v._event > p._cut - {interval(feature.window)}")
        parts += [f"coalesce({_condition(c, source)}, FALSE)" for c in feature.where]
        if self.x is not None and (feature.agg not in ("first", "last") or feature.skip_nulls):
            parts.append(f"{self.x} IS NOT NULL")
        self.eligible = " AND ".join(parts) or "TRUE"

    def aggregate(self, reading: str) -> str:
        """The feature value under one reading, before defaults."""
        keep = f"FILTER ({READINGS[reading]} AND {self.eligible})"
        agg, x = self.feature.agg, self.x
        if agg == "count":
            return f"count(*) {keep}"
        if agg == "count_distinct":
            return f"count(DISTINCT {x}) {keep}"
        if agg == "seconds_since_last":
            return f"max(v._event) {keep}"
        if agg in ("min", "max"):
            return f"{agg}({x}) {keep}"
        if agg in ("first", "last"):
            # The _null variants do not skip a record because its value is missing.
            pick = "arg_min_null" if agg == "first" else "arg_max_null"
            return f"{pick}({x}, v._ord) {keep}"
        function = "sum" if agg == "sum" else "avg"
        base = self.type.upper()
        if base == "BOOLEAN":
            return f"CAST({function}(CAST({x} AS INTEGER)) {keep} AS DOUBLE)"
        if base in INTEGER_TYPES or base.startswith("DECIMAL"):
            return f"CAST({function}({x}) {keep} AS DOUBLE)"
        # Floating point addition depends on order, so fix the order.
        double = f"CAST({x} AS DOUBLE)"
        return f"{function}({double} ORDER BY {double}) {keep}"

    def picked(self, reading: str) -> str:
        """Rank of the single record behind an order-sensitive aggregation."""
        keep = f"FILTER ({READINGS[reading]} AND {self.eligible})"
        return f"{'min' if self.feature.agg == 'first' else 'max'}(v._ord) {keep}"

    def touches_unknown(self, reading: str) -> str:
        """TRUE when a contributing record was not provably readable at prediction time."""
        keep = f"FILTER ({READINGS[reading]} AND {self.eligible})"
        agg = self.feature.agg
        if agg in ("first", "last", "seconds_since_last"):
            pick = "arg_min" if agg == "first" else "arg_max"
            return f"coalesce({pick}({_NOT_KNOWN}, v._ord) {keep}, FALSE)"
        if agg == "max":
            pair = f"{{'x': {self.x}, 'bad': {_NOT_KNOWN}}}"
            return f"coalesce(struct_extract(max({pair}) {keep}, 'bad'), FALSE)"
        if agg == "min":
            pair = f"{{'x': {self.x}, 'ok': NOT {_NOT_KNOWN}}}"
            return f"coalesce(NOT struct_extract(min({pair}) {keep}, 'ok'), FALSE)"
        return f"coalesce(bool_or({_NOT_KNOWN}) {keep}, FALSE)"

    def finish(self, raw: str) -> str:
        """Turn a raw aggregate into the final value, filling gaps with the default."""
        agg, default = self.feature.agg, self.feature.default
        if agg in ("count", "count_distinct"):
            return f"coalesce({raw}, 0)"
        if agg == "seconds_since_last":
            raw = f"((epoch_us(p._t) - epoch_us({raw})) / 1000000.0)"
        if default is None:
            return raw
        numeric = self.result_family == "number"
        if numeric != (isinstance(default, int | float) and not isinstance(default, bool)):
            raise ConfigError(
                f"default {default!r} of feature '{self.feature.name}' does not match its type"
            )
        return f"coalesce({raw}, {literal(default)})"

    @property
    def result_family(self) -> str:
        if self.feature.agg in ("count", "count_distinct", "sum", "mean", "seconds_since_last"):
            return "number"
        return family(self.type)

    def contributes(self, reading: str, alias: str) -> str:
        """Restrict version rows to those that produced the value stored in ``alias``."""
        agg = self.feature.agg
        base = f"{READINGS[reading]} AND {self.eligible}"
        if agg in ("first", "last", "seconds_since_last"):
            return f"{base} AND v._ord = {alias}.o{self.index}_{reading}"
        if agg in ("min", "max"):
            return f"{base} AND {self.x} = {alias}.r{self.index}_{reading}"
        return base


class Engine:
    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        config: AuditConfig,
        tables: Mapping[str, Any],
        timer: Timer,
    ) -> None:
        self.con = con
        self.config = config
        self.timer = timer
        with timer.stage("load"):
            self.data: Loaded = load(con, config, tables)
        self.plans = [
            FeaturePlan(i, feature, self.data.sources[feature.source])
            for i, feature in enumerate(config.features)
        ]

    # -- reconstruction ---------------------------------------------------------------------

    def readings_for(self, plan: FeaturePlan, full_audit: bool) -> list[str]:
        if not full_audit:
            return ["pit"]
        readings = ["pit"]
        if plan.source.unknown_availability:
            readings.append("len")
        if self.config.observed is not None:
            return [*readings, "evt", "full"]
        return [*readings, "evt" if self.config.audit.baseline == "event_time" else "full"]

    def reconstruct(self, full_audit: bool) -> None:
        """Compute every feature under every required reading into the wide table ``w``."""
        joins = []
        for name, source in self.data.sources.items():
            plans = [p for p in self.plans if p.source.name == name]
            if not plans:
                continue
            columns = ["p._pid"]
            readings: set[str] = set()
            for plan in plans:
                i = plan.index
                picks = plan.feature.agg in ("first", "last", "seconds_since_last")
                for reading in self.readings_for(plan, full_audit):
                    readings.add(reading)
                    columns.append(f"{plan.aggregate(reading)} AS r{i}_{reading}")
                    if picks and full_audit:
                        columns.append(f"{plan.picked(reading)} AS o{i}_{reading}")
                if full_audit and self.config.observed is None:
                    baseline = self.readings_for(plan, True)[-1]
                    columns.append(f"{plan.touches_unknown(baseline)} AS b{i}")
            prune = []
            if "full" not in readings:
                prune.append("v._event <= p._cut")
            windows = [plan.feature.window for plan in plans]
            if all(w is not None for w in windows):
                longest = max(w for w in windows if w is not None)
                prune.append(f"v._event > p._cut - {interval(longest)}")
            where = f" WHERE {' AND '.join(prune)}" if prune else ""
            self.con.execute(
                f"CREATE TEMP TABLE a_{name} AS SELECT {', '.join(columns)} "
                f"FROM p JOIN {source.table} v ON {source.on()}{where} GROUP BY p._pid"
            )
            joins.append(f" LEFT JOIN a_{name} USING (_pid)")

        outputs = ["p._pid", "p._t", "p._cut"]
        for plan in self.plans:
            i = plan.index
            readings_ = self.readings_for(plan, full_audit)
            for reading in readings_:
                outputs.append(f"r{i}_{reading}")
                outputs.append(f"{plan.finish(f'r{i}_{reading}')} AS f{i}_{reading}")
                if full_audit and plan.feature.agg in ("first", "last", "seconds_since_last"):
                    outputs.append(f"o{i}_{reading}")
            if full_audit and "len" not in readings_:
                outputs.append(f"f{i}_pit AS f{i}_len")
            if full_audit and self.config.observed is None:
                outputs.append(f"coalesce(b{i}, FALSE) AS b{i}")
        if full_audit and self.data.observed is not None:
            joins.append(self._observed_join(outputs))
        self.con.execute(
            f"CREATE TEMP TABLE w AS SELECT {', '.join(outputs)} FROM p{''.join(joins)}"
        )

    def _observed_join(self, outputs: list[str]) -> str:
        observed, spec = self.data.observed, self.config.observed
        assert observed is not None
        assert spec is not None
        described = {
            row[0]: row[1]
            for row in self.con.execute(
                "DESCRIBE SELECT "
                + ", ".join(f"{p.finish(self._typed_null(p))} AS f{p.index}" for p in self.plans)
                + " FROM p"
            ).fetchall()
        }
        outputs.append("ob._oid IS NOT NULL AS _has_obs")
        columns = [f"{ident(spec.id)} AS _oid"]
        for plan in self.plans:
            i = plan.index
            column = spec.columns.get(plan.feature.name, plan.feature.name)
            actual = observed.require(column, f"feature '{plan.feature.name}'")
            expected = described[f"f{i}"]
            name = ident(column)
            if family(actual) == family(expected):
                value = (
                    f"CASE WHEN isnan({name}) THEN NULL ELSE {name} END"
                    if actual
                    in (
                        "FLOAT",
                        "DOUBLE",
                    )
                    else name
                )
            elif {family(actual), family(expected)} == {"number", "boolean"}:
                value = f"CAST({name} AS {expected})"
            elif actual == "VARCHAR":
                # An all-empty CSV column is read as text; anything else must convert cleanly.
                value = f"TRY_CAST({name} AS {expected})"
                bad = fetch_row(
                    self.con,
                    f"SELECT count(*) FROM {observed.relation} "
                    f"WHERE {name} IS NOT NULL AND {value} IS NULL",
                )
                if bad and bad[0]:
                    raise DataError(
                        f"observed: column '{column}' holds text that is not {expected}"
                    )
            else:
                raise DataError(
                    f"observed: column '{column}' is {actual} but feature "
                    f"'{plan.feature.name}' produces {expected}"
                )
            columns.append(f"{value} AS u{i}")
            outputs.append(f"u{i}")
        return (
            f" LEFT JOIN (SELECT {', '.join(columns)} FROM {observed.relation}) ob "
            "ON ob._oid = p._id"
        )

    @staticmethod
    def _typed_null(plan: FeaturePlan) -> str:
        agg = plan.feature.agg
        if agg in ("count", "count_distinct"):
            return "CAST(NULL AS BIGINT)"
        if agg == "seconds_since_last":
            return "CAST(NULL AS TIMESTAMP)"
        if agg in ("sum", "mean"):
            return "CAST(NULL AS DOUBLE)"
        return f"CAST(NULL AS {plan.type})"

    # -- classification ---------------------------------------------------------------------

    def _same(self, plan: FeaturePlan, left: str, right: str) -> str:
        if plan.result_family != "number":
            return f"({left} IS NOT DISTINCT FROM {right})"
        options = self.config.audit
        a, b = f"CAST({left} AS DOUBLE)", f"CAST({right} AS DOUBLE)"
        limit = (
            f"{options.absolute_tolerance!r}::DOUBLE + {options.relative_tolerance!r}::DOUBLE "
            f"* greatest(abs({a}), abs({b}))"
        )
        return (
            f"({left} IS NOT DISTINCT FROM {right} OR "
            f"coalesce(isfinite({a}) AND isfinite({b}) AND abs({a} - {b}) <= {limit}, FALSE))"
        )

    def classify(self) -> None:
        """Fill the ``findings`` and ``evidence`` tables."""
        self.con.execute(
            "CREATE TEMP TABLE findings (_pid BIGINT, _fid INTEGER, status VARCHAR, "
            "reason VARCHAR, violations VARCHAR, matched VARCHAR, used VARCHAR, "
            "corrected VARCHAR, evidence_total BIGINT, max_lead_seconds DOUBLE)"
        )
        self.con.execute(
            "CREATE TEMP TABLE evidence (_pid BIGINT, _fid INTEGER, _n INTEGER, kind VARCHAR, "
            "_row BIGINT, _rid VARCHAR, _event TIMESTAMP, _avail TIMESTAMP, value VARCHAR, "
            "lead_seconds DOUBLE)"
        )
        for plan in self.plans:
            self._classify_feature(plan)

    def _classify_feature(self, plan: FeaturePlan) -> None:
        i, con = plan.index, self.con
        observed = self.config.observed is not None
        pit, len_ = f"w.f{i}_pit", f"w.f{i}_len"
        if observed:
            used = f"w.u{i}"
            has = "w._has_obs"
            mode = (
                f"CASE WHEN {self._same(plan, used, f'w.f{i}_evt')} THEN 'evt' "
                f"WHEN {self._same(plan, used, f'w.f{i}_full')} THEN 'full' ELSE 'none' END"
            )
            clean = f"{self._same(plan, used, pit)} AND {self._same(plan, len_, pit)}"
            modes = ["evt", "full"]
        else:
            baseline = self.readings_for(plan, True)[-1]
            used = f"w.f{i}_{baseline}"
            has = "TRUE"
            mode = f"'{baseline}'"
            clean = (
                f"{self._same(plan, used, pit)} AND {self._same(plan, len_, pit)} AND NOT w.b{i}"
            )
            modes = [baseline]

        con.execute(
            f"CREATE OR REPLACE TEMP TABLE cand AS SELECT w.*, {has} AS has_value, "
            f"{mode} AS mode, {self._same(plan, used, pit)} AS is_pit, "
            f"{self._same(plan, used, len_)} AS is_len, "
            f"NOT {self._same(plan, len_, pit)} AS ambiguous, "
            f"CAST({used} AS VARCHAR) AS used, CAST({pit} AS VARCHAR) AS corrected "
            f"FROM w WHERE NOT ({has} AND {clean})"
        )

        source = plan.source
        value = f"CAST({plan.x} AS VARCHAR)" if plan.x is not None else "NULL"
        assumed = source.config.assumed_delay is not None
        late = "assumed_availability" if assumed else "late_arrival"
        fixed = "assumed_availability" if assumed else "future_correction"
        kind = (
            f"CASE WHEN v._avail > p._cut AND v._prev <= p._cut THEN '{fixed}' "
            "WHEN v._event > p._cut THEN 'future_event' "
            f"WHEN v._avail > p._cut THEN '{late}' "
            "ELSE 'unknown_availability' END"
        )
        lead = "(epoch_us(greatest(coalesce(v._avail, v._event), v._event)) - epoch_us(p._t)) / 1e6"
        row = f"p._pid, {kind} AS kind, v._row, v._rid, v._event, v._avail, {value} AS value"
        parts = [
            # Records the leaking calculation read although they were not yet known.
            f"SELECT {row}, {lead} AS lead_seconds, v._ord FROM cand p2 JOIN p USING (_pid) "
            f"JOIN {source.table} v ON {source.on()} WHERE p2.has_value AND p2.mode = '{reading}' "
            f"AND {_NOT_KNOWN} AND {plan.contributes(reading, 'p2')}"
            for reading in modes
        ]
        if source.config.record_id is not None:
            # Records whose known version was later replaced, moved or retracted.
            newer = row.replace("v._prev <= p._cut", "TRUE")
            parts.append(
                f"SELECT {newer}, {lead} AS lead_seconds, v._ord FROM ("
                f"SELECT p._pid, v._rid FROM cand p2 JOIN p USING (_pid) "
                f"JOIN {source.table} v ON {source.on()} WHERE p2.has_value AND p2.mode <> 'none' "
                f"AND NOT v._final AND {plan.contributes('pit', 'p2')}) old "
                f"JOIN p USING (_pid) JOIN {source.table} v ON v._rid = old._rid AND v._final"
            )
        present = ", ".join(
            f"CASE WHEN bool_or(kind = '{k}') OVER every_row THEN '{k}' END" for k in KINDS
        )
        cap = self.config.audit.max_evidence_per_finding
        con.execute(
            "CREATE OR REPLACE TEMP TABLE ev AS SELECT *, count(*) OVER every_row AS total, "
            "max(lead_seconds) OVER every_row AS max_lead, "
            "bool_or(kind IN ('future_event', 'late_arrival', 'future_correction')) "
            "OVER every_row AS proven, "
            "bool_or(kind = 'assumed_availability') OVER every_row AS assumed, "
            "bool_or(kind = 'unknown_availability') OVER every_row AS unknown, "
            "row_number() OVER (PARTITION BY _pid ORDER BY _ord DESC, kind) AS n, "
            f"concat_ws(';', {present}) AS kinds "
            f"FROM ({' UNION '.join(parts)}) "
            f"WINDOW every_row AS (PARTITION BY _pid) QUALIFY n <= {cap}"
        )

        status = """CASE
            WHEN NOT c.has_value THEN 'unverifiable:missing_observation'
            WHEN c.is_pit AND (c.ambiguous OR coalesce(e.unknown, FALSE))
                THEN 'unverifiable:unknown_availability'
            WHEN c.is_pit THEN 'suspicious:latent_exposure'
            WHEN c.mode = 'none' AND c.ambiguous THEN 'unverifiable:unknown_availability'
            WHEN c.mode = 'none' THEN 'suspicious:unexplained_mismatch'
            WHEN c.is_len THEN 'unverifiable:unknown_availability'
            WHEN e.proven THEN 'confirmed:temporal_violation'
            WHEN e.assumed THEN 'suspicious:assumed_availability'
            WHEN e.unknown THEN 'unverifiable:unknown_availability'
            ELSE 'suspicious:unexplained_mismatch' END"""
        con.execute(
            f"INSERT INTO findings SELECT c._pid, {i}, split_part(s, ':', 1), "
            "split_part(s, ':', 2), coalesce(kinds, ''), "
            "CASE WHEN has_value THEN mode ELSE 'none' END, used, corrected, "
            f"coalesce(total, 0), max_lead FROM (SELECT c.*, e.*  EXCLUDE (_pid), {status} AS s "
            "FROM cand c LEFT JOIN (SELECT * FROM ev WHERE n = 1) e USING (_pid)) c"
        )
        con.execute(
            f"INSERT INTO evidence SELECT _pid, {i}, n, kind, _row, _rid, _event, _avail, value, "
            "lead_seconds FROM ev"
        )

    # -- outputs ----------------------------------------------------------------------------

    def corrected_query(self) -> str:
        """The original prediction columns followed by the reconstructed features."""
        dataset = self.data.predictions
        columns = list(dataset.types)
        labels = self.config.labels
        if labels is not None and labels.path == self.config.predictions.path:
            columns = [c for c in columns if c not in (labels.column, labels.time)]
        features = [f"w.f{p.index}_pit AS {ident(p.feature.name)}" for p in self.plans]
        selected = [f"raw.{ident(c)}" for c in columns] + features
        return (
            f"SELECT {', '.join(selected)} FROM (SELECT *, row_number() OVER () AS _temvian_pid "
            f"FROM {dataset.relation}) raw JOIN w ON w._pid = raw._temvian_pid ORDER BY w._pid"
        )


def _database_error(exc: duckdb.Error) -> DataError:
    return DataError(f"the query engine could not process the data: {exc}")


def audit(config: AuditConfig, tables: Mapping[str, Any] | None = None) -> AuditResult:
    """Audit a dataset for temporal leakage.

    ``tables`` may supply in-memory Arrow, pandas or Polars tables under the keys
    ``predictions``, ``observed``, ``labels`` or any source name. They take precedence over paths.
    """
    timer = Timer()
    with tempfile.TemporaryDirectory(prefix="temvian-", ignore_cleanup_errors=True) as temp_dir:
        con = connect(config, temp_dir)
        try:
            engine = Engine(con, config, tables or {}, timer)
            with timer.stage("reconstruct"):
                engine.reconstruct(full_audit=True)
            with timer.stage("classify"):
                engine.classify()
            with timer.stage("summarize"):
                extra = dataset_findings(engine)
                summary = summarize(engine, extra)
                shown = timelines(engine)
                corrected = con.sql(engine.corrected_query()).to_arrow_table()
                result = AuditResult.collect(
                    con, config, engine, summary, extra, shown, corrected, timer.stages
                )
        except duckdb.Error as exc:
            raise _database_error(exc) from exc
        finally:
            con.close()
    return result


def reconstruct(config: AuditConfig, tables: Mapping[str, Any] | None = None) -> Any:
    """Build only the point-in-time-correct feature table and return it as an Arrow table."""
    with tempfile.TemporaryDirectory(prefix="temvian-", ignore_cleanup_errors=True) as temp_dir:
        con = connect(config, temp_dir)
        try:
            engine = Engine(con, config, tables or {}, Timer())
            engine.reconstruct(full_audit=False)
            return con.sql(engine.corrected_query()).to_arrow_table()
        except duckdb.Error as exc:
            raise _database_error(exc) from exc
        finally:
            con.close()
