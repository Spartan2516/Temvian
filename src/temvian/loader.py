"""Loads datasets into DuckDB, normalizes timestamps to UTC and validates schemas.

Every source ends up as a "version table" named ``v_<source>`` with these internal columns:

``_row``      1-based data row in the input file
``_event``    when the record occurred, UTC
``_avail``    when the record became readable, UTC, or NULL when unknown
``_availl``   the lenient form of ``_avail``: falls back to ``_event`` when unknown
``_rid``      logical record id; versions of one record share it
``_ord``      deterministic global rank used by order-sensitive aggregations
``_sup``      first moment a higher version of the record was available (strict)
``_supl``     the same, under the lenient reading
``_prev``     first moment any lower version of the record was available
``_final``    TRUE for the highest version of each record
``_del``      TRUE when the version retracts the record
``k0..``      entity keys, ``c0..`` value columns, ``t0..`` tie breakers
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb

from temvian.config import AuditConfig, Source
from temvian.errors import DataError

INTEGER_TYPES = {
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
}  # fmt: skip

# An explicit offset can only follow a time of day, so "2024-01-05" is not mistaken for one.
_HAS_OFFSET = r"[0-9]{2}:[0-9]{2}.*(Z|z|[+-][0-9]{2}(:?[0-9]{2})?)$"


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def literal(value: Any) -> str:
    """Render a Python scalar as a SQL literal."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"'{value!r}'::DOUBLE"
    return "'" + str(value).replace("'", "''") + "'"


def interval(delta: timedelta) -> str:
    microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    return f"to_microseconds({microseconds})"


def family(sql_type: str) -> str:
    """Group SQL types into the families Temvian is willing to compare with each other."""
    base = sql_type.upper()
    if base in INTEGER_TYPES or base.startswith("DECIMAL") or base in ("FLOAT", "DOUBLE"):
        return "number"
    if base.startswith("TIMESTAMP") or base == "DATE":
        return "timestamp"
    if base == "VARCHAR" or base.startswith("ENUM"):
        return "text"
    return base.lower()


@dataclass(frozen=True)
class Dataset:
    """A readable relation plus its schema."""

    label: str
    relation: str
    types: dict[str, str]
    path: Path | None = None

    def require(self, column: str, role: str) -> str:
        """Return the SQL type of ``column`` or explain what is missing."""
        if column in self.types:
            return self.types[column]
        close = difflib.get_close_matches(column, self.types, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise DataError(
            f"{self.label}: {role} column '{column}' does not exist.{hint} "
            f"Available columns: {', '.join(self.types)}"
        )


@dataclass
class Issue:
    """A data quality observation that does not stop the audit."""

    code: str
    dataset: str
    count: int
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "dataset": self.dataset,
            "count": self.count,
            "detail": self.detail,
        }


@dataclass
class LoadedSource:
    name: str
    config: Source
    dataset: Dataset
    rows: int
    unknown_availability: int
    columns: dict[str, str]  # original column -> internal column
    column_types: dict[str, str]  # original column -> SQL type

    @property
    def table(self) -> str:
        return f"v_{self.name}"

    def on(self) -> str:
        """Join condition between the prediction table ``p`` and the version table ``v``."""
        return " AND ".join(f"p.k_{self.name}_{i} = v.k{i}" for i in range(len(self.config.entity)))


@dataclass
class Loaded:
    predictions: Dataset
    prediction_count: int
    sources: dict[str, LoadedSource]
    observed: Dataset | None
    labels: Dataset | None
    issues: list[Issue] = field(default_factory=list)


def connect(config: AuditConfig, temp_dir: str) -> duckdb.DuckDBPyConnection:
    """Open an in-memory database that never downloads extensions."""
    con = duckdb.connect(
        ":memory:",
        config={"autoinstall_known_extensions": "false", "temp_directory": temp_dir},
    )
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET enable_progress_bar = false")
    if config.engine.threads is not None:
        con.execute(f"SET threads = {config.engine.threads}")
    if config.engine.memory_limit is not None:
        con.execute(f"SET memory_limit = {literal(config.engine.memory_limit)}")
    return con


def fetch_row(con: duckdb.DuckDBPyConnection, sql: str, parameters: Any = None) -> Any:
    """Return the first row, or None. Reading every row frees the connection for reuse."""
    rows = con.execute(sql, parameters).fetchall()
    return rows[0] if rows else None


def _describe(con: duckdb.DuckDBPyConnection, relation: str) -> dict[str, str]:
    return {row[0]: row[1] for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()}


def open_dataset(
    con: duckdb.DuckDBPyConnection,
    label: str,
    path: Path | None,
    table: Any | None,
    text_columns: list[str],
) -> Dataset:
    """Make a CSV file, Parquet file or in-memory table readable from SQL.

    ``text_columns`` are read from CSV as text so that timestamps are parsed by Temvian's own
    rules rather than by CSV type detection.
    """
    if table is not None:
        view = "in_" + "".join(ch if ch.isalnum() else "_" for ch in label)
        try:
            con.register(view, table)
            return Dataset(label, ident(view), _describe(con, ident(view)))
        except duckdb.Error as exc:
            raise DataError(f"{label}: cannot read the in-memory table: {exc}") from exc
    if path is None:
        raise DataError(f"{label}: no 'path' configured and no in-memory table supplied")
    if not path.is_file():
        raise DataError(f"{label}: file not found: {path}")
    suffix = path.suffix.lower()
    # Glob characters in a real file name must not expand to other files.
    escaped = "".join(f"[{ch}]" if ch in "*?[" else ch for ch in path.as_posix())
    try:
        if suffix in (".parquet", ".pq"):
            relation = f"read_parquet({literal(escaped)})"
            return Dataset(label, relation, _describe(con, relation), path)
        if suffix in (".csv", ".tsv"):
            base = f"{literal(escaped)}, header = true, sample_size = -1"
            types = _describe(con, f"read_csv({base})")
            forced = [name for name in text_columns if name in types]
            if forced:
                mapping = ", ".join(f"{literal(name)}: 'VARCHAR'" for name in forced)
                base += f", types = {{{mapping}}}"
            relation = f"read_csv({base})"
            return Dataset(label, relation, _describe(con, relation), path)
    except duckdb.Error as exc:
        raise DataError(f"{label}: cannot read {path}: {exc}") from exc
    raise DataError(f"{label}: unsupported file type '{suffix}'; use .csv, .tsv or .parquet")


def utc_timestamp(dataset: Dataset, column: str, role: str, timezone: str) -> str:
    """SQL that converts a column to a UTC ``TIMESTAMP``; unparseable values become NULL."""
    sql_type = dataset.require(column, role).upper()
    name = ident(column)
    zone = literal(timezone)

    def localize(expression: str) -> str:
        if timezone == "UTC":
            return expression
        return f"CAST(({expression}) AT TIME ZONE {zone} AS TIMESTAMP)"

    if sql_type in ("TIMESTAMP WITH TIME ZONE", "TIMESTAMPTZ"):
        parsed = f"CAST({name} AS TIMESTAMP)"
    elif sql_type.startswith("TIMESTAMP") or sql_type == "DATE":
        parsed = localize(f"CAST({name} AS TIMESTAMP)")
    elif sql_type == "VARCHAR":
        text = f"trim({name})"
        parsed = (
            f"CASE WHEN regexp_matches({text}, {literal(_HAS_OFFSET)}) "
            f"THEN CAST(TRY_CAST({text} AS TIMESTAMPTZ) AS TIMESTAMP) "
            f"ELSE {localize(f'TRY_CAST({text} AS TIMESTAMP)')} END"
        )
    else:
        raise DataError(
            f"{dataset.label}: {role} column '{column}' has type {sql_type}. "
            "Expected a timestamp, a date, or ISO 8601 text"
        )
    return f"(CASE WHEN isfinite({parsed}) THEN {parsed} END)"


def _is_present(dataset: Dataset, column: str) -> str:
    name = ident(column)
    if dataset.types[column].upper() == "VARCHAR":
        return f"({name} IS NOT NULL AND trim({name}) <> '')"
    return f"({name} IS NOT NULL)"


def _value(dataset: Dataset, column: str) -> str:
    """Select a value column, treating floating point NaN as missing."""
    name = ident(column)
    if dataset.types[column].upper() in ("FLOAT", "DOUBLE"):
        return f"(CASE WHEN isnan({name}) THEN NULL ELSE {name} END)"
    return name


def _samples(con: duckdb.DuckDBPyConnection, dataset: Dataset, column: str, parsed: str) -> str:
    rows = con.execute(
        f"SELECT n, CAST(raw AS VARCHAR) FROM (SELECT row_number() OVER () AS n, "
        f"{ident(column)} AS raw, {parsed} AS parsed, {_is_present(dataset, column)} AS present "
        f"FROM {dataset.relation}) WHERE present AND parsed IS NULL ORDER BY n LIMIT 3"
    ).fetchall()
    return ", ".join(f"row {n}: {raw!r}" for n, raw in rows)


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    row = fetch_row(con, sql)
    return None if row is None else row[0]


def _run(con: duckdb.DuckDBPyConnection, label: str, sql: str) -> None:
    try:
        con.execute(sql)
    except duckdb.Error as exc:
        raise DataError(f"{label}: cannot load data: {exc}") from exc


def _load_predictions(
    con: duckdb.DuckDBPyConnection, config: AuditConfig, dataset: Dataset, issues: list[Issue]
) -> int:
    spec = config.predictions
    parsed = utc_timestamp(dataset, spec.time, "prediction time", spec.timezone)
    keys = []
    for name, source in config.sources.items():
        for i, column in enumerate(source.entity):
            dataset.require(column, f"entity (source '{name}')")
            keys.append(f"{ident(column)} AS k_{name}_{i}")
    if spec.id is not None:
        dataset.require(spec.id, "id")
    prediction_id = ident(spec.id) if spec.id is not None else "row_number() OVER ()"
    # An exclusive boundary is the inclusive one shifted by the clock resolution.
    shift = "" if config.audit.boundary == "inclusive" else " - to_microseconds(1)"
    _run(
        con,
        dataset.label,
        f"CREATE TEMP TABLE p AS SELECT *, _t{shift} AS _cut FROM (SELECT "
        f"row_number() OVER () AS _pid, {prediction_id} AS _id, {parsed} AS _t, "
        f"{', '.join(keys)} FROM {dataset.relation})",
    )
    count = int(_scalar(con, "SELECT count(*) FROM p"))
    if count == 0:
        raise DataError(f"{dataset.label}: the dataset has no rows")
    missing = _scalar(con, "SELECT count(*) FROM p WHERE _t IS NULL")
    if missing:
        samples = _samples(con, dataset, spec.time, parsed) or "all of them are empty"
        raise DataError(
            f"{dataset.label}: {missing} row(s) have no valid prediction time in "
            f"'{spec.time}' ({samples})"
        )
    if spec.id is not None:
        if _scalar(con, "SELECT count(*) FROM p WHERE _id IS NULL"):
            raise DataError(f"{dataset.label}: id column '{spec.id}' contains missing values")
        duplicate = fetch_row(
            con,
            "SELECT CAST(_id AS VARCHAR), count(*) FROM p GROUP BY _id HAVING count(*) > 1 "
            "ORDER BY 1 LIMIT 1",
        )
        if duplicate:
            raise DataError(
                f"{dataset.label}: id '{duplicate[0]}' appears {duplicate[1]} times; "
                "prediction ids must be unique"
            )
    for name, source in config.sources.items():
        absent = " OR ".join(f"k_{name}_{i} IS NULL" for i in range(len(source.entity)))
        unmatched = _scalar(con, f"SELECT count(*) FROM p WHERE {absent}")
        if unmatched:
            issues.append(
                Issue(
                    "missing_entity_key",
                    dataset.label,
                    unmatched,
                    f"predictions without a complete key for source '{name}' match no records",
                )
            )
    return count


def _load_source(
    con: duckdb.DuckDBPyConnection,
    config: AuditConfig,
    name: str,
    dataset: Dataset,
    predictions: Dataset,
    issues: list[Issue],
) -> LoadedSource:
    spec = config.sources[name]
    label = dataset.label

    for left, right in spec.entity.items():
        left_type = predictions.types[left]
        right_type = dataset.require(right, "entity")
        if family(left_type) != family(right_type):
            raise DataError(
                f"{label}: entity column '{right}' is {right_type} but prediction column "
                f"'{left}' is {left_type}; convert them to the same type"
            )

    features = [f for f in config.features if f.source == name]
    value_columns: dict[str, None] = {}
    for feature in features:
        if feature.column is not None:
            sql_type = dataset.require(feature.column, f"feature '{feature.name}'")
            if feature.agg in ("sum", "mean") and family(sql_type) not in ("number", "boolean"):
                raise DataError(
                    f"{label}: feature '{feature.name}' cannot take the {feature.agg} of "
                    f"'{feature.column}' because its type is {sql_type}"
                )
            value_columns[feature.column] = None
        for condition in feature.where:
            sql_type = dataset.require(condition.column, f"feature '{feature.name}' filter")
            values = condition.value if isinstance(condition.value, list) else [condition.value]
            for value in values:
                expected = (
                    "boolean"
                    if isinstance(value, bool)
                    else "number"
                    if isinstance(value, int | float)
                    else "text"
                )
                actual = family(sql_type)
                if actual != expected and not (actual == "timestamp" and expected == "text"):
                    raise DataError(
                        f"{label}: feature '{feature.name}' compares {sql_type} column "
                        f"'{condition.column}' with {value!r}"
                    )
            value_columns[condition.column] = None
    columns = {column: f"c{i}" for i, column in enumerate(value_columns)}

    event = utc_timestamp(dataset, spec.event_time, "event_time", spec.timezone)
    available_column = spec.available_column
    bad_available = "FALSE"
    if available_column is not None:
        available = utc_timestamp(dataset, available_column, "available_time", spec.timezone)
        bad_available = f"({_is_present(dataset, available_column)} AND ({available}) IS NULL)"
    elif spec.assumed_delay is not None:
        available = f"({event} + {interval(spec.assumed_delay)})"
    else:
        available = "CAST(NULL AS TIMESTAMP)"

    select = [
        "row_number() OVER () AS _row",
        f"{event} AS _event",
        f"{available} AS _avail",
        f"({_is_present(dataset, spec.event_time)} AND ({event}) IS NULL) AS _bad_event",
        f"{bad_available} AS _bad_avail",
    ]
    select += [f"{ident(column)} AS k{i}" for i, column in enumerate(spec.entity.values())]
    select += [f"{_value(dataset, column)} AS {alias}" for column, alias in columns.items()]
    for i, column in enumerate(spec.tie_breakers):
        dataset.require(column, "tie breaker")
        select.append(f"{ident(column)} AS t{i}")
    if spec.record_id is not None:
        dataset.require(spec.record_id, "record_id")
        select.append(f"CAST({ident(spec.record_id)} AS VARCHAR) AS _given_rid")
    if spec.version is not None:
        sql_type = dataset.require(spec.version, "version")
        if family(sql_type) not in ("number", "timestamp"):
            raise DataError(
                f"{label}: version column '{spec.version}' is {sql_type}; "
                "it must be a number or a timestamp so versions sort correctly"
            )
        select.append(f"{ident(spec.version)} AS _ver")
    if spec.deleted is not None:
        sql_type = dataset.require(spec.deleted, "deleted")
        if family(sql_type) not in ("boolean", "number"):
            raise DataError(
                f"{label}: deleted column '{spec.deleted}' is {sql_type}; expected a boolean"
            )
        select.append(f"coalesce(CAST({ident(spec.deleted)} AS BOOLEAN), FALSE) AS _del")
    else:
        select.append("FALSE AS _del")

    staging = f"n_{name}"
    _run(
        con,
        label,
        f"CREATE TEMP TABLE {staging} AS SELECT {', '.join(select)} FROM {dataset.relation}",
    )

    total, no_event, bad_event, bad_avail = fetch_row(
        con,
        f"SELECT count(*), count(*) FILTER (_event IS NULL AND NOT _bad_event), "
        f"count(*) FILTER (_bad_event), count(*) FILTER (_bad_avail) FROM {staging}",
    ) or (0, 0, 0, 0)

    for count, stamp, parsed, code, effect in (
        (bad_event, spec.event_time, event, "invalid_event_time", "rows were excluded"),
        (
            bad_avail,
            available_column,
            available,
            "invalid_available_time",
            "their availability is treated as unknown",
        ),
    ):
        if count and stamp is not None:
            samples = _samples(con, dataset, stamp, parsed)
            if config.audit.on_invalid_timestamp == "error":
                raise DataError(
                    f"{label}: {count} invalid timestamp(s) in '{stamp}' ({samples}). Fix them, "
                    "or set audit.on_invalid_timestamp to 'quarantine' to exclude and report them"
                )
            issues.append(Issue(code, label, count, f"{effect} ({samples})"))
    if no_event:
        issues.append(
            Issue(
                "missing_event_time",
                label,
                no_event,
                f"rows without '{spec.event_time}' were excluded",
            )
        )
    absent = " OR ".join(f"k{i} IS NULL" for i in range(len(spec.entity)))
    no_key = _scalar(con, f"SELECT count(*) FROM {staging} WHERE {absent}")
    if no_key:
        issues.append(
            Issue("missing_entity_key", label, no_key, "rows without a complete key match nothing")
        )

    version = ["_ver"] if spec.version is not None else []
    ties = [f"t{i}" for i in range(len(spec.tie_breakers))]
    aliases = list(columns.values())
    keys = [f"k{i}" for i in range(len(spec.entity))]
    nulls_first = " NULLS FIRST"

    def order(columns_: list[str]) -> str:
        return ", ".join(column + nulls_first for column in columns_)

    pick_order = order(
        [
            "_event",
            *ties,
            "_availl",
            *version,
            # Not _rid: ids made up from row numbers would make ties depend on input order.
            *(["_given_rid"] if spec.record_id is not None else []),
            *aliases,
            "_row",
        ]
    )
    if spec.record_id is not None:
        rid = "coalesce(_given_rid, '(no id, row ' || _row || ')')"
        version_order = order([*version, "_availl", *ties, "_event", "_del", *aliases, *keys])
        frame = f"PARTITION BY _rid ORDER BY {version_order}, _row ROWS BETWEEN"
        lifecycle = (
            f"min(_avail) OVER ({frame} 1 FOLLOWING AND UNBOUNDED FOLLOWING) AS _sup, "
            f"min(_availl) OVER ({frame} 1 FOLLOWING AND UNBOUNDED FOLLOWING) AS _supl, "
            f"min(_avail) OVER ({frame} UNBOUNDED PRECEDING AND 1 PRECEDING) AS _prev, "
            f"count(*) OVER ({frame} 1 FOLLOWING AND UNBOUNDED FOLLOWING) = 0 AS _final"
        )
        missing_id = _scalar(con, f"SELECT count(*) FROM {staging} WHERE _given_rid IS NULL")
        if missing_id:
            issues.append(
                Issue(
                    "missing_record_id",
                    label,
                    missing_id,
                    "each row without a record id is treated as its own record",
                )
            )
    else:
        rid = "'row:' || _row"
        lifecycle = (
            "CAST(NULL AS TIMESTAMP) AS _sup, CAST(NULL AS TIMESTAMP) AS _supl, "
            "CAST(NULL AS TIMESTAMP) AS _prev, TRUE AS _final"
        )

    projected = ", ".join(["_row", "_event", "_avail", "_availl", "_rid", "_del", *keys, *aliases])
    _run(
        con,
        label,
        f"CREATE TEMP TABLE v_{name} AS SELECT {projected}, "
        f"row_number() OVER (ORDER BY {pick_order}) AS _ord, {lifecycle} FROM ("
        f"SELECT *, coalesce(_avail, _event) AS _availl, {rid} AS _rid "
        f"FROM {staging} WHERE _event IS NOT NULL)",
    )
    if spec.record_id is not None:
        same = ", ".join(["_given_rid", "coalesce(_avail, _event)", *version])
        duplicates = _scalar(
            con,
            f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n FROM {staging} "
            f"WHERE _given_rid IS NOT NULL AND _event IS NOT NULL "
            f"GROUP BY {same} HAVING count(*) > 1)",
        )
        if duplicates:
            issues.append(
                Issue(
                    "duplicate_versions",
                    label,
                    int(duplicates),
                    "rows repeat a record id, version and availability time; one of each was kept",
                )
            )
    else:
        distinct = ", ".join(["_event", "_availl", *keys, *aliases])
        duplicates = _scalar(
            con,
            f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n FROM v_{name} "
            f"GROUP BY {distinct} HAVING count(*) > 1)",
        )
        if duplicates:
            issues.append(
                Issue(
                    "duplicate_rows",
                    label,
                    int(duplicates),
                    "rows repeat another row in every configured column and are counted "
                    "separately; set 'record_id' to collapse them",
                )
            )

    con.execute(f"DROP TABLE {staging}")
    unknown = int(_scalar(con, f"SELECT count(*) FROM v_{name} WHERE _avail IS NULL"))
    return LoadedSource(
        name=name,
        config=spec,
        dataset=dataset,
        rows=int(total),
        unknown_availability=unknown,
        columns=columns,
        column_types={column: dataset.types[column] for column in columns},
    )


def load(con: duckdb.DuckDBPyConnection, config: AuditConfig, tables: Mapping[str, Any]) -> Loaded:
    """Open, validate and normalize every configured dataset."""
    known = {"predictions", "observed", "labels", *config.sources}
    unknown = set(tables) - known
    if unknown:
        raise DataError(f"tables for unknown datasets: {', '.join(sorted(unknown))}")

    issues: list[Issue] = []
    predictions = open_dataset(
        con,
        "predictions",
        config.predictions.path,
        tables.get("predictions"),
        [config.predictions.time],
    )
    count = _load_predictions(con, config, predictions, issues)
    clash = {f.name.lower() for f in config.features} & {c.lower() for c in predictions.types}
    if clash:
        raise DataError(
            f"predictions already contain feature column(s): {', '.join(sorted(clash))}"
        )

    sources = {}
    for name, spec in config.sources.items():
        text = [spec.event_time]
        if spec.available_column is not None:
            text.append(spec.available_column)
        dataset = open_dataset(con, f"source '{name}'", spec.path, tables.get(name), text)
        sources[name] = _load_source(con, config, name, dataset, predictions, issues)

    observed = labels = None
    if config.observed is not None:
        observed = open_dataset(con, "observed", config.observed.path, tables.get("observed"), [])
        _check_side_table(con, observed, config.observed.id, predictions, config)
    if config.labels is not None:
        text = [config.labels.time] if config.labels.time else []
        labels = open_dataset(con, "labels", config.labels.path, tables.get("labels"), text)
        labels.require(config.labels.column, "label")
        _check_side_table(con, labels, config.labels.id, predictions, config)
    return Loaded(predictions, count, sources, observed, labels, issues)


def _check_side_table(
    con: duckdb.DuckDBPyConnection,
    dataset: Dataset,
    id_column: str,
    predictions: Dataset,
    config: AuditConfig,
) -> None:
    id_type = dataset.require(id_column, "id")
    prediction_id = config.predictions.id
    assert prediction_id is not None  # guaranteed by AuditConfig
    if family(id_type) != family(predictions.types[prediction_id]):
        raise DataError(
            f"{dataset.label}: id column '{id_column}' is {id_type} but predictions use "
            f"{predictions.types[prediction_id]}"
        )
    duplicate = fetch_row(
        con,
        f"SELECT CAST({ident(id_column)} AS VARCHAR) FROM {dataset.relation} "
        f"GROUP BY {ident(id_column)} HAVING count(*) > 1 ORDER BY 1 LIMIT 1",
    )
    if duplicate:
        raise DataError(f"{dataset.label}: id '{duplicate[0]}' appears more than once")
