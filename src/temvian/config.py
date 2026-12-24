"""Declarative audit configuration.

The models here are the single source of truth for what a ``temvian.yaml`` file may contain.
Unknown keys are rejected so that a typo such as ``availble_time`` fails loudly instead of
silently weakening an audit.
"""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from temvian.errors import ConfigError

Aggregation = Literal[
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
Baseline = Literal["full", "event_time"]
Scalar = bool | int | float | str

_DURATION = re.compile(r"^\s*(\d+)\s*(s|m|h|d|w)\s*$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_duration(value: Any) -> timedelta:
    """Parse ``"90s"``, ``"30m"``, ``"12h"``, ``"7d"`` or ``"2w"``."""
    if isinstance(value, timedelta):
        return value
    match = _DURATION.match(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"expected a duration such as '30m', '12h' or '7d', got {value!r}")
    return timedelta(**{_UNITS[match.group(2)]: int(match.group(1))})


def _parse_window(value: Any) -> timedelta:
    window = parse_duration(value)
    if window <= timedelta(0):
        raise ValueError("a window must be longer than zero")
    return window


Duration = Annotated[timedelta, BeforeValidator(parse_duration)]
Window = Annotated[timedelta, BeforeValidator(_parse_window)]


def _check_timezone(value: str) -> str:
    try:
        ZoneInfo(value)
    except Exception as exc:
        raise ValueError(f"unknown timezone {value!r}; use an IANA name such as 'UTC'") from exc
    return value


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Predictions(_Model):
    """The prediction rows ("spine"): one row per decision the model has to make."""

    path: Path | None = None
    time: str = Field(description="Column holding the moment each prediction is made.")
    id: str | None = Field(default=None, description="Unique row id. Defaults to the row number.")
    timezone: str = Field(default="UTC", description="Applied to timestamps without an offset.")

    _tz = field_validator("timezone")(_check_timezone)


class AssumedAvailability(_Model):
    """States that records become available a fixed delay after they occur."""

    assume_delay: Duration


class Source(_Model):
    """A historical record table that features are computed from."""

    path: Path | None = None
    entity: dict[str, str] = Field(
        min_length=1,
        description="Join keys as {prediction column: source column}. A list means same names.",
    )
    event_time: str
    available_time: str | AssumedAvailability | None = Field(
        default=None,
        description="Column holding when a record could first be read. Leave it out if unknown.",
    )
    record_id: str | None = Field(
        default=None, description="Rows sharing this id are versions of one logical record."
    )
    version: str | None = Field(default=None, description="Orderable column; the highest wins.")
    deleted: str | None = Field(default=None, description="Boolean column marking retractions.")
    tie_breakers: list[str] = Field(default_factory=list)
    timezone: str = "UTC"

    _tz = field_validator("timezone")(_check_timezone)

    @field_validator("entity", mode="before")
    @classmethod
    def _expand_entity(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {value: value}
        if isinstance(value, list):
            return {item: item for item in value}
        return value

    @model_validator(mode="after")
    def _corrections_need_record_id(self) -> Source:
        for name in ("version", "deleted"):
            if getattr(self, name) is not None and self.record_id is None:
                raise ValueError(f"'{name}' needs 'record_id' to know which rows are versions")
        return self

    @property
    def available_column(self) -> str | None:
        return self.available_time if isinstance(self.available_time, str) else None

    @property
    def assumed_delay(self) -> timedelta | None:
        if isinstance(self.available_time, AssumedAvailability):
            return self.available_time.assume_delay
        return None


class Condition(_Model):
    """A row filter applied before aggregation."""

    column: str
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "in"] = "eq"
    value: Scalar | list[Scalar]

    @model_validator(mode="after")
    def _list_matches_operator(self) -> Condition:
        if (self.op == "in") != isinstance(self.value, list):
            raise ValueError("use a list with op 'in' and a single value with every other op")
        if self.value == []:
            raise ValueError("op 'in' needs at least one value")
        return self


class Feature(_Model):
    """One feature column and the temporal join rule that produces it."""

    name: str
    source: str
    agg: Aggregation
    column: str | None = None
    window: Window | None = Field(default=None, description="Look back no further than this.")
    where: list[Condition] = Field(default_factory=list)
    default: Scalar | None = Field(default=None, description="Used when the result is missing.")
    skip_nulls: bool = Field(
        default=False, description="Let 'first' and 'last' skip records with a missing value."
    )

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not _NAME.match(value):
            raise ValueError("feature names may use letters, digits and underscores only")
        return value

    @model_validator(mode="after")
    def _column_matches_aggregation(self) -> Feature:
        if self.agg == "seconds_since_last":
            if self.column is not None:
                raise ValueError("'seconds_since_last' reads event_time and takes no 'column'")
        elif self.agg != "count" and self.column is None:
            raise ValueError(f"aggregation '{self.agg}' needs a 'column'")
        if self.agg in ("count", "count_distinct") and self.default is not None:
            raise ValueError(f"'{self.agg}' already returns 0 for missing records; drop 'default'")
        if self.skip_nulls and self.agg not in ("first", "last"):
            raise ValueError("'skip_nulls' only applies to 'first' and 'last'")
        return self


class Observed(_Model):
    """Feature values that an existing pipeline actually produced."""

    path: Path | None = None
    id: str = Field(description="Column matching the prediction id.")
    columns: dict[str, str] = Field(
        default_factory=dict,
        description="{feature name: column name}. Features left out use their own name.",
    )
    ignore: list[str] = Field(
        default_factory=list,
        description="Columns that are known not to be derived from the audited sources.",
    )


class Labels(_Model):
    """The training target. It is never joined into the corrected features."""

    path: Path | None = None
    id: str
    column: str
    time: str | None = Field(default=None, description="When the label became known.")
    timezone: str = "UTC"

    _tz = field_validator("timezone")(_check_timezone)


class AuditOptions(_Model):
    baseline: Baseline = Field(
        default="full",
        description=(
            "Calculation to test when no observed features are supplied. 'full' reads every "
            "record in its latest version. 'event_time' stops at the prediction time but ignores "
            "when records arrived."
        ),
    )
    boundary: Literal["inclusive", "exclusive"] = Field(
        default="inclusive",
        description="Whether a record stamped exactly at the prediction time counts as known.",
    )
    on_invalid_timestamp: Literal["error", "quarantine"] = "error"
    absolute_tolerance: float = Field(default=1e-9, ge=0)
    relative_tolerance: float = Field(default=1e-9, ge=0)
    max_evidence_per_finding: int = Field(default=5, ge=1)


class Checks(_Model):
    """Limits for CI mode. ``null`` turns a check off."""

    max_confirmed: int | None = Field(default=0, ge=0)
    max_unverifiable: int | None = Field(default=None, ge=0)
    max_suspicious: int | None = Field(default=None, ge=0)


class EngineOptions(_Model):
    threads: int | None = Field(default=None, ge=1)
    memory_limit: str | None = Field(default=None, pattern=r"^\d+(\.\d+)?\s*(MB|GB|MiB|GiB)$")


class AuditConfig(_Model):
    version: Literal[1] = 1
    name: str = "Temporal leakage audit"
    predictions: Predictions
    sources: dict[str, Source] = Field(min_length=1)
    features: list[Feature] = Field(min_length=1)
    observed: Observed | None = None
    labels: Labels | None = None
    audit: AuditOptions = AuditOptions()
    checks: Checks = Checks()
    engine: EngineOptions = EngineOptions()

    @model_validator(mode="after")
    def _cross_checks(self) -> AuditConfig:
        seen: set[str] = set()
        for name in self.sources:
            if not _NAME.match(name):
                raise ValueError(f"source name {name!r} may use letters, digits and underscores")
        for feature in self.features:
            if feature.name.lower() in seen:
                raise ValueError(f"feature '{feature.name}' is defined twice")
            seen.add(feature.name.lower())
            if feature.source not in self.sources:
                known = ", ".join(sorted(self.sources))
                raise ValueError(
                    f"feature '{feature.name}' uses unknown source '{feature.source}' "
                    f"(known sources: {known})"
                )
            source = self.sources[feature.source]
            if (
                self.labels is not None
                and self.labels.path is not None
                and source.path == self.labels.path
                and feature.column == self.labels.column
            ):
                raise ValueError(f"feature '{feature.name}' reads the label column directly")
        if self.observed is not None:
            if self.predictions.id is None:
                raise ValueError("'observed' needs 'predictions.id' to match rows")
            unknown = set(self.observed.columns) - {f.name for f in self.features}
            if unknown:
                raise ValueError(f"'observed.columns' names unknown features: {sorted(unknown)}")
        if self.labels is not None and self.predictions.id is None:
            raise ValueError("'labels' needs 'predictions.id' to match rows")
        return self

    def resolve_paths(self, base: Path) -> AuditConfig:
        """Return a copy whose relative dataset paths are anchored at ``base``."""

        def fix(section: Any) -> Any:
            if section is None or section.path is None or section.path.is_absolute():
                return section
            return section.model_copy(update={"path": (base / section.path).resolve()})

        return self.model_copy(
            update={
                "predictions": fix(self.predictions),
                "sources": {name: fix(source) for name, source in self.sources.items()},
                "observed": fix(self.observed),
                "labels": fix(self.labels),
            }
        )


def parse_config(data: Any) -> AuditConfig:
    """Validate a plain mapping and turn validation problems into one readable error."""
    if not isinstance(data, dict):
        raise ConfigError("the configuration must be a mapping of settings")
    try:
        return AuditConfig.model_validate(data)
    except ValidationError as exc:
        lines = []
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"]) or "configuration"
            lines.append(f"  {where}: {error['msg'].removeprefix('Value error, ')}")
        raise ConfigError("invalid configuration\n" + "\n".join(lines)) from exc


def load_config(path: str | Path) -> AuditConfig:
    """Read a YAML or JSON configuration. Dataset paths are relative to the file itself."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read configuration {path}: {exc}") from exc
    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot parse configuration {path}: {exc}") from exc
    return parse_config(data).resolve_paths(path.resolve().parent)
