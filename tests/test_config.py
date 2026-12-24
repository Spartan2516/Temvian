from __future__ import annotations

import copy
import json
from datetime import timedelta

import pytest

from temvian import ConfigError, load_config, parse_config
from temvian.cli import STARTER
from temvian.config import parse_duration

VALID = {
    "predictions": {"path": "p.csv", "id": "id", "time": "at"},
    "sources": {"s": {"path": "s.csv", "entity": ["user"], "event_time": "t"}},
    "features": [{"name": "n", "source": "s", "agg": "count"}],
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("90s", timedelta(seconds=90)),
        ("30m", timedelta(minutes=30)),
        (" 7 d ", timedelta(days=7)),
        ("2w", timedelta(weeks=2)),
    ],
)
def test_durations(text, expected):
    assert parse_duration(text) == expected


@pytest.mark.parametrize("text", ["7", "1.5h", "-3d", "d", "", None, 5])
def test_bad_durations(text):
    with pytest.raises(ValueError, match="expected a duration"):
        parse_duration(text)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("sources", "s", "availble_time"), "x", "sources.s.availble_time"),
        (("sources", "s", "version"), "v", "needs 'record_id'"),
        (("sources", "s", "timezone"), "Mars/Base", "unknown timezone"),
        (("features", 0, "source"), "zzz", "unknown source 'zzz'"),
        (("features", 0, "name"), "bad name", "letters, digits and underscores"),
        (("features", 0, "agg"), "sum", "needs a 'column'"),
        (("features", 0, "agg"), "median", "features.0.agg"),
        (("features", 0, "window"), "0d", "longer than zero"),
        (("features", 0, "skip_nulls"), True, "only applies to"),
        (("features", 0, "default"), 0, "already returns 0"),
        (("features", 0, "where"), [{"column": "c", "op": "in", "value": 1}], "use a list"),
        (("features", 0, "where"), [{"column": "c", "op": "in", "value": []}], "at least one"),
        (("features",), [VALID["features"][0]] * 2, "defined twice"),
        (("features",), [], "features"),
        (("checks",), {"max_confirmed": -1}, "checks.max_confirmed"),
        (("observed",), {"id": "id", "columns": {"zzz": "n"}}, "unknown features"),
        (("predictions",), {"time": "at"}, None),
    ],
)
def test_invalid_configurations(path, value, message):
    data = copy.deepcopy(VALID)
    target = data
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    if message is None:
        assert parse_config(data).predictions.id is None
        data["observed"] = {"id": "id"}
        message = "needs 'predictions.id'"
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_reading_the_label_as_a_feature_is_rejected():
    data = copy.deepcopy(VALID)
    data["features"] = [{"name": "f", "source": "s", "agg": "last", "column": "y"}]
    data["labels"] = {"path": "s.csv", "id": "id", "column": "y"}
    with pytest.raises(ConfigError, match="reads the label column"):
        parse_config(data)


def test_paths_are_relative_to_the_file(tmp_path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(VALID), encoding="utf-8")
    config = load_config(path)
    assert config.predictions.path == (tmp_path / "p.csv").resolve()
    assert config.sources["s"].path == (tmp_path / "s.csv").resolve()


@pytest.mark.parametrize("text", ["a: [", "just text", "- 1", ""])
def test_unusable_files(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_starter_configuration_is_valid(tmp_path):
    path = tmp_path / "temvian.yaml"
    path.write_text(STARTER, encoding="utf-8")
    assert len(load_config(path).features) == 2
