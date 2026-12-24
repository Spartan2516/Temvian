"""Behavior of the engine on small, hand-checked histories."""

from __future__ import annotations

import shutil

import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest

import temvian
from temvian import ConfigError, DataError

BEFORE = "2024-01-09T00:00:00Z"
AFTER = "2024-01-11T00:00:00Z"
EXACT = "2024-01-10T12:00:00Z"


def corrected(result, row=0):
    return result.corrected.to_pylist()[row]


def finding(result, feature="n"):
    rows = [f for f in result.findings.to_pylist() if f["feature"] == feature]
    return rows[0] if rows else None


def kinds(result, feature="n"):
    return [e["violation"] for e in result.evidence.to_pylist() if e["feature"] == feature]


# -- violations -----------------------------------------------------------------------------


def test_future_event_is_confirmed_and_removed(workspace, run):
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{AFTER},{AFTER},7")
    result = run()
    assert corrected(result)["n"] == 1
    assert corrected(result)["total"] == 5
    assert corrected(result)["latest"] == 5
    row = finding(result)
    assert (row["status"], row["used_value"], row["corrected_value"]) == ("confirmed", "2", "1")
    assert kinds(result) == ["future_event"]
    evidence = result.evidence.to_pylist()[0]
    assert evidence["source_row"] == 2
    assert evidence["lead_seconds"] == 12 * 3600


@pytest.mark.parametrize("baseline", ["full", "event_time"])
def test_late_arrival_is_caught_by_both_baselines(workspace, run, baseline):
    workspace.config["audit"] = {"baseline": baseline}
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{BEFORE},{AFTER},7")
    result = run()
    assert corrected(result)["n"] == 1
    assert finding(result)["status"] == "confirmed"
    assert finding(result)["violations"] == "late_arrival"


def test_event_announced_in_advance_has_not_occurred_yet(workspace, run):
    workspace.set_events(f"a,{AFTER},{BEFORE},5")
    result = run()
    assert corrected(result)["n"] == 0
    assert kinds(result) == ["future_event"]


def test_event_time_baseline_ignores_future_events(workspace, run):
    workspace.config["audit"] = {"baseline": "event_time"}
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{AFTER},{AFTER},7")
    assert run().findings.num_rows == 0


HISTORY = "user,happened,arrived,amount,rid,rev,gone"


def with_corrections(workspace, *rows):
    workspace.events.update({"record_id": "rid", "version": "rev", "deleted": "gone"})
    workspace.set_events(*rows, header=HISTORY)


def test_correction_uses_the_value_known_at_the_time(workspace, run):
    with_corrections(
        workspace, f"a,{BEFORE},{BEFORE},5,r1,1,false", f"a,{BEFORE},{AFTER},50,r1,2,false"
    )
    result = run()
    assert corrected(result) | {"id": 1} == corrected(result)
    assert corrected(result)["total"] == 5
    assert corrected(result)["n"] == 1
    assert finding(result, "total")["violations"] == "future_correction"
    # The count is right either way, but it was computed from a record that did not exist yet.
    assert finding(result, "n")["reason"] == "latent_exposure"


def test_correction_that_arrived_in_time_replaces_the_original(workspace, run):
    with_corrections(
        workspace, f"a,{BEFORE},{BEFORE},5,r1,1,false", f"a,{BEFORE},{EXACT},50,r1,2,false"
    )
    result = run()
    assert corrected(result)["total"] == 50
    assert result.findings.num_rows == 0


def test_old_version_arriving_late_does_not_replace_a_newer_one(workspace, run):
    with_corrections(
        workspace,
        f"a,{BEFORE},2024-01-09T01:00:00Z,50,r1,2,false",
        f"a,{BEFORE},2024-01-09T02:00:00Z,5,r1,1,false",
    )
    assert corrected(run())["total"] == 50


def test_versions_that_arrive_out_of_order_never_coexist(workspace, run):
    with_corrections(
        workspace,
        f"a,{BEFORE},2024-01-09T01:00:00Z,1,r1,1,false",
        f"a,{BEFORE},{AFTER},2,r1,2,false",
        f"a,{BEFORE},2024-01-09T02:00:00Z,3,r1,3,false",
    )
    result = run()
    assert corrected(result)["n"] == 1
    assert corrected(result)["total"] == 3


def test_later_retraction_keeps_the_record_and_is_cited(workspace, run):
    with_corrections(
        workspace, f"a,{BEFORE},{BEFORE},5,r1,1,false", f"a,{BEFORE},{AFTER},5,r1,2,true"
    )
    result = run()
    assert corrected(result)["n"] == 1
    assert finding(result)["used_value"] == "0"
    assert kinds(result) == ["future_correction"]


def test_correction_that_moves_a_record_to_another_entity(workspace, run):
    workspace.write("predictions.csv", f"id,user,at\n1,a,{EXACT}\n2,b,{EXACT}\n")
    with_corrections(
        workspace, f"a,{BEFORE},{BEFORE},5,r1,1,false", f"b,{BEFORE},{AFTER},5,r1,2,false"
    )
    result = run()
    assert [r["n"] for r in result.corrected.to_pylist()] == [1, 0]
    rows = [f for f in result.findings.to_pylist() if f["feature"] == "n"]
    assert [(r["prediction_id"], r["status"]) for r in rows] == [
        (1, "confirmed"),
        (2, "confirmed"),
    ]
    assert kinds(result) == ["future_correction", "future_correction"]


# -- boundaries, windows and ties -----------------------------------------------------------


@pytest.mark.parametrize(("boundary", "count"), [("inclusive", 1), ("exclusive", 0)])
def test_record_exactly_at_prediction_time(workspace, run, boundary, count):
    workspace.config["audit"] = {"boundary": boundary}
    workspace.set_events(f"a,{EXACT},{EXACT},5")
    assert corrected(run())["n"] == count


def test_one_microsecond_after_the_prediction_is_too_late(workspace, run):
    workspace.set_events(f"a,{EXACT},2024-01-10T12:00:00.000001Z,5")
    result = run()
    assert corrected(result)["n"] == 0
    assert result.evidence.to_pylist()[0]["lead_seconds"] == pytest.approx(1e-6)


@pytest.mark.parametrize(("boundary", "count"), [("inclusive", 1), ("exclusive", 2)])
def test_window_is_half_open(workspace, run, boundary, count):
    """Inclusive windows are (T - w, T]; exclusive ones are [T - w, T)."""
    workspace.config["audit"] = {"boundary": boundary}
    workspace.config["features"] = [
        {"name": "n", "source": "events", "agg": "count", "window": "24h"}
    ]
    workspace.set_events(
        "a,2024-01-09T12:00:00Z,2024-01-09T12:00:00Z,1",
        "a,2024-01-09T12:00:01Z,2024-01-09T12:00:01Z,1",
    )
    assert corrected(run())["n"] == count


def test_equal_event_times_use_tie_breakers_then_arrival(workspace, run):
    header = "user,happened,arrived,amount,seq"
    rows = [f"a,{BEFORE},2024-01-09T02:00:00Z,1,1", f"a,{BEFORE},2024-01-09T01:00:00Z,2,2"]
    workspace.set_events(*rows, header=header)
    assert corrected(run())["latest"] == 1  # arrived later
    workspace.events["tie_breakers"] = ["seq"]
    assert corrected(run())["latest"] == 2  # highest sequence


def test_records_without_an_id_lose_ties_in_any_input_order(workspace, run):
    workspace.events["record_id"] = "rid"
    rows = [f"a,{BEFORE},{BEFORE},1,", f"a,{BEFORE},{BEFORE},2,r1"]
    for order in (rows, rows[::-1]):
        workspace.set_events(*order, header="user,happened,arrived,amount,rid")
        assert corrected(run())["latest"] == 2


def test_duplicate_rows_are_reported_and_collapse_with_a_record_id(workspace, run):
    row = f"a,{BEFORE},{BEFORE},5,r1"
    workspace.set_events(row, row, header="user,happened,arrived,amount,rid")
    result = run()
    assert corrected(result)["n"] == 2
    assert result.summary["data_issues"][0]["code"] == "duplicate_rows"
    workspace.events["record_id"] = "rid"
    result = run()
    assert corrected(result)["n"] == 1
    assert result.summary["data_issues"][0]["code"] == "duplicate_versions"


# -- missing data and provenance ------------------------------------------------------------


def test_predictions_without_records_get_missing_values_and_defaults(workspace, run):
    workspace.config["features"].append(
        {"name": "filled", "source": "events", "agg": "max", "column": "amount", "default": -1}
    )
    workspace.set_events(f"someone_else,{BEFORE},{BEFORE},5")
    result = run()
    row = corrected(result)
    assert (row["n"], row["total"], row["latest"], row["filled"]) == (0, None, None, -1)
    assert result.passed


def test_missing_values_are_kept_by_last_unless_skipped(workspace, run):
    workspace.config["features"].append(
        {
            "name": "latest_known",
            "source": "events",
            "agg": "last",
            "column": "amount",
            "skip_nulls": True,
        }
    )
    workspace.set_events(f"a,2024-01-08T00:00:00Z,{BEFORE},5", f"a,{BEFORE},{BEFORE},")
    row = corrected(run())
    assert row["latest"] is None
    assert row["latest_known"] == 5


def test_missing_availability_is_unverifiable_not_confirmed(workspace, run):
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{BEFORE},,7")
    result = run()
    assert corrected(result)["n"] == 1
    assert finding(result)["status"] == "unverifiable"
    assert result.confirmed == 0
    codes = [f["code"] for f in result.summary["dataset_findings"]]
    assert "missing_availability_time" in codes


def test_value_explained_by_an_unknown_arrival_is_not_confirmed(workspace, run):
    """A future record also holds the maximum, but the unknown one alone explains the value."""
    workspace.config["features"] = [
        {"name": "n", "source": "events", "agg": "max", "column": "amount"}
    ]
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{BEFORE},,7", f"a,{AFTER},{AFTER},7")
    result = run()
    assert finding(result)["status"] == "unverifiable"
    assert sorted(kinds(result)) == ["future_event", "unknown_availability"]


def test_no_availability_column_still_confirms_future_events(workspace, run):
    del workspace.events["available_time"]
    workspace.set_events(f"a,{BEFORE},x,5")
    assert finding(run())["status"] == "unverifiable"
    workspace.set_events(f"a,{AFTER},x,5")
    assert finding(run())["status"] == "confirmed"


def test_assumed_delay_yields_suspicion_not_confirmation(workspace, run):
    workspace.events["available_time"] = {"assume_delay": "2d"}
    workspace.set_events(f"a,{BEFORE},x,5")
    result = run()
    assert corrected(result)["n"] == 0
    row = finding(result)
    assert (row["status"], row["reason"]) == ("suspicious", "assumed_availability")


def test_multiple_entities_and_composite_keys_do_not_mix(workspace, run):
    workspace.write(
        "predictions.csv",
        f"id,user,shop,at\n1,a,x,{EXACT}\n2,a,y,{EXACT}\n3,b,x,{EXACT}\n",
    )
    workspace.events["entity"] = {"user": "who", "shop": "place"}
    workspace.set_events(
        f"a,x,{BEFORE},{BEFORE},1",
        f"a,y,{BEFORE},{BEFORE},10",
        f"b,x,{BEFORE},{BEFORE},100",
        f"b,x,{AFTER},{AFTER},1000",
        header="who,place,happened,arrived,amount",
    )
    result = run()
    assert [r["total"] for r in result.corrected.to_pylist()] == [1, 10, 100]
    assert {f["prediction_id"] for f in result.findings.to_pylist()} == {3}


def test_filters_apply_before_aggregation(workspace, run):
    workspace.config["features"] = [
        {
            "name": "n",
            "source": "events",
            "agg": "count",
            "where": [
                {"column": "amount", "op": "ge", "value": 2},
                {"column": "amount", "op": "in", "value": [1, 2]},
            ],
        }
    ]
    workspace.set_events(*(f"a,{BEFORE},{BEFORE},{x}" for x in (1, 2, 3)))
    assert corrected(run())["n"] == 1


# -- timestamps -----------------------------------------------------------------------------


def test_offsets_and_named_timezones_are_normalized(workspace, run):
    # 12:00Z is 07:00 in New York, so 06:59 local is in time and 07:01 local is not.
    workspace.events["timezone"] = "America/New_York"
    workspace.set_events(
        "a,2024-01-10 06:59,2024-01-10 06:59,1",
        "a,2024-01-10 07:01,2024-01-10 07:01,2",
        "a,2024-01-10T13:30:00+02:00,2024-01-10T13:30:00+0200,4",
        "a,2024-01-10T14:30:00+02:00,2024-01-10T14:30:00+02,8",
    )
    assert corrected(run())["total"] == 5


@pytest.mark.parametrize("bad", ["not a date", "2024-02-30", "2024-01-09T25:00:00Z", "infinity"])
def test_invalid_timestamps_stop_the_audit_with_the_row(workspace, run, bad):
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{bad},{BEFORE},7")
    with pytest.raises(DataError, match=r"1 invalid timestamp.*'happened'.*row 2"):
        run()


def test_quarantine_excludes_and_reports_invalid_timestamps(workspace, run):
    workspace.config["audit"] = {"on_invalid_timestamp": "quarantine"}
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,oops,{BEFORE},7", f"a,{BEFORE},oops,9")
    result = run()
    assert corrected(result)["total"] == 5
    codes = {i["code"]: i["count"] for i in result.summary["data_issues"]}
    assert codes == {"invalid_event_time": 1, "invalid_available_time": 1}
    assert finding(result)["status"] == "unverifiable"


def test_invalid_prediction_time_is_always_an_error(workspace, run):
    workspace.config["audit"] = {"on_invalid_timestamp": "quarantine"}
    workspace.write("predictions.csv", "id,user,at\n1,a,soon\n")
    workspace.set_events(f"a,{BEFORE},{BEFORE},5")
    with pytest.raises(DataError, match="no valid prediction time"):
        run()


# -- observed features ----------------------------------------------------------------------


@pytest.fixture
def observed(workspace):
    workspace.config["observed"] = {"path": "observed.csv", "id": "id"}
    workspace.set_events(
        f"a,{BEFORE},{BEFORE},5", f"a,{BEFORE},{AFTER},7", f"a,{AFTER},{AFTER},100"
    )
    return lambda row: workspace.write("observed.csv", f"id,n,total,latest\n{row}\n")


def test_correct_observed_features_are_clean(run, observed):
    observed("1,1,5,5")
    result = run()
    assert result.findings.num_rows == 0
    assert result.passed


def test_observed_values_are_traced_to_the_reading_that_explains_them(run, observed):
    observed("1,2,112,42")
    result = run()
    assert finding(result, "n")["matched_reading"] == "event_time"
    assert finding(result, "total")["matched_reading"] == "full"
    assert sorted(kinds(result, "total")) == ["future_event", "late_arrival"]
    odd = finding(result, "latest")
    assert (odd["status"], odd["reason"]) == ("suspicious", "unexplained_mismatch")


def test_missing_observation_is_unverifiable(run, observed):
    observed("2,1,5,5")
    result = run()
    assert finding(result)["reason"] == "missing_observation"
    assert result.summary["dataset_findings"][0]["code"] == "unknown_prediction"


def test_undeclared_observed_columns_are_reported(workspace, run, observed):
    workspace.write("observed.csv", "id,n,total,latest,mystery\n1,1,5,5,9\n")
    result = run()
    assert [f["code"] for f in result.summary["dataset_findings"]] == ["undeclared_feature"]
    workspace.config["observed"]["ignore"] = ["mystery"]
    assert run().summary["dataset_findings"] == []


def test_observed_text_in_a_numeric_feature_is_an_error(run, observed):
    observed("1,1,lots,5")
    with pytest.raises(DataError, match="'total' holds text"):
        run()


# -- dataset patterns -----------------------------------------------------------------------


def codes(result):
    return {f["code"]: f["status"] for f in result.summary["dataset_findings"]}


def test_suspicious_availability_patterns(workspace, run):
    days = [f"2023-12-{d:02d}T00:00:00Z" for d in range(1, 31)]
    workspace.set_events(*(f"a,{d},{d},1" for d in days))
    assert codes(run()) == {"availability_equals_event": "suspicious"}
    workspace.set_events(*(f"a,{d},2024-01-05T00:00:00Z,1" for d in days))
    assert codes(run()) == {"bulk_availability": "suspicious"}
    workspace.set_events("a,2024-01-02T00:00:00Z,2024-01-01T00:00:00Z,1")
    assert codes(run()) == {"available_before_event": "suspicious"}


def test_label_patterns(workspace, run):
    n = 60
    workspace.write(
        "predictions.csv", "id,user,at\n" + "".join(f"{i},u{i},{EXACT}\n" for i in range(n))
    )
    workspace.set_events(*(f"u{i},{BEFORE},{BEFORE},{i % 2}" for i in range(n)))
    known = [BEFORE if i == 0 else AFTER for i in range(n)]
    workspace.write(
        "labels.csv", "id,y,known\n" + "".join(f"{i},{i % 2},{known[i]}\n" for i in range(n))
    )
    workspace.config["labels"] = {"path": "labels.csv", "id": "id", "column": "y", "time": "known"}
    found = {(f["code"], f["subject"]): f["count"] for f in run().summary["dataset_findings"]}
    assert found[("label_known_before_prediction", "labels")] == 1
    assert ("near_perfect_feature", "feature 'latest'") in found
    assert ("near_perfect_feature", "feature 'n'") not in found


def test_labels_stored_with_predictions_stay_out_of_corrected_features(workspace, run):
    workspace.write("predictions.csv", f"id,user,at,y\n1,a,{EXACT},1\n")
    workspace.config["labels"] = {"path": "predictions.csv", "id": "id", "column": "y"}
    workspace.set_events(f"a,{BEFORE},{BEFORE},5")
    assert run().corrected.column_names == ["id", "user", "at", "n", "total", "latest"]


# -- inputs, schema validation and determinism ----------------------------------------------


def test_parquet_csv_and_in_memory_inputs_agree(workspace, run):
    workspace.set_events(f"a,{BEFORE},{BEFORE},5", f"a,{BEFORE},{AFTER},7")
    from_csv = run()
    table = pa_csv.read_csv(workspace.root / "events.csv")
    pq.write_table(table, workspace.root / "events.parquet")
    workspace.events["path"] = "events.parquet"
    from_parquet = run()
    del workspace.events["path"]
    config = temvian.load_config(workspace.save())
    in_memory = temvian.audit(config, {"events": table})
    assert from_csv.corrected.equals(from_parquet.corrected)
    assert from_csv.findings.equals(from_parquet.findings)
    assert from_csv.findings.equals(in_memory.findings)
    assert isinstance(in_memory.corrected, pa.Table)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["sources"]["events"].update(event_time="hapened"), "Did you mean 'happened'"),
        (lambda c: c["sources"]["events"].update(entity={"id": "user"}), "same type"),
        (lambda c: c["sources"]["events"].update(path="nope.csv"), "file not found"),
        (lambda c: c["sources"]["events"].update(path="temvian.yaml"), "unsupported file type"),
        (lambda c: c["predictions"].update(id="user"), "must be unique"),
        (lambda c: c["features"][1].update(column="user"), "cannot take the sum"),
        (lambda c: c["features"][0].update(name="user"), "already contain feature column"),
        (
            lambda c: c["features"][0].update(where=[{"column": "amount", "value": "x"}]),
            "compares BIGINT column",
        ),
        (
            lambda c: c["sources"]["events"].update(record_id="user", version="user"),
            "must be a number or a timestamp",
        ),
    ],
)
def test_schema_problems_are_explained(workspace, run, change, message):
    workspace.write("predictions.csv", f"id,user,at\n1,a,{EXACT}\n2,a,{EXACT}\n")
    workspace.set_events(f"a,{BEFORE},{BEFORE},5")
    change(workspace.config)
    with pytest.raises(DataError, match=message):
        run()


def test_numeric_timestamps_are_rejected(workspace):
    workspace.set_events()
    events = pa.table({"user": ["a"], "happened": [1704844800], "arrived": [1], "amount": [1]})
    with pytest.raises(DataError, match="Expected a timestamp"):
        temvian.audit(temvian.load_config(workspace.save()), {"events": events})


def test_default_of_the_wrong_type_is_a_config_error(workspace, run):
    workspace.config["features"][2]["default"] = "none"
    workspace.set_events(f"a,{BEFORE},{BEFORE},5")
    with pytest.raises(ConfigError, match="does not match its type"):
        run()


def test_empty_predictions_are_rejected(workspace, run):
    workspace.write("predictions.csv", "id,user,at\n")
    workspace.set_events(f"a,{BEFORE},{BEFORE},5")
    with pytest.raises(DataError, match="no rows"):
        run()


def test_awkward_names_are_quoted(workspace, run, tmp_path):
    odd = tmp_path / "it's [odd] data"
    odd.mkdir()
    workspace.set_events(
        f"a,{BEFORE},{BEFORE},5", header='user,happened,arrived,"am""ou\'nt; DROP"'
    )
    shutil.move(workspace.root / "events.csv", odd / "events.csv")
    workspace.events["path"] = "it's [odd] data/events.csv"
    for feature in workspace.config["features"][1:]:
        feature["column"] = "am\"ou'nt; DROP"
    assert corrected(run())["total"] == 5


def test_exports_are_byte_identical_between_runs(workspace, run, tmp_path):
    rows = [
        f"a,2024-01-0{1 + i % 9}T0{i % 7}:00:00Z,2024-01-{8 + i % 5:02d},{i / 7}" for i in range(80)
    ]
    workspace.set_events(*rows)
    first = run().write(tmp_path / "one")
    second = run().write(tmp_path / "two")
    for name in set(first) - {"run", "report"}:
        assert first[name].read_bytes() == second[name].read_bytes(), name
