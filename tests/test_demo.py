"""End-to-end checks of the shipment demonstration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import temvian
from temvian.cli import main
from temvian.demo import run_demo
from temvian.demo.generate import generate
from temvian.demo.pipelines import chronological_split
from tests.reference import Record, compute, same

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    return out, run_demo(out, shipments=1500, seed=3)


def test_generator_is_reproducible_and_large_enough():
    first, second = generate(10_000, 7), generate(10_000, 7)
    assert all(first[name].equals(second[name]) for name in first)
    assert first["shipments"].num_rows == 10_000
    assert not generate(100, 1)["scans"].equals(generate(100, 2)["scans"])


def test_generated_history_is_plausible():
    tables = generate(3000, 7)
    for name, event, known in (
        ("scans", "scanned_at", "ingested_at"),
        ("deliveries", "delivered_at", "reported_at"),
        ("weights", "booked_at", "recorded_at"),
    ):
        lag = np.subtract(
            tables[name].column(known).to_numpy(), tables[name].column(event).to_numpy()
        )
        assert (lag >= np.timedelta64(0, "us")).all()
    assert (np.asarray(tables["scans"].column("revision")) == 2).any()
    assert 0.1 < np.asarray(tables["labels"].column("delivered_late")).mean() < 0.5


def test_audit_finds_the_planted_leaks_and_nothing_else(demo):
    _, outcome = demo
    features = {f["name"]: f for f in outcome["result"].summary["features"]}
    assert features["latest_delay_minutes"]["violations"]["future_event"] > 1000
    assert features["lane_late_rate_30d"]["violations"]["late_arrival"] > 0
    assert features["lane_late_rate_30d"]["violations"]["future_event"] == 0
    assert features["weight_kg"]["violations"]["future_correction"] > 0
    assert features["seconds_since_booking"]["confirmed"] == 0
    assert all(f["suspicious"] + f["unverifiable"] == 0 for f in features.values())


def test_corrected_features_match_the_reference_on_shipments(demo):
    out, outcome = demo
    scans = [
        Record(
            i + 1,
            s["shipment_id"],
            s["scanned_at"],
            s["ingested_at"],
            s["delay_minutes"],
            s["scan_id"],
            s["revision"],
        )
        for i, s in enumerate(pq.read_table(out / "data" / "scans.parquet").to_pylist())
    ]
    by_shipment: dict[str, list[Record]] = {}
    for scan in scans:
        by_shipment.setdefault(scan.entity, []).append(scan)
    for row in outcome["result"].corrected.to_pylist():
        history = by_shipment.get(row["shipment_id"], [])
        args = (history, row["shipment_id"], row["predicted_at"])
        assert same(row["latest_delay_minutes"], compute(*args, "last", None, "pit"))
        assert row["scan_count"] == compute(*args, "count", None, "pit")


def test_corrected_features_pass_the_ci_gate(demo, tmp_path):
    """Feeding the corrected table back in as the observed features must come out clean."""
    out, outcome = demo
    names = [f["name"] for f in outcome["result"].summary["features"]]
    table = outcome["result"].corrected.select(["shipment_id", *names])
    result = temvian.audit(temvian.load_config(out / "temvian.yaml"), {"observed": table})
    assert result.findings.num_rows == 0
    assert result.passed


def test_split_is_chronological_and_purges_unknown_outcomes():
    predicted = np.arange(10)
    known = predicted + 3
    train, test = chronological_split(predicted, known)
    assert test.nonzero()[0].tolist() == [7, 8, 9]
    # Rows 4 to 6 were predicted before the cutoff but their outcome was not known by then.
    assert train.nonzero()[0].tolist() == [0, 1, 2, 3]


def test_model_comparison_is_reproducible(demo, tmp_path):
    _, outcome = demo
    again = run_demo(tmp_path, shipments=1500, seed=3)
    assert again["comparison"] == outcome["comparison"]
    assert again["result"].findings.equals(outcome["result"].findings)
    keys = [run["key"] for run in outcome["comparison"]["runs"]]
    assert keys == ["leaky_offline", "leaky_live", "correct"]


def test_bundled_example_fails_the_ci_gate(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "shipments" / "temvian.yaml"
    assert main(["audit", str(example), "-o", str(tmp_path), "--ci"]) == 1


def test_demo_command(tmp_path, capsys):
    assert main(["demo", "-o", str(tmp_path), "--shipments", "10"]) == 2
    assert main(["demo", "-o", str(tmp_path), "--shipments", "600"]) == 0
    assert "Point-in-time-correct pipeline" in capsys.readouterr().out
    models = json.loads((tmp_path / "report" / "models.json").read_text(encoding="utf-8"))
    assert models["split"] == "chronological"
    assert (tmp_path / "report" / "report.html").stat().st_size > 20_000
