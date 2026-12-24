from __future__ import annotations

import csv
import json
import subprocess
import sys

import pyarrow.parquet as pq
import pytest

import temvian
from temvian.cli import main

LEAKY = ("a,2024-01-09T00:00:00Z,2024-01-11T00:00:00Z,5",)
CLEAN = ("a,2024-01-09T00:00:00Z,2024-01-09T01:00:00Z,5",)


def test_ci_mode_exit_codes(workspace, tmp_path, capsys):
    out = str(tmp_path / "out")
    workspace.set_events(*LEAKY)
    config = str(workspace.save())
    assert main(["audit", config, "-o", out]) == 0
    assert main(["audit", config, "-o", out, "--ci"]) == 1
    captured = capsys.readouterr()
    assert "FAIL max_confirmed: found 3, limit 0" in captured.out
    assert "leakage checks failed" in captured.err
    workspace.set_events(*CLEAN)
    assert main(["audit", config, "-o", out, "--ci"]) == 0


def test_ci_limits_are_configurable(workspace, tmp_path):
    workspace.set_events("a,2024-01-09T00:00:00Z,,5")
    out = str(tmp_path / "out")
    assert main(["audit", str(workspace.save()), "-o", out, "--ci"]) == 0
    workspace.config["checks"] = {"max_unverifiable": 0}
    assert main(["audit", str(workspace.save()), "-o", out, "--ci"]) == 1
    workspace.set_events(*LEAKY)
    workspace.config["checks"] = {"max_confirmed": 3}
    assert main(["audit", str(workspace.save()), "-o", out, "--ci"]) == 0


def test_audit_writes_every_export(workspace, tmp_path):
    workspace.set_events(*LEAKY)
    out = tmp_path / "nested" / "out"
    assert main(["audit", str(workspace.save()), "-o", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {
        "audit.json",
        "findings.csv",
        "evidence.csv",
        "corrected_features.parquet",
        "corrected_features.csv",
        "run.json",
        "report.html",
    }
    summary = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert summary["totals"]["confirmed"] == 3
    assert str(tmp_path) not in (out / "audit.json").read_text(encoding="utf-8")
    with (out / "evidence.csv").open(encoding="utf-8") as handle:
        evidence = list(csv.DictReader(handle))
    assert evidence[0]["available_time"] == "2024-01-11T00:00:00.000000Z"
    assert evidence[0]["source_row"] == "1"


def test_json_output_and_no_html(workspace, tmp_path, capsys):
    workspace.set_events(*CLEAN)
    out = tmp_path / "out"
    assert main(["audit", str(workspace.save()), "-o", str(out), "--json", "--no-html"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert not (out / "report.html").exists()


@pytest.mark.parametrize("suffix", ["parquet", "csv"])
def test_reconstruct(workspace, tmp_path, suffix):
    workspace.set_events(*CLEAN)
    out = tmp_path / f"features.{suffix}"
    assert main(["reconstruct", str(workspace.save()), "-o", str(out)]) == 0
    if suffix == "parquet":
        assert pq.read_table(out).to_pylist()[0]["total"] == 5
    else:
        assert out.read_text(encoding="utf-8").splitlines()[1].endswith("1,5.0,5")


def test_errors_exit_with_two_and_no_traceback(workspace, tmp_path, capsys):
    workspace.set_events(*CLEAN)
    config = str(workspace.save())
    assert main(["reconstruct", config, "-o", str(tmp_path / "x.txt")]) == 2
    assert main(["audit", str(tmp_path / "missing.yaml")]) == 2
    (workspace.root / "events.csv").unlink()
    assert main(["audit", config, "-o", str(tmp_path / "o"), "--ci"]) == 2
    err = capsys.readouterr().err
    assert err.count("temvian: error:") == 3
    assert "file not found" in err


def test_validate_and_init(tmp_path, capsys):
    path = tmp_path / "temvian.yaml"
    assert main(["init", str(path)]) == 0
    assert main(["init", str(path)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["validate", str(path)]) == 0
    path.write_text("version: 2\n", encoding="utf-8")
    assert main(["validate", str(path)]) == 2


def test_module_entry_point_and_usage_errors():
    done = subprocess.run(
        [sys.executable, "-m", "temvian", "--version"], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == f"temvian {temvian.__version__}"
    bad = subprocess.run(
        [sys.executable, "-m", "temvian", "explode"], capture_output=True, text=True, check=False
    )
    assert bad.returncode == 2
    assert "invalid choice" in bad.stderr


def test_report_is_offline_and_escapes_data(workspace, tmp_path):
    attack = "</script><img src=x onerror=alert(1)>"
    workspace.write("predictions.csv", f"id,user,at\n{attack},a,2024-01-10T12:00:00Z\n")
    workspace.set_events(*LEAKY)
    workspace.config["name"] = attack
    out = tmp_path / "out"
    assert main(["audit", str(workspace.save()), "-o", str(out)]) == 0
    html = (out / "report.html").read_text(encoding="utf-8")
    assert attack not in html
    assert "__TEMVIAN_DATA__" not in html
    assert "default-src 'none'" in html
    assert html.count("http") == html.count("http-equiv") + html.count("http://www.w3.org")
