"""Command line interface.

Exit codes: 0 success, 1 a leakage check failed in CI mode, 2 invalid usage, configuration or data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from temvian.config import AuditConfig, load_config
from temvian.engine import audit, reconstruct
from temvian.errors import ConfigError, TemvianError
from temvian.result import AuditResult, package_version, write_csv

EXIT_OK, EXIT_LEAKAGE, EXIT_ERROR = 0, 1, 2

STARTER = """\
# Temvian audit configuration. Paths are relative to this file.
version: 1
name: My temporal leakage audit

predictions:                    # one row per prediction
  path: predictions.csv
  id: prediction_id
  time: predicted_at            # the moment the model has to answer
  timezone: UTC                 # used for timestamps without an offset

sources:
  events:
    path: events.csv
    entity: [customer_id]       # or {prediction_column: source_column}
    event_time: occurred_at     # when it happened
    available_time: ingested_at # when you could first read it
    # record_id: event_id       # rows sharing an id are corrections of one record
    # version: revision         # the highest version wins

features:
  - name: events_30d
    source: events
    agg: count
    window: 30d
  - name: last_amount
    source: events
    agg: last
    column: amount

# observed:                     # audit the features your pipeline actually produced
#   path: training_features.csv
#   id: prediction_id

checks:                         # limits applied by `temvian audit --ci`
  max_confirmed: 0
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="temvian",
        description="Find temporal data leakage by rebuilding what was known at prediction time.",
    )
    parser.add_argument("--version", action="version", version=f"temvian {package_version()}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = commands.add_parser("audit", help="audit a dataset and write reports")
    run.add_argument("config", type=Path, help="YAML or JSON configuration file")
    run.add_argument(
        "-o", "--out", type=Path, default=Path("temvian-report"), help="output directory"
    )
    run.add_argument(
        "--ci", action="store_true", help="exit with code 1 when a configured check fails"
    )
    run.add_argument("--no-html", action="store_true", help="skip the HTML report")
    run.add_argument(
        "--json", action="store_true", help="print the full summary as JSON instead of text"
    )

    build = commands.add_parser("reconstruct", help="write point-in-time-correct features only")
    build.add_argument("config", type=Path)
    build.add_argument(
        "-o", "--out", type=Path, required=True, help="output file (.parquet or .csv)"
    )

    check = commands.add_parser("validate", help="check a configuration file without reading data")
    check.add_argument("config", type=Path)

    init = commands.add_parser("init", help="write a commented starter configuration")
    init.add_argument("path", type=Path, nargs="?", default=Path("temvian.yaml"))

    demo = commands.add_parser(
        "demo", help="generate shipments, train both pipelines and write the report"
    )
    demo.add_argument("-o", "--out", type=Path, default=Path("temvian-demo"))
    demo.add_argument("--shipments", type=int, default=12_000, help="number of shipments")
    demo.add_argument("--seed", type=int, default=7)
    return parser


def format_summary(result: AuditResult) -> str:
    """A compact plain-text summary for terminals and CI logs."""
    summary = result.summary
    totals = summary["totals"]
    lines = [
        f"{summary['name']} ({summary['audited']})",
        f"  {totals['predictions']:,} predictions x {totals['features']} features",
        "",
        f"  {'feature':<28}{'confirmed':>11}{'suspicious':>12}{'unverifiable':>14}",
    ]
    lines += [
        f"  {f['name']:<28}{f['confirmed']:>11,}{f['suspicious']:>12,}{f['unverifiable']:>14,}"
        for f in summary["features"]
    ]
    lines += [
        "",
        f"  {totals['affected_predictions']:,} of {totals['predictions']:,} predictions used "
        "information that was not available yet",
    ]
    lines += [
        f"  {f['status']}: {f['subject']}: {f['detail']} ({f['count']:,})"
        for f in summary["dataset_findings"]
    ]
    lines += [
        f"  note: {i['dataset']}: {i['count']:,} {i['detail']}" for i in summary["data_issues"]
    ]
    lines.append("")
    for check in summary["checks"]:
        if check["limit"] is not None:
            mark = "PASS" if check["passed"] else "FAIL"
            lines.append(
                f"  {mark} {check['check']}: found {check['found']:,}, limit {check['limit']:,}"
            )
    return "\n".join(lines)


def _audit(args: argparse.Namespace) -> int:
    result = audit(load_config(args.config))
    paths = result.write(args.out, report=not args.no_html)
    if args.json:
        print(json.dumps(result.summary, indent=2))
    else:
        print(format_summary(result))
        print(f"\n  Wrote {len(paths)} files to {args.out}")
    if args.ci and not result.passed:
        print("temvian: leakage checks failed", file=sys.stderr)
        return EXIT_LEAKAGE
    return EXIT_OK


def _reconstruct(args: argparse.Namespace) -> int:
    suffix = args.out.suffix.lower()
    if suffix not in (".parquet", ".csv"):
        raise ConfigError("the output file must end in .parquet or .csv")
    table = reconstruct(load_config(args.config))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        write_csv(table, args.out)
    else:
        import pyarrow.parquet as pq

        pq.write_table(table, args.out)
    print(f"Wrote {table.num_rows:,} rows to {args.out}")
    return EXIT_OK


def _validate(args: argparse.Namespace) -> int:
    config: AuditConfig = load_config(args.config)
    counts = f"{len(config.sources)} source(s), {len(config.features)} feature(s)"
    print(f"{args.config} is valid: {counts}")
    return EXIT_OK


def _init(args: argparse.Namespace) -> int:
    try:
        with args.path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(STARTER)
    except FileExistsError:
        raise ConfigError(f"{args.path} already exists") from None
    print(f"Wrote {args.path}")
    return EXIT_OK


def _demo(args: argparse.Namespace) -> int:
    try:
        from temvian.demo import run_demo
    except ModuleNotFoundError as exc:
        raise ConfigError(
            f"the demo needs {exc.name}; install scikit-learn and numpy, or Temvian's 'demo' extra"
        ) from exc
    if args.shipments < 500:
        raise ConfigError("the demo needs at least 500 shipments to train a model")
    outcome: dict[str, Any] = run_demo(args.out, shipments=args.shipments, seed=args.seed)
    print(format_summary(outcome["result"]))
    print("\n  Late delivery model, evaluated on the most recent shipments")
    print(f"  {'pipeline':<44}{'ROC AUC':>9}{'avg precision':>15}")
    for run in outcome["comparison"]["runs"]:
        metrics = run["metrics"]
        print(f"  {run['name']:<44}{metrics['roc_auc']:>9.3f}{metrics['average_precision']:>15.3f}")
    print(f"\n  Open {outcome['paths']['report']}")
    return EXIT_OK


_COMMANDS = {
    "audit": _audit,
    "reconstruct": _reconstruct,
    "validate": _validate,
    "init": _init,
    "demo": _demo,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except TemvianError as exc:
        print(f"temvian: error: {exc}", file=sys.stderr)
    except BrokenPipeError:
        # The reader closed the pipe. Point stdout elsewhere so shutdown does not complain.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_OK
    except OSError as exc:
        print(f"temvian: error: {exc}", file=sys.stderr)
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
