# Temvian

[![CI](https://github.com/Spartan2516/Temvian/actions/workflows/ci.yml/badge.svg)](https://github.com/Spartan2516/Temvian/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Spartan2516/Temvian)](https://github.com/Spartan2516/Temvian/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Temvian finds machine learning features that used information from the future.** It rebuilds what
your data knew at each prediction time, points to the source rows that leaked, and writes a
corrected dataset. Everything runs on your computer.

**[Explore the live report](https://spartan2516.github.io/Temvian/demo/)** · [Project site](https://spartan2516.github.io/Temvian/) · [How it decides](docs/semantics.md) · [Configuration](docs/configuration.md)

[![Audit report: the leaky model scored 0.92 offline and 0.67 with only the information it would really have](docs/images/overview.png)](https://spartan2516.github.io/Temvian/demo/)

## The problem

A record has two clocks: when something happened, and when your database found out. Training data
is usually built long afterward, when every late upload and correction is already in place. A join
that forgets this gives the model answers it will never have in production. Offline scores look
great, and the live model disappoints.

Temvian checks for three versions of this mistake:

| Violation | Example |
| --- | --- |
| **Future event** | A scan made after the prediction |
| **Late arrival** | A delivery from before the prediction that was uploaded the next day |
| **Future correction** | A weight that was corrected a week later |

## What it costs a model

The demo trains the same classifier twice on 12,000 synthetic shipments. One pipeline uses ordinary
joins, the other uses features rebuilt by Temvian. Both are tested on the 3,600 most recent
shipments.

| Pipeline | ROC AUC | 95% interval | Average precision |
| --- | --- | --- | --- |
| Leaky, as evaluated offline | 0.924 | 0.912 to 0.935 | 0.889 |
| Leaky, given only what was really known | 0.674 | 0.653 to 0.695 | 0.493 |
| Point-in-time correct | 0.708 | 0.691 to 0.726 | 0.519 |

The first row is the number a team would have reported. The second is closer to what it would have
experienced. These are measured results for one synthetic dataset, not a prediction about yours.
The size of the gap depends on how the data was generated.

## Quick start

You need Python 3.11 or newer.

```bash
pip install "temvian[demo] @ https://github.com/Spartan2516/Temvian/releases/download/v0.1.0/temvian-0.1.0-py3-none-any.whl"
temvian demo
```

This generates the shipments, audits the leaky pipeline, trains both models and writes
`temvian-demo/report/report.html`. Leave out `[demo]` if you only want the auditor.

For your own data, run `temvian init` and describe your tables:

```yaml
predictions:
  path: orders.csv
  id: order_id
  time: scored_at

sources:
  payments:
    path: payments.parquet
    entity: [customer_id]
    event_time: paid_at          # when it happened
    available_time: loaded_at    # when you could first read it
    record_id: payment_id        # rows with the same id are corrections

features:
  - name: paid_30d
    source: payments
    agg: sum
    column: amount
    window: 30d

observed:                        # the features your pipeline produced
  path: training_features.csv
  id: order_id
```

```bash
temvian audit temvian.yaml         # writes the report, evidence and corrected features
temvian audit temvian.yaml --ci    # exits with 1 when leakage is confirmed
```

Or from Python:

```python
import temvian

config = temvian.load_config("temvian.yaml")
result = temvian.audit(config, {"observed": training_features})  # Arrow, pandas or Polars
if not result.passed:
    raise RuntimeError(f"{result.confirmed} feature values used future information")

clean = temvian.reconstruct(config)  # only the corrected features
```

See [command line and Python API](docs/usage.md) for every option and output file, and
[examples](examples/README.md) for a dataset you can audit right away.

## Reading the results

![Timeline of the records behind one feature value. Two deliveries happened before the prediction but arrived after it.](docs/images/timeline.png)

Every finding falls into one of three groups:

- **Confirmed**: the value differs from what was known, a leaking calculation reproduces it, and
  specific source rows prove the violation.
- **Suspicious**: something looks wrong, but the evidence does not prove a violation. An example is
  a value that matches no known calculation.
- **Unverifiable**: the data lacks the timestamps needed to decide.

[How Temvian decides what was known](docs/semantics.md) covers boundaries, ties, corrections, time
zones and missing values.

## How it works

```mermaid
flowchart LR
    A[CSV, Parquet or<br/>in-memory tables] --> B[Validate schemas and<br/>normalize time to UTC]
    B --> C[Turn corrections into<br/>validity intervals]
    C --> D[Compute each feature<br/>as known then, and<br/>as leaking joins see it]
    D --> E[Classify differences<br/>and cite source rows]
    E --> F[HTML, JSON, CSV<br/>and CI exit code]
    D --> G[Corrected features]
```

DuckDB does the work inside your Python process. Each record version gets an interval during which
it was the current one, so finding what was known at time `T` becomes a range check in a normal
join. [Architecture](docs/architecture.md) explains the design decisions.

## Benchmarks

Five features on synthetic events, with 5% corrections and two predictions per entity. Median of
three runs, each in a fresh process.

| Source records | Predictions | Rebuild features | Peak memory | Full audit | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 2,000 | 0.08 s | 114 MB | 0.41 s | 130 MB |
| 100,000 | 20,000 | 0.21 s | 170 MB | 1.08 s | 262 MB |
| 1,000,000 | 200,000 | 0.66 s | 547 MB | 5.02 s | 1,184 MB |
| 5,000,000 | 1,000,000 | 2.80 s | 1,791 MB | 21.09 s | 5,978 MB |

Measured on Windows 11 with an Intel Core Ultra 7 265F, 16 GB of memory, Python 3.12 and DuckDB
2.0.1. This dataset leaks heavily, with about 80% of values confirmed, so most of the audit time
goes into collecting evidence. Times exclude writing files. At 10,000 records, all 10,000 rebuilt
values matched the plain Python reference, which took about as long as the engine. DuckDB pays off
on larger data.

Reproduce with `python benchmarks/run_benchmark.py`. The raw numbers are in
[`benchmarks/results.json`](benchmarks/results.json).

## Testing

The engine is checked against a [separate reference implementation](tests/reference.py) written in
plain Python loops. Property-based tests generate random histories with late records, corrections,
retractions, ties and missing values, and require both to agree. They also verify that:

- every confirmed finding cites rows that really were unavailable
- corrected features come out clean when audited again
- shuffling the input or deleting later records changes nothing

CI runs on Linux, Windows and macOS, on Python 3.11 to 3.14, and with the oldest supported
dependencies.

## Limitations

- Temvian detects the temporal patterns described above, for the features you configure. It cannot
  prove that a dataset has no leakage. Target leakage inside a value, duplicates across a split,
  and preprocessing fitted on test data are out of scope.
- It trusts your timestamps. If a backfill overwrote the original arrival times, late data looks
  punctual. Temvian flags some signs of this but cannot recover what was lost.
- Corrections can only be checked if the old versions were kept. A table that is updated in place
  has no history to rebuild.
- Your feature definition has to match your pipeline. If it does not, differences are reported as
  suspicious. In rare cases an unrelated bug can produce exactly the value a leaking join would.
- Features must be expressible as one of nine aggregations over one source. Joins between sources,
  ratios and custom SQL are not supported yet.
- Work grows with the number of prediction and record pairs per entity. Many predictions about one
  very active entity can be slow, and the result has to fit in memory.
- Version 0.1 may still change its configuration format and API.

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), and report
security problems through [SECURITY.md](SECURITY.md).

[MIT License](LICENSE)
