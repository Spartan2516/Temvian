# Command line and Python API

## Command line

| Command | What it does |
| --- | --- |
| `temvian audit CONFIG [-o DIR] [--ci] [--no-html] [--json]` | Audits the data and writes every report to `DIR` (default `temvian-report`) |
| `temvian reconstruct CONFIG -o FILE` | Writes only the corrected features, as `.parquet` or `.csv` |
| `temvian validate CONFIG` | Checks a configuration without reading data |
| `temvian init [PATH]` | Writes a commented starter configuration. Never overwrites a file |
| `temvian demo [-o DIR] [--shipments N] [--seed N]` | Runs the shipment demonstration. Needs the `demo` extra |

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | The command finished. With `--ci`, every check also passed |
| 1 | `--ci` was set and at least one check exceeded its limit |
| 2 | Wrong usage, invalid configuration or unreadable data |

Without `--ci`, an audit that finds leakage still exits with 0, so you can explore freely.

### Output files

| File | Contents |
| --- | --- |
| `audit.json` | Summary, per-feature counts, checks, input hashes and the configuration |
| `findings.csv` | One row per affected prediction and feature, with the used and corrected values |
| `evidence.csv` | The source rows behind each finding, with both timestamps |
| `corrected_features.parquet`, `.csv` | Your prediction rows with point-in-time-correct features |
| `report.html` | Interactive report in one file. It makes no network requests |
| `run.json` | Processing time per stage |

Everything except `report.html` and `run.json` is identical between runs on the same inputs and
the same Temvian and DuckDB versions. Reports record file names without their folders.

### GitHub Actions

```yaml
- run: pip install https://github.com/Spartan2516/Temvian/releases/download/v0.1.0/temvian-0.1.0-py3-none-any.whl
- run: temvian audit audits/temvian.yaml -o temvian-report --ci
- uses: actions/upload-artifact@v7
  if: always()
  with:
    name: temvian-report
    path: temvian-report
```

The uploaded report contains values from your data. Check who can download artifacts before you
enable this step in a public repository.

## Python

```python
import temvian

config = temvian.load_config("temvian.yaml")
result = temvian.audit(config)

result.passed  # did every configured check pass?
result.confirmed  # number of confirmed feature values
result.summary["features"]  # counts per feature
result.findings.to_pandas()  # one row per finding (needs pandas)
result.evidence  # PyArrow table of cited source rows
result.write("temvian-report")  # the same files the CLI writes
```

Build training data without running an audit:

```python
features = temvian.reconstruct(config)  # PyArrow table
```

Pass tables that are already in memory. Any PyArrow, pandas or Polars table works, and tables take
the place of paths:

```python
config = temvian.parse_config(
    {
        "predictions": {"id": "order_id", "time": "scored_at"},
        "sources": {
            "payments": {
                "entity": ["customer_id"],
                "event_time": "paid_at",
                "available_time": "loaded_at",
            }
        },
        "features": [
            {
                "name": "paid_30d",
                "source": "payments",
                "agg": "sum",
                "column": "amount",
                "window": "30d",
            }
        ],
    }
)
result = temvian.audit(
    config,
    {
        "predictions": orders,
        "payments": payments,
    },
)
```

The keys are `predictions`, `observed`, `labels` and your source names.

Use it as a guard inside a training job:

```python
if not temvian.audit(config, {"observed": training_features}).passed:
    raise RuntimeError("training features contain temporal leakage")
```

### Errors

| Exception | Raised when |
| --- | --- |
| `temvian.ConfigError` | The configuration is invalid |
| `temvian.DataError` | A dataset is missing, unreadable or does not match the configuration |
| `temvian.TemvianError` | Base class of both |

`result.write(directory, model_comparison=...)` adds a model performance section to the report.
See [`compare_models`](../src/temvian/demo/pipelines.py) for the expected structure.
