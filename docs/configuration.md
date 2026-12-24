# Configuration reference

Temvian reads one YAML or JSON file. Dataset paths are relative to that file. Unknown keys are
errors, so a misspelled setting cannot silently weaken an audit. Run `temvian validate FILE` to
check a file without reading any data, or `temvian init` to create a commented starter.

Datasets can be `.parquet`, `.csv` or `.tsv`. CSV files need a header row.

```yaml
version: 1
name: Shipment delay features

predictions:
  path: shipments.parquet
  id: shipment_id
  time: predicted_at

sources:
  scans:
    path: scans.parquet
    entity: [shipment_id]
    event_time: scanned_at
    available_time: ingested_at
    record_id: scan_id
    version: revision

features:
  - name: latest_delay_minutes
    source: scans
    agg: last
    column: delay_minutes
  - name: exceptions_7d
    source: scans
    agg: count
    window: 7d
    where:
      - {column: exception, value: true}

observed:
  path: training_features.parquet
  id: shipment_id

checks:
  max_confirmed: 0
```

## `predictions`

One row for each prediction your model makes.

| Key | Required | Meaning |
| --- | --- | --- |
| `path` | yes, unless passed in memory | Dataset file |
| `time` | yes | The moment each prediction is made |
| `id` | for `observed` and `labels` | Unique row id. Defaults to the row number |
| `timezone` | no, `UTC` | IANA time zone for timestamps without an offset |

## `sources.<name>`

A table of historical records.

| Key | Required | Meaning |
| --- | --- | --- |
| `path` | yes, unless passed in memory | Dataset file |
| `entity` | yes | Join columns. Use a list when both tables share the names, or `{prediction_column: source_column}` |
| `event_time` | yes | When the record happened |
| `available_time` | recommended | Column with the time the record could first be read, or `{assume_delay: 2h}` |
| `record_id` | for corrections | Rows with the same id are versions of one record |
| `version` | no | Number or timestamp. The highest version wins |
| `deleted` | no | Boolean column that marks a retraction |
| `tie_breakers` | no | Columns that order records with equal event times. Higher wins |
| `timezone` | no, `UTC` | IANA time zone for timestamps without an offset |

## `features`

| Key | Required | Meaning |
| --- | --- | --- |
| `name` | yes | Column name in the corrected dataset |
| `source` | yes | A name from `sources` |
| `agg` | yes | `last`, `first`, `count`, `count_distinct`, `sum`, `mean`, `min`, `max` or `seconds_since_last` |
| `column` | for most | Source column to aggregate. Optional for `count`, not used by `seconds_since_last` |
| `window` | no | How far to look back, such as `90s`, `30m`, `12h`, `7d` or `2w` |
| `where` | no | List of `{column, op, value}` filters that must all match. `op` is `eq` (default), `ne`, `lt`, `le`, `gt`, `ge` or `in` |
| `default` | no | Replaces a missing result |
| `skip_nulls` | no, `false` | Lets `first` and `last` skip missing values |

## `observed`

The feature values your existing pipeline produced. Leave this section out to audit a calculation
instead (see `audit.baseline`).

| Key | Required | Meaning |
| --- | --- | --- |
| `path` | yes, unless passed in memory | Dataset file |
| `id` | yes | Column that matches `predictions.id` |
| `columns` | no | `{feature name: column name}` where the names differ |
| `ignore` | no | Columns that do not come from the audited sources |

## `labels`

Optional. Used only for the label checks and never joined into corrected features.

| Key | Required | Meaning |
| --- | --- | --- |
| `path` | yes, unless passed in memory | Dataset file |
| `id` | yes | Column that matches `predictions.id` |
| `column` | yes | The target |
| `time` | no | When the label became known |
| `timezone` | no, `UTC` | IANA time zone for timestamps without an offset |

## `audit`

| Key | Default | Meaning |
| --- | --- | --- |
| `baseline` | `full` | Calculation to test when `observed` is absent: `full` or `event_time` |
| `boundary` | `inclusive` | Whether a record stamped exactly at the prediction time counts as known |
| `on_invalid_timestamp` | `error` | `error` or `quarantine` |
| `absolute_tolerance` | `1e-9` | Allowed numeric difference |
| `relative_tolerance` | `1e-9` | Allowed numeric difference, relative to the larger value |
| `max_evidence_per_finding` | `5` | Source records exported for each finding. Totals always count all of them |

## `checks`

Limits used by `temvian audit --ci` and `result.passed`. Each limit counts affected feature values
plus dataset-level observations with that result. `null` turns a check off.

| Key | Default |
| --- | --- |
| `max_confirmed` | `0` |
| `max_suspicious` | `null` |
| `max_unverifiable` | `null` |

## `engine`

| Key | Default | Meaning |
| --- | --- | --- |
| `threads` | all cores | DuckDB worker threads |
| `memory_limit` | DuckDB default | For example `4GB`. DuckDB spills to a temporary folder when it can |
