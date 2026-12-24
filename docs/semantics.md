# How Temvian decides what was known

These rules define the engine's behavior. The independent reference implementation in
[`tests/reference.py`](../tests/reference.py) follows the same rules with plain Python loops, and
property-based tests compare the two.

## Two clocks

Every source record has two timestamps:

- **Event time**: when the thing happened.
- **Availability time**: when your systems could first read the record.

A delivery completed at 09:00 but uploaded at 17:00 has an event time of 09:00 and an availability
time of 17:00. A prediction made at noon could not have used it, even though the delivery had
already happened.

## What counts as known

For a prediction made at time `T`, Temvian looks at each logical record and does the following:

1. Keep the versions with an availability time at or before `T`.
2. Take the highest remaining version. With a `version` column that is the highest version number.
   Without one it is the version that became available last.
3. Drop the record if that version is marked `deleted`, belongs to a different entity, or has an
   event time after `T`.

Step 3 runs after step 2 on purpose. If a correction that arrived in time moves a record to another
entity, the older version must not reappear.

With `boundary: exclusive`, "at or before `T`" becomes "strictly before `T`" for both clocks.

A `window` keeps records with an event time in `(T - window, T]`. With an exclusive boundary the
range is `[T - window, T)`.

## Aggregations

| Name | Result | With no records |
| --- | --- | --- |
| `last`, `first` | Value of the newest or oldest record, even if that value is missing | missing |
| `count` | Number of records, or of non-missing values when `column` is set | 0 |
| `count_distinct` | Number of different non-missing values | 0 |
| `sum`, `mean` | Computed over non-missing values as 64-bit floats | missing |
| `min`, `max` | Computed over non-missing values | missing |
| `seconds_since_last` | Seconds between the newest event and the prediction | missing |

Set `skip_nulls: true` on `first` or `last` to use the nearest record that has a value.
A floating point NaN is treated as missing.

## Deterministic ties

When two records share an event time, `first` and `last` compare, in order: the configured
`tie_breakers`, availability time, version, record id, and finally the values the features use.
Missing values sort first. Records that tie on all of these are interchangeable, so shuffling the
input file never changes a feature. Floating point sums add values in sorted order for the same
reason.

When versions of one record tie, the same idea applies: version, availability time, tie breakers,
event time, deletion flag, values, then entity.

## Timestamps

- Everything is converted to UTC and stored with microsecond precision. Finer digits are cut off.
- A timestamp with an offset is used as written. One without an offset is read in the `timezone`
  configured for that dataset, which defaults to UTC.
- Local times that repeat or do not exist around a daylight saving change are ambiguous. DuckDB's
  time zone library picks one reading. Store offsets if that hour matters to you.
- Text that cannot be parsed stops the audit and names the rows. With
  `on_invalid_timestamp: quarantine`, rows without a usable event time are excluded and rows
  without a usable availability time are treated as unknown. Both are listed in the report.
- An invalid prediction time is always an error.

## How leakage is detected

Temvian computes each feature under several readings of the same history:

| Reading | Records it sees |
| --- | --- |
| Point in time | Exactly what was known, using the rules above |
| Event time | The final version of every record that happened by `T`, ignoring when it arrived |
| Full | The final version of every record, including the future |

**With `observed` features**, Temvian takes the value your pipeline produced and compares it with
the point-in-time value. If they differ, it looks for the reading that reproduces your value.

**Without `observed` features**, Temvian compares the reading chosen by `audit.baseline` with the
point-in-time value. This answers "would this calculation leak on this data?"

Numbers are equal when they differ by no more than
`absolute_tolerance + relative_tolerance * max(|a|, |b|)`. Both default to `1e-9`.

## What each result means

| Result | Reason | Meaning |
| --- | --- | --- |
| **confirmed** | `temporal_violation` | The value differs from the point-in-time value, a leaking reading reproduces it, and at least one specific record was provably unavailable. |
| **suspicious** | `latent_exposure` | The baseline read unavailable records, but the value came out the same. Only reported without `observed`. |
| **suspicious** | `unexplained_mismatch` | Your value matches no reading. The feature definition may be wrong, or something else leaks. |
| **suspicious** | `assumed_availability` | The violation depends on the delay you told Temvian to assume. |
| **unverifiable** | `unknown_availability` | A missing availability time could explain the difference. |
| **unverifiable** | `missing_observation` | The observed dataset has no row for this prediction. |

Confirmed findings cite their records with one of these violations:

| Violation | Meaning |
| --- | --- |
| `future_event` | The event happened after the prediction. |
| `late_arrival` | The event happened before the prediction but arrived after it. |
| `future_correction` | An earlier version was known, but the version used arrived later. |

A record with no availability time can still be cited as `future_event`, because its event time is
enough to prove the violation.

## Dataset-level observations

Some problems belong to a whole dataset:

| Code | Result | Trigger |
| --- | --- | --- |
| `no_availability_time` | unverifiable | The source has no availability column. |
| `assumed_availability` | unverifiable | Availability comes from `assume_delay`. |
| `missing_availability_time` | unverifiable | Some records have no availability time. |
| `undeclared_feature` | unverifiable | The observed data has a column that no feature describes. |
| `unknown_prediction` | unverifiable | Observed rows match no prediction. |
| `available_before_event` | suspicious | Records were available before they happened. |
| `availability_equals_event` | suspicious | At least 99% of 20 or more records have equal timestamps. |
| `bulk_availability` | suspicious | More than half of 20 or more records share one availability time. |
| `label_known_before_prediction` | suspicious | The outcome was known when the prediction was made. |
| `near_perfect_feature` | suspicious | One feature separates a binary label with ROC AUC of at least 0.98. |

These are prompts for a closer look. Each one can have an innocent explanation.
