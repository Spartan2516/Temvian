# Architecture

```mermaid
flowchart LR
    subgraph Inputs
        P[Predictions]
        S[Source records]
        O[Observed features]
        L[Labels]
    end
    C[Configuration<br/>config.py] --> D
    P --> D
    S --> D
    O --> R
    D[Validate, convert to UTC,<br/>build version intervals<br/>loader.py] --> R
    R[Compute each feature<br/>under every reading<br/>engine.py] --> K
    K[Classify differences<br/>and cite source records<br/>engine.py] --> M
    L --> M
    M[Summary and checks<br/>result.py] --> J[JSON and CSV]
    M --> H[HTML report]
    M --> X[Exit code]
    R --> F[Corrected features]
```

| Module | Responsibility |
| --- | --- |
| `config.py` | Pydantic models. Rejects unknown keys and contradictory rules before any data is read |
| `loader.py` | Opens files, checks schemas, normalizes time and turns corrections into validity intervals |
| `engine.py` | Generates SQL for each feature and reading, then classifies differences |
| `result.py` | Dataset-level observations, summary, checks and exports |
| `report/` | One HTML template with inline CSS and JavaScript |
| `cli.py` | Commands and exit codes |
| `demo/` | Synthetic shipments and the two model pipelines. Not used by the engine |

## Decisions

### Corrections become validity intervals

The direct approach asks, for every prediction and record, "which version was the newest one
available then?" That needs a ranking step per prediction.

Temvian instead computes one extra value per version while loading: the first moment any higher
version became available. A version is current at time `T` when
`available_at <= T < superseded_at`. The question becomes a range test inside an ordinary join,
and an old version that arrives late gets an empty interval without special handling.

### One join evaluates every reading

Point-in-time, event-time and full readings differ only in which rows they accept. Each reading is
a `FILTER` clause on the same join, so an audit does not scan the sources once per reading.

### Findings need evidence

A different value alone does not prove leakage. A finding is only confirmed when a second query
returns specific source rows that were unavailable at the prediction time. Everything else is
reported as suspicious or unverifiable.

### Unknown is its own answer

A missing availability time does not mean "available immediately" or "never available". Temvian
computes a fourth, lenient reading for sources with gaps. When that reading explains the
difference, the result is unverifiable.

### DuckDB runs inside the process

There is no server to operate and nothing leaves the machine. Extension downloads are turned off
when Temvian connects. DuckDB can also spill large joins to disk.

### The report is one file

The HTML file carries its data, styles and code, and its content security policy blocks every
network request. It can be emailed, archived or opened offline. Values from your data are inserted
as text, never as markup.

## Cost

Loading sorts each source once: `O(n log n)`. Reconstruction joins predictions to records by
entity, so its work grows with the number of prediction and record pairs that share an entity. Many
predictions about one very active entity are the expensive case. A `window` on every feature of a
source lets DuckDB discard pairs early, although it still has to compare them.
