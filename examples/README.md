# Examples

## Shipments

[`shipments/`](shipments) holds a 200-shipment sample of the synthetic demo data as CSV files, plus
the features a leaky pipeline produced from it.

```bash
temvian audit examples/shipments/temvian.yaml -o temvian-report --ci
```

This exits with code 1 because the leakage is real. Open `temvian-report/report.html` to explore it.

| File | Contents |
| --- | --- |
| `shipments.csv` | One prediction per shipment |
| `scans.csv` | Carrier scans, some uploaded late and some corrected later |
| `deliveries.csv` | Past delivery outcomes for each carrier and lane, reported in delayed batches |
| `weights.csv` | Declared weights, a third of them corrected after delivery |
| `leaky_features.csv` | Output of the leaky pipeline |
| `labels.csv` | Whether each shipment was late, and when that became known |

`temvian demo` creates the full 12,000-shipment version and trains both models.

## Python API

[`python_api.py`](python_api.py) audits two small in-memory tables and prints the evidence.
