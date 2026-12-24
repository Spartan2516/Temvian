# Changelog

This project follows [Semantic Versioning](https://semver.org). Until 1.0, minor versions may
change the configuration format or the Python API.

## 0.1.0 (2026-12-24)

First release.

- Point-in-time feature reconstruction from CSV, Parquet or in-memory tables, including late
  arrivals, corrections, retractions and composite keys.
- Leakage findings classified as confirmed, suspicious or unverifiable, with source-row evidence.
- Nine aggregations with windows, filters and defaults.
- JSON, CSV and Parquet exports, plus a self-contained interactive HTML report.
- Python API and command line, with a CI mode that fails when leakage exceeds a limit.
- Shipment demonstration that compares a leaky model pipeline with a correct one.
