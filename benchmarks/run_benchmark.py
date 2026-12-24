"""Measures audit runtime and peak memory at several dataset sizes.

Usage: python benchmarks/run_benchmark.py [--records 10000 100000 1000000] [--repeats 3]

Each run happens in a fresh process so that peak memory belongs to that run alone. The smallest
size is also computed with the pure Python reference from the tests, which checks that both agree
and shows what the simple approach costs.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import duckdb
import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RECORDS_PER_ENTITY = 10
PREDICTIONS_PER_ENTITY = 2
FEATURES = [
    {"name": "last_value", "agg": "last", "column": "value"},
    {"name": "events", "agg": "count"},
    {"name": "total_7d", "agg": "sum", "column": "value", "window": "7d"},
    {"name": "mean_30d", "agg": "mean", "column": "value", "window": "30d"},
    {"name": "max_30d", "agg": "max", "column": "value", "window": "30d"},
]


def make_dataset(directory: Path, records: int, seed: int = 11) -> None:
    """Write events with late arrivals and corrections, plus two predictions per entity."""
    rng = np.random.default_rng(seed)
    entities = max(1, records // RECORDS_PER_ENTITY)
    corrections = records // 20
    originals = records - corrections
    origin = int(np.datetime64("2024-01-01", "us").astype("int64"))
    hour = 3_600_000_000
    entity = rng.integers(0, entities, originals)
    event = rng.integers(0, 90 * 24 * hour, originals)
    arrived = event + (rng.exponential(6, originals) * hour).astype("int64")
    fixed = rng.choice(originals, corrections, replace=False)
    source = np.concatenate([np.arange(originals), fixed])
    moment = pa.timestamp("us")
    available = np.concatenate(
        [arrived, arrived[fixed] + rng.integers(hour, 200 * hour, corrections)]
    )
    pq.write_table(
        pa.table(
            {
                "record_id": source,
                "revision": np.concatenate([np.ones(originals, int), np.full(corrections, 2)]),
                "entity": entity[source],
                "event_time": pa.array(event[source] + origin).cast(moment),
                "available_time": pa.array(available + origin).cast(moment),
                "value": np.round(rng.normal(100, 25, records), 3),
            }
        ),
        directory / "events.parquet",
    )
    count = entities * PREDICTIONS_PER_ENTITY
    pq.write_table(
        pa.table(
            {
                "id": np.arange(count),
                "entity": np.repeat(np.arange(entities), PREDICTIONS_PER_ENTITY),
                "at": pa.array(rng.integers(20 * 24 * hour, 90 * 24 * hour, count) + origin).cast(
                    moment
                ),
            }
        ),
        directory / "predictions.parquet",
    )
    config = {
        "predictions": {"path": "predictions.parquet", "id": "id", "time": "at"},
        "sources": {
            "events": {
                "path": "events.parquet",
                "entity": ["entity"],
                "event_time": "event_time",
                "available_time": "available_time",
                "record_id": "record_id",
                "version": "revision",
            }
        },
        "features": [{"source": "events", **feature} for feature in FEATURES],
    }
    (directory / "temvian.json").write_text(json.dumps(config), encoding="utf-8")


class PeakMemory:
    """Peak resident memory, from the OS where it is tracked and by sampling elsewhere."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self) -> None:
        while not self.done.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def stop(self) -> int:
        self.done.set()
        self.thread.join()
        return max(self.peak, getattr(self.process.memory_info(), "peak_wset", 0))


def worker(directory: Path, mode: str) -> None:
    import temvian

    config = temvian.load_config(directory / "temvian.json")
    memory = PeakMemory()
    start = time.perf_counter()
    if mode == "reconstruct":
        temvian.reconstruct(config)
        confirmed = None
    else:
        confirmed = temvian.audit(config).confirmed
    seconds = time.perf_counter() - start
    print(json.dumps({"seconds": seconds, "peak": memory.stop(), "confirmed": confirmed}))


def measure(directory: Path, mode: str, repeats: int) -> dict:
    runs = []
    for _ in range(repeats):
        done = subprocess.run(
            [sys.executable, __file__, "--worker", str(directory), mode],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        runs.append(json.loads(done.stdout))
    return {
        "median_seconds": round(statistics.median(r["seconds"] for r in runs), 3),
        "min_seconds": round(min(r["seconds"] for r in runs), 3),
        "max_seconds": round(max(r["seconds"] for r in runs), 3),
        "peak_memory_mb": round(max(r["peak"] for r in runs) / 2**20),
        "confirmed": runs[0]["confirmed"],
    }


def run_reference(directory: Path) -> dict:
    """Time the plain Python reference and compare every value with the engine."""
    sys.path.insert(0, str(ROOT))
    import temvian
    from tests.reference import Record, compute, same

    config = temvian.load_config(directory / "temvian.json")
    corrected = temvian.reconstruct(config).to_pylist()
    start = time.perf_counter()
    grouped: dict[int, list[Record]] = {}
    for i, r in enumerate(pq.read_table(directory / "events.parquet").to_pylist()):
        record = Record(
            i + 1, r["entity"], r["event_time"], r["available_time"], r["value"],
            r["record_id"], r["revision"],
        )  # fmt: skip
        grouped.setdefault(record.entity, []).append(record)
    values = [
        [
            compute(grouped.get(p["entity"], []), p["entity"], p["at"], f.agg, f.window, "pit")
            for f in config.features
        ]
        for p in pq.read_table(directory / "predictions.parquet").to_pylist()
    ]
    seconds = time.perf_counter() - start
    mismatches = sum(
        not same(row[f.name], value)
        for row, wanted in zip(corrected, values, strict=True)
        for f, value in zip(config.features, wanted, strict=True)
    )
    return {
        "median_seconds": round(seconds, 3),
        "values_compared": len(values) * len(config.features),
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results.json")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(Path(args.worker[0]), args.worker[1])
        return

    import temvian

    results = []
    for records in args.records:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            make_dataset(directory, records)
            entry = {
                "records": records,
                "predictions": max(1, records // RECORDS_PER_ENTITY) * PREDICTIONS_PER_ENTITY,
                "features": len(FEATURES),
                "reconstruct": measure(directory, "reconstruct", args.repeats),
                "audit": measure(directory, "audit", args.repeats),
            }
            if records == min(args.records):
                entry["reference"] = run_reference(directory)
            results.append(entry)
            print(json.dumps(entry), flush=True)
    report = {
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "processor": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "temvian": temvian.__version__,
        },
        "repeats": args.repeats,
        "results": results,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
