"""Generates an original synthetic shipment history.

Nothing here is copied from a real carrier. A shipment's delay builds up along its route, driven
partly by conditions that are visible early (lane quality, service level, distance) and partly by
later events that nobody can know in advance. That second part is what a leaky pipeline exploits.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

EPOCH = datetime(2024, 1, 1)
DAYS = 180
LATE_AFTER_MINUTES = 240
CARRIERS = ["Northline", "Bluepeak", "Harborway", "Cedar Freight", "Quickspan", "Atlas Loop"]
SERVICES = ["economy", "standard", "express"]
STAGES = ["pickup", "origin_hub", "linehaul", "destination_hub", "out_for_delivery"]
# Share of the planned transit at which each scan happens.
PROGRESS = [0.0, 0.12, 0.45, 0.75, 0.93]
# Predictions are made after the origin hub scan is due and before the linehaul scan.
PREDICT_AT = 0.3


def _moments(hours: np.ndarray) -> pa.Array:
    """Convert hours since the epoch to second-resolution timestamps."""
    seconds = np.rint(hours * 3600).astype("int64")
    base = int((EPOCH - datetime(1970, 1, 1)) / timedelta(seconds=1))
    return pa.array((seconds + base) * 1_000_000, pa.int64()).cast(pa.timestamp("us"))


def generate(shipments: int, seed: int) -> dict[str, Any]:
    """Return the tables ``shipments``, ``scans``, ``deliveries``, ``weights`` and ``labels``."""
    rng = np.random.default_rng(seed)
    n = shipments

    lanes = 20
    carrier = rng.integers(0, len(CARRIERS), n)
    lane = rng.integers(0, lanes, n)
    service = rng.choice(len(SERVICES), n, p=[0.35, 0.45, 0.20])
    distance = np.round(rng.gamma(4.0, 220.0, n) + 80, 1)
    booked = np.sort(rng.uniform(0, DAYS * 24, n))
    transit = 14 + distance / np.array([32.0, 42.0, 60.0])[service] + rng.uniform(0, 6, n)
    picked_up = booked + rng.uniform(1, 12, n)
    predicted = picked_up + PREDICT_AT * transit

    # Lane quality drifts, so a rolling late rate carries real signal.
    quality = rng.normal(0, 0.75, (len(CARRIERS), lanes))
    phase = rng.uniform(0, 2 * np.pi, (len(CARRIERS), lanes))
    season = 0.5 * np.sin(2 * np.pi * picked_up / (60 * 24) + phase[carrier, lane])
    pressure = quality[carrier, lane] + season + np.array([0.25, 0.0, -0.35])[service]

    # Delay accumulates stage by stage. Early stages hint at the outcome but do not decide it.
    steps = np.column_stack(
        [
            rng.gamma(1.2, 12.0, n) * np.exp(0.35 * pressure),
            rng.gamma(1.2, 18.0, n) * np.exp(0.45 * pressure),
            rng.gamma(0.8, 45.0, n) * np.exp(0.50 * pressure),
            rng.gamma(0.7, 45.0, n) * np.exp(0.40 * pressure),
            rng.gamma(0.7, 25.0, n) * np.exp(0.30 * pressure),
        ]
    )
    disrupted = rng.random((n, 5)) < np.array([0.01, 0.03, 0.06, 0.05, 0.03]) * np.exp(
        0.4 * pressure
    ).reshape(-1, 1)
    steps += disrupted * rng.gamma(2.0, 70.0, (n, 5))
    delay = np.cumsum(steps, axis=1)
    # The last mile happens after the final scan, so even leaked scans do not settle the outcome.
    last_mile = rng.gamma(0.7, 50.0, n) * np.exp(0.30 * pressure)
    last_mile += (rng.random(n) < 0.06) * rng.gamma(2.0, 70.0, n)
    final_delay = delay[:, -1] + last_mile
    delivered = picked_up + transit + final_delay / 60 + rng.uniform(0.2, 1.5, n)
    late = final_delay > LATE_AFTER_MINUTES

    ids = np.array([f"SHP-{i + 1:06d}" for i in range(n)])
    names = np.array(CARRIERS)[carrier]
    lane_names = np.array([f"L{i + 1:02d}" for i in range(lanes)])[lane]

    # Carrier scans. Most arrive within minutes, but offline scanners upload hours later.
    stage = np.tile(np.arange(5), n)
    owner: np.ndarray = np.repeat(np.arange(n), 5)
    happened = picked_up[owner] + np.array(PROGRESS)[stage] * transit[owner]
    happened += delay[owner, stage] / 60
    lag = rng.exponential(0.4, 5 * n)
    offline = rng.random(5 * n) < 0.12
    lag += offline * rng.uniform(4, 30, 5 * n)
    reported = np.round(np.maximum(delay[owner, stage] + rng.normal(0, 4, 5 * n), 0), 1)
    scan_ids = np.array([f"SCN-{i + 1:07d}" for i in range(5 * n)])
    # Some scans are first reported wrong and corrected a day or so later.
    wrong = rng.random(5 * n) < 0.06
    first_report = np.where(wrong, np.round(reported * rng.uniform(0.1, 0.6, 5 * n), 1), reported)
    kept = rng.random(5 * n) >= 0.02  # a few scans never happen
    fix = np.flatnonzero(wrong & kept)
    base = np.flatnonzero(kept)
    index = np.concatenate([base, fix])
    revision = np.concatenate([np.ones(len(base), int), np.full(len(fix), 2)])
    ingested = np.concatenate(
        [happened[base] + lag[base], happened[fix] + lag[fix] + rng.uniform(6, 60, len(fix))]
    )
    shown = np.concatenate([first_report[base], reported[fix]])
    order = np.argsort(ingested, kind="stable")
    index, revision, ingested, shown = index[order], revision[order], ingested[order], shown[order]
    scans = pa.table(
        {
            "scan_id": scan_ids[index],
            "revision": revision,
            "shipment_id": ids[owner[index]],
            "stage": np.array(STAGES)[stage[index]],
            "delay_minutes": shown,
            "exception": disrupted[owner[index], stage[index]],
            "scanned_at": _moments(happened[index]),
            "ingested_at": _moments(ingested),
        }
    )

    # Proof of delivery reaches the warehouse in batches, hours to days after the fact.
    reported_at = delivered + rng.gamma(2.0, 14.0, n)
    order = np.argsort(reported_at, kind="stable")
    deliveries = pa.table(
        {
            "shipment_id": ids[order],
            "carrier": names[order],
            "lane": lane_names[order],
            "was_late": late[order],
            "delivered_at": _moments(delivered[order]),
            "reported_at": _moments(reported_at[order]),
        }
    )

    # Declared weight at booking, re-measured for a third of shipments by an invoice audit.
    declared = np.round(rng.gamma(2.5, 60.0, n) + 2, 1)
    audited = np.flatnonzero(rng.random(n) < 0.33)
    measured = np.round(declared[audited] * rng.uniform(1.02, 1.4, len(audited)), 1)
    who = np.concatenate([np.arange(n), audited])
    known = np.concatenate([booked + 0.1, delivered[audited] + rng.uniform(24, 240, len(audited))])
    weight = np.concatenate([declared, measured])
    number = np.concatenate([np.ones(n, int), np.full(len(audited), 2)])
    order = np.argsort(known, kind="stable")
    weights = pa.table(
        {
            "shipment_id": ids[who[order]],
            "revision": number[order],
            "weight_kg": weight[order],
            "booked_at": _moments(booked[who[order]]),
            "recorded_at": _moments(known[order]),
        }
    )

    spine = pa.table(
        {
            "shipment_id": ids,
            "carrier": names,
            "lane": lane_names,
            "service_level": np.array(SERVICES)[service],
            "distance_km": distance,
            "planned_transit_hours": np.round(transit, 2),
            "predicted_at": _moments(predicted),
        }
    )
    labels = pa.table(
        {
            "shipment_id": ids,
            "delivered_late": late.astype("int8"),
            "known_at": _moments(reported_at),
        }
    )
    return {
        "shipments": spine,
        "scans": scans,
        "deliveries": deliveries,
        "weights": weights,
        "labels": labels,
    }


def write_dataset(directory: Path, shipments: int, seed: int, fmt: str = "parquet") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in generate(shipments, seed).items():
        if fmt == "parquet":
            pq.write_table(table, directory / f"{name}.parquet")
        else:
            pa_csv.write_csv(table, directory / f"{name}.csv")
