"""Two pipelines that predict late deliveries from the same raw data.

``leaky_features`` is written the way such bugs usually appear: ordinary warehouse joins that read
the tables as they look today. It does not use the Temvian engine. The correct pipeline takes its
features from Temvian's point-in-time reconstruction. Everything after that is identical.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

STATIC_FEATURES = ["distance_km", "planned_transit_hours"]
TRAIN_SHARE = 0.7


def leaky_features(data: Path) -> Any:
    """Build features from the current state of each table, a common and costly mistake."""
    con = duckdb.connect(config={"autoinstall_known_extensions": "false"})
    try:
        con.execute("SET TimeZone = 'UTC'")
        for name in ("shipments", "scans", "deliveries", "weights"):
            con.read_parquet((data / f"{name}.parquet").as_posix()).create_view(name)
        return con.sql(
            """
            WITH current_scans AS (
                SELECT * FROM scans
                QUALIFY row_number() OVER (PARTITION BY scan_id ORDER BY revision DESC) = 1
            ),
            per_shipment AS (              -- mistake: also reads scans made after the prediction
                SELECT shipment_id,
                       arg_max(delay_minutes, scanned_at) AS latest_delay_minutes,
                       count(*) AS scan_count,
                       count(*) FILTER (exception) AS exception_count
                FROM current_scans GROUP BY shipment_id
            ),
            lanes AS (                     -- mistake: ignores when deliveries were reported
                SELECT s.shipment_id,
                       avg(d.was_late::INTEGER) AS lane_late_rate_30d,
                       count(*) AS lane_deliveries_30d
                FROM shipments s JOIN deliveries d
                  ON d.carrier = s.carrier AND d.lane = s.lane
                 AND d.delivered_at <= s.predicted_at
                 AND d.delivered_at > s.predicted_at - INTERVAL 30 DAY
                GROUP BY s.shipment_id
            ),
            current_weights AS (           -- mistake: uses weights corrected after delivery
                SELECT * FROM weights
                QUALIFY row_number() OVER (PARTITION BY shipment_id ORDER BY revision DESC) = 1
            )
            SELECT s.shipment_id,
                   p.latest_delay_minutes,
                   coalesce(p.scan_count, 0) AS scan_count,
                   coalesce(p.exception_count, 0) AS exception_count,
                   l.lane_late_rate_30d,
                   coalesce(l.lane_deliveries_30d, 0) AS lane_deliveries_30d,
                   w.weight_kg,
                   date_diff('second', w.booked_at, s.predicted_at) AS seconds_since_booking
            FROM shipments s
            LEFT JOIN per_shipment p USING (shipment_id)
            LEFT JOIN lanes l USING (shipment_id)
            LEFT JOIN current_weights w USING (shipment_id)
            ORDER BY s.shipment_id
            """
        ).to_arrow_table()
    finally:
        con.close()


def _matrix(features: Any, spine: Any, names: list[str]) -> np.ndarray:
    """Align features to the spine order and return a float matrix with NaN for missing."""
    position = {key: i for i, key in enumerate(features.column("shipment_id").to_pylist())}
    rows = np.array([position[key] for key in spine.column("shipment_id").to_pylist()])
    columns = [
        features.column(name).cast(pa.float64()).to_numpy(zero_copy_only=False)[rows]
        for name in names
    ]
    columns += [spine.column(name).to_numpy(zero_copy_only=False) for name in STATIC_FEATURES]
    matrix: np.ndarray = np.column_stack(columns)
    return matrix


def _seconds(column: Any) -> np.ndarray:
    values: np.ndarray = column.cast(pa.int64()).to_numpy()
    return values


def chronological_split(predicted: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Train on the past and evaluate on the future.

    Training rows whose label was not yet known when evaluation starts are dropped. Without this,
    the split itself would leak.
    """
    cutoff = np.sort(predicted)[int(len(predicted) * TRAIN_SHARE)]
    test = predicted >= cutoff
    train = ~test & (known < cutoff)
    return train, test


def _score(truth: np.ndarray, probability: np.ndarray, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    resampled = []
    for _ in range(300):
        pick = rng.integers(0, len(truth), len(truth))
        if 0 < truth[pick].sum() < len(pick):
            resampled.append(roc_auc_score(truth[pick], probability[pick]))
    low, high = np.quantile(resampled, [0.025, 0.975])
    return {
        "roc_auc": round(float(roc_auc_score(truth, probability)), 4),
        "roc_auc_low": round(float(low), 4),
        "roc_auc_high": round(float(high), 4),
        "average_precision": round(float(average_precision_score(truth, probability)), 4),
        "brier": round(float(brier_score_loss(truth, probability)), 4),
    }


def compare_models(data: Path, corrected: Any, names: list[str], seed: int) -> dict[str, Any]:
    """Train one model per pipeline and measure both on the same later shipments."""
    spine = pq.read_table(data / "shipments.parquet")
    labels = pq.read_table(data / "labels.parquet")
    if labels.column("shipment_id") != spine.column("shipment_id"):
        raise ValueError("labels and shipments must list the same ids in the same order")
    truth = labels.column("delivered_late").to_numpy()
    train, test = chronological_split(
        _seconds(spine.column("predicted_at")), _seconds(labels.column("known_at"))
    )
    leaky = _matrix(pq.read_table(data / "leaky_features.parquet"), spine, names)
    correct = _matrix(corrected, spine, names)

    def fit(matrix: np.ndarray) -> HistGradientBoostingClassifier:
        model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=seed,
        )  # fmt: skip
        return model.fit(matrix[train], truth[train])

    leaky_model, correct_model = fit(leaky), fit(correct)

    def run(key: str, name: str, model: Any, matrix: np.ndarray, note: str) -> dict[str, Any]:
        probability = model.predict_proba(matrix[test])[:, 1]
        return {
            "key": key,
            "name": name,
            "note": note,
            "metrics": _score(truth[test], probability, seed),
        }

    return {
        "task": "Predict whether a shipment arrives more than 4 hours late",
        "model": "HistGradientBoostingClassifier (scikit-learn), identical settings for all runs",
        "split": "chronological",
        "train_rows": int(train.sum()),
        "purged_rows": int((~train & ~test).sum()),
        "test_rows": int(test.sum()),
        "test_positive_rate": round(float(truth[test].mean()), 4),
        "runs": [
            run(
                "leaky_offline",
                "Leaky pipeline, offline evaluation",
                leaky_model,
                leaky,
                "Trained and evaluated on leaked features. This is the number a team would report.",
            ),
            run(
                "leaky_live",
                "Leaky pipeline, real prediction conditions",
                leaky_model,
                correct,
                "The same model given only what was known at prediction time.",
            ),
            run(
                "correct",
                "Point-in-time-correct pipeline",
                correct_model,
                correct,
                "Trained and evaluated on features rebuilt by Temvian.",
            ),
        ],
    }
