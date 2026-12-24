"""The shipment demonstration: synthetic data, a leaky pipeline and a correct one."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from temvian.config import load_config
from temvian.demo.generate import write_dataset
from temvian.demo.pipelines import compare_models, leaky_features
from temvian.engine import audit


def run_demo(out: Path, shipments: int = 12_000, seed: int = 7) -> dict[str, Any]:
    """Generate the data, audit the leaky pipeline, train both models and write the report."""
    data = out / "data"
    write_dataset(data, shipments, seed)
    pq.write_table(leaky_features(data), data / "leaky_features.parquet")
    config_path = out / "temvian.yaml"
    config_path.write_text(
        files("temvian.demo").joinpath("shipments.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    config = load_config(config_path)
    result = audit(config)
    names = [feature.name for feature in config.features]
    comparison = compare_models(data, result.corrected, names, seed)
    report = out / "report"
    paths = result.write(report, model_comparison=comparison)
    paths["models"] = report / "models.json"
    paths["models"].write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return {"result": result, "comparison": comparison, "paths": paths}
