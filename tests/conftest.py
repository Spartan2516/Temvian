from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import HealthCheck, settings

settings.register_profile("default", max_examples=40, deadline=None)
settings.register_profile(
    "thorough", max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


class Workspace:
    """Writes small CSV datasets and a configuration that points at them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.config: dict[str, Any] = {
            "predictions": {"path": "predictions.csv", "id": "id", "time": "at"},
            "sources": {
                "events": {
                    "path": "events.csv",
                    "entity": ["user"],
                    "event_time": "happened",
                    "available_time": "arrived",
                }
            },
            "features": [
                {"name": "n", "source": "events", "agg": "count"},
                {"name": "total", "source": "events", "agg": "sum", "column": "amount"},
                {"name": "latest", "source": "events", "agg": "last", "column": "amount"},
            ],
        }
        self.write("predictions.csv", "id,user,at\n1,a,2024-01-10T12:00:00Z\n")

    @property
    def events(self) -> dict[str, Any]:
        source: dict[str, Any] = self.config["sources"]["events"]
        return source

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def set_events(self, *rows: str, header: str = "user,happened,arrived,amount") -> None:
        self.write("events.csv", "\n".join([header, *rows]) + "\n")

    def save(self) -> Path:
        return self.write("temvian.yaml", yaml.safe_dump(self.config, sort_keys=False))


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


@pytest.fixture
def run(workspace: Workspace) -> Callable[[], Any]:
    import temvian

    return lambda: temvian.audit(temvian.load_config(workspace.save()))
