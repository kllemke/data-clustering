"""Persistent JSON storage for reproducible clustering runs."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_run(report: dict[str, Any], directory: str | Path = "clustering_runs") -> Path:
    """Write one timestamped JSON file per run; existing run files are never overwritten."""
    output_directory = Path(directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    source = str(report.get("source") or "dataset")
    safe_source = "".join(character if character.isalnum() or character in "-_" else "_" for character in source)
    filename = f"{timestamp}_{safe_source[:60]}.json"

    reproducibility = dict(report.get("reproducibility") or {})
    reproducibility.update({
        "created_at_utc": timestamp,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    })
    report = dict(report)
    report["reproducibility"] = reproducibility

    path = output_directory / filename
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def list_runs(directory: str | Path = "clustering_runs") -> list[Path]:
    output_directory = Path(directory)
    if not output_directory.exists():
        return []
    return sorted(output_directory.glob("*.json"), reverse=True)
