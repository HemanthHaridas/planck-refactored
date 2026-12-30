"""Strict reader for Planck's --json results records (src/io/results_json.h)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSIONS = (1,)


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON token {token!r} in results file")


def read_results_json(path: str | Path) -> dict[str, Any]:
    """Load and validate a Planck --json results file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Empty JSON file: {p}")
    data = json.loads(text, parse_constant=_reject_nonfinite)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}")
    ver = data.get("schema_version")
    if ver is not None and ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported Planck results schema_version: {ver!r}")
    return data
