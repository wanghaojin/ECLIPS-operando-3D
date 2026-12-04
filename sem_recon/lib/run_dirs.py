"""Output folder of one run: <output_dir>/{sample_id}_{timestamp}/ with one subfolder per step."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from lib.paths import ensure_dir


SUBDIRS = (
    "00_inputs",
    "01_adapt",
    "02_vft",
    "03_bse_calib",
    "04_depth",
)


def make_run_dir(
    sample_id: int | str,
    output_root: str | Path,
    timestamp: str | None = None,
) -> Path:
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ensure_dir(Path(output_root) / f"{sample_id}_{timestamp}")
    for sub in SUBDIRS:
        ensure_dir(run_dir / sub)
    return run_dir


def write_manifest(run_dir: Path, payload: Dict[str, Any]) -> Path:
    path = run_dir / "run_manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path
