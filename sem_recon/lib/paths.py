"""Path helpers for the sem_recon package.

Code and configurations live in this repository. Paths in the configurations that start with assets/ refer to the
weight folder: sem_recon/assets by default, or the folder given with --assets_dir. Other relative paths are resolved
against sem_recon/. The input folder and the output folder are given on the command line
(scripts/run_pipeline.py --data_dir, --output_dir).
"""
from __future__ import annotations

from pathlib import Path

SEM_RECON_ROOT = Path(__file__).resolve().parents[1]   # <repo>/sem_recon (config/, lib/, scripts/)
REPO_ROOT = SEM_RECON_ROOT.parent                      # <repo>
ASSET_ROOT = SEM_RECON_ROOT / "assets"                 # weight folder (set_asset_root / --assets_dir)


def set_asset_root(path: str | Path) -> None:
    """Use another weight folder for paths starting with assets/."""
    global ASSET_ROOT
    ASSET_ROOT = Path(path).resolve()


def sem_recon_path(*parts: str) -> Path:
    """Path inside the sem_recon code tree."""
    return SEM_RECON_ROOT.joinpath(*parts)


def asset_path(*parts: str) -> Path:
    return ASSET_ROOT.joinpath(*parts)


def resolve_path(p: str | Path, base: Path | None = None) -> Path:
    p = Path(p)
    if p.is_absolute():
        return p.resolve()
    if p.parts and p.parts[0] == "assets":
        return ASSET_ROOT.joinpath(*p.parts[1:]).resolve()
    return ((Path(base) if base is not None else SEM_RECON_ROOT) / p).resolve()


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
