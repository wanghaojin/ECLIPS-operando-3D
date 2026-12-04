"""Load a pipeline configuration (YAML) and resolve its paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from lib.paths import SEM_RECON_ROOT, resolve_path, set_asset_root


def load_pipeline_config(config_path: str | Path | None = None, *, data_dir: str | Path | None = None,
                         assets_dir: str | Path | None = None) -> Dict[str, Any]:
    """Read a pipeline configuration (default config/pipeline.yaml) and resolve its paths.

    data_dir: input folder ({id}-{0,90,180,270} files), stored as cfg["data"]["sem_real_dir"].
    assets_dir: weight folder for the paths that start with assets/ (default sem_recon/assets)."""
    if assets_dir is not None:
        set_asset_root(assets_dir)
    if config_path is None:
        config_path = SEM_RECON_ROOT / "config" / "pipeline.yaml"
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    def _resolve_section(section: Dict[str, Any], keys: tuple[str, ...]) -> None:
        for k in keys:
            if k in section and section[k] is not None:
                section[k] = str(resolve_path(section[k]))

    cfg.setdefault("data", {})
    if data_dir is not None:
        cfg["data"]["sem_real_dir"] = str(Path(data_dir).resolve())
    if "pretrain" in cfg:
        _resolve_section(cfg["pretrain"], ("init_ckpt",))
    if "vft" in cfg:
        _resolve_section(cfg["vft"], ("ckpt", "vsa"))
    if "bse_calib" in cfg:
        _resolve_section(cfg["bse_calib"], ("ckpt_dir",))
    return cfg
