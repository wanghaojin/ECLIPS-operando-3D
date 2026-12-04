#!/usr/bin/env python3
"""Closed-loop reconstruction of one or many fields of view: adaptation (step01), forward model of the result
(step_export_artifacts) and height integration (step02)."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config_loader import load_pipeline_config
from lib.paths import SEM_RECON_ROOT
from lib.pretrain.input_sem import SEM_EXTENSIONS, discover_sample_ids, parse_sample_indices
from lib.run_dirs import make_run_dir, write_manifest

# The steps run inside this process (same scripts and arguments as on the command line).
_STEP_MODULES: dict = {}


def _run_script(name: str, extra: list[str]) -> None:
    script = SEM_RECON_ROOT / "scripts" / name
    print(f"[run_pipeline] {name} {' '.join(extra)}", flush=True)
    mod = _STEP_MODULES.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(f"_sem_recon_step_{script.stem}", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _STEP_MODULES[name] = mod
    argv, cwd = sys.argv, os.getcwd()
    sys.argv = [str(script)] + extra
    os.chdir(SEM_RECON_ROOT)
    try:
        mod.main()
    except SystemExit as exc:  # argparse / sys.exit inside a step: fail like a non-zero exit code
        if exc.code not in (None, 0):
            raise RuntimeError(f"{name} exited with code {exc.code}") from exc
    finally:
        sys.argv = argv
        os.chdir(cwd)
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()  # give the step's GPU memory back between steps
        sys.stdout.flush()


def run_one_sample(
    sample_id: int,
    cfg_path: str,
    out_root: Path,
    timestamp: str,
    *,
    data_dir: str,
    assets_dir: str | None = None,
) -> Path:
    run_dir = make_run_dir(sample_id, out_root, timestamp)
    step_args = ["--sample_id", str(sample_id), "--run_dir", str(run_dir)]
    common = step_args + ["--config", cfg_path, "--data_dir", str(data_dir)]
    if assets_dir:
        common += ["--assets_dir", str(assets_dir)]

    _run_script("step01_feedback_adapt.py", common)
    _run_script("step_export_artifacts.py", common)
    _run_script("step02_depth_from_normal.py", step_args)

    manifest: dict = {
        "sample_id": sample_id,
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "config": cfg_path,
        "data_dir": str(data_dir),
        "paths": {
            "00_inputs": str(run_dir / "00_inputs"),
            "01_adapt": str(run_dir / "01_adapt"),
            "02_vft": str(run_dir / "02_vft"),
            "03_bse_calib": str(run_dir / "03_bse_calib"),
            "04_depth": str(run_dir / "04_depth"),
        },
    }
    write_manifest(run_dir, manifest)
    print(f"[run_pipeline] sample {sample_id} -> {run_dir}")
    return run_dir


def resolve_sample_list(args: argparse.Namespace, sem_dir: Path) -> list[int]:
    if args.all_samples:
        ids = discover_sample_ids(sem_dir)
        if not ids:
            raise FileNotFoundError(
                f"No complete 4-angle samples under {sem_dir}. "
                f"Need {{id}}-{{0,90,180,270}} with extension "
                f"{', '.join(SEM_EXTENSIONS)} (e.g. 1-0.jpg). "
                f"Check --data_dir."
            )
        return ids
    if args.sample_indices is not None:
        return parse_sample_indices(args.sample_indices)
    return [int(args.sample_id)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop reconstruction of one or many fields of view.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample_id", type=int, default=None, help="Single sample id")
    g.add_argument(
        "--sample_indices",
        type=str,
        default=None,
        help='Batch: "1,3,5" or range "1-10" or "1:10" (inclusive)',
    )
    g.add_argument(
        "--all_samples",
        action="store_true",
        help="All samples in --data_dir with four channels present",
    )
    ap.add_argument("--config", type=str, default=None, help="pipeline configuration (default config/pipeline.yaml)")
    ap.add_argument("--data_dir", type=str, required=True,
                    help="input folder with {id}-{0,90,180,270} images (grey levels 0-255)")
    ap.add_argument("--output_dir", type=str, required=True, help="output folder; each run writes {id}_{timestamp}/")
    ap.add_argument("--assets_dir", type=str, default=None, help="weight folder (default sem_recon/assets)")
    ap.add_argument(
        "--continue_on_error",
        action="store_true",
        help="Batch only: log failure and continue with next sample",
    )
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config, data_dir=args.data_dir, assets_dir=args.assets_dir)
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sem_dir = Path(cfg["data"]["sem_real_dir"])
    sample_ids = resolve_sample_list(args, sem_dir)
    cfg_path = str(Path(args.config).resolve()) if args.config else str(SEM_RECON_ROOT / "config" / "pipeline.yaml")
    batch_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"[run_pipeline] {len(sample_ids)} sample(s): {sample_ids[:20]}{'...' if len(sample_ids) > 20 else ''}")

    run_dirs: list[dict] = []
    errors: list[dict] = []

    for i, sid in enumerate(sample_ids):
        ts = batch_ts if len(sample_ids) == 1 else f"{batch_ts}_{i:04d}"
        try:
            rd = run_one_sample(
                sid,
                cfg_path,
                out_root,
                ts,
                data_dir=str(sem_dir),
                assets_dir=str(Path(args.assets_dir).resolve()) if args.assets_dir else None,
            )
            run_dirs.append({"sample_id": sid, "run_dir": str(rd)})
        except Exception as e:
            errors.append({"sample_id": sid, "error": str(e)})
            print(f"[run_pipeline] FAILED sample {sid}: {e}")
            if not args.continue_on_error:
                raise

    if len(sample_ids) > 1:
        summary_path = out_root / f"batch_{batch_ts}.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_timestamp": batch_ts,
                    "n_samples": len(sample_ids),
                    "n_ok": len(run_dirs),
                    "n_failed": len(errors),
                    "runs": run_dirs,
                    "errors": errors,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[run_pipeline] batch summary -> {summary_path}")


if __name__ == "__main__":
    main()
