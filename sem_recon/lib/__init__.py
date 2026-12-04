"""Closed-loop reconstruction library (sem_recon).

The model definitions are imported from the training modules of the repository (VFT/, bse_calib/, pretrain/), so the
repository root is added to the module search path here.
"""
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
