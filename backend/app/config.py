"""Path configuration for Attrition Evidence Lab (AEL) backend."""

from __future__ import annotations

from pathlib import Path

# Repository root (two levels up from this file: backend/app/config.py)
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Default artifact directory; override via AEL_ARTIFACTS_DIR environment variable.
import os as _os

ARTIFACTS_DIR: Path = Path(
    _os.environ.get("AEL_ARTIFACTS_DIR", str(_REPO_ROOT / "ml" / "artifacts"))
)

BUNDLE_PATH: Path = ARTIFACTS_DIR / "model_bundle.joblib"
REPORT_PATH: Path = ARTIFACTS_DIR / "evaluation_report.json"
