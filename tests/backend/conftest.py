"""
conftest.py for backend tests.

Sets AEL_ARTIFACTS_DIR to a session-scoped temp directory BEFORE any backend
module is imported, so config.py picks up the right path at import time.
Individual tests receive a function-scoped sub-directory to stay isolated.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def _session_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a session-level artifact root and set the env var before any import."""
    base = tmp_path_factory.mktemp("ael_artifacts_session")
    os.environ["AEL_ARTIFACTS_DIR"] = str(base)
    # Remove any already-cached backend modules so they re-import with new env var.
    for key in list(sys.modules.keys()):
        if key.startswith("backend."):
            del sys.modules[key]
    return base
