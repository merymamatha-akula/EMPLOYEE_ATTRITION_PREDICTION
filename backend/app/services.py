"""Application-level service layer: artifact loading, training orchestration, and inference.

This module is the single point of contact between FastAPI routers and the ML layer.
It holds the in-process model bundle cache and owns all error translation.
"""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.config import BUNDLE_PATH, REPORT_PATH
from ml.src.explain import get_shap_status
from ml.src.predict import load_model_bundle, predict_batch, predict_single
from ml.src.train import train_and_evaluate


# ---------------------------------------------------------------------------
# In-process bundle cache (loaded lazily, invalidated after training)
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cached_bundle: dict[str, Any] | None = None


def _invalidate_cache() -> None:
    global _cached_bundle
    with _cache_lock:
        _cached_bundle = None


def get_bundle() -> dict[str, Any] | None:
    """Return the cached model bundle, loading from disk on first access."""
    global _cached_bundle
    with _cache_lock:
        if _cached_bundle is None and BUNDLE_PATH.exists():
            try:
                _cached_bundle = load_model_bundle(BUNDLE_PATH)
            except Exception:
                _cached_bundle = None
        return _cached_bundle


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def build_health_payload() -> dict[str, Any]:
    """Return current service state without fabricating metrics."""
    shap = get_shap_status()
    bundle = get_bundle()

    if bundle is not None:
        return {
            "status": "ready",
            "model_trained": True,
            "model_name": bundle.get("model_name"),
            "trained_at": bundle.get("trained_at"),
            "shap_available": bool(shap["available"]),
            "shap_version": shap.get("version"),
            "artifact_path": str(BUNDLE_PATH),
        }

    return {
        "status": "uninitialized",
        "model_trained": False,
        "model_name": None,
        "trained_at": None,
        "shap_available": bool(shap["available"]),
        "shap_version": shap.get("version"),
        "artifact_path": None,
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_training(
    file_bytes: bytes,
    filename: str,
    *,
    target_column: str,
    positive_label: str | None,
    exclude_columns: list[str],
    auto_exclude_identifiers: bool,
    test_size: float,
    cv_folds: int,
    selection_metric: str,
    class_weight: str,
    random_state: int,
) -> dict[str, Any]:
    """Parse uploaded CSV, run training, persist artifacts, and return evaluation report.

    Raises ValueError for dataset or configuration problems.
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse uploaded file '{filename}': {exc}") from exc

    if df.empty or df.shape[1] == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    report = train_and_evaluate(
        df,
        target_column=target_column,
        source_name=filename,
        positive_label=positive_label if positive_label else None,
        exclude_columns=exclude_columns or None,
        auto_exclude_identifiers=auto_exclude_identifiers,
        test_size=test_size,
        cv_folds=cv_folds,
        selection_metric=selection_metric,
        class_weight=class_weight,
        random_state=random_state,
        artifacts_dir=BUNDLE_PATH.parent,
    )

    _invalidate_cache()
    return report


# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------

def load_evaluation_report() -> dict[str, Any] | None:
    """Read the persisted evaluation_report.json from disk; return None if absent."""
    if not REPORT_PATH.exists():
        return None
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_single_prediction(
    record: dict[str, Any],
    *,
    threshold: float,
    include_explanation: bool,
    top_k_factors: int,
) -> dict[str, Any]:
    """Score a single feature record dict. Raises FileNotFoundError / ValueError."""
    bundle = get_bundle()
    if bundle is None:
        raise FileNotFoundError(
            "No trained model found. Upload a dataset and train a model first."
        )
    return predict_single(
        bundle,
        record,
        threshold=threshold,
        include_explanation=include_explanation,
        top_k_factors=top_k_factors,
    )


def run_batch_prediction(
    file_bytes: bytes,
    filename: str,
    *,
    threshold: float,
    id_column: str | None,
) -> dict[str, Any]:
    """Parse a CSV upload and score all rows. Raises FileNotFoundError / ValueError."""
    bundle = get_bundle()
    if bundle is None:
        raise FileNotFoundError(
            "No trained model found. Upload a dataset and train a model first."
        )

    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse batch CSV '{filename}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Batch file '{filename}' is empty.")

    return predict_batch(bundle, df, threshold=threshold, id_column=id_column or None)
