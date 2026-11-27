"""GET /api/health — reports readiness, model state, and SHAP availability."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas import HealthResponse
from backend.app.services import build_health_payload

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health and model readiness")
def health() -> HealthResponse:
    """Return current service status.

    - `status`: `"ready"` once a trained model artifact exists; `"uninitialized"` otherwise.
    - `model_trained`: `false` until a CSV has been uploaded and training completed.
    - Reports SHAP availability without fabricating metrics.
    """
    return HealthResponse(**build_health_payload())
