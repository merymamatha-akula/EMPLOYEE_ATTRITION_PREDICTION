"""Backend API tests for Attrition Evidence Lab (AEL).

All ML fixtures are synthetic and labelled accordingly.
Tests verify correct HTTP status codes, response schemas, and error handling using
the actual ML pipeline.  No specific metric values are asserted.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Generator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Per-test artifact isolation
# ---------------------------------------------------------------------------

@pytest.fixture()
def artifact_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """Give each test its own artifact directory and patch the service layer."""
    import backend.app.config as _cfg
    import backend.app.services as _svc

    orig_bundle = _cfg.BUNDLE_PATH
    orig_report = _cfg.REPORT_PATH
    orig_svc_bundle = _svc.BUNDLE_PATH
    orig_svc_report = _svc.REPORT_PATH

    _cfg.BUNDLE_PATH = tmp_path / "model_bundle.joblib"
    _cfg.REPORT_PATH = tmp_path / "evaluation_report.json"
    _svc.BUNDLE_PATH = tmp_path / "model_bundle.joblib"
    _svc.REPORT_PATH = tmp_path / "evaluation_report.json"
    _svc._cached_bundle = None  # type: ignore[attr-defined]

    yield tmp_path

    _svc._cached_bundle = None  # type: ignore[attr-defined]
    _cfg.BUNDLE_PATH = orig_bundle
    _cfg.REPORT_PATH = orig_report
    _svc.BUNDLE_PATH = orig_svc_bundle
    _svc.REPORT_PATH = orig_svc_report


@pytest.fixture()
def client(artifact_dir: Path) -> TestClient:
    """Return a TestClient against the AEL app.

    Uses raise_server_exceptions=True so Python-level errors surface clearly.
    """
    from backend.app.main import app
    # Disable ASGI lifespan to avoid anyio stalls on Windows / Python 3.14.
    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# Synthetic CSV builder (software-test fixture only, not real employee data)
# ---------------------------------------------------------------------------

def _synthetic_csv_bytes(n_rows: int = 80) -> bytes:
    rng = np.random.default_rng(42)
    f_num = rng.normal(0.0, 1.0, n_rows)
    f_cat = np.where(f_num > 0.0, "Alpha", "Beta")
    target = np.where(f_num > 0.3, "Yes", "No")
    df = pd.DataFrame({
        "emp_id": [f"E{i:04d}" for i in range(n_rows)],
        "f_num": f_num,
        "f_cat": f_cat,
        "Attrition": target,
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


def _do_train(client: TestClient) -> None:
    """POST a training request; assert HTTP 200."""
    resp = client.post(
        "/api/models/train",
        data={"target_column": "Attrition", "cv_folds": "3", "selection_metric": "roc_auc"},
        files={"file": ("fixture.csv", _synthetic_csv_bytes(), "text/csv")},
    )
    assert resp.status_code == 200, f"Training failed: {resp.text}"


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_uninitialized_before_training(self, client: TestClient) -> None:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "uninitialized"
        assert body["model_trained"] is False
        assert body["model_name"] is None

    def test_ready_after_training(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["model_trained"] is True
        assert isinstance(body["model_name"], str)
        assert isinstance(body["trained_at"], str)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TestTrain:
    def test_successful_training_returns_evaluation_report(self, client: TestClient) -> None:
        resp = client.post(
            "/api/models/train",
            data={"target_column": "Attrition", "cv_folds": "3"},
            files={"file": ("fixture.csv", _synthetic_csv_bytes(), "text/csv")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "selected_model" in body
        assert len(body["models"]) == 4
        for model in body["models"]:
            assert 0.0 <= model["cv_metrics"]["roc_auc"] <= 1.0
            assert 0.0 <= model["test_metrics"]["roc_auc"] <= 1.0
        assert "disclaimer" in body
        assert "global_feature_importance" in body
        # emp_id must be auto-excluded; it must not appear as a feature
        fi_names = [item["feature"] for item in body["global_feature_importance"]]
        assert "emp_id" not in fi_names

    def test_missing_target_column_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/api/models/train",
            data={"target_column": "nonexistent_column", "cv_folds": "3"},
            files={"file": ("fixture.csv", _synthetic_csv_bytes(), "text/csv")},
        )
        assert resp.status_code == 422

    def test_empty_file_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/api/models/train",
            data={"target_column": "Attrition"},
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert resp.status_code == 422

    def test_invalid_selection_metric_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/api/models/train",
            data={"target_column": "Attrition", "selection_metric": "accuracy"},
            files={"file": ("fixture.csv", _synthetic_csv_bytes(), "text/csv")},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class TestEvaluation:
    def test_uninitialized_returns_trained_false(self, client: TestClient) -> None:
        resp = client.get("/api/models/evaluation")
        assert resp.status_code == 200
        assert resp.json()["trained"] is False

    def test_returns_full_report_after_training(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.get("/api/models/evaluation")
        assert resp.status_code == 200
        body = resp.json()
        assert body["trained"] is True
        assert isinstance(body["selected_model"], str)
        assert isinstance(body["models"], list)
        assert len(body["models"]) == 4


# ---------------------------------------------------------------------------
# Single prediction
# ---------------------------------------------------------------------------

class TestPredictSingle:
    def test_404_before_training(self, client: TestClient) -> None:
        resp = client.post("/api/predict", json={"record": {"f_num": 1.0, "f_cat": "Alpha"}})
        assert resp.status_code == 404

    def test_valid_prediction_returns_probability_and_explanation(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post(
            "/api/predict",
            json={"record": {"f_num": 2.5, "f_cat": "Alpha"}, "include_explanation": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["attrition_probability"] <= 1.0
        assert abs(body["attrition_probability"] + body["retention_probability"] - 1.0) < 1e-5
        assert body["risk_band"] in {"low", "moderate", "high"}
        assert body["explanation"] is not None
        assert isinstance(body["explanation"]["top_contributions"], list)

    def test_missing_feature_column_returns_422(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post("/api/predict", json={"record": {"f_num": 1.0}})  # f_cat missing
        assert resp.status_code == 422

    def test_invalid_numeric_value_returns_422(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post(
            "/api/predict",
            json={"record": {"f_num": "not-a-number", "f_cat": "Alpha"}},
        )
        assert resp.status_code == 422

    def test_null_numeric_handled_by_imputer(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post(
            "/api/predict",
            json={"record": {"f_num": None, "f_cat": "Alpha"}},
        )
        assert resp.status_code == 200
        assert 0.0 <= resp.json()["attrition_probability"] <= 1.0

    def test_unseen_category_handled_gracefully(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post(
            "/api/predict",
            json={"record": {"f_num": 1.0, "f_cat": "NeverSeenBefore"}},
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------

class TestPredictBatch:
    def test_404_before_training(self, client: TestClient) -> None:
        resp = client.post(
            "/api/predict/batch",
            data={"threshold": "0.5"},
            files={"file": ("batch.csv", _synthetic_csv_bytes(), "text/csv")},
        )
        assert resp.status_code == 404

    def test_batch_returns_all_rows(self, client: TestClient) -> None:
        _do_train(client)
        rng = np.random.default_rng(99)
        batch = pd.DataFrame({
            "emp_id": ["E001", "E002", "E003"],
            "f_num": rng.normal(0, 1, 3),
            "f_cat": ["Alpha", "Beta", "Alpha"],
        })
        buf = io.StringIO()
        batch.to_csv(buf, index=False)
        resp = client.post(
            "/api/predict/batch",
            data={"threshold": "0.5", "id_column": "emp_id"},
            files={"file": ("batch.csv", buf.getvalue().encode(), "text/csv")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_records"] == 3
        assert len(body["predictions"]) == 3
        for row in body["predictions"]:
            assert 0.0 <= row["attrition_probability"] <= 1.0
            assert row["risk_band"] in {"low", "moderate", "high"}

    def test_empty_batch_file_returns_422(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post(
            "/api/predict/batch",
            data={"threshold": "0.5"},
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert resp.status_code == 422

    def test_invalid_threshold_returns_422(self, client: TestClient) -> None:
        _do_train(client)
        resp = client.post(
            "/api/predict/batch",
            data={"threshold": "1.5"},
            files={"file": ("batch.csv", _synthetic_csv_bytes(), "text/csv")},
        )
        assert resp.status_code == 422
