"""Unit tests for ml.src.predict using synthetic software-test fixtures only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.src.predict import load_model_bundle, predict_batch, predict_single
from ml.src.train import train_and_evaluate


def _synthetic_predict_fixture(n_rows: int = 60) -> pd.DataFrame:
    """Create a synthetic software-test fixture (not real employee data)."""
    rng = np.random.default_rng(123)
    f_num_1 = rng.normal(0.0, 1.0, size=n_rows)
    f_cat_1 = np.where(f_num_1 > 0.0, "High", "Low")
    target = np.where(f_num_1 > 0.3, "Yes", "No")
    return pd.DataFrame(
        {
            "record_id": [f"EMP-{i:03d}" for i in range(n_rows)],
            "f_num_1": f_num_1,
            "f_cat_1": f_cat_1,
            "target_flag": target,
        }
    )


def test_predict_single_and_batch_consistent_schema(tmp_path: Path) -> None:
    df = _synthetic_predict_fixture()
    train_and_evaluate(
        df,
        target_column="target_flag",
        source_name="predict_fixture",
        cv_folds=3,
        artifacts_dir=tmp_path,
    )
    bundle = load_model_bundle(tmp_path / "model_bundle.joblib")

    single = predict_single(
        bundle,
        {"f_num_1": 2.0, "f_cat_1": "High"},
        include_explanation=True,
    )
    assert 0.0 <= single["attrition_probability"] <= 1.0
    assert pytest.approx(single["attrition_probability"] + single["retention_probability"], abs=1e-5) == 1.0
    assert single["risk_band"] in {"low", "moderate", "high"}
    assert "heuristic probability display tiers" in single["risk_band_note"]
    assert single["explanation"] is not None
    assert len(single["explanation"]["top_contributions"]) == 2

    batch_df = pd.DataFrame(
        [
            {"record_id": "R1", "extra_col": "ignored", "f_num_1": 2.5, "f_cat_1": "High"},
            {"record_id": "R2", "extra_col": "ignored", "f_num_1": -2.5, "f_cat_1": "UnseenCat"},
        ]
    )
    batch_out = predict_batch(bundle, batch_df, id_column="record_id")
    assert batch_out["total_records"] == 2
    assert batch_out["predictions"][0]["record_id"] == "R1"
    assert batch_out["predictions"][1]["record_id"] == "R2"
    assert batch_out["predictions"][0]["attrition_probability"] > batch_out["predictions"][1]["attrition_probability"]


def test_predict_preserves_custom_binary_labels(tmp_path: Path) -> None:
    df = _synthetic_predict_fixture()
    df["target_flag"] = np.where(df["target_flag"] == "Yes", "Attrited", "Active")
    train_and_evaluate(
        df,
        target_column="target_flag",
        positive_label="Attrited",
        cv_folds=3,
        artifacts_dir=tmp_path,
    )
    bundle = load_model_bundle(tmp_path / "model_bundle.joblib")
    high = predict_single(bundle, {"f_num_1": 3.0, "f_cat_1": "High"}, include_explanation=False)
    low = predict_single(bundle, {"f_num_1": -3.0, "f_cat_1": "Low"}, include_explanation=False)
    assert high["predicted_label"] == "Attrited"
    assert low["predicted_label"] == "Active"
    assert high["attrition_probability"] > low["attrition_probability"]


def test_predict_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_bundle(tmp_path / "missing.joblib")

    df = _synthetic_predict_fixture()
    train_and_evaluate(df, target_column="target_flag", cv_folds=3, artifacts_dir=tmp_path)
    bundle = load_model_bundle(tmp_path / "model_bundle.joblib")

    with pytest.raises(ValueError, match="missing required feature"):
        predict_single(bundle, {"f_num_1": 1.0})

    with pytest.raises(ValueError, match="expects a numeric value"):
        predict_single(bundle, {"f_num_1": "not-a-number", "f_cat_1": "High"})

    with pytest.raises(ValueError, match="got boolean"):
        predict_single(bundle, {"f_num_1": True, "f_cat_1": "High"})

    with pytest.raises(ValueError, match="scalar categorical value"):
        predict_single(bundle, {"f_num_1": 1.0, "f_cat_1": ["High"]})

    with pytest.raises(ValueError, match="empty"):
        predict_batch(bundle, pd.DataFrame(columns=["f_num_1", "f_cat_1"]))
