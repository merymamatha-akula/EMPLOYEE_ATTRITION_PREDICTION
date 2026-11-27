"""Unit tests for ml.src.preprocessing using synthetic software-test fixtures only."""

import numpy as np
import pandas as pd
import pytest

from ml.src.preprocessing import (
    build_preprocessor,
    get_transformed_feature_names,
    prepare_feature_frame,
    split_features_and_target,
)
from ml.src.schema import validate_dataset


def _synthetic_preprocessing_fixture() -> pd.DataFrame:
    """Create a synthetic fixture with numeric, categorical, boolean, and missing values."""
    rows = 40
    return pd.DataFrame(
        {
            "record_id": [f"ID-{i}" for i in range(rows)],
            "f_num_1": [float(i) if i % 5 != 0 else np.nan for i in range(rows)],
            "f_num_2": [100.0 + i * 2.5 for i in range(rows)],
            "f_cat_1": ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else None) for i in range(rows)],
            "f_bool_1": [i % 2 == 0 for i in range(rows)],
            "target_flag": ["Yes" if i % 4 == 0 else "No" for i in range(rows)],
        }
    )


def test_stratified_split_and_no_leakage() -> None:
    df = _synthetic_preprocessing_fixture()
    report = validate_dataset(df, target_column="target_flag", source_name="prep_fixture")
    split = split_features_and_target(df, report, test_size=0.25, random_state=42)

    assert len(split.X_train) == 30
    assert len(split.X_test) == 10
    assert "record_id" not in split.X_train.columns
    assert "target_flag" not in split.X_train.columns

    # Verify stratified positive proportions match overall 25% positive rate
    assert pytest.approx(float(split.y_train.mean()), abs=0.05) == 0.25
    assert pytest.approx(float(split.y_test.mean()), abs=0.05) == 0.25

    # Verify preprocessing statistics are fitted ONLY on X_train
    preprocessor = build_preprocessor(split.numeric_features, split.categorical_features)
    X_train_t = preprocessor.fit_transform(split.X_train)
    X_test_t = preprocessor.transform(split.X_test)

    assert X_train_t.shape[0] == 30
    assert X_test_t.shape[0] == 10
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()

    # Imputed median in X_train must match X_train's median, not full df's median
    train_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    expected_train_median = float(split.X_train["f_num_1"].median())
    assert pytest.approx(float(train_imputer.statistics_[0]), rel=1e-6) == expected_train_median

    feature_names = get_transformed_feature_names(preprocessor)
    assert len(feature_names) == X_train_t.shape[1]


def test_unseen_category_and_missing_values_handled_safely() -> None:
    df = _synthetic_preprocessing_fixture()
    report = validate_dataset(df, target_column="target_flag")
    split = split_features_and_target(df, report, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor(split.numeric_features, split.categorical_features)
    preprocessor.fit(split.X_train)

    unseen = pd.DataFrame(
        {
            "f_num_1": [np.nan],
            "f_num_2": [50.0],
            "f_cat_1": ["UNSEEN_CATEGORY"],
            "f_bool_1": [True],
        }
    )
    prepared = prepare_feature_frame(unseen, split.numeric_features, split.categorical_features)
    transformed = preprocessor.transform(prepared)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()
