"""Leakage-free preprocessing and stratified train/test splitting for AEL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.src.schema import DatasetValidationReport, normalize_binary_target


@dataclass
class SplitDataset:
    """Stratified train/test split plus verified feature schema."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]
    positive_label: object
    negative_label: object


def prepare_feature_frame(
    df: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> pd.DataFrame:
    """Align columns to canonical feature schema and normalize Pandas dtypes for sklearn."""
    expected = list(numeric_features) + list(categorical_features)
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature column(s): {missing_cols}")

    out = pd.DataFrame(index=df.index)
    for col in numeric_features:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    for col in categorical_features:
        series = df[col]
        # Convert nullable/StringDtype/bool values to object with np.nan for missing entries
        # so SimpleImputer and OneHotEncoder behave consistently across Pandas 3.x dtypes.
        values = [np.nan if pd.isna(v) else str(v) for v in series.tolist()]
        out[col] = pd.Series(values, index=df.index, dtype=object)

    return out


def split_features_and_target(
    df: pd.DataFrame,
    report: DatasetValidationReport,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> SplitDataset:
    """Create a stratified train/test split using only validated feature columns."""
    if not report.is_valid:
        raise ValueError(f"Cannot split invalid dataset: {'; '.join(report.errors)}")
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be between 0.05 and 0.5; got {test_size}.")

    y, pos_label, neg_label = normalize_binary_target(
        df[report.target_column], positive_label=report.positive_label
    )
    X = prepare_feature_frame(df, report.numeric_features, report.categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return SplitDataset(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        numeric_features=list(report.numeric_features),
        categorical_features=list(report.categorical_features),
        positive_label=pos_label,
        negative_label=neg_label,
    )


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical features."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        num_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(numeric_features)))

    if categorical_features:
        cat_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, list(categorical_features)))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return output feature names from a fitted ColumnTransformer."""
    return [str(name) for name in preprocessor.get_feature_names_out()]
