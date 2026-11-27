"""Dataset loading, schema validation, and leakage detection for AEL."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


_ID_NAME_PATTERN = re.compile(
    r"^(?:id|index|unnamed:\s*0|(?:emp|employee|staff|worker|user|person|record)_?(?:id|no|num|number))$",
    re.IGNORECASE,
)

_LEAKAGE_NAME_PATTERNS = (
    re.compile(r"(?:termination|exit|resignation|separation|offboarding|churn|attrition).*(?:date|reason|code|status|flag)", re.IGNORECASE),
    re.compile(r"(?:date_of_leaving|last_working_day|leaving_reason|relieving_date|end_date)", re.IGNORECASE),
)

_PREFERRED_POSITIVE_TOKENS = {"yes", "true", "1", "1.0", "left", "attrited", "churned", "terminated"}


@dataclass
class ColumnProfile:
    """Summary metadata for a single dataset column."""

    name: str
    inferred_role: str
    dtype: str
    missing_count: int
    missing_rate: float
    unique_count: int
    sample_values: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class LeakageFinding:
    """Potential identifier or target-leakage warning for a column."""

    column: str
    reason: str
    severity: str


@dataclass
class DatasetValidationReport:
    """Structured validation report for a tabular attrition dataset."""

    source_name: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    target_column: str
    positive_label: Any
    negative_label: Any
    class_distribution: dict[str, int]
    positive_rate: float
    numeric_features: list[str]
    categorical_features: list[str]
    excluded_columns: list[str]
    identifier_candidates: list[str]
    constant_columns: list[str]
    leakage_findings: list[LeakageFinding]
    column_profiles: list[ColumnProfile]
    warnings: list[str]
    errors: list[str]
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file and verify it contains rows and columns."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Dataset path is not a file: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset '{csv_path.name}' is empty.") from exc
    if df.empty or df.shape[1] == 0:
        raise ValueError(f"Dataset '{csv_path.name}' is empty.")
    return df


def _to_native_scalar(value: Any) -> Any:
    """Convert NumPy/Pandas scalar types to standard Python primitives."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def normalize_binary_target(
    series: pd.Series,
    positive_label: Any = None,
) -> tuple[pd.Series, Any, Any]:
    """Map a binary target Series to 0/1 integers and return (y, pos_label, neg_label)."""
    if series.isna().any():
        missing = int(series.isna().sum())
        raise ValueError(f"Target column contains {missing} missing value(s).")

    unique_vals = [_to_native_scalar(v) for v in pd.unique(series)]
    if len(unique_vals) != 2:
        raise ValueError(
            f"Target column must have exactly 2 distinct classes; found {len(unique_vals)}."
        )

    if positive_label is not None:
        matched = [v for v in unique_vals if str(v) == str(positive_label) or v == positive_label]
        if not matched:
            raise ValueError(
                f"Specified positive_label {positive_label!r} not found in target values {unique_vals}."
            )
        pos = matched[0]
    else:
        preferred = [v for v in unique_vals if str(v).strip().lower() in _PREFERRED_POSITIVE_TOKENS]
        if len(preferred) == 1:
            pos = preferred[0]
        else:
            pos = sorted(unique_vals, key=lambda x: str(x))[-1]

    neg = [v for v in unique_vals if v != pos][0]
    mapped = series.map(lambda v: 1 if _to_native_scalar(v) == pos else 0).astype(int)
    return mapped, pos, neg


def _is_numeric_feature(series: pd.Series) -> bool:
    """Return True if a Series should be treated as numeric (excluding booleans)."""
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


def _detect_statistical_leakage(
    series: pd.Series,
    y: pd.Series,
    col_name: str,
) -> LeakageFinding | None:
    """Flag features that show near-deterministic correlation or class purity with target."""
    non_null_mask = series.notna()
    if int(non_null_mask.sum()) < 20:
        return None

    s_clean = series.loc[non_null_mask]
    y_clean = y.loc[non_null_mask]

    if _is_numeric_feature(s_clean):
        if float(s_clean.std(ddof=0)) == 0.0:
            return None
        corr = float(np.corrcoef(s_clean.astype(float), y_clean.astype(float))[0, 1])
        if np.isfinite(corr) and abs(corr) >= 0.98:
            return LeakageFinding(
                column=col_name,
                reason=f"Near-deterministic numeric correlation with target (|r|={abs(corr):.3f}).",
                severity="high",
            )
    else:
        nunique = int(s_clean.nunique())
        if 2 <= nunique <= 10:
            grouped = y_clean.groupby(s_clean.astype(str), observed=True)
            means = grouped.mean()
            counts = grouped.size()
            purities = np.maximum(means, 1.0 - means)
            weighted_purity = float((purities * counts).sum() / len(y_clean))
            if weighted_purity >= 0.98:
                return LeakageFinding(
                    column=col_name,
                    reason=(
                        f"Categorical values separate target classes with {weighted_purity:.1%} purity."
                    ),
                    severity="high",
                )
    return None


def validate_dataset(
    df: pd.DataFrame,
    target_column: str,
    *,
    source_name: str = "dataset",
    positive_label: Any = None,
    exclude_columns: Sequence[str] | None = None,
    auto_exclude_identifiers: bool = True,
    min_rows: int = 10,
) -> DatasetValidationReport:
    """Inspect a DataFrame and produce a validation, schema, and leakage report.

    Constant columns are always excluded and identifier candidates are excluded when
    `auto_exclude_identifiers=True`. Suspected target-leaking columns are surfaced in
    `leakage_findings` for explicit user review and optional exclusion via `exclude_columns`.
    """
    errors: list[str] = []
    warnings: list[str] = []
    leakage_findings: list[LeakageFinding] = []

    row_count = int(df.shape[0])
    column_count = int(df.shape[1])
    duplicate_row_count = int(df.duplicated().sum())

    if duplicate_row_count > 0:
        warnings.append(f"Dataset contains {duplicate_row_count} exact duplicate row(s).")

    if row_count < min_rows:
        errors.append(f"Dataset has {row_count} row(s); at least {min_rows} are required.")

    if target_column not in df.columns:
        errors.append(f"Target column '{target_column}' does not exist in dataset.")
        return DatasetValidationReport(
            source_name=source_name,
            row_count=row_count,
            column_count=column_count,
            duplicate_row_count=duplicate_row_count,
            target_column=target_column,
            positive_label=None,
            negative_label=None,
            class_distribution={},
            positive_rate=0.0,
            numeric_features=[],
            categorical_features=[],
            excluded_columns=list(exclude_columns or []),
            identifier_candidates=[],
            constant_columns=[],
            leakage_findings=[],
            column_profiles=[],
            warnings=warnings,
            errors=errors,
            is_valid=False,
        )

    y_binary: pd.Series | None = None
    pos_label: Any = None
    neg_label: Any = None
    class_distribution: dict[str, int] = {}
    positive_rate = 0.0

    try:
        y_binary, pos_label, neg_label = normalize_binary_target(
            df[target_column], positive_label=positive_label
        )
        raw_counts = df[target_column].value_counts(dropna=False)
        class_distribution = {str(_to_native_scalar(k)): int(v) for k, v in raw_counts.items()}
        positive_rate = float(y_binary.mean())
    except ValueError as exc:
        errors.append(str(exc))

    manual_exclude = set(exclude_columns or [])
    unknown_excludes = sorted(c for c in manual_exclude if c not in df.columns)
    if unknown_excludes:
        warnings.append(f"Ignored unknown exclude_columns: {unknown_excludes}")

    constant_columns: list[str] = []
    identifier_candidates: list[str] = []
    excluded_columns: list[str] = []
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    column_profiles: list[ColumnProfile] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_rate = float(missing_count / row_count) if row_count > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))
        samples = [str(_to_native_scalar(v)) for v in series.dropna().head(3).tolist()]
        col_warnings: list[str] = []

        if missing_rate >= 0.30:
            col_warnings.append(f"High missingness ({missing_rate:.1%}).")

        if col == target_column:
            column_profiles.append(
                ColumnProfile(
                    name=col,
                    inferred_role="target",
                    dtype=str(series.dtype),
                    missing_count=missing_count,
                    missing_rate=missing_rate,
                    unique_count=unique_count,
                    sample_values=samples,
                    warnings=col_warnings,
                )
            )
            continue

        is_constant = unique_count <= 1
        is_name_id = bool(_ID_NAME_PATTERN.match(col.strip()))
        is_unique_string_id = (
            row_count >= 10
            and missing_count == 0
            and unique_count == row_count
            and not _is_numeric_feature(series)
        )
        is_identifier = is_name_id or is_unique_string_id

        if is_constant:
            constant_columns.append(col)
            col_warnings.append("Constant or all-null column excluded.")
        if is_identifier:
            identifier_candidates.append(col)
            col_warnings.append("Likely row/entity identifier.")
            leakage_findings.append(
                LeakageFinding(
                    column=col,
                    reason="Column matches identifier naming or all-unique non-numeric pattern.",
                    severity="medium",
                )
            )

        for pat in _LEAKAGE_NAME_PATTERNS:
            if pat.search(col):
                msg = "Column name suggests post-outcome / target-leaking information."
                col_warnings.append(msg)
                leakage_findings.append(
                    LeakageFinding(column=col, reason=msg, severity="high")
                )
                break

        if y_binary is not None and not is_constant and not is_identifier:
            stat_finding = _detect_statistical_leakage(series, y_binary, col)
            if stat_finding is not None:
                col_warnings.append(stat_finding.reason)
                leakage_findings.append(stat_finding)

        should_exclude = (
            col in manual_exclude
            or is_constant
            or (auto_exclude_identifiers and is_identifier)
        )

        if should_exclude:
            excluded_columns.append(col)
            role = "excluded"
        elif _is_numeric_feature(series):
            numeric_features.append(col)
            role = "numeric"
        else:
            categorical_features.append(col)
            role = "boolean" if pd.api.types.is_bool_dtype(series) else "categorical"

        column_profiles.append(
            ColumnProfile(
                name=col,
                inferred_role=role,
                dtype=str(series.dtype),
                missing_count=missing_count,
                missing_rate=missing_rate,
                unique_count=unique_count,
                sample_values=samples,
                warnings=col_warnings,
            )
        )

    if not numeric_features and not categorical_features:
        errors.append("No usable feature columns remain after exclusions.")

    if y_binary is not None:
        min_class_count = int(y_binary.value_counts().min())
        if min_class_count < 2:
            errors.append(
                f"Minority target class has only {min_class_count} sample(s); need at least 2."
            )
        elif positive_rate < 0.20 or positive_rate > 0.80:
            warnings.append(
                f"Class imbalance detected (positive rate: {positive_rate:.1%})."
            )

    return DatasetValidationReport(
        source_name=source_name,
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_row_count,
        target_column=target_column,
        positive_label=pos_label,
        negative_label=neg_label,
        class_distribution=class_distribution,
        positive_rate=positive_rate,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        excluded_columns=excluded_columns,
        identifier_candidates=identifier_candidates,
        constant_columns=constant_columns,
        leakage_findings=leakage_findings,
        column_profiles=column_profiles,
        warnings=warnings,
        errors=errors,
        is_valid=len(errors) == 0,
    )
