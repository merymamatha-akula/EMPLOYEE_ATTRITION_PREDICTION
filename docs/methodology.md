# Methodology & Scientific Integrity — Attrition Evidence Lab (AEL)

## Data & Validation Policy

- AEL does **not** ship with fabricated datasets, hardcoded benchmark metrics, or synthetic accuracy claims.
- Users provide a tabular CSV dataset and designate a binary attrition target column (plus optional identifier columns to exclude).
- Columns with constant values or identifier-like semantics (when flagged) are excluded prior to fitting to prevent leakage.

## Synthetic vs. Real Employee Data

- If a synthetic or public benchmark dataset is used, any resulting metrics, feature rankings, or predictions reflect statistical patterns within **that synthetic/benchmark dataset only**.
- Synthetic data must **not** be treated as representative of real employee behavior, HR causality, or organizational attrition risk without domain validation on real historical workforce records.

## Preprocessing & Modeling Strategy

- **Split:** Stratified train/test split (`random_state` fixed for reproducibility) applied *before* fitting transformers.
- **Numeric features:** Median imputation + scaling where appropriate inside `ColumnTransformer`.
- **Categorical features:** Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
- **Models evaluated:**
  - Baseline: `LogisticRegression`
  - Ensemble candidates: `RandomForestClassifier`, `ExtraTreesClassifier`, and `HistGradientBoostingClassifier`
- **Model selection:** Empirical selection via stratified cross-validation (`roc_auc`, `pr_auc`, or `f1`); if the `LogisticRegression` baseline achieves the highest CV score, it is selected rather than forcing an ensemble.
- **Metrics recorded strictly from actual evaluation:** ROC-AUC, PR-AUC (Average Precision), F1, Precision, Recall, confusion matrix, and threshold curve coordinates.
- **Scope boundaries:** No validated fairness audit (note: benchmark datasets such as IBM HR include `Gender`), no post-hoc probability calibration, and no distribution-shift robustness experiments are implemented.

## Explainability

- Global feature importance is computed via held-out permutation importance, which measures predictive sensitivity when a feature is shuffled and does **not** establish causal relationships.
- Local per-prediction explanations use `shap` when available and compatible with the runtime environment; otherwise, AEL falls back to a clearly labeled permutation/contribution method and surfaces the active explainer mode in API responses and UI.
