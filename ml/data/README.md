# Datasets Directory

Place user-supplied HR attrition CSV datasets here (ignored by Git via `.gitignore`).

## Included Benchmark Dataset

- **File:** `WA_Fn-UseC_-HR-Employee-Attrition.csv` (gitignored; downloaded from `IBM/employee-attrition-aif360` — `data/emp_attrition.csv`)
- **Shape:** 1,470 rows × 35 columns (target column: `Attrition`, values `Yes` / `No`)
- **Provenance & Nature:** **Synthetic benchmark dataset** created by IBM data scientists for exploring HR analytics and testing employee attrition pipelines.
- **Limitation & Scope Disclosure:** Because this dataset is **synthetic**, any model metrics, feature importances, or predictions derived from it reflect statistical patterns in that synthetic benchmark only and must **not** be treated as evidence of real-world employee behavior. Note also that `Gender` is present among the benchmark features and **no validated fairness audit** has been performed.
