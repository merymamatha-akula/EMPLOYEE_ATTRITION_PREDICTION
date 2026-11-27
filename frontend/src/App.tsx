
import { useEffect, useState, type FormEvent } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type Section =
  | "Overview"
  | "Dataset & Training"
  | "Model Evaluation"
  | "Explainability"
  | "Predictions";

type Metrics = {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
};

type ModelResult = {
  name: string;
  display_name: string;
  is_ensemble: boolean;
  cv_score_for_selection: number;
  cv_metrics: Metrics;
  cv_std: { roc_auc: number; pr_auc: number; f1: number };
  test_metrics: Metrics & {
    confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
    roc_curve: { x: number; y: number }[];
    pr_curve: { x: number; y: number }[];
  };
};
type FeatureMetadata =
  | {
      type: "numeric";
      min: number;
      max: number;
      median: number;
    }
  | {
      type: "categorical";
      categories: string[];
      mode: string;
    };
type TrainReport = {
  trained_at: string;
  source_name: string;
  selected_model: string;
  selected_model_display_name: string;
  selected_model_is_ensemble: boolean;
  split_summary: Record<string, unknown>;
  training_config: Record<string, unknown>;
  feature_schema?: Record<string, FeatureMetadata>;
  global_feature_importance: {
    feature: string;
    importance_mean: number;
    importance_std: number;
  }[];
  global_feature_importance_metadata: Record<string, unknown>;
  models: ModelResult[];
  disclaimer: string;
};

type PredictionResult = {
  model_name: string;
  display_name: string;
  class_weight: string;
  predicted_label: string | number | boolean;
  attrition_probability: number;
  retention_probability: number;
  risk_band: "low" | "moderate" | "high";
  risk_band_note: string;
  threshold: number;
  explanation: {
    method: string;
    shap_available: boolean;
    fallback_reason: string | null;
    interpretation_note: string;
    top_contributions: {
      feature: string;
      value: string | null;
      contribution: number;
      direction: string;
    }[];
  } | null;
};

type BatchResult = {
  model_name: string;
  display_name: string;
  class_weight: string;
  threshold: number;
  risk_band_note: string;
  total_records: number;
  predicted_positive_count: number;
  predicted_positive_rate: number;
  predictions: {
    row_index: number;
    record_id: string | null;
    predicted_label: string | number | boolean;
    attrition_probability: number;
    retention_probability: number;
    risk_band: string;
  }[];
};

type Health = {
  status: string;
  model_trained: boolean;
  model_name: string | null;
  trained_at: string | null;
  shap_available: boolean;
};

const navigation: { label: Section; icon: string }[] = [
  { label: "Overview", icon: "◫" },
  { label: "Dataset & Training", icon: "▤" },
  { label: "Model Evaluation", icon: "▥" },
  { label: "Explainability", icon: "⌁" },
  { label: "Predictions", icon: "◎" },
];

const formatMetric = (value: number | undefined) =>
  typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : "—";

function App() {
  const [activeSection, setActiveSection] = useState<Section>("Overview");
  const [health, setHealth] = useState<Health | null>(null);
  const [connectionError, setConnectionError] = useState(false);
  const [report, setReport] = useState<TrainReport | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [targetColumn, setTargetColumn] = useState("");
  const [positiveLabel, setPositiveLabel] = useState("");
  const [excludeColumns, setExcludeColumns] = useState("");
  const [testSize, setTestSize] = useState("0.2");
  const [cvFolds, setCvFolds] = useState("5");
  const [selectionMetric, setSelectionMetric] = useState("roc_auc");
  const [classWeight, setClassWeight] = useState("balanced");
  const [autoExclude, setAutoExclude] = useState(true);

  const [training, setTraining] = useState(false);
  const [trainingError, setTrainingError] = useState("");
  const [trainingMessage, setTrainingMessage] = useState("");

  const [predictionValues, setPredictionValues] = useState<Record<string, string>>({});
  const [predictionThreshold, setPredictionThreshold] = useState("0.5");
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [predictionError, setPredictionError] = useState("");
  const [predicting, setPredicting] = useState(false);

  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchIdColumn, setBatchIdColumn] = useState("");
  const [batchResult, setBatchResult] = useState<BatchResult | null>(null);
  const [batchError, setBatchError] = useState("");
  const [batchLoading, setBatchLoading] = useState(false);

  useEffect(() => {
    let mounted = true;

    async function loadWorkspace() {
      try {
        const [healthResponse, evaluationResponse] = await Promise.all([
          fetch("/api/health"),
          fetch("/api/models/evaluation"),
        ]);

        if (!healthResponse.ok) throw new Error("Backend unavailable");

        const healthData: Health = await healthResponse.json();

        if (mounted) {
          setHealth(healthData);
          setConnectionError(false);

          if (evaluationResponse.ok) {
            const evaluation = await evaluationResponse.json();
            if (evaluation.trained) {
              setReport(evaluation as TrainReport);
            }
          }
        }
      } catch {
        if (mounted) setConnectionError(true);
      }
    }

    loadWorkspace();
    const interval = window.setInterval(loadWorkspace, 10000);

    return () => {
      mounted = false;
      window.clearInterval(interval);
    };
  }, []);

  async function handleTraining(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setTrainingError("");
    setTrainingMessage("");

    if (!file) {
      setTrainingError("Please select a CSV dataset first.");
      return;
    }

    if (!targetColumn.trim()) {
      setTrainingError("Please enter the target column name.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("target_column", targetColumn.trim());
    if (positiveLabel.trim()) {
  formData.append("positive_label", positiveLabel.trim());
}
    formData.append("exclude_columns", excludeColumns);
    formData.append("auto_exclude_identifiers", String(autoExclude));
    formData.append("test_size", testSize);
    formData.append("cv_folds", cvFolds);
    formData.append("selection_metric", selectionMetric);
    formData.append("class_weight", classWeight);
    formData.append("random_state", "42");

    setTraining(true);
    setTrainingMessage("Validating dataset and training candidate models. Please wait...");

    try {
      const response = await fetch("/api/models/train", {
        method: "POST",
        body: formData,
      });

      const result = await response.json();

      if (!response.ok) {
        const detail = result.detail;
        throw new Error(
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail.map((item: { msg?: string }) => item.msg ?? "Validation error").join("; ")
              : "Training failed. Check your dataset and configuration.",
        );
      }

      const evaluationResponse = await fetch("/api/models/evaluation");

      if (!evaluationResponse.ok) {
        throw new Error("Training succeeded, but evaluation details could not be loaded.");
      }

      const evaluation = await evaluationResponse.json();
      setReport(evaluation as TrainReport);
      setTrainingMessage(
        "Training completed successfully. Results are from the actual uploaded dataset."
      );

      setHealth((previous) =>
        previous
          ? { ...previous, model_trained: true, model_name: result.selected_model }
          : previous,
      );
      setActiveSection("Model Evaluation");
    } catch (error) {
      setTrainingError(
        error instanceof Error ? error.message : "An unexpected training error occurred.",
      );
      setTrainingMessage("");
    } finally {
      setTraining(false);
    }
  }

  useEffect(() => {
    const schema = report?.feature_schema;
    if (!schema) return;

    const defaults: Record<string, string> = {};
    for (const [feature, metadata] of Object.entries(schema)) {
      defaults[feature] =
        metadata.type === "numeric"
          ? String(metadata.median)
          : metadata.mode;
    }
    setPredictionValues(defaults);
  }, [report?.trained_at, report?.feature_schema]);

  async function handleSinglePrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPredictionError("");
    setPredictionResult(null);

    if (!report?.feature_schema) {
      setPredictionError("Train a model before making predictions.");
      return;
    }

    const threshold = Number(predictionThreshold);

    if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) {
      setPredictionError("Threshold must be greater than 0 and less than 1.");
      return;
    }

    const record: Record<string, unknown> = {};

    for (const [feature, metadata] of Object.entries(report.feature_schema)) {
      const raw = predictionValues[feature] ?? "";

      if (metadata.type === "numeric") {
        if (raw.trim() === "") {
          record[feature] = null;
        } else {
          const value = Number(raw);

          if (!Number.isFinite(value)) {
            setPredictionError(`Enter a valid number for ${feature}.`);
            return;
          }

          record[feature] = value;
        }
      } else {
        record[feature] = raw;
      }
    }

    setPredicting(true);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          record,
          threshold,
          include_explanation: true,
          top_k_factors: 8,
        }),
      });

      const result = await response.json();

      if (!response.ok) {
        const detail = result.detail;
        throw new Error(
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail.map((item: { msg?: string }) => item.msg ?? "Validation error").join("; ")
              : "Prediction failed. Check the supplied values.",
        );
      }

      setPredictionResult(result as PredictionResult);
    } catch (error) {
      setPredictionError(
        error instanceof Error ? error.message : "An unexpected prediction error occurred.",
      );
    } finally {
      setPredicting(false);
    }
  }

  async function handleBatchPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBatchError("");
    setBatchResult(null);

    if (!batchFile) {
      setBatchError("Please select a CSV file.");
      return;
    }

    const threshold = Number(predictionThreshold);

    if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) {
      setBatchError("Threshold must be greater than 0 and less than 1.");
      return;
    }

    const formData = new FormData();
    formData.append("file", batchFile);
    formData.append("threshold", String(threshold));
    if (batchIdColumn.trim()) {
      formData.append("id_column", batchIdColumn.trim());
    }

    setBatchLoading(true);

    try {
      const response = await fetch("/api/predict/batch", {
        method: "POST",
        body: formData,
      });

      const result = await response.json();

      if (!response.ok) {
        const detail = result.detail;
        throw new Error(
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail.map((item: { msg?: string }) => item.msg ?? "Validation error").join("; ")
              : "Batch prediction failed. Check your CSV file.",
        );
      }

      setBatchResult(result as BatchResult);
    } catch (error) {
      setBatchError(
        error instanceof Error ? error.message : "An unexpected batch prediction error occurred.",
      );
    } finally {
      setBatchLoading(false);
    }
  }

  const isTrained = report !== null;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">A</div>
          <div>
            <div className="brand-name">AEL</div>
            <div className="brand-caption">ATTRITION EVIDENCE LAB</div>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav className="navigation">
          {navigation.map((item) => (
            <button
              key={item.label}
              className={`nav-item ${activeSection === item.label ? "active" : ""}`}
              onClick={() => setActiveSection(item.label)}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className={`status-dot ${connectionError ? "offline" : "online"}`} />
            <span>{connectionError ? "API disconnected" : "API monitoring"}</span>
          </div>
          <p>Predict responsibly.<br />Explain transparently.<br />Validate rigorously.</p>
          <span className="version">AEL · VERSION 0.1.0</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="breadcrumb">
              WORKSPACE / <span>{activeSection.toUpperCase()}</span>
            </div>
            <h1>{activeSection}</h1>
          </div>
          <div className="topbar-right">
            <span className={`connection-pill ${connectionError ? "disconnected" : ""}`}>
              <span className={`status-dot ${connectionError ? "offline" : "online"}`} />
              {connectionError ? "Backend offline" : "Backend connected"}
            </span>
            <div className="avatar">A</div>
          </div>
        </header>

        {activeSection === "Overview" && (
          <section className="page-content">
            <div className="welcome-row">
              <div>
                <p className="eyebrow">EMPLOYEE ANALYTICS · RESEARCH WORKSPACE</p>
                <h2>Understand attrition.<br /><span>Build evidence, not assumptions.</span></h2>
                <p className="welcome-description">
                  An experimental environment for comparing a Logistic Regression baseline
                  against ensemble classifiers with holdout evaluation and feature-level explainability.
                </p>
              </div>
              <div className="welcome-decoration">
                <div className="decoration-ring ring-one" />
                <div className="decoration-ring ring-two" />
                <div className="decoration-center">AEL</div>
              </div>
            </div>

            <div className="section-heading">
              <div>
                <h3>Workspace overview</h3>
                <p>Live status of your research environment</p>
              </div>
              <span className="live-label"><span className="status-dot online" /> LIVE STATUS</span>
            </div>

            <div className="stats-grid">
              <article className="stat-card">
                <div className="stat-top"><span>Backend status</span><span className="stat-icon">⌘</span></div>
                <div className="stat-value">{connectionError ? "Offline" : health ? "Online" : "Checking"}</div>
                <div className="stat-note">FastAPI service</div>
              </article>
              <article className="stat-card">
                <div className="stat-top"><span>Model status</span><span className="stat-icon">◈</span></div>
                <div className="stat-value">{isTrained ? "Trained" : "Not trained"}</div>
                <div className="stat-note">{report?.selected_model_display_name ?? "No model artifact loaded"}</div>
              </article>
              <article className="stat-card">
                <div className="stat-top"><span>Explainability</span><span className="stat-icon">⌁</span></div>
                <div className="stat-value">{health?.shap_available ? "SHAP ready" : health ? "Fallback" : "Checking"}</div>
                <div className="stat-note">Perturbation explanation available when trained</div>
              </article>
              <article className="stat-card">
                <div className="stat-top"><span>Evaluation</span><span className="stat-icon">▥</span></div>
                <div className="stat-value">{isTrained ? "Available" : "Pending"}</div>
                <div className="stat-note">Holdout test evaluation</div>
              </article>
            </div>

            <div className="content-grid">
              <article className="panel research-panel">
                <div className="panel-heading">
                  <div><h3>Research objective</h3><p>What this platform investigates</p></div>
                  <span className="panel-symbol">✳</span>
                </div>
                <p className="research-question">
                  How do Random Forest, Extra Trees, and HistGradientBoosting compare against
                  a Logistic Regression baseline on stratified cross-validation and untouched
                  holdout attrition data?
                </p>
                <div className="objective-tags">
                  <span>Logistic Regression Baseline</span><span>Ensemble Comparison</span><span>Stratified CV</span><span>Explainability</span>
                </div>
              </article>

              <article className="panel workflow-panel">
                <div className="panel-heading">
                  <div><h3>Research workflow</h3><p>From data to responsible insights</p></div>
                </div>
                <div className="workflow-list">
                  {["Validate dataset", "Train candidate models", "Evaluate holdout performance", "Inspect explanations"].map((step, index) => (
                    <div className="workflow-step" key={step}>
                      <span className="step-number">{String(index + 1).padStart(2, "0")}</span>
                      <span>{step}</span><span className="step-arrow">→</span>
                    </div>
                  ))}
                </div>
              </article>
            </div>

            <div className="notice">
              <span className="notice-icon">ⓘ</span>
              <p><strong>Responsible use &amp; scope disclosure:</strong> Predictions are experimental estimates, not proof that an employee will leave, and must not be used as the sole basis for employment decisions. Benchmark datasets such as the synthetic IBM HR dataset include sensitive attributes (including <code>Gender</code>); no validated fairness audit, probability calibration, or distribution-shift robustness study has been performed.</p>
            </div>
          </section>
        )}

        {activeSection === "Dataset & Training" && (
          <section className="page-content">
            <div className="page-intro">
              <p className="eyebrow">MACHINE LEARNING WORKSPACE</p>
              <h2>Prepare your dataset</h2>
              <p>Upload an attrition dataset and configure the training experiment.</p>
            </div>

            <form className="panel training-form" onSubmit={handleTraining}>
              <div className="form-section-heading">
                <span className="form-step">01</span>
                <div><h3>Dataset source</h3><p>Provide a labeled CSV dataset</p></div>
              </div>

              <label className="field-label">Upload CSV dataset <span>*</span></label>
              <input
                className="file-input"
                type="file"
                accept=".csv,text/csv"
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
              />
              <p className="field-hint">{file ? `Selected: ${file.name} · ${(file.size / 1024).toFixed(1)} KB` : "CSV format only. Your file is processed by the local backend."}</p>

              <div className="form-divider" />
              <div className="form-section-heading">
                <span className="form-step">02</span>
                <div><h3>Target configuration</h3><p>Identify the outcome column</p></div>
              </div>

              <div className="form-grid">
                <div>
                  <label className="field-label">Target column name <span>*</span></label>
                  <input
                    className="text-input"
                    value={targetColumn}
                    onChange={(event) => setTargetColumn(event.target.value)}
                    placeholder="e.g. Attrition"
                    required
                  />
                  <p className="field-hint">Must exactly match a column header in your CSV.</p>
                </div>
                <div>
                  <label className="field-label">Positive class label</label>
                  <input
                    className="text-input"
                    value={positiveLabel}
                    onChange={(event) => setPositiveLabel(event.target.value)}
                    placeholder="e.g. Yes (leave blank to infer)"
                  />
                  <p className="field-hint">The value representing employee attrition.</p>
                </div>
                <div className="full-width">
                  <label className="field-label">Columns to exclude</label>
                  <input
                    className="text-input"
                    value={excludeColumns}
                    onChange={(event) => setExcludeColumns(event.target.value)}
                    placeholder="e.g. EmployeeID, Name"
                  />
                  <p className="field-hint">Optional, comma-separated column names.</p>
                </div>
              </div>

              <label className="check-row">
                <input
                  type="checkbox"
                  checked={autoExclude}
                  onChange={(event) => setAutoExclude(event.target.checked)}
                />
                <span><strong>Automatically exclude likely identifiers</strong><small>Uses backend identifier detection. Review your dataset and exclusions carefully.</small></span>
              </label>

              <div className="form-divider" />
              <div className="form-section-heading">
                <span className="form-step">03</span>
                <div><h3>Training configuration</h3><p>Control the model evaluation experiment</p></div>
              </div>

              <div className="form-grid">
                <div>
                  <label className="field-label">Holdout test size</label>
                  <select className="text-input" value={testSize} onChange={(event) => setTestSize(event.target.value)}>
                    <option value="0.2">20%</option>
                    <option value="0.25">25%</option>
                    <option value="0.3">30%</option>
                    <option value="0.15">15%</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Cross-validation folds</label>
                  <select className="text-input" value={cvFolds} onChange={(event) => setCvFolds(event.target.value)}>
                    <option value="3">3 folds</option>
                    <option value="5">5 folds</option>
                    <option value="10">10 folds</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Model selection metric</label>
                  <select className="text-input" value={selectionMetric} onChange={(event) => setSelectionMetric(event.target.value)}>
                    <option value="roc_auc">ROC-AUC</option>
                    <option value="pr_auc">PR-AUC</option>
                    <option value="f1">F1 Score</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Class weighting</label>
                  <select className="text-input" value={classWeight} onChange={(event) => setClassWeight(event.target.value)}>
                    <option value="balanced">Balanced</option>
                    <option value="none">None</option>
                  </select>
                </div>
              </div>

              {trainingError && <div className="error-message">⚠ {trainingError}</div>}
              {trainingMessage && <div className="success-message">{trainingMessage}</div>}

              <div className="training-actions">
                <p>Training runs dataset validation, cross-validation and final holdout evaluation.</p>
                <button className="primary-button train-button" type="submit" disabled={training || connectionError}>
                  {training ? "Training in progress..." : "Run training experiment →"}
                </button>
              </div>
            </form>

            <div className="notice">
              <span className="notice-icon">ⓘ</span>
              <p><strong>Dataset integrity:</strong> Use data you are authorized to process. Public benchmark results describe that benchmark only. Synthetic datasets can test pipeline behavior but cannot establish real-world employee attrition patterns.</p>
            </div>
          </section>
        )}

        {activeSection === "Model Evaluation" && (
          <section className="page-content">
            <div className="page-intro">
              <p className="eyebrow">EXPERIMENT RESULTS</p>
              <h2>Model evaluation</h2>
              <p>Cross-validation model selection and independent holdout test performance.</p>
            </div>

            {!report ? (
              <div className="panel empty-state">
                <div className="coming-icon">▥</div>
                <h3>No evaluation results yet</h3>
                <p>Upload a dataset and run a training experiment to see real model metrics here.</p>
                <button className="primary-button" onClick={() => setActiveSection("Dataset & Training")}>Go to dataset training</button>
              </div>
            ) : (
              <>
                <div className="panel selected-model-panel">
                  <div>
                    <p className="eyebrow">SELECTED MODEL (BY CV {String(report.training_config?.selection_metric ?? "roc_auc").toUpperCase()})</p>
                    <h2>{report.selected_model_display_name}</h2>
                    <p>
                      Dataset: {report.source_name} · Selected empirically by stratified cross-validation
                      {!report.selected_model_is_ensemble
                        ? " (baseline outperformed ensemble candidates on CV)."
                        : "."}
                    </p>
                  </div>
                  <span className="selected-tag">{report.selected_model_is_ensemble ? "ENSEMBLE MODEL" : "BASELINE MODEL"}</span>
                </div>

                <div className="section-heading">
                  <div><h3>Candidate model comparison</h3><p>All metrics below are calculated from the uploaded dataset.</p></div>
                </div>

                <div className="panel table-panel">
                  <div className="table-scroll">
                    <table className="results-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>CV ROC-AUC</th>
                          <th>Test Accuracy</th>
                          <th>Test Precision</th>
                          <th>Test Recall</th>
                          <th>Test F1</th>
                          <th>Test PR-AUC</th>
                        </tr>
                      </thead>
                      <tbody>
                        {report.models.map((model) => (
                          <tr key={model.name}>
                            <td><strong>{model.display_name}</strong>{model.name === report.selected_model && <small className="selected-row-label">SELECTED</small>}</td>
                            <td>{formatMetric(model.cv_metrics.roc_auc)}</td>
                            <td>{formatMetric(model.test_metrics.accuracy)}</td>
                            <td>{formatMetric(model.test_metrics.precision)}</td>
                            <td>{formatMetric(model.test_metrics.recall)}</td>
                            <td>{formatMetric(model.test_metrics.f1)}</td>
                            <td>{formatMetric(model.test_metrics.pr_auc)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="section-heading">
                  <div><h3>Selected model · Holdout metrics</h3><p>Final test metrics on the untouched holdout split.</p></div>
                </div>

                {(() => {
                  const selected = report.models.find((model) => model.name === report.selected_model);
                  if (!selected) return <p>Selected model metrics are unavailable in this report.</p>;
                  const metrics = selected.test_metrics;
                  return (
                    <>
                      <div className="stats-grid metric-grid">
                        {[
                          ["Accuracy", metrics.accuracy],
                          ["Precision", metrics.precision],
                          ["Recall", metrics.recall],
                          ["F1 Score", metrics.f1],
                          ["ROC-AUC", metrics.roc_auc],
                          ["PR-AUC", metrics.pr_auc],
                        ].map(([label, value]) => (
                          <article className="stat-card" key={String(label)}>
                            <div className="stat-top"><span>{label}</span></div>
                            <div className="stat-value">{formatMetric(Number(value))}</div>
                            <div className="stat-note">Holdout test result</div>
                          </article>
                        ))}
                      </div>

                      <div className="panel confusion-panel">
                        <h3>Confusion matrix</h3>
                        <p>Actual and predicted class counts for the selected model.</p>
                        <div className="confusion-grid">
                          <div><small>TRUE NEGATIVE</small><strong>{metrics.confusion_matrix.tn}</strong></div>
                          <div><small>FALSE POSITIVE</small><strong>{metrics.confusion_matrix.fp}</strong></div>
                          <div><small>FALSE NEGATIVE</small><strong>{metrics.confusion_matrix.fn}</strong></div>
                          <div><small>TRUE POSITIVE</small><strong>{metrics.confusion_matrix.tp}</strong></div>
                        </div>
                      </div>

                      <div className="charts-grid">
                        <div className="panel chart-panel">
                          <h3>Candidate model comparison</h3>
                          <p>CV ROC-AUC vs. holdout ROC-AUC, PR-AUC, and F1 across all models.</p>
                          <div className="chart-box">
                            <ResponsiveContainer width="100%" height={260}>
                              <BarChart
                                data={report.models.map((m) => ({
                                  name: m.display_name.replace(" (Baseline)", ""),
                                  "CV ROC-AUC": Number((m.cv_metrics.roc_auc * 100).toFixed(1)),
                                  "Test ROC-AUC": Number((m.test_metrics.roc_auc * 100).toFixed(1)),
                                  "Test PR-AUC": Number((m.test_metrics.pr_auc * 100).toFixed(1)),
                                  "Test F1": Number((m.test_metrics.f1 * 100).toFixed(1)),
                                }))}
                                margin={{ top: 12, right: 12, left: -12, bottom: 8 }}
                              >
                                <CartesianGrid strokeDasharray="3 3" stroke="#263249" />
                                <XAxis dataKey="name" stroke="#8a9bb3" tick={{ fontSize: 10 }} />
                                <YAxis domain={[0, 100]} stroke="#8a9bb3" tick={{ fontSize: 10 }} unit="%" />
                                <Tooltip
                                  contentStyle={{ background: "#0e1527", border: "1px solid #2b3c58", borderRadius: 8, fontSize: 11 }}
                                />
                                <Legend wrapperStyle={{ fontSize: 10 }} />
                                <Bar dataKey="CV ROC-AUC" fill="#58d6c3" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="Test ROC-AUC" fill="#438cce" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="Test PR-AUC" fill="#e7bf72" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="Test F1" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                        </div>

                        <div className="panel chart-panel">
                          <h3>ROC &amp; Precision-Recall curves ({selected.display_name})</h3>
                          <p>Holdout threshold trade-off curves on the untouched test split.</p>
                          <div className="chart-box">
                            <ResponsiveContainer width="100%" height={260}>
                              <LineChart margin={{ top: 12, right: 12, left: -12, bottom: 8 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#263249" />
                                <XAxis
                                  dataKey="x"
                                  type="number"
                                  domain={[0, 1]}
                                  stroke="#8a9bb3"
                                  tick={{ fontSize: 10 }}
                                />
                                <YAxis
                                  type="number"
                                  domain={[0, 1]}
                                  stroke="#8a9bb3"
                                  tick={{ fontSize: 10 }}
                                />
                                <Tooltip
                                  contentStyle={{ background: "#0e1527", border: "1px solid #2b3c58", borderRadius: 8, fontSize: 11 }}
                                />
                                <Legend wrapperStyle={{ fontSize: 10 }} />
                                <Line
                                  data={metrics.roc_curve}
                                  type="monotone"
                                  dataKey="y"
                                  name="ROC (TPR vs FPR)"
                                  stroke="#58d6c3"
                                  strokeWidth={2}
                                  dot={false}
                                />
                                <Line
                                  data={metrics.pr_curve}
                                  type="monotone"
                                  dataKey="y"
                                  name="PR (Precision vs Recall)"
                                  stroke="#e7bf72"
                                  strokeWidth={2}
                                  dot={false}
                                />
                              </LineChart>
                            </ResponsiveContainer>
                          </div>
                        </div>
                      </div>
                    </>
                  );
                })()}

                <div className="notice">
                  <span className="notice-icon">ⓘ</span>
                  <p><strong>Interpretation:</strong> Cross-validation scores guide model selection. Holdout metrics estimate performance on data not used for model selection. They do not guarantee performance on future workforces.</p>
                </div>
              </>
            )}
          </section>
        )}

        {activeSection === "Explainability" && (
          <section className="page-content">
            <div className="page-intro">
              <p className="eyebrow">MODEL TRANSPARENCY</p>
              <h2>Global feature importance</h2>
              <p>Features associated with model predictions, based on holdout permutation importance.</p>
            </div>
            {!report ? (
              <div className="panel empty-state">
                <h3>No explanation results yet</h3>
                <p>Train a model to calculate feature importance.</p>
                <button className="primary-button" onClick={() => setActiveSection("Dataset & Training")}>Go to training</button>
              </div>
            ) : (
              <div className="panel importance-panel">
                <h3>Feature importance ranking</h3>
                <p>Permutation importance measures how model performance changes when a feature is shuffled. It does not establish causation.</p>
                <div className="notice" style={{ marginTop: 12, marginBottom: 16 }}>
                  <span className="notice-icon">ⓘ</span>
                  <p>
                    <strong>Explainability mode:</strong>{" "}
                    {health?.shap_available
                      ? "SHAP is active for individual predictions alongside holdout permutation importance."
                      : "SHAP is not available in this Python environment. Individual prediction explanations transparently use the baseline perturbation fallback method."}
                  </p>
                </div>
                {report.global_feature_importance.map((item) => (
                  <div className="importance-row" key={item.feature}>
                    <div className="importance-label">
                      <strong>{item.feature}</strong>
                      <span>{item.importance_mean.toFixed(4)}</span>
                    </div>
                    <div className="importance-track">
                      <div
                        className="importance-fill"
                        style={{
                          width: `${Math.min(100, Math.max(0, item.importance_mean / Math.max(...report.global_feature_importance.map((x) => Math.max(0, x.importance_mean)), 0.000001) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                ))}
                {report.global_feature_importance.length === 0 && <p>No feature importance values were returned.</p>}
              </div>
            )}
          </section>
        )}

        {activeSection === "Predictions" && (
          <section className="page-content">
            <div className="page-intro">
              <p className="eyebrow">PREDICTION WORKSPACE</p>
              <h2>Employee predictions</h2>
              <p>Generate individual estimates or evaluate multiple records using the trained model.</p>
            </div>

            {!report?.feature_schema ? (
              <div className="panel empty-state">
                <div className="coming-icon">◎</div>
                <h3>{report ? "Feature schema unavailable" : "Train a model first"}</h3>
                <p>
                  {report
                    ? "The loaded evaluation report does not contain the feature schema required to build prediction inputs. Refresh the workspace or train the model again."
                    : "Upload a labeled dataset and train a model before making predictions."}
                </p>
                <button
                  className="primary-button"
                  onClick={() => setActiveSection("Dataset & Training")}
                >
                  Go to dataset training
                </button>
              </div>
            ) : (
              <>
                <div className="panel">
                  <div className="form-section-heading">
                    <span className="form-step">01</span>
                    <div>
                      <h3>Prediction configuration</h3>
                      <p>Configure the classification threshold</p>
                    </div>
                  </div>

                  <div className="form-grid">
                    <div>
                      <label className="field-label">Classification threshold</label>
                      <input
                        className="text-input"
                        type="number"
                        min="0.01"
                        max="0.99"
                        step="0.01"
                        value={predictionThreshold}
                        onChange={(event) => setPredictionThreshold(event.target.value)}
                      />
                      <p className="field-hint">
                        Default: 0.50. A record is classified as positive when its attrition
                        probability meets or exceeds this threshold.
                      </p>
                    </div>
                    <div>
                      <label className="field-label">Active model</label>
                      <div className="text-input">
                        {report.selected_model_display_name}
                      </div>
                      <p className="field-hint">Trained using {report.source_name}</p>
                    </div>
                  </div>
                </div>

                <div className="panel training-form">
                  <div className="form-section-heading">
                    <span className="form-step">02</span>
                    <div>
                      <h3>Individual prediction</h3>
                      <p>Enter one employee record using the trained feature schema</p>
                    </div>
                  </div>

                  <p className="field-hint">
                    Numeric fields are initially populated with training-set medians.
                    Categorical fields use training-set modes. These are suggested values,
                    not actual employee information. Edit them to represent the record.
                  </p>

                  <form onSubmit={handleSinglePrediction}>
                    <div className="form-grid">
                      {Object.entries(report.feature_schema).map(([feature, metadata]) => (
                        <div key={feature}>
                          <label className="field-label">{feature}</label>

                          {metadata.type === "numeric" ? (
                            <input
                              className="text-input"
                              type="number"
                              step="any"
                              value={predictionValues[feature] ?? ""}
                              onChange={(event) => {
                                setPredictionValues((previous) => ({
                                  ...previous,
                                  [feature]: event.target.value,
                                }));
                              }}
                            />
                          ) : metadata.categories.length > 0 ? (
                            <select
                              className="text-input"
                              value={predictionValues[feature] ?? ""}
                              onChange={(event) => {
                                setPredictionValues((previous) => ({
                                  ...previous,
                                  [feature]: event.target.value,
                                }));
                              }}
                            >
                              {metadata.categories.map((category) => (
                                <option key={category} value={category}>
                                  {category}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input
                              className="text-input"
                              type="text"
                              value={predictionValues[feature] ?? ""}
                              onChange={(event) => {
                                setPredictionValues((previous) => ({
                                  ...previous,
                                  [feature]: event.target.value,
                                }));
                              }}
                            />
                          )}

                          {metadata.type === "numeric" && (
                            <p className="field-hint">
                              Training range: {metadata.min} – {metadata.max} ·
                              Median: {metadata.median}
                            </p>
                          )}

                          {metadata.type === "categorical" && (
                            <p className="field-hint">
                              Training-set mode: {metadata.mode}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>

                    {predictionError && (
                      <div className="error-message">⚠ {predictionError}</div>
                    )}

                    <div className="training-actions">
                      <p>Prediction is an estimate, not a certainty.</p>
                      <button
                        className="primary-button"
                        type="submit"
                        disabled={predicting}
                      >
                        {predicting ? "Generating prediction..." : "Generate prediction →"}
                      </button>
                    </div>
                  </form>
                </div>

                {predictionResult && (
                  <div className="panel">
                    <div className="panel-heading">
                      <div>
                        <h3>Individual prediction result</h3>
                        <p>{predictionResult.display_name}</p>
                      </div>
                      <span className="selected-tag">
                        {predictionResult.risk_band.toUpperCase()} RISK BAND
                      </span>
                    </div>

                    <div className="stats-grid metric-grid">
                      <article className="stat-card">
                        <div className="stat-top"><span>Attrition probability</span></div>
                        <div className="stat-value">
                          {formatMetric(predictionResult.attrition_probability)}
                        </div>
                        <div className="stat-note">Estimated positive-class probability</div>
                      </article>

                      <article className="stat-card">
                        <div className="stat-top"><span>Retention probability</span></div>
                        <div className="stat-value">
                          {formatMetric(predictionResult.retention_probability)}
                        </div>
                        <div className="stat-note">Estimated negative-class probability</div>
                      </article>

                      <article className="stat-card">
                        <div className="stat-top"><span>Predicted label</span></div>
                        <div className="stat-value">
                          {String(predictionResult.predicted_label)}
                        </div>
                        <div className="stat-note">
                          Threshold: {predictionResult.threshold.toFixed(2)}
                        </div>
                      </article>
                    </div>

                    <p className="field-hint">{predictionResult.risk_band_note}</p>

                    {predictionResult.explanation && (
                      <div className="importance-panel">
                        <h3>Prediction explanation</h3>
                        <p>{predictionResult.explanation.interpretation_note}</p>
                        <p className="field-hint">
                          Method: {predictionResult.explanation.method}
                        </p>

                        {predictionResult.explanation.fallback_reason && (
                          <p className="field-hint">
                            Explanation note: {predictionResult.explanation.fallback_reason}
                          </p>
                        )}

                        {predictionResult.explanation.top_contributions.map((item, index) => (
                          <div className="importance-row" key={`${item.feature}-${index}`}>
                            <div className="importance-label">
                              <strong>{item.feature}</strong>
                              <span>
                                {item.direction} · {item.contribution.toFixed(4)}
                              </span>
                            </div>
                            <p className="field-hint">Input value: {item.value ?? "Missing"}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                <div className="panel training-form">
                  <div className="form-section-heading">
                    <span className="form-step">03</span>
                    <div>
                      <h3>Batch prediction</h3>
                      <p>Upload a CSV containing the trained model's feature columns</p>
                    </div>
                  </div>

                  <form onSubmit={handleBatchPrediction}>
                    <label className="field-label">Upload prediction CSV</label>
                    <input
                      className="file-input"
                      type="file"
                      accept=".csv,text/csv"
                      onChange={(event) => {
                        setBatchFile(event.target.files?.[0] ?? null);
                        setBatchResult(null);
                        setBatchError("");
                      }}
                    />
                    <p className="field-hint">
                      Include all required feature columns from the training dataset.
                      Do not include the target column.
                    </p>

                    <label className="field-label">Record ID column (optional)</label>
                    <input
                      className="text-input"
                      value={batchIdColumn}
                      onChange={(event) => setBatchIdColumn(event.target.value)}
                      placeholder="e.g. EmployeeNumber"
                    />
                    <p className="field-hint">
                      Optional column name to display as the record identifier in batch results.
                    </p>

                    {batchError && (
                      <div className="error-message">⚠ {batchError}</div>
                    )}

                    <div className="training-actions">
                      <p>{batchFile ? `Selected: ${batchFile.name}` : "No CSV selected."}</p>
                      <button
                        className="primary-button"
                        type="submit"
                        disabled={batchLoading || !batchFile}
                      >
                        {batchLoading ? "Processing CSV..." : "Run batch prediction →"}
                      </button>
                    </div>
                  </form>
                </div>

                {batchResult && (
                  <div className="panel table-panel">
                    <h3>Batch prediction results</h3>
                    <p>
                      Processed {batchResult.total_records} records.
                      {" "}{batchResult.predicted_positive_count} were classified as positive
                      ({formatMetric(batchResult.predicted_positive_rate)}).
                    </p>

                    <div className="table-scroll">
                      <table className="results-table">
                        <thead>
                          <tr>
                            <th>Record</th>
                            <th>Predicted label</th>
                            <th>Attrition probability</th>
                            <th>Retention probability</th>
                            <th>Risk band</th>
                          </tr>
                        </thead>
                        <tbody>
                          {batchResult.predictions.map((item) => (
                            <tr key={item.row_index}>
                              <td>{item.record_id ?? item.row_index + 1}</td>
                              <td>{String(item.predicted_label)}</td>
                              <td>{formatMetric(item.attrition_probability)}</td>
                              <td>{formatMetric(item.retention_probability)}</td>
                              <td>{item.risk_band}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <p className="field-hint">{batchResult.risk_band_note}</p>
                  </div>
                )}

                <div className="notice">
                  <span className="notice-icon">ⓘ</span>
                  <p>
                    <strong>Responsible use:</strong> These probabilities are model estimates
                    based on the training data. Risk bands are heuristic categories, not
                    validated employment-risk thresholds. Never use predictions as proof
                    of an employee's intentions or as the sole basis for employment decisions.
                  </p>
                </div>
              </>
            )}
          </section>
        )}


        <footer className="footer">
          <span>ATTRITION EVIDENCE LAB</span>
          <span>Research prototype · Use responsibly</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
