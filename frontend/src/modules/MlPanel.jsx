import React, { useEffect, useMemo, useState } from "react";
import {
  enqueueMlTraining,
  extractApiError,
  fetchExperimentRun,
  fetchJobStatus,
  fetchMlModelDetail,
  fetchMlModels,
  fetchMlRun,
  predictWithCsv,
  predictWithJson,
  validateMlSetup,
} from "../api/client";
import {
  ConfusionMatrixHeatmap,
  HorizontalBarChart,
  MultiLineChart,
  VerticalColumnChart,
} from "../components/charts/Charts";
import {
  BigPictureBanner,
  FindingsList,
  GuidedSteps,
  NextActionCallout,
  ResultsHeader,
} from "../components/ResultsFramework";
import { EmptyState, LoadingSkeleton, StatusPill } from "../components/UiPrimitives";

const RISK_BADGE_CLASS = {
  High: "border-rose-200 bg-rose-50 text-rose-800",
  Medium: "border-amber-200 bg-amber-50 text-amber-800",
  Low: "border-emerald-200 bg-emerald-50 text-emerald-800",
};

function formatProgressStage(stage) {
  if (!stage) return "Working...";
  if (stage === "queued") return "Queued in background worker...";
  if (stage === "loading_dataset") return "Preparing dataset...";
  if (stage === "validating") return "Validating features & data splits...";
  if (stage === "training_models" || stage === "cross_validation") {
    return "Training & comparing predictive models...";
  }
  if (stage === "evaluating" || stage === "saving_artifacts") {
    return "Evaluating accuracy & building business insights...";
  }
  return stage.replace(/_/g, " ");
}

function downloadPredictionsCsv(rows, filename = "liftlab_predictions.csv") {
  if (!rows || rows.length === 0) return;
  const headers = [
    "record_id",
    "predicted_label",
    "risk_level",
    "probability",
    "what_to_do",
  ];
  const escapeCell = (val) => {
    const s = val == null ? "" : String(val);
    if (s.includes(",") || s.includes('"') || s.includes("\n")) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  };
  const lines = [headers.join(",")];
  for (const r of rows) {
    lines.push(
      [
        r.record_id || `Record #${(r.row_index ?? 0) + 1}`,
        r.predicted_label ?? "",
        r.risk_level ?? "",
        r.probability != null ? Number(r.probability).toFixed(4) : "",
        r.what_to_do ?? "",
      ]
        .map(escapeCell)
        .join(",")
    );
  }
  const blob = new Blob([lines.join("\n")], {
    type: "text/csv;charset=utf-8;",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function buildProbabilityBuckets(rows) {
  const buckets = [
    { label: "0–20%", min: 0, max: 0.2, value: 0, color: "#15803D" },
    { label: "20–40%", min: 0.2, max: 0.4, value: 0, color: "#0D9488" },
    { label: "40–60%", min: 0.4, max: 0.6, value: 0, color: "#D97706" },
    { label: "60–80%", min: 0.6, max: 0.8, value: 0, color: "#EA580C" },
    { label: "80–100%", min: 0.8, max: 1.01, value: 0, color: "#BE123C" },
  ];
  for (const row of rows || []) {
    const p = Number(row.probability ?? row.positive_probability);
    if (!Number.isFinite(p)) continue;
    const clamped = Math.min(1, Math.max(0, p));
    const bucket = buckets.find((b) => clamped >= b.min && clamped < b.max);
    if (bucket) bucket.value += 1;
  }
  return buckets.map(({ label, value, color }) => ({ label, value, color }));
}

export default function MlPanel({
  sessionId,
  activeDataset,
  initialRunId,
  initialModelId,
  onNavigate,
  onRunCompleted,
  onOpenAnalyst,
}) {
  const columns = useMemo(
    () => activeDataset?.profile?.columns || [],
    [activeDataset]
  );
  const binaryCandidates = useMemo(
    () => activeDataset?.profile?.binary_target_candidates || [],
    [activeDataset]
  );

  const [targetColumn, setTargetColumn] = useState("");
  const [positiveLabel, setPositiveLabel] = useState("");
  const [trainingMode, setTrainingMode] = useState("fast");
  const [modelPreference, setModelPreference] = useState("auto");
  const [customThreshold, setCustomThreshold] = useState("");
  const [dropColumns, setDropColumns] = useState([]);
  const [showAdvancedSetup, setShowAdvancedSetup] = useState(false);

  const [validationSummary, setValidationSummary] = useState(null);
  const [activeJob, setActiveJob] = useState(null);
  const [activeRunId, setActiveRunId] = useState(null);
  const [mlResult, setMlResult] = useState(null);
  const [viewMode, setViewMode] = useState("business");
  const [comparisonMetric, setComparisonMetric] = useState("accuracy");

  const [models, setModels] = useState([]);
  const [selectedModelId, setSelectedModelId] = useState(null);
  const [selectedModelDetail, setSelectedModelDetail] = useState(null);

  const [predictFile, setPredictFile] = useState(null);
  const [showJsonScoring, setShowJsonScoring] = useState(false);
  const [predictJsonText, setPredictJsonText] = useState("[\n  {}\n]");
  const [predictThresholdOverride, setPredictThresholdOverride] = useState("");
  const [predictionOutput, setPredictionOutput] = useState(null);

  const [attentionSource, setAttentionSource] = useState("holdout");
  const [riskFilter, setRiskFilter] = useState("All");
  const [searchTerm, setSearchTerm] = useState("");
  const [inspectedRecord, setInspectedRecord] = useState(null);

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    if (!activeDataset) return;
    const preferred =
      binaryCandidates.find((c) =>
        ["churn", "churned", "converted", "y", "target", "label"].includes(
          c.toLowerCase()
        )
      ) ||
      binaryCandidates[0] ||
      columns[columns.length - 1]?.name ||
      "";
    setTargetColumn(preferred);
    setPositiveLabel("");
    setDropColumns([]);
    setValidationSummary(null);
    setErrorMsg("");
  }, [activeDataset, binaryCandidates, columns]);

  useEffect(() => {
    if (!activeDataset?.id || !targetColumn) return;
    let cancelled = false;
    validateMlSetup({
      dataset_id: activeDataset.id,
      target_column: targetColumn,
      positive_label: positiveLabel || null,
      drop_columns: dropColumns,
    })
      .then((res) => {
        if (!cancelled && res) setValidationSummary(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeDataset?.id, targetColumn, dropColumns, positiveLabel]);

  const refreshModels = async () => {
    try {
      const list = await fetchMlModels(sessionId);
      setModels(list);
      if (list.length > 0 && !selectedModelId) {
        setSelectedModelId(list[0].id);
        const detail = await fetchMlModelDetail(list[0].id);
        setSelectedModelDetail(detail);
      }
    } catch {
      // keep initial empty list safely
    }
  };

  useEffect(() => {
    refreshModels();
  }, [sessionId]);

  // Hydrate when opened from Overview or Experiment History
  useEffect(() => {
    if (!initialRunId) return;
    let cancelled = false;
    (async () => {
      try {
        const run = await fetchExperimentRun(initialRunId, sessionId);
        if (cancelled) return;
        if (run?.result_json) {
          setMlResult(run.result_json);
          setActiveRunId(run.id);
          setAttentionSource("holdout");
          setRiskFilter("All");
          setInspectedRecord(null);
          if (run.result_json?.saved_model?.id) {
            setSelectedModelId(run.result_json.saved_model.id);
            const detail = await fetchMlModelDetail(
              run.result_json.saved_model.id
            );
            if (!cancelled) setSelectedModelDetail(detail);
          }
        }
      } catch {
        // ignore if unavailable
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [initialRunId]);

  useEffect(() => {
    if (!initialModelId) return;
    let cancelled = false;
    (async () => {
      try {
        const detail = await fetchMlModelDetail(initialModelId);
        if (cancelled) return;
        setSelectedModelId(detail.id);
        setSelectedModelDetail(detail);
        const targetRunId = detail.run_id || detail.experiment_run_id;
        if (targetRunId) {
          const runData = await fetchMlRun(targetRunId, sessionId);
          const payload = runData?.result_json || runData;
          if (!cancelled && payload) {
            setMlResult(payload);
            setActiveRunId(targetRunId);
            setAttentionSource("holdout");
            setRiskFilter("All");
            setInspectedRecord(null);
          }
        }
      } catch {
        // ignore
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [initialModelId]);

  useEffect(() => {
    const feats =
      selectedModelDetail?.feature_schema?.expected_features ||
      selectedModelDetail?.expected_features ||
      [];
    if (!feats.length) return;
    const exampleObj = {};
    for (const f of feats) {
      exampleObj[f] = "";
    }
    setPredictJsonText(JSON.stringify([exampleObj], null, 2));
  }, [selectedModelDetail]);

  useEffect(() => {
    if (!activeJob || !["queued", "running"].includes(activeJob.status)) return;
    const timer = setInterval(async () => {
      try {
        const updated = await fetchJobStatus(activeJob.id);
        setActiveJob(updated);
        if (updated.status === "completed") {
          clearInterval(timer);
          const completedRunId = updated.experiment_run_id || updated.run_id;
          let payload = updated.result_json || null;
          if (!payload && completedRunId) {
            const runData = await fetchMlRun(completedRunId, sessionId);
            payload = runData?.result_json || runData;
          }
          if (payload) {
            setMlResult(payload);
            setActiveRunId(completedRunId || null);
            setAttentionSource("holdout");
            setRiskFilter("All");
            setInspectedRecord(null);
            if (payload?.saved_model?.id) {
              setSelectedModelId(payload.saved_model.id);
              const detail = await fetchMlModelDetail(payload.saved_model.id);
              setSelectedModelDetail(detail);
            }
          }
          await refreshModels();
          onRunCompleted?.();
        } else if (updated.status === "failed") {
          clearInterval(timer);
          setErrorMsg(updated.last_error || "Model training job failed.");
        }
      } catch (err) {
        setErrorMsg(extractApiError(err));
      }
    }, 900);
    return () => clearInterval(timer);
  }, [activeJob, onRunCompleted]);

  const toggleDropColumn = (colName) => {
    setDropColumns((prev) =>
      prev.includes(colName)
        ? prev.filter((c) => c !== colName)
        : [...prev, colName]
    );
  };

  const handleValidate = async () => {
    if (!activeDataset || !targetColumn) return;
    setBusy(true);
    setErrorMsg("");
    try {
      const res = await validateMlSetup({
        dataset_id: activeDataset.id,
        target_column: targetColumn,
        positive_label: positiveLabel || null,
        drop_columns: dropColumns,
      });
      setValidationSummary(res);
    } catch (err) {
      setErrorMsg(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleTrain = async (overrideDrops = null) => {
    if (!activeDataset || !targetColumn) return;
    const effectiveDrops = Array.isArray(overrideDrops) ? overrideDrops : dropColumns;
    setBusy(true);
    setErrorMsg("");
    setMlResult(null);
    try {
      const resp = await enqueueMlTraining({
        dataset_id: activeDataset.id,
        target_column: targetColumn,
        positive_label: positiveLabel || null,
        drop_columns: effectiveDrops,
        training_mode: trainingMode,
        model_preference: modelPreference,
        custom_threshold:
          customThreshold !== "" ? Number(customThreshold) : null,
      });
      setActiveRunId(resp.run_id);
      setActiveJob({
        id: resp.job_id,
        status: resp.status,
        progress_pct: 5,
        progress_stage: "queued",
      });
    } catch (err) {
      setErrorMsg(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleLoadModelRun = async (modelRow) => {
    setErrorMsg("");
    try {
      setSelectedModelId(modelRow.id);
      const detail = await fetchMlModelDetail(modelRow.id);
      setSelectedModelDetail(detail);
      const targetRunId = modelRow.run_id || modelRow.experiment_run_id;
      if (targetRunId) {
        const runData = await fetchMlRun(targetRunId, sessionId);
        const payload = runData?.result_json || runData;
        if (payload) {
          setMlResult(payload);
          setActiveRunId(targetRunId);
          setAttentionSource("holdout");
          setRiskFilter("All");
          setInspectedRecord(null);
        }
      }
    } catch (err) {
      setErrorMsg(extractApiError(err));
    }
  };

  const handlePredictCsv = async (e) => {
    e.preventDefault();
    if (!selectedModelId || !predictFile) return;
    setBusy(true);
    setErrorMsg("");
    try {
      const res = await predictWithCsv({
        modelId: selectedModelId,
        file: predictFile,
        thresholdOverride:
          predictThresholdOverride !== ""
            ? Number(predictThresholdOverride)
            : null,
      });
      setPredictionOutput(res);
      if (mlResult) {
        setAttentionSource("new");
      }
      setRiskFilter("All");
      setInspectedRecord(null);
    } catch (err) {
      setErrorMsg(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const handlePredictJson = async () => {
    if (!selectedModelId) return;
    setBusy(true);
    setErrorMsg("");
    try {
      const parsed = JSON.parse(predictJsonText);
      const records = Array.isArray(parsed) ? parsed : [parsed];
      const res = await predictWithJson({
        model_id: selectedModelId,
        rows: records,
        threshold_override:
          predictThresholdOverride !== ""
            ? Number(predictThresholdOverride)
            : null,
      });
      setPredictionOutput(res);
      if (mlResult) {
        setAttentionSource("new");
      }
      setRiskFilter("All");
      setInspectedRecord(null);
    } catch (err) {
      setErrorMsg(
        err instanceof SyntaxError
          ? `Invalid JSON syntax: ${err.message}`
          : extractApiError(err)
      );
    } finally {
      setBusy(false);
    }
  };

  const selectedDetails = mlResult?.selected_model_details;
  const cm = selectedDetails?.confusion_matrix;
  const targetColProfile = useMemo(
    () => columns.find((c) => c.name === targetColumn),
    [columns, targetColumn]
  );

  const activeAttentionRows = useMemo(() => {
    if (attentionSource === "new" && predictionOutput?.predictions) {
      return predictionOutput.predictions;
    }
    return mlResult?.attention_records || [];
  }, [attentionSource, predictionOutput, mlResult]);

  const activeTierCounts = useMemo(() => {
    if (attentionSource === "new" && predictionOutput?.risk_tier_counts) {
      return predictionOutput.risk_tier_counts;
    }
    if (mlResult?.risk_tier_counts) {
      return mlResult.risk_tier_counts;
    }
    const counts = { High: 0, Medium: 0, Low: 0 };
    for (const r of activeAttentionRows) {
      if (counts[r.risk_level] !== undefined) counts[r.risk_level] += 1;
    }
    return counts;
  }, [attentionSource, predictionOutput, mlResult, activeAttentionRows]);

  const filteredAttentionRows = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return activeAttentionRows.filter((row) => {
      if (riskFilter !== "All" && row.risk_level !== riskFilter) return false;
      if (!q) return true;
      const recStr = String(
        row.record_id || `Record #${(row.row_index ?? 0) + 1}`
      ).toLowerCase();
      const actStr = String(row.what_to_do || "").toLowerCase();
      const lblStr = String(row.predicted_label || "").toLowerCase();
      return recStr.includes(q) || actStr.includes(q) || lblStr.includes(q);
    });
  }, [activeAttentionRows, riskFilter, searchTerm]);

  const probDistributionItems = useMemo(
    () => buildProbabilityBuckets(activeAttentionRows),
    [activeAttentionRows]
  );

  const sortedPrCurve = useMemo(() => {
    const pts = selectedDetails?.pr_curve || [];
    return [...pts].sort((a, b) => a.x - b.x);
  }, [selectedDetails]);

  const currentStep = predictionOutput || mlResult
    ? 4
    : activeJob && ["queued", "running"].includes(activeJob.status)
    ? 3
    : validationSummary
    ? 2
    : activeDataset && targetColumn
    ? 1
    : 0;

  return (
    <div className="ll-fade-in space-y-6">
      {errorMsg && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {errorMsg}
        </div>
      )}

      {/* Guided Setup Card */}
      <section className="ll-card p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Teach LiftLab to predict outcomes
            </h2>
            <p className="text-xs text-slate-500">
              Pick what you want to forecast, review your data, and let LiftLab
              find patterns and flag records that need attention.
            </p>
          </div>
          {activeDataset && (
            <button
              type="button"
              onClick={() => setShowAdvancedSetup((v) => !v)}
              className="ll-btn-secondary"
            >
              {showAdvancedSetup ? "Hide Advanced Options" : "Advanced Options"}
            </button>
          )}
        </div>

        <GuidedSteps
          steps={[
            "Upload your data",
            "Choose what you want to predict",
            "Review your data",
            "Train your models",
            "Explore predictions",
          ]}
          currentStep={currentStep}
        />

        {!activeDataset ? (
          <EmptyState
            title="No dataset selected yet"
            description="Upload a CSV file or select a built-in dataset to start predicting customer or business outcomes."
            actionLabel={onNavigate ? "Go to Datasets" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
          />
        ) : (
          <>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3 md:items-end">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  1. What do you want to predict?
                </label>
                <select
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                      {c.is_binary_candidate ? " (recommended)" : ""}
                    </option>
                  ))}
                </select>
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-50/80 px-3.5 py-2 text-xs text-slate-600">
                <div className="text-[11px] font-medium text-slate-500">
                  2. Simple Data Summary
                </div>
                <div className="mt-0.5">
                  <strong className="text-slate-900">
                    {activeDataset.row_count.toLocaleString()}
                  </strong>{" "}
                  records •{" "}
                  <strong className="text-slate-900">
                    {Math.max(0, activeDataset.column_count - 1)}
                  </strong>{" "}
                  input columns
                  {targetColProfile?.positive_class_pct != null && (
                    <>
                      {" "}
                      •{" "}
                      <span className="font-medium text-blue-700">
                        {targetColProfile.positive_class_pct}% minority class
                      </span>
                    </>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  disabled={busy || !targetColumn}
                  onClick={() => handleTrain()}
                  className="flex-1 rounded-lg bg-blue-700 px-5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50 transition"
                >
                  {busy ? "Starting..." : "Train Model"}
                </button>
              </div>
            </div>

            {showAdvancedSetup && (
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      Positive Outcome Label
                    </label>
                    <input
                      type="text"
                      value={positiveLabel}
                      onChange={(e) => setPositiveLabel(e.target.value)}
                      placeholder="Auto-detect"
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      Search Depth
                    </label>
                    <select
                      value={trainingMode}
                      onChange={(e) => setTrainingMode(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    >
                      <option value="fast">Fast AutoML Search</option>
                      <option value="full">Thorough AutoML Search</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      Model Preference
                    </label>
                    <select
                      value={modelPreference}
                      onChange={(e) => setModelPreference(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    >
                      <option value="auto">Auto-Select Best Model</option>
                      <option value="ensemble">Soft Voting Ensemble</option>
                      <option value="logistic_regression">
                        Logistic Regression
                      </option>
                      <option value="random_forest">Random Forest</option>
                      <option value="extra_trees">Extra Trees</option>
                      <option value="hist_gradient_boosting">
                        HistGradientBoosting
                      </option>
                      <option value="xgboost">XGBoost</option>
                      <option value="lightgbm">LightGBM</option>
                      <option value="catboost">CatBoost</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      Custom Cutoff (0.05–0.95)
                    </label>
                    <input
                      type="number"
                      min="0.05"
                      max="0.95"
                      step="0.01"
                      value={customThreshold}
                      onChange={(e) => setCustomThreshold(e.target.value)}
                      placeholder="Auto on Validation"
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    />
                  </div>
                </div>

                <div>
                  <span className="mb-1.5 block text-xs font-medium text-slate-600">
                    Optional: Exclude Columns (e.g., IDs or post-outcome
                    leakage):
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {columns
                      .filter((c) => c.name !== targetColumn)
                      .map((c) => {
                        const checked = dropColumns.includes(c.name);
                        return (
                          <label
                            key={c.name}
                            className={`flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] ${
                              checked
                                ? "border-rose-300 bg-rose-50 text-rose-800"
                                : "border-slate-200 bg-white text-slate-700"
                            }`}
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleDropColumn(c.name)}
                            />
                            <span>{c.name}</span>
                            {c.suspected_leakage && (
                              <span className="text-[10px] font-medium text-amber-700">
                                (possible leakage)
                              </span>
                            )}
                          </label>
                        );
                      })}
                  </div>
                </div>

                <div>
                  <button
                    type="button"
                    disabled={busy || !targetColumn}
                    onClick={handleValidate}
                    className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-blue-400 disabled:opacity-50"
                  >
                    Validate Setup Only
                  </button>
                </div>
              </div>
            )}
          </>
        )}

        {(() => {
          const vDiags = (validationSummary?.leakage_diagnostics || []).filter(
            (d) => d.suspected_leakage
          );
          const pDiags = (activeDataset?.profile?.leakage_diagnostics || []).filter(
            (d) => d.suspected_leakage && !dropColumns.includes(d.column)
          );
          const leakItems = vDiags.length > 0 ? vDiags : pDiags;
          const confirmedCols = leakItems
            .filter((d) => d.category === "confirmed_deterministic_proxy")
            .map((d) => d.column);
          if (leakItems.length === 0) return null;

          return (
            <div className="rounded-lg border border-rose-200 bg-rose-50/70 p-4 text-xs space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-rose-900">
                  Target Leakage Diagnostics ({leakItems.length} flagged)
                </span>
                {confirmedCols.length > 0 && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      const nextDrops = Array.from(
                        new Set([...dropColumns, ...confirmedCols])
                      );
                      setDropColumns(nextDrops);
                      handleTrain(nextDrops);
                    }}
                    className="rounded-md bg-rose-700 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-rose-800 disabled:opacity-50 transition"
                  >
                    Exclude {confirmedCols.join(", ")} &amp; Train Clean Model
                  </button>
                )}
              </div>
              <ul className="space-y-2">
                {leakItems.map((d) => {
                  const isExcluded = dropColumns.includes(d.column);
                  return (
                    <li
                      key={d.column}
                      className="rounded-md border border-rose-200/80 bg-white p-2.5 space-y-1"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <code className="font-mono font-semibold text-slate-900">
                            {d.column}
                          </code>
                          <StatusPill
                            tone={d.severity === "critical" ? "rose" : "amber"}
                          >
                            {d.severity === "critical"
                              ? "Critical — Confirmed Leakage"
                              : d.severity === "high"
                              ? "High — Suspicious"
                              : "Medium — Review Timing"}
                          </StatusPill>
                          <StatusPill tone={isExcluded ? "teal" : "neutral"}>
                            {isExcluded ? "Excluded" : "Currently Retained"}
                          </StatusPill>
                        </div>
                        <button
                          type="button"
                          onClick={() => toggleDropColumn(d.column)}
                          className="ll-btn-secondary"
                        >
                          {isExcluded ? "Keep Column" : `Exclude '${d.column}'`}
                        </button>
                      </div>
                      <div className="text-slate-700">{d.reason}</div>
                      {d.investigation_hint && (
                        <div className="text-[11px] text-slate-500">
                          Investigate: {d.investigation_hint}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          );
        })()}

        {validationSummary && showAdvancedSetup && (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-emerald-900">
                Data Ready for Training
              </span>
              <span className="text-emerald-800">
                {validationSummary.total_rows} rows •{" "}
                {validationSummary.retained_features.length} features •{" "}
                {validationSummary.cv_folds}-fold CV
              </span>
            </div>
            {validationSummary.warnings.length > 0 && (
              <div className="text-amber-800">
                {validationSummary.warnings.join(" | ")}
              </div>
            )}
          </div>
        )}

        {activeJob && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-800">
                {activeJob.status === "completed"
                  ? "Model Ready"
                  : activeJob.status === "failed"
                  ? "Training Failed"
                  : formatProgressStage(activeJob.progress_stage)}
              </span>
              <span className="font-mono text-slate-500">
                {activeJob.progress_pct}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
              <div
                className={`h-full transition-all ${
                  activeJob.status === "completed"
                    ? "bg-emerald-600"
                    : activeJob.status === "failed"
                    ? "bg-rose-600"
                    : "bg-blue-700"
                }`}
                style={{ width: `${activeJob.progress_pct || 0}%` }}
              />
            </div>
          </div>
        )}
      </section>

      {/* Results Presentation */}
      {mlResult &&
        (() => {
          const insights = mlResult.business_insights;
          const selectedMetrics = selectedDetails?.metrics || {};
          const totalTestRows =
            insights?.prediction_overview?.total_records_analysed ??
            (cm
              ? cm.tn + cm.fp + cm.fn + cm.tp
              : mlResult.data?.test_rows ?? 0);
          const predictedPositive =
            insights?.prediction_overview?.predicted_positive_count ??
            (cm ? cm.tp + cm.fp : 0);
          const predictedNegative =
            insights?.prediction_overview?.predicted_negative_count ??
            (cm ? cm.tn + cm.fn : 0);
          const predictedPosPct =
            insights?.prediction_overview?.predicted_positive_pct ??
            (totalTestRows
              ? Math.round((predictedPositive / totalTestRows) * 1000) / 10
              : 0);
          const posLabel =
            insights?.prediction_overview?.positive_label ??
            mlResult.target_mapping?.["1"] ??
            "positive";
          const negLabel =
            insights?.prediction_overview?.negative_label ??
            mlResult.target_mapping?.["0"] ??
            "safe";
          const majorityBaseline =
            insights?.model_quality?.majority_class_baseline_accuracy ??
            mlResult.data?.majority_class_baseline_accuracy ??
            null;
          const qualityTier = insights?.model_quality?.tier ?? "moderate";
          const qualityLabel =
            insights?.model_quality?.quality_label ??
            (qualityTier === "strong"
              ? "Performing well"
              : qualityTier === "weak"
              ? "Needs improvement"
              : "Performing reasonably");
          const approxCorrect =
            insights?.model_quality?.approx_correct_per_100 ??
            Math.round((selectedMetrics.accuracy ?? 0) * 100);
          const badgeTone =
            qualityTier === "strong"
              ? "success"
              : qualityTier === "weak"
              ? "rose"
              : "blue";

          const featureBarItems = (selectedDetails?.feature_importances || [])
            .slice(0, 8)
            .map((item, idx) => ({
              label: item.feature,
              value: Number((item.normalized_importance * 100).toFixed(1)),
              color: idx < 3 ? "#1D4ED8" : "#0D9488",
            }));

          const riskChartItems = [
            {
              label: "High Risk",
              value: activeTierCounts?.High ?? 0,
              color: "#BE123C",
            },
            {
              label: "Medium Risk",
              value: activeTierCounts?.Medium ?? 0,
              color: "#D97706",
            },
            {
              label: "Low Risk",
              value: activeTierCounts?.Low ?? 0,
              color: "#15803D",
            },
          ];

          const comparisonItems = (mlResult.model_comparison || []).map(
            (row) => {
              const raw = row[comparisonMetric];
              const isSelected =
                row.model === mlResult.model_selection?.selected_model;
              return {
                label: row.model.replace(" (v1.0.0)", ""),
                value: raw != null ? Number(raw) * 100 : 0,
                color: isSelected ? "#1D4ED8" : "#94A3B8",
              };
            }
          );

          const sortedFeatures = selectedDetails?.feature_importances || [];
          const findings = [];
          if (insights?.discoveries?.key_patterns_summary) {
            findings.push(insights.discoveries.key_patterns_summary);
          }
          if (insights?.discoveries?.higher_risk_factors?.[0]) {
            const hf = insights.discoveries.higher_risk_factors[0];
            findings.push(`${hf.pattern}: ${hf.evidence}`);
          }
          if (insights?.discoveries?.lower_risk_factors?.[0]) {
            const lf = insights.discoveries.lower_risk_factors[0];
            findings.push(`${lf.pattern}: ${lf.evidence}`);
          }
          if (sortedFeatures[0]) {
            findings.push(
              `'${sortedFeatures[0].feature}' is the strongest predictor of '${posLabel}' in this dataset.`
            );
          }

          const recommendedHeadline =
            insights?.recommended_actions?.[0] ||
            `Prioritize outreach for the ${(
              activeTierCounts?.High ?? predictedPositive
            ).toLocaleString()} highest-risk records first, treating scores as likelihoods rather than guarantees.`;

          const correctTestCount = Math.round(
            (selectedMetrics.accuracy ?? approxCorrect / 100) * totalTestRows
          );
          const accPctLabel =
            selectedMetrics.accuracy != null
              ? `${Number((selectedMetrics.accuracy * 100).toFixed(1))}%`
              : `${approxCorrect}%`;
          const leakageAudit = mlResult.historical_leakage_audit;
          const runLeakageItems = (mlResult.leakage_diagnostics || []).filter(
            (d) => d.suspected_leakage
          );

          return (
            <section className="ll-card p-6 space-y-6">
              <ResultsHeader
                title={`Predictions for ${mlResult.dataset}`}
                subtitle={
                  viewMode === "business"
                    ? `Outcome: ${mlResult.target_column} (${posLabel} vs. ${negLabel})`
                    : `Predicting ${mlResult.target_column} (${posLabel} vs. ${negLabel}) • Observational Holdout Evaluation`
                }
                badgeText={
                  leakageAudit?.affected_by_leakage
                    ? "Affected by Target Leakage"
                    : qualityLabel
                }
                badgeTone={
                  leakageAudit?.affected_by_leakage ? "rose" : badgeTone
                }
                viewMode={viewMode}
                onViewModeChange={setViewMode}
                onOpenAnalyst={
                  activeRunId ? () => onOpenAnalyst?.(activeRunId) : null
                }
              />

              {leakageAudit?.affected_by_leakage && (
                <div className="rounded-lg border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-900 space-y-1">
                  <div className="font-semibold">
                    Historical Run Affected by Target Leakage — Not a Valid
                    Predictive Benchmark
                  </div>
                  <p>{leakageAudit.note}</p>
                </div>
              )}

              {!leakageAudit?.affected_by_leakage &&
                runLeakageItems.length > 0 && (
                  <div className="rounded-lg border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-900 space-y-1">
                    <div className="font-semibold">
                      Feature Leakage Review Notices
                    </div>
                    <ul className="space-y-1">
                      {runLeakageItems.map((d) => (
                        <li key={d.column}>
                          <code className="font-mono font-semibold">
                            {d.column}
                          </code>{" "}
                          ({d.severity} •{" "}
                          {d.status === "excluded" ? "Excluded" : "Retained"}):{" "}
                          {d.reason}{" "}
                          {d.investigation_hint
                            ? `(${d.investigation_hint})`
                            : ""}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

              {viewMode === "business" ? (
                <div className="space-y-6">
                  {/* A. The Big Picture */}
                  <BigPictureBanner
                    tone={predictedPosPct >= 30 ? "amber" : "blue"}
                    headline={`Around ${Math.round(
                      predictedPosPct
                    )}% of your records (${predictedPositive.toLocaleString()} of ${totalTestRows.toLocaleString()}) are likely to result in '${posLabel}'.`}
                    supporting={`${(
                      activeTierCounts?.High ?? 0
                    ).toLocaleString()} records are at high risk and need early attention. ${accPctLabel} test accuracy — ${correctTestCount.toLocaleString()} of ${totalTestRows.toLocaleString()} holdout records correctly classified. Predictions reflect historical likelihoods, not guaranteed future outcomes.`}
                    metrics={[
                      {
                        label: `Likely '${posLabel}'`,
                        value: `${predictedPositive.toLocaleString()} (${predictedPosPct}%)`,
                      },
                      {
                        label: "High-Risk Records",
                        value: (activeTierCounts?.High ?? 0).toLocaleString(),
                      },
                      {
                        label: `Likely '${negLabel}'`,
                        value: predictedNegative.toLocaleString(),
                      },
                      {
                        label: `Test Accuracy (${totalTestRows.toLocaleString()} rows)`,
                        value: `${accPctLabel} (${correctTestCount.toLocaleString()}/${totalTestRows.toLocaleString()})`,
                      },
                    ]}
                  />

                  {/* B. What We Found */}
                  <FindingsList title="What We Found" items={findings} />

                  {/* C. Visual Insights */}
                  <div className="space-y-2.5">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Visual Insights
                    </h4>
                    <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                      <HorizontalBarChart
                        title="Risk Distribution"
                        subtitle={`${(
                          activeTierCounts?.High ?? 0
                        ).toLocaleString()} High-risk and ${(
                          activeTierCounts?.Medium ?? 0
                        ).toLocaleString()} Medium-risk records identified`}
                        items={riskChartItems}
                        valueFormatter={(v) => Math.round(v).toLocaleString()}
                      />
                      <VerticalColumnChart
                        title="Likelihood Score Spread"
                        subtitle="Records grouped from low likelihood (left) to high likelihood (right)"
                        items={probDistributionItems}
                        valueFormatter={(v) => Math.round(v).toLocaleString()}
                      />
                      <HorizontalBarChart
                        title="What Factors Influence the Prediction?"
                        subtitle={
                          featureBarItems[0]
                            ? `'${featureBarItems[0].label}' has the strongest influence on outcomes`
                            : "Key signals shaping predictions"
                        }
                        items={featureBarItems}
                        valueFormatter={(v) => `${Number(v).toFixed(1)}%`}
                      />
                    </div>
                  </div>

                  {/* D. What Should You Do Next? */}
                  <NextActionCallout onTechnical={() => setViewMode("technical")}>
                    {recommendedHeadline}
                  </NextActionCallout>

                  {/* E. Detailed Records — Who Needs Attention Table */}
                  <div className="rounded-lg border border-slate-200 bg-white p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                          Detailed Records — Which Records Need Attention?
                        </h4>
                        <p className="text-[11px] text-slate-500">
                          {attentionSource === "new" && predictionOutput
                            ? `Showing newly scored predictions (${predictionOutput.total_rows} records)`
                            : `Showing ${activeAttentionRows.length} evaluated records sorted by priority`}
                        </p>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        {predictionOutput && (
                          <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                            <button
                              type="button"
                              onClick={() => {
                                setAttentionSource("holdout");
                                setInspectedRecord(null);
                              }}
                              className={`rounded-md px-2.5 py-1 font-medium ${
                                attentionSource === "holdout"
                                  ? "bg-blue-700 text-white"
                                  : "text-slate-600"
                              }`}
                            >
                              Test Sample
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setAttentionSource("new");
                                setInspectedRecord(null);
                              }}
                              className={`rounded-md px-2.5 py-1 font-medium ${
                                attentionSource === "new"
                                  ? "bg-blue-700 text-white"
                                  : "text-slate-600"
                              }`}
                            >
                              New Predictions
                            </button>
                          </div>
                        )}
                        <button
                          type="button"
                          disabled={filteredAttentionRows.length === 0}
                          onClick={() =>
                            downloadPredictionsCsv(
                              filteredAttentionRows,
                              `liftlab_predictions_${
                                mlResult.target_column || "results"
                              }.csv`
                            )
                          }
                          className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-[11px] font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-40"
                        >
                          Download Predictions CSV
                        </button>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {["All", "High", "Medium", "Low"].map((tier) => {
                          const count =
                            tier === "All"
                              ? activeAttentionRows.length
                              : activeTierCounts?.[tier] ?? 0;
                          return (
                            <button
                              key={tier}
                              type="button"
                              onClick={() => setRiskFilter(tier)}
                              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                                riskFilter === tier
                                  ? "border-blue-600 bg-blue-50 text-blue-800"
                                  : "border-slate-200 bg-white text-slate-600 hover:border-slate-300"
                              }`}
                            >
                              {tier} ({count})
                            </button>
                          );
                        })}
                      </div>
                      <input
                        type="text"
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                        placeholder="Search ID or action..."
                        className="w-56 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-800 placeholder:text-slate-400"
                      />
                    </div>

                    {filteredAttentionRows.length === 0 ? (
                      <p className="py-4 text-center text-xs text-slate-500">
                        No records match the current filter.
                      </p>
                    ) : (
                      <div className="max-h-72 overflow-y-auto overflow-x-auto">
                        <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                          <thead className="text-slate-500">
                            <tr>
                              <th className="py-2 pr-3">Customer / Record</th>
                              <th className="py-2 pr-3">Risk Level</th>
                              <th className="py-2 pr-3">What to Do</th>
                              <th className="py-2">Details</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 text-slate-700">
                            {filteredAttentionRows.slice(0, 50).map((row) => {
                              const label =
                                row.record_id ||
                                `Record #${(row.row_index ?? 0) + 1}`;
                              const risk = row.risk_level || "Low";
                              return (
                                <tr key={`${label}-${row.row_index}`}>
                                  <td className="py-2 pr-3 font-medium text-slate-900">
                                    {label}
                                  </td>
                                  <td className="py-2 pr-3">
                                    <span
                                      className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                                        RISK_BADGE_CLASS[risk] ||
                                        "border-slate-200 text-slate-600"
                                      }`}
                                    >
                                      {risk}
                                    </span>
                                  </td>
                                  <td className="py-2 pr-3">
                                    {row.what_to_do || "Review record"}
                                  </td>
                                  <td className="py-2">
                                    <button
                                      type="button"
                                      onClick={() => setInspectedRecord(row)}
                                      className="rounded-md border border-slate-200 px-2 py-0.5 text-[11px] font-medium text-blue-700 hover:border-blue-400"
                                    >
                                      View
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {inspectedRecord && (
                      <div className="rounded-xl border border-blue-200 bg-blue-50/40 p-3.5 text-xs space-y-2">
                        <div className="flex items-center justify-between">
                          <div className="font-semibold text-slate-900">
                            Record Details:{" "}
                            {inspectedRecord.record_id ||
                              `Record #${
                                (inspectedRecord.row_index ?? 0) + 1
                              }`}
                          </div>
                          <button
                            type="button"
                            onClick={() => setInspectedRecord(null)}
                            className="text-[11px] text-slate-500 hover:text-slate-800"
                          >
                            Close
                          </button>
                        </div>
                        <div className="flex flex-wrap gap-3 text-[11px] text-slate-600">
                          <span>
                            Risk Level:{" "}
                            <strong className="text-slate-900">
                              {inspectedRecord.risk_level}
                            </strong>
                          </span>
                          <span>
                            Predicted Outcome:{" "}
                            <strong className="text-slate-900">
                              {inspectedRecord.predicted_label}
                            </strong>
                          </span>
                          <span>
                            Estimated Risk Score:{" "}
                            <strong className="text-slate-900">
                              {((inspectedRecord.probability ?? 0) * 100).toFixed(
                                1
                              )}
                              %
                            </strong>
                          </span>
                          <span>
                            Suggested Next Step:{" "}
                            <strong className="text-blue-800">
                              {inspectedRecord.what_to_do}
                            </strong>
                          </span>
                        </div>
                        {inspectedRecord.attributes &&
                          Object.keys(inspectedRecord.attributes).length > 0 && (
                            <div className="grid grid-cols-2 gap-2 pt-1 sm:grid-cols-3">
                              {Object.entries(inspectedRecord.attributes).map(
                                ([k, v]) => (
                                  <div
                                    key={k}
                                    className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px]"
                                  >
                                    <div className="text-slate-500">{k}</div>
                                    <div className="truncate font-medium text-slate-900">
                                      {v == null || v === ""
                                        ? "Missing"
                                        : String(v)}
                                    </div>
                                  </div>
                                )
                              )}
                            </div>
                          )}
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="space-y-5">
                  {/* Technical Summary Strip */}
                  <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                      <div className="text-slate-500">Selected Model</div>
                      <div className="mt-1 font-bold text-slate-900">
                        {mlResult.model_selection.selected_model}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        Cutoff: {mlResult.model_selection.selected_threshold}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                      <div className="text-slate-500">Holdout Accuracy</div>
                      <div className="mt-1 text-base font-bold text-slate-900">
                        {selectedMetrics.accuracy != null
                          ? `${(selectedMetrics.accuracy * 100).toFixed(2)}%`
                          : "—"}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        F1:{" "}
                        {selectedMetrics.f1 != null
                          ? selectedMetrics.f1.toFixed(4)
                          : "—"}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                      <div className="text-slate-500">ROC-AUC / PR-AUC</div>
                      <div className="mt-1 text-base font-bold text-slate-900">
                        {selectedMetrics.roc_auc ?? "—"}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        PR-AUC: {selectedMetrics.pr_auc ?? "—"}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                      <div className="text-slate-500">Validation &amp; Mode</div>
                      <div className="mt-1 font-bold text-slate-900">
                        {mlResult.cross_validation?.cv_folds ?? 5}-fold CV
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {mlResult.training_mode || "fast"} • Calibrated:{" "}
                        {selectedDetails?.calibrated ? "Yes" : "No"}
                      </div>
                    </div>
                  </div>

                  {/* Model Comparison + Metric Toggle */}
                  <div className="rounded-xl border border-slate-200 bg-slate-50/50 p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h4 className="text-xs font-semibold text-slate-900">
                          Candidate Model Comparison
                        </h4>
                        <p className="text-[11px] text-slate-500">
                          Selected winner highlighted in blue ({mlResult.model_selection.selection_criterion})
                        </p>
                      </div>
                      <div className="flex flex-wrap gap-1 rounded-lg border border-slate-200 bg-white p-0.5 text-[11px]">
                        {[
                          { id: "accuracy", label: "Accuracy" },
                          { id: "roc_auc", label: "ROC-AUC" },
                          { id: "pr_auc", label: "PR-AUC" },
                          { id: "f1", label: "F1" },
                        ].map((m) => (
                          <button
                            key={m.id}
                            type="button"
                            onClick={() => setComparisonMetric(m.id)}
                            className={`rounded-md px-2.5 py-1 font-medium ${
                              comparisonMetric === m.id
                                ? "bg-blue-700 text-white"
                                : "text-slate-600"
                            }`}
                          >
                            {m.label}
                          </button>
                        ))}
                      </div>
                    </div>
                    <VerticalColumnChart
                      title={`Model Comparison (${comparisonMetric.toUpperCase()})`}
                      items={comparisonItems}
                      valueFormatter={(v) => `${Number(v).toFixed(1)}%`}
                    />
                  </div>

                  {/* ROC Curve & Precision-Recall Curve */}
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <MultiLineChart
                      title="ROC Curve"
                      subtitle={`True Positive Rate vs. False Positive Rate (AUC = ${
                        selectedMetrics.roc_auc ?? "—"
                      })`}
                      series={[
                        {
                          name: selectedDetails?.model || "Selected Model",
                          color: "#1D4ED8",
                          points: selectedDetails?.roc_curve || [],
                        },
                      ]}
                      diagonalBaseline
                      xLabel="False Positive Rate"
                      yMin={0}
                      yMax={1}
                      xFormat={(x) => Number(x).toFixed(2)}
                      yFormat={(y) => Number(y).toFixed(2)}
                    />
                    <MultiLineChart
                      title="Precision-Recall Curve"
                      subtitle={`Precision vs. Recall across probability cutoffs (PR-AUC = ${
                        selectedMetrics.pr_auc ?? "—"
                      })`}
                      series={[
                        {
                          name: selectedDetails?.model || "Selected Model",
                          color: "#0D9488",
                          points: sortedPrCurve,
                        },
                      ]}
                      xLabel="Recall"
                      yMin={0}
                      yMax={1}
                      xFormat={(x) => Number(x).toFixed(2)}
                      yFormat={(y) => Number(y).toFixed(2)}
                    />
                  </div>

                  {/* Confusion Matrix Heatmap & Feature Importance */}
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    {cm && <ConfusionMatrixHeatmap cm={cm} />}
                    <HorizontalBarChart
                      title="Feature Importances"
                      subtitle="Normalized relative importance across retained features"
                      items={featureBarItems}
                      valueFormatter={(v) => `${Number(v).toFixed(1)}%`}
                    />
                  </div>

                  {/* Probability Spread & Risk Distribution */}
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <VerticalColumnChart
                      title="Prediction Probability Distribution"
                      subtitle="Histogram of predicted positive probabilities"
                      items={probDistributionItems}
                      valueFormatter={(v) => Math.round(v).toLocaleString()}
                    />
                    <HorizontalBarChart
                      title="Risk Category Breakdown"
                      subtitle="Counts by High / Medium / Low risk tier"
                      items={riskChartItems}
                      valueFormatter={(v) => Math.round(v).toLocaleString()}
                    />
                  </div>

                  {/* Full Candidate Metrics Table */}
                  <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-3">
                    <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                      <thead className="text-slate-500">
                        <tr>
                          <th className="py-2 pr-3">Model</th>
                          <th className="py-2 pr-3">Thr</th>
                          <th className="py-2 pr-3">CV Acc</th>
                          <th className="py-2 pr-3">Accuracy</th>
                          <th className="py-2 pr-3">Precision</th>
                          <th className="py-2 pr-3">Recall</th>
                          <th className="py-2 pr-3">F1</th>
                          <th className="py-2 pr-3">ROC-AUC</th>
                          <th className="py-2">PR-AUC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 text-slate-700">
                        {mlResult.model_comparison.map((row) => (
                          <tr key={row.model}>
                            <td className="py-2 pr-3 font-semibold text-slate-900">
                              {row.model}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {row.threshold}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {row.cv_accuracy ?? "—"}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {row.accuracy}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {row.precision}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {row.recall}
                            </td>
                            <td className="py-2 pr-3 font-mono">{row.f1}</td>
                            <td className="py-2 pr-3 font-mono">
                              {row.roc_auc ?? "N/A"}
                            </td>
                            <td className="py-2 font-mono">
                              {row.pr_auc ?? "N/A"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
          );
        })()}

      {/* Step 6: Score New Records & Saved Models */}
      <section className="ll-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Score New Records &amp; Saved Models
            </h3>
            <p className="text-xs text-slate-500">
              Upload new CSV records to flag high-risk rows and export results.
            </p>
          </div>
          <button
            type="button"
            onClick={refreshModels}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-300"
          >
            Refresh Saved Models
          </button>
        </div>

        {selectedModelDetail && (
          <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-medium text-slate-700">
                Active Model:{" "}
                <span className="font-semibold text-blue-700">
                  {selectedModelDetail.dataset_name || "Dataset"} —{" "}
                  {selectedModelDetail.target_column || "Outcome"}
                </span>{" "}
                <span className="text-slate-500">
                  ({selectedModelDetail.model_name})
                </span>
              </div>
              <button
                type="button"
                onClick={() => setShowJsonScoring((v) => !v)}
                className="text-[11px] font-medium text-slate-600 hover:text-blue-700"
              >
                {showJsonScoring
                  ? "Hide Single-Record JSON"
                  : "Single-Record JSON Input"}
              </button>
            </div>

            <form
              onSubmit={handlePredictCsv}
              className="flex flex-wrap items-center gap-3"
            >
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setPredictFile(e.target.files?.[0] || null)}
                className="block flex-1 text-xs text-slate-600 file:mr-3 file:rounded-lg file:border file:border-slate-200 file:bg-white file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-700"
              />
              <button
                type="submit"
                disabled={!predictFile || busy}
                className="rounded-lg bg-teal-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
              >
                Score New CSV
              </button>
            </form>

            {showJsonScoring && (
              <div className="space-y-2 border-t border-slate-200 pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-slate-500">
                    Test Individual Record(s) via JSON
                  </span>
                  <input
                    type="number"
                    min="0.01"
                    max="0.99"
                    step="0.01"
                    value={predictThresholdOverride}
                    onChange={(e) =>
                      setPredictThresholdOverride(e.target.value)
                    }
                    placeholder={`Optional cutoff (${selectedModelDetail.threshold})`}
                    className="w-44 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-800"
                  />
                </div>
                <textarea
                  rows={4}
                  value={predictJsonText}
                  onChange={(e) => setPredictJsonText(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white p-2.5 font-mono text-[11px] text-slate-800"
                />
                <button
                  type="button"
                  disabled={busy}
                  onClick={handlePredictJson}
                  className="rounded-lg border border-teal-300 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800 hover:bg-teal-100 disabled:opacity-50"
                >
                  Score Record(s)
                </button>
              </div>
            )}
          </div>
        )}

        {predictionOutput && !mlResult && (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-emerald-900">
                Scored {predictionOutput.total_rows} Records (
                {predictionOutput.positive_predictions} predicted at risk)
              </span>
              <button
                type="button"
                onClick={() =>
                  downloadPredictionsCsv(
                    predictionOutput.predictions,
                    "liftlab_new_predictions.csv"
                  )
                }
                className="rounded-lg border border-emerald-300 bg-white px-3 py-1 text-[11px] font-medium text-emerald-800"
              >
                Download Predictions CSV
              </button>
            </div>
          </div>
        )}

        {models.length === 0 ? (
          <p className="text-xs text-slate-500">
            No saved models yet. Train a model above to begin generating
            predictions.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Dataset &amp; Outcome</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Trained At</th>
                  <th className="py-2 pr-3">Test Accuracy</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-700">
                {models.map((m) => {
                  const isActive = selectedModelId === m.id;
                  const tm = m.evaluation_metrics?.test_metrics || {};
                  const trainedStr = m.created_at
                    ? new Date(m.created_at).toLocaleString()
                    : "—";
                  return (
                    <tr
                      key={m.id}
                      className={isActive ? "bg-blue-50/60" : ""}
                    >
                      <td className="py-2 pr-3">
                        <div className="font-medium text-slate-900">
                          {m.dataset_name || "Dataset unavailable"}
                        </div>
                        <div className="text-[10px] text-slate-500">
                          Target:{" "}
                          {m.target_column || m.target_mapping?.["1"] || "—"}
                        </div>
                      </td>
                      <td className="py-2 pr-3">
                        <div className="font-medium">
                          {m.model_name} (v{m.model_version})
                        </div>
                        <div className="text-[10px] text-slate-500">
                          Cutoff: {m.threshold}
                        </div>
                      </td>
                      <td className="py-2 pr-3 text-[11px] text-slate-500">
                        {trainedStr}
                      </td>
                      <td className="py-2 pr-3 text-[11px] font-medium tabular-nums">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span>
                            {tm.accuracy != null
                              ? `${Number((tm.accuracy * 100).toFixed(1))}% test accuracy`
                              : "—"}
                          </span>
                          {m.affected_by_leakage && (
                            <StatusPill tone="rose">
                              Affected by Leakage
                            </StatusPill>
                          )}
                        </div>
                      </td>
                      <td className="py-2">
                        <div className="flex flex-wrap items-center gap-2">
                          {isActive && (
                            <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-medium text-emerald-800">
                              Selected
                            </span>
                          )}
                          <button
                            type="button"
                            onClick={() => handleLoadModelRun(m)}
                            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-blue-700 hover:border-blue-400"
                          >
                            Select &amp; View
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
