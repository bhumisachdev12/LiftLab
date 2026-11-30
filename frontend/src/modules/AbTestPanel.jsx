import React, { useEffect, useMemo, useState } from "react";
import {
  enqueueAbTest,
  extractApiError,
  fetchExperimentHistory,
  fetchExperimentRun,
  fetchJobStatus,
} from "../api/client";
import {
  ConfidenceIntervalChart,
  HorizontalBarChart,
  VerticalColumnChart,
} from "../components/charts/Charts";
import {
  BigPictureBanner,
  FindingsList,
  GuidedSteps,
  NextActionCallout,
  ResultsHeader,
} from "../components/ResultsFramework";
import { EmptyState } from "../components/UiPrimitives";

export default function AbTestPanel({
  sessionId,
  activeDataset,
  initialRunId,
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

  const [groupColumn, setGroupColumn] = useState("group");
  const [controlLabel, setControlLabel] = useState("control");
  const [treatmentLabel, setTreatmentLabel] = useState("treatment");
  const [conversionColumn, setConversionColumn] = useState("converted");
  const [userIdColumn, setUserIdColumn] = useState("");
  const [cupedCovariate, setCupedCovariate] = useState("");
  const [guardrailColumns, setGuardrailColumns] = useState([]);
  const [segmentColumns, setSegmentColumns] = useState([]);
  const [alpha, setAlpha] = useState(0.05);
  const [showAdvancedConfig, setShowAdvancedConfig] = useState(false);

  const [activeJob, setActiveJob] = useState(null);
  const [activeRunId, setActiveRunId] = useState(null);
  const [abResult, setAbResult] = useState(null);
  const [viewMode, setViewMode] = useState("business");
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const isObservational = activeDataset?.study_design === "observational";

  const selectedGroupMeta = useMemo(
    () => columns.find((c) => c.name === groupColumn) || null,
    [columns, groupColumn]
  );

  const groupOptions = useMemo(() => {
    if (!selectedGroupMeta) return [];
    if (
      Array.isArray(selectedGroupMeta.top_values) &&
      selectedGroupMeta.top_values.length > 0 &&
      (selectedGroupMeta.unique_count || 0) <= 20
    ) {
      return selectedGroupMeta.top_values.map((t) => ({
        value: String(t.value),
        count: Number(t.count || 0),
      }));
    }
    if (Array.isArray(selectedGroupMeta.binary_values)) {
      return selectedGroupMeta.binary_values.map((v) => ({
        value: String(v),
        count: null,
      }));
    }
    return [];
  }, [selectedGroupMeta]);

  const isMultiArmGroup =
    (selectedGroupMeta?.unique_count || groupOptions.length) > 2;
  const hasBlockingQualityErrors =
    (activeDataset?.profile?.experiment_quality?.blocking_errors?.length || 0) > 0;
  const sameGroupAndConversion =
    Boolean(groupColumn && conversionColumn && groupColumn === conversionColumn);
  const sameGroupLabels =
    Boolean(controlLabel && treatmentLabel && controlLabel === treatmentLabel);

  const numericColumns = useMemo(
    () =>
      columns.filter(
        (c) =>
          c.inferred_type === "numeric" &&
          c.name !== conversionColumn &&
          c.name !== userIdColumn &&
          !guardrailColumns.includes(c.name)
      ),
    [columns, conversionColumn, userIdColumn, guardrailColumns]
  );

  useEffect(() => {
    if (!activeDataset) return;
    const names = columns.map((c) => c.name);
    const assignmentHints = [
      "group",
      "variant",
      "arm",
      "treatment",
      "bucket",
      "cohort",
      "split",
    ];
    const outcomeHints = new Set(["converted", "conversion", "reward", "revenue", "outcome"]);
    const defaultGroup =
      names.find((n) => assignmentHints.includes(n.toLowerCase())) ||
      columns.find(
        (c) =>
          !c.is_potential_identifier &&
          !outcomeHints.has(c.name.toLowerCase()) &&
          (c.unique_count || 0) >= 2 &&
          (c.unique_count || 0) <= 10 &&
          c.inferred_type === "categorical"
      )?.name ||
      binaryCandidates.find((c) => !outcomeHints.has(c.toLowerCase())) ||
      names.find((n) => !outcomeHints.has(n.toLowerCase())) ||
      names[0] ||
      "";
    const defaultConv =
      names.find((n) => n.toLowerCase() === "converted" && n !== defaultGroup) ||
      names.find((n) => n.toLowerCase() === "conversion" && n !== defaultGroup) ||
      binaryCandidates.find((c) => c !== defaultGroup) ||
      names.find((n) => n !== defaultGroup) ||
      "";
    const defaultUid =
      names.find((n) => n.toLowerCase().includes("user_id")) || "";
    const defaultCov =
      names.find(
        (n) =>
          n.toLowerCase().includes("pre_experiment") ||
          n.toLowerCase().includes("pre_period")
      ) || "";

    setGroupColumn(defaultGroup);
    setConversionColumn(defaultConv);
    setUserIdColumn(defaultUid);
    setCupedCovariate(defaultCov);
    setGuardrailColumns([]);
    setSegmentColumns([]);
    setErrorMsg("");
  }, [activeDataset, columns, binaryCandidates]);

  useEffect(() => {
    if (groupOptions.length >= 2) {
      const vals = groupOptions.map((o) => o.value);
      const ctrl =
        vals.find((v) => v.toLowerCase().includes("control")) || vals[0];
      const trt = vals.find((v) => v !== ctrl) || vals[1];
      setControlLabel(ctrl);
      setTreatmentLabel(trt);
    }
  }, [groupColumn, groupOptions]);

  const refreshHistory = async () => {
    try {
      const rows = await fetchExperimentHistory(sessionId, "ab_test");
      setHistory(rows);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshHistory();
  }, [sessionId]);

  const handleLoadRun = async (runId) => {
    if (!runId) return;
    setErrorMsg("");
    try {
      const run = await fetchExperimentRun(runId, sessionId);
      if (run.config_json) {
        if (run.config_json.group_column) setGroupColumn(run.config_json.group_column);
        if (run.config_json.control_label) setControlLabel(run.config_json.control_label);
        if (run.config_json.treatment_label) setTreatmentLabel(run.config_json.treatment_label);
        if (run.config_json.conversion_column) setConversionColumn(run.config_json.conversion_column);
      }
      if (run.result_json) {
        setAbResult(run.result_json);
        setActiveRunId(runId);
        onRunCompleted?.(runId);
      }
    } catch (err) {
      setErrorMsg(extractApiError(err));
    }
  };

  useEffect(() => {
    if (initialRunId && initialRunId !== activeRunId) {
      handleLoadRun(initialRunId);
    }
  }, [initialRunId]);

  useEffect(() => {
    if (
      !activeJob ||
      activeJob.status === "completed" ||
      activeJob.status === "failed"
    ) {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const updated = await fetchJobStatus(activeJob.id);
        setActiveJob(updated);
        if (updated.status === "completed") {
          setAbResult(updated.result_json);
          setActiveRunId(updated.experiment_run_id);
          await refreshHistory();
          onRunCompleted?.(updated.experiment_run_id);
        } else if (updated.status === "failed") {
          setErrorMsg(updated.last_error || "A/B test execution failed.");
        }
      } catch (err) {
        setErrorMsg(extractApiError(err));
      }
    }, 800);
    return () => clearInterval(timer);
  }, [activeJob]);

  const toggleItem = (setter, col) => {
    setter((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleRunExperiment = async () => {
    if (!activeDataset) return;
    if (hasBlockingQualityErrors || sameGroupAndConversion || sameGroupLabels) {
      return;
    }
    setBusy(true);
    setErrorMsg("");
    setAbResult(null);
    try {
      const resp = await enqueueAbTest({
        dataset_id: activeDataset.id,
        group_column: groupColumn,
        control_label: controlLabel,
        treatment_label: treatmentLabel,
        conversion_column: conversionColumn,
        user_id_column: userIdColumn || null,
        cuped_covariate_column: cupedCovariate || null,
        guardrail_columns: guardrailColumns,
        segment_columns: segmentColumns,
        alpha: Number(alpha),
        allow_multi_arm_subset: isMultiArmGroup,
      });
      setActiveRunId(resp.run_id);
      setActiveJob({
        id: resp.job_id,
        status: resp.status,
        progress_pct: 0,
        progress_stage: "queued",
      });
    } catch (err) {
      setErrorMsg(extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const primary = abResult?.primary_metrics;
  const cuped = abResult?.cuped;
  const currentStep = abResult ? 4 : activeDataset && !isObservational ? 2 : 0;

  return (
    <div className="ll-fade-in space-y-6">
      {errorMsg && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {errorMsg}
        </div>
      )}

      {/* Guided A/B Setup */}
      <section className="ll-card p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Compare two versions cleanly
            </h2>
            <p className="text-xs text-slate-500">
              Find out which version performed better, whether the improvement is
              convincing enough to act on, and if you should adopt it.
            </p>
          </div>
          {activeDataset && !isObservational && (
            <button
              type="button"
              onClick={() => setShowAdvancedConfig((v) => !v)}
              className="ll-btn-secondary"
            >
              {showAdvancedConfig
                ? "Hide Advanced Options"
                : "CUPED, Guardrails & Segments"}
            </button>
          )}
        </div>

        <GuidedSteps
          steps={[
            "Load test data",
            "Identify versions",
            "Select conversion goal",
            "Run comparison",
            "Decide next step",
          ]}
          currentStep={currentStep}
        />

        {!activeDataset ? (
          <EmptyState
            title="No experiment data selected yet"
            description="Upload a randomized A/B CSV dataset or load the built-in Randomized Marketing A/B sample from Datasets."
            actionLabel={onNavigate ? "Go to Datasets" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
          />
        ) : isObservational ? (
          <EmptyState
            title={`'${activeDataset.name}' is observational business data`}
            description="Observational datasets are great for Predictive ML, but A/B Testing requires users to be randomly split between control and treatment."
            actionLabel={onNavigate ? "Switch Dataset" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
            secondaryLabel={onNavigate ? "Open Predictive ML" : undefined}
            onSecondary={onNavigate ? () => onNavigate("ml") : undefined}
          />
        ) : (
          <>
            {activeDataset.profile?.experiment_quality?.evaluated &&
              (activeDataset.profile.experiment_quality.blocking_errors?.length >
                0 ||
                activeDataset.profile.experiment_quality.warnings?.length >
                  0) && (
                <div className="space-y-2">
                  {activeDataset.profile.experiment_quality.blocking_errors
                    ?.length > 0 && (
                    <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-900 space-y-1">
                      <div className="font-semibold">
                        Data Quality Blocking Errors Detected
                      </div>
                      {activeDataset.profile.experiment_quality.blocking_errors.map(
                        (err, idx) => (
                          <div key={`${err.code}-${idx}`}>
                            • <strong>{err.title}:</strong> {err.message}
                          </div>
                        )
                      )}
                    </div>
                  )}
                  {activeDataset.profile.experiment_quality.warnings?.length >
                    0 && (
                    <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900 space-y-1">
                      <div className="font-semibold">
                        Data Quality Warnings Detected
                      </div>
                      {activeDataset.profile.experiment_quality.warnings.map(
                        (warn, idx) => (
                          <div key={`${warn.code}-${idx}`}>
                            • <strong>{warn.title}:</strong> {warn.message}
                          </div>
                        )
                      )}
                    </div>
                  )}
                </div>
              )}

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  Group Column
                </label>
                <select
                  value={groupColumn}
                  onChange={(e) => setGroupColumn(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  Baseline (Control)
                </label>
                {groupOptions.length >= 2 ? (
                  <select
                    value={controlLabel}
                    onChange={(e) => setControlLabel(e.target.value)}
                    className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                  >
                    {groupOptions.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.value}
                        {opt.count != null ? ` (${opt.count.toLocaleString()} users)` : ""}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={controlLabel}
                    onChange={(e) => setControlLabel(e.target.value)}
                    className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                  />
                )}
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  New Variant (Treatment)
                </label>
                {groupOptions.length >= 2 ? (
                  <select
                    value={treatmentLabel}
                    onChange={(e) => setTreatmentLabel(e.target.value)}
                    className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                  >
                    {groupOptions.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.value}
                        {opt.count != null ? ` (${opt.count.toLocaleString()} users)` : ""}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={treatmentLabel}
                    onChange={(e) => setTreatmentLabel(e.target.value)}
                    className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                  />
                )}
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  Conversion Outcome (0/1)
                </label>
                <select
                  value={conversionColumn}
                  onChange={(e) => setConversionColumn(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {showAdvancedConfig && (
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-4">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      User ID Column (Deduplication)
                    </label>
                    <select
                      value={userIdColumn}
                      onChange={(e) => setUserIdColumn(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    >
                      <option value="">None</option>
                      {columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      CUPED Pre-Experiment Covariate
                    </label>
                    <select
                      value={cupedCovariate}
                      onChange={(e) => setCupedCovariate(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    >
                      <option value="">Disabled</option>
                      {numericColumns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-600">
                      Significance Level (Alpha)
                    </label>
                    <select
                      value={alpha}
                      onChange={(e) => setAlpha(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    >
                      <option value={0.01}>0.01 (Strict)</option>
                      <option value={0.05}>0.05 (Standard)</option>
                      <option value={0.1}>0.10 (Relaxed)</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <span className="mb-1.5 block text-xs font-medium text-slate-600">
                      Guardrail Metrics (Safety Checks)
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {columns
                        .filter(
                          (c) =>
                            c.inferred_type === "numeric" &&
                            c.name !== conversionColumn &&
                            c.name !== userIdColumn &&
                            c.name !== cupedCovariate
                        )
                        .map((c) => (
                          <label
                            key={c.name}
                            className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700"
                          >
                            <input
                              type="checkbox"
                              checked={guardrailColumns.includes(c.name)}
                              onChange={() =>
                                toggleItem(setGuardrailColumns, c.name)
                              }
                            />
                            <span>{c.name}</span>
                          </label>
                        ))}
                    </div>
                  </div>

                  <div>
                    <span className="mb-1.5 block text-xs font-medium text-slate-600">
                      Segments to Break Down
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {columns
                        .filter(
                          (c) =>
                            c.inferred_type === "categorical" &&
                            c.name !== groupColumn
                        )
                        .map((c) => (
                          <label
                            key={c.name}
                            className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700"
                          >
                            <input
                              type="checkbox"
                              checked={segmentColumns.includes(c.name)}
                              onChange={() =>
                                toggleItem(setSegmentColumns, c.name)
                              }
                            />
                            <span>{c.name}</span>
                          </label>
                        ))}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {groupOptions.length > 0 && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700 flex flex-wrap items-center gap-x-4 gap-y-1">
                <span className="font-medium text-slate-800">
                  Groups in <code className="font-mono">{groupColumn}</code>:
                </span>
                {groupOptions.map((opt) => {
                  const isExcluded =
                    isMultiArmGroup &&
                    opt.value !== controlLabel &&
                    opt.value !== treatmentLabel;
                  return (
                    <span
                      key={opt.value}
                      className={isExcluded ? "text-slate-400 line-through" : "text-slate-700"}
                    >
                      <strong>{opt.value}</strong>
                      {opt.count != null ? ` (${opt.count.toLocaleString()})` : ""}
                      {isExcluded ? " [excluded]" : ""}
                    </span>
                  );
                })}
              </div>
            )}

            {(sameGroupAndConversion || sameGroupLabels) && (
              <div className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
                {sameGroupAndConversion
                  ? `Assignment column '${groupColumn}' and conversion outcome column '${conversionColumn}' must be different.`
                  : "Baseline (Control) and New Variant (Treatment) groups must be distinct."}
              </div>
            )}

            <div className="flex items-center gap-3">
              <button
                type="button"
                disabled={
                  busy ||
                  hasBlockingQualityErrors ||
                  sameGroupAndConversion ||
                  sameGroupLabels ||
                  !groupColumn ||
                  !conversionColumn
                }
                onClick={handleRunExperiment}
                className="rounded-lg bg-blue-700 px-5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50 transition"
              >
                {busy ? "Running..." : "Run Experiment"}
              </button>
              {cupedCovariate && (
                <span className="text-xs text-teal-700">
                  CUPED enabled using <code className="font-mono">{cupedCovariate}</code>
                </span>
              )}
            </div>
          </>
        )}

        {activeJob && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-800">
                {activeJob.status === "completed"
                  ? "Experiment Complete"
                  : activeJob.status === "failed"
                  ? "Experiment Failed"
                  : "Analyzing control vs. treatment performance..."}
              </span>
              <span className="font-mono text-slate-500">
                {activeJob.progress_pct}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
              <div
                className="h-full bg-blue-700 transition-all"
                style={{ width: `${activeJob.progress_pct || 0}%` }}
              />
            </div>
          </div>
        )}
      </section>

      {/* Results Presentation (5-part story + Business vs Technical View + Charts) */}
      {abResult && primary && (() => {
        const ctrl = primary.groups.control;
        const trt = primary.groups.treatment;
        const sig = primary.hypothesis_test.statistically_significant;
        const liftPp = primary.lift.absolute_lift_pp;
        const verdict = abResult.decision.verdict;
        const srmPassed = abResult.validation.srm.passed;

        const ciBounds = primary.hypothesis_test?.confidence_interval;
        const ciLo = ciBounds ? (ciBounds[0] * 100).toFixed(2) : null;
        const ciHi = ciBounds ? (ciBounds[1] * 100).toFixed(2) : null;
        const totalUsers = ctrl.users + trt.users;
        const winnerLabel = liftPp >= 0 ? treatmentLabel : controlLabel;

        const bigHeadline = !srmPassed
          ? `Traffic between ${controlLabel} and ${treatmentLabel} was split unevenly—verify setup before deciding.`
          : sig && liftPp > 0
          ? `${treatmentLabel} outperformed ${controlLabel} and is bringing in more conversions.`
          : sig && liftPp < 0
          ? `${controlLabel} outperformed ${treatmentLabel}—keep the existing version.`
          : `${treatmentLabel} and ${controlLabel} performed similarly—not enough difference to pick a clear winner yet.`;

        const bigSupporting = !srmPassed
          ? "One group received noticeably more traffic than expected, which can skew results."
          : sig
          ? `Based on ${totalUsers.toLocaleString()} users, the improvement is statistically convincing rather than random chance.`
          : `Although ${winnerLabel} is slightly ahead in this sample (${ctrl.conversion_rate !== trt.conversion_rate ? `${liftPp >= 0 ? "+" : ""}${liftPp.toFixed(2)} pp` : "tied"}), the difference could still be normal day-to-day variation.`;

        const abFindings = [
          `${treatmentLabel} converted ${(trt.conversion_rate * 100).toFixed(
            2
          )}% (${trt.conversions.toLocaleString()} of ${trt.users.toLocaleString()}) versus ${(
            ctrl.conversion_rate * 100
          ).toFixed(2)}% (${ctrl.conversions.toLocaleString()} of ${ctrl.users.toLocaleString()}) for ${controlLabel}.`,
          `Absolute improvement is ${liftPp >= 0 ? "+" : ""}${liftPp.toFixed(
            2
          )} percentage points${
            primary.lift.relative_lift_pct != null
              ? ` (${primary.lift.relative_lift_pct >= 0 ? "+" : ""}${primary.lift.relative_lift_pct.toFixed(
                  1
                )}% relative change)`
              : ""
          }.`,
          ciLo != null && ciHi != null
            ? `The data supports an impact between ${ciLo}% and ${ciHi}%.`
            : null,
          cuped
            ? `Adjusting for prior user activity (${cuped.covariate_column}) reduced background noise by ${cuped.variance_reduction_pct.toFixed(
                1
              )}%.`
            : abResult.guardrails?.evaluated
            ? abResult.guardrails.metrics.some((m) => m.significant)
              ? "Warning: At least one safety metric changed significantly—check Technical View before launching."
              : "All checked safety guardrail metrics remained stable."
            : null,
        ].filter(Boolean);

        const nextStepText = !srmPassed
          ? "Investigate why traffic wasn't split evenly before rolling out any change."
          : sig && liftPp > 0
          ? `Switching to ${treatmentLabel} is recommended.`
          : sig && liftPp < 0
          ? `Keep ${controlLabel} live and avoid switching to ${treatmentLabel}.`
          : "Keep gathering data or test a stronger variation before making a change.";

        const headerBadgeText =
          viewMode === "business"
            ? !srmPassed
              ? "Check Traffic Split"
              : sig
              ? "Convincing Result"
              : "Too Close to Call"
            : srmPassed
            ? "Traffic Split Balanced"
            : "Traffic Split Imbalance Warning";

        const headerBadgeTone = !srmPassed
          ? "rose"
          : sig && liftPp > 0
          ? "success"
          : sig && liftPp < 0
          ? "amber"
          : "neutral";

        return (
          <section className="ll-card p-6 space-y-6">
            <ResultsHeader
              title={
                viewMode === "business"
                  ? sig && liftPp > 0
                    ? `${treatmentLabel} is winning`
                    : sig && liftPp < 0
                    ? `${controlLabel} stays ahead`
                    : "No clear winner yet"
                  : `Experiment Result: ${verdict}`
              }
              subtitle={
                viewMode === "business"
                  ? `Goal: ${abResult.conversion_column || conversionColumn} • ${totalUsers.toLocaleString()} users included`
                  : abResult.decision.explanation
              }
              badgeText={headerBadgeText}
              badgeTone={headerBadgeTone}
              viewMode={viewMode}
              onViewModeChange={setViewMode}
              onOpenAnalyst={
                activeRunId ? () => onOpenAnalyst?.(activeRunId) : null
              }
            />

            {(primary.extreme_conversion_anomaly ||
              (abResult.validation?.warnings?.length || 0) > 0) && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900 space-y-1">
                <div className="font-semibold">
                  Experiment Integrity Warnings
                </div>
                {(abResult.validation?.warnings || []).map((w, idx) => (
                  <div key={idx}>• {w}</div>
                ))}
              </div>
            )}

            {viewMode === "business" ? (
              <div className="space-y-6">
                {/* A. The Big Picture */}
                <BigPictureBanner
                  tone={!srmPassed ? "rose" : sig && liftPp > 0 ? "success" : "blue"}
                  headline={bigHeadline}
                  supporting={bigSupporting}
                  metrics={[
                    {
                      label: `${controlLabel} Rate`,
                      value: `${(ctrl.conversion_rate * 100).toFixed(2)}%`,
                    },
                    {
                      label: `${treatmentLabel} Rate`,
                      value: `${(trt.conversion_rate * 100).toFixed(2)}%`,
                    },
                    {
                      label: "Absolute Improvement",
                      value: `${liftPp >= 0 ? "+" : ""}${liftPp.toFixed(2)} pp`,
                    },
                    {
                      label: "Relative Improvement",
                      value:
                        primary.lift.relative_lift_pct != null
                          ? `${primary.lift.relative_lift_pct >= 0 ? "+" : ""}${primary.lift.relative_lift_pct.toFixed(
                              1
                            )}%`
                          : "—",
                    },
                  ]}
                />

                {/* B. What We Found */}
                <FindingsList title="What We Found" items={abFindings} />

                {/* C. Visual Insights */}
                <div className="space-y-2.5">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Visual Insights
                  </h4>
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <VerticalColumnChart
                      title="Conversion Rate by Version"
                      subtitle={`${winnerLabel} leads by ${Math.abs(
                        liftPp
                      ).toFixed(2)} percentage points`}
                      items={[
                        {
                          label: controlLabel,
                          value: ctrl.conversion_rate * 100,
                          color: "#64748B",
                        },
                        {
                          label: treatmentLabel,
                          value: trt.conversion_rate * 100,
                          color: liftPp >= 0 ? "#0D9488" : "#BE123C",
                        },
                      ]}
                      valueFormatter={(v) => `${Number(v).toFixed(2)}%`}
                    />

                    <VerticalColumnChart
                      title="People Included in Each Version"
                      subtitle={
                        srmPassed
                          ? "Both versions received a balanced share of visitors"
                          : "Uneven traffic split detected—verify your assignment setup"
                      }
                      items={[
                        { label: controlLabel, value: ctrl.users, color: "#1D4ED8" },
                        { label: treatmentLabel, value: trt.users, color: "#0D9488" },
                      ]}
                      valueFormatter={(v) => Math.round(v).toLocaleString()}
                    />
                  </div>

                  <ConfidenceIntervalChart
                    primary={primary}
                    cuped={cuped}
                    plainLanguage
                    takeaway={
                      ciLo != null && ciHi != null
                        ? `Improvement is likely between ${ciLo}% and ${ciHi}% (${
                            Number(ciLo) > 0
                              ? "entirely positive—supports a genuine gain"
                              : Number(ciHi) < 0
                              ? "entirely negative—original performs better"
                              : "crosses 0%—results could still go either way"
                          }).`
                        : ""
                    }
                  />
                </div>

                {/* D. What Should You Do Next? */}
                <NextActionCallout onTechnical={() => setViewMode("technical")}>
                  {nextStepText}
                </NextActionCallout>
              </div>
            ) : (
              <div className="space-y-5">
                {/* Technical View */}
                <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Absolute Lift</div>
                    <div className="mt-1 text-base font-bold text-slate-900">
                      {liftPp >= 0 ? "+" : ""}
                      {liftPp.toFixed(2)} pp
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Rel:{" "}
                      {primary.lift.relative_lift_pct != null
                        ? `${primary.lift.relative_lift_pct.toFixed(2)}%`
                        : "N/A"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Chance of Random Result (p-value)</div>
                    <div className="mt-1 text-base font-bold text-slate-900 tabular-nums">
                      p = {primary.hypothesis_test.p_value}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Z = {primary.hypothesis_test.z_statistic} (alpha=
                      {primary.alpha})
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Cohen&apos;s h</div>
                    <div className="mt-1 text-base font-bold text-slate-900">
                      {primary.effect_size.cohens_h}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      {primary.effect_size.interpretation}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Observed Power / SRM</div>
                    <div className="mt-1 text-base font-bold text-slate-900">
                      {(primary.power.observed_power * 100).toFixed(1)}%
                    </div>
                    <div className="text-[11px] text-slate-500">
                      SRM p = {abResult.validation.srm.p_value}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <HorizontalBarChart
                    title="Group Conversion Rates & Wilson 95% CIs"
                    items={[
                      {
                        label: `${controlLabel} (${ctrl.conversions}/${ctrl.users})`,
                        value: ctrl.conversion_rate * 100,
                        color: "#64748B",
                      },
                      {
                        label: `${treatmentLabel} (${trt.conversions}/${trt.users})`,
                        value: trt.conversion_rate * 100,
                        color: "#0D9488",
                      },
                    ]}
                    valueFormatter={(v) => `${v.toFixed(2)}%`}
                  />
                  <ConfidenceIntervalChart primary={primary} cuped={cuped} />
                </div>

                {cuped && (
                  <div className="rounded-xl border border-teal-200 bg-teal-50/60 p-4 space-y-2 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-teal-900">
                        CUPED Variance Reduction ({cuped.covariate_column})
                      </span>
                      <span className="rounded-full bg-teal-100 px-2.5 py-0.5 font-semibold text-teal-900">
                        -{cuped.variance_reduction_pct.toFixed(2)}% variance
                      </span>
                    </div>
                    <p className="text-slate-700">{cuped.note}</p>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 font-mono text-[11px] text-slate-800">
                      <div>Corr: {cuped.covariate_outcome_correlation}</div>
                      <div>Theta: {cuped.theta}</div>
                      <div>
                        SE: {cuped.original_se} → {cuped.adjusted_se}
                      </div>
                      <div>Adj. p: {cuped.adjusted_p_value}</div>
                    </div>
                  </div>
                )}

                {abResult.guardrails?.evaluated && (
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                      <thead className="bg-slate-50 text-slate-600">
                        <tr>
                          <th className="px-3 py-2">Guardrail Metric</th>
                          <th className="px-3 py-2">Test</th>
                          <th className="px-3 py-2">Control Mean</th>
                          <th className="px-3 py-2">Treatment Mean</th>
                          <th className="px-3 py-2">Bonferroni P</th>
                          <th className="px-3 py-2">Significant</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                        {abResult.guardrails.metrics.map((m) => (
                          <tr key={m.metric}>
                            <td className="px-3 py-1.5 font-mono">{m.metric}</td>
                            <td className="px-3 py-1.5">{m.test}</td>
                            <td className="px-3 py-1.5">{m.control_mean}</td>
                            <td className="px-3 py-1.5">{m.treatment_mean}</td>
                            <td className="px-3 py-1.5">{m.adjusted_p_value}</td>
                            <td className="px-3 py-1.5">
                              {m.significant ? "Yes" : "No"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {abResult.segments?.evaluated && (
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                      <thead className="bg-slate-50 text-slate-600">
                        <tr>
                          <th className="px-3 py-2">Segment</th>
                          <th className="px-3 py-2">Control</th>
                          <th className="px-3 py-2">Treatment</th>
                          <th className="px-3 py-2">Abs Lift (pp)</th>
                          <th className="px-3 py-2">BH-FDR P</th>
                          <th className="px-3 py-2">Sig.</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                        {abResult.segments.segments.map((s) => (
                          <tr key={`${s.segment_column}:${s.segment}`}>
                            <td className="px-3 py-1.5">
                              {s.segment_column}: {s.segment}
                            </td>
                            <td className="px-3 py-1.5">
                              {(s.control_rate * 100).toFixed(2)}%
                            </td>
                            <td className="px-3 py-1.5">
                              {(s.treatment_rate * 100).toFixed(2)}%
                            </td>
                            <td className="px-3 py-1.5">
                              {(s.absolute_lift * 100).toFixed(2)}
                            </td>
                            <td className="px-3 py-1.5">{s.fdr_adjusted_p_value}</td>
                            <td className="px-3 py-1.5">
                              {s.fdr_significant ? "Yes" : "No"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </section>
        );
      })()}

      {/* Session A/B History */}
      <section className="ll-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">
            Recent A/B Experiments
          </h3>
          <button
            type="button"
            onClick={refreshHistory}
            className="rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-600 hover:border-blue-400"
          >
            Refresh
          </button>
        </div>
        {history.length === 0 ? (
          <p className="text-xs text-slate-500">
            No A/B experiments run in this session yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="text-slate-500">
                <tr>
                  <th className="py-1.5 pr-3">Summary</th>
                  <th className="py-1.5 pr-3">Status</th>
                  <th className="py-1.5 pr-3">Date</th>
                  <th className="py-1.5">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-800">
                {history.map((h) => (
                  <tr key={h.id}>
                    <td className="py-2 pr-3 font-medium">{h.headline}</td>
                    <td className="py-2 pr-3 uppercase text-[11px]">
                      {h.status}
                    </td>
                    <td className="py-2 pr-3 text-slate-500">
                      {new Date(h.created_at).toLocaleString()}
                    </td>
                    <td className="py-2">
                      <button
                        type="button"
                        onClick={() => handleLoadRun(h.id)}
                        className="rounded border border-slate-200 px-2.5 py-0.5 text-[11px] font-medium text-blue-700 hover:border-blue-400"
                      >
                        Load Result
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
