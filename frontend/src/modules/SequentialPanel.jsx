import React, { useEffect, useMemo, useState } from "react";
import {
  enqueueSequentialTest,
  extractApiError,
  fetchExperimentHistory,
  fetchExperimentRun,
  fetchJobStatus,
} from "../api/client";
import { MultiLineChart } from "../components/charts/Charts";
import {
  BigPictureBanner,
  FindingsList,
  GuidedSteps,
  NextActionCallout,
  ResultsHeader,
} from "../components/ResultsFramework";
import { EmptyState } from "../components/UiPrimitives";

const DECISION_LABELS = {
  STOP_EFFICACY: {
    business: "Stop Early — Clear Winner Found",
    tone: "success",
  },
  STOP_FUTILITY: {
    business: "Stop Early — Unlikely to Show Meaningful Improvement",
    tone: "amber",
  },
  CONTINUE: {
    business: "Keep Running — Need More Evidence",
    tone: "blue",
  },
};

export default function SequentialPanel({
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

  const [method, setMethod] = useState("msprt");
  const [alpha, setAlpha] = useState(0.05);
  const [minSamplePerGroup, setMinSamplePerGroup] = useState(50);
  const [msprtTau, setMsprtTau] = useState(0.05);
  const [plannedMaxN, setPlannedMaxN] = useState("");
  const [enableFutility, setEnableFutility] = useState(true);
  const [futilityMde, setFutilityMde] = useState(0.03);
  const [futilityCpThreshold, setFutilityCpThreshold] = useState(0.10);
  const [futilityMinInfoFraction, setFutilityMinInfoFraction] = useState(0.35);
  const [showAdvancedConfig, setShowAdvancedConfig] = useState(false);

  const [checkpointColumn, setCheckpointColumn] = useState("checkpoint");
  const [numCheckpoints, setNumCheckpoints] = useState(10);
  const [groupColumn, setGroupColumn] = useState("group");
  const [controlLabel, setControlLabel] = useState("control");
  const [treatmentLabel, setTreatmentLabel] = useState("treatment");
  const [conversionColumn, setConversionColumn] = useState("converted");

  const [activeJob, setActiveJob] = useState(null);
  const [activeRunId, setActiveRunId] = useState(null);
  const [seqResult, setSeqResult] = useState(null);
  const [viewMode, setViewMode] = useState("business");
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const allowedEngines = activeDataset?.profile?.allowed_engines || [];
  const isDatasetAllowed =
    !activeDataset || allowedEngines.includes("sequential");

  useEffect(() => {
    if (!activeDataset) return;
    const names = columns.map((c) => c.name);
    const hasCkpt = names.find((n) =>
      ["checkpoint", "step", "batch", "day"].includes(n.toLowerCase())
    );
    const defaultGroup =
      names.find((n) => n.toLowerCase() === "group") ||
      binaryCandidates.find((c) => c !== "converted") ||
      names[0] ||
      "";
    const defaultConv =
      names.find((n) => n.toLowerCase() === "converted") ||
      binaryCandidates.find((c) => c !== defaultGroup) ||
      names[1] ||
      "";

    setCheckpointColumn(hasCkpt || "");
    setGroupColumn(defaultGroup);
    setConversionColumn(defaultConv);
    setErrorMsg("");
  }, [activeDataset, columns, binaryCandidates]);

  useEffect(() => {
    const colMeta = columns.find((c) => c.name === groupColumn);
    if (colMeta?.binary_values?.length === 2) {
      const vals = colMeta.binary_values;
      const ctrl =
        vals.find((v) => v.toLowerCase().includes("control")) || vals[0];
      const trt = vals.find((v) => v !== ctrl) || vals[1];
      setControlLabel(ctrl);
      setTreatmentLabel(trt);
    }
  }, [groupColumn, columns]);

  const refreshHistory = async () => {
    try {
      const rows = await fetchExperimentHistory(sessionId, "sequential");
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
      if (run.result_json) {
        setSeqResult(run.result_json);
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
          setSeqResult(updated.result_json);
          setActiveRunId(updated.experiment_run_id);
          await refreshHistory();
          onRunCompleted?.(updated.experiment_run_id);
        } else if (updated.status === "failed") {
          setErrorMsg(updated.last_error || "Sequential analysis failed.");
        }
      } catch (err) {
        setErrorMsg(extractApiError(err));
      }
    }, 800);
    return () => clearInterval(timer);
  }, [activeJob]);

  const handleRun = async () => {
    if (!activeDataset) return;
    setBusy(true);
    setErrorMsg("");
    setSeqResult(null);
    try {
      const resp = await enqueueSequentialTest({
        dataset_id: activeDataset.id,
        checkpoint_column: checkpointColumn || null,
        num_checkpoints: Number(numCheckpoints),
        group_column: groupColumn,
        control_label: controlLabel,
        treatment_label: treatmentLabel,
        conversion_column: conversionColumn,
        method,
        alpha: Number(alpha),
        min_sample_per_group: Number(minSamplePerGroup),
        msprt_tau: Number(msprtTau),
        planned_max_n: plannedMaxN !== "" ? Number(plannedMaxN) : null,
        enable_futility: Boolean(enableFutility),
        futility_mde: Number(futilityMde),
        futility_cp_threshold: Number(futilityCpThreshold),
        futility_min_info_fraction: Number(futilityMinInfoFraction),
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

  const summary = seqResult?.current_summary;
  const checkpoints = seqResult?.checkpoints || [];
  const isMsprt = seqResult?.method === "msprt";
  const decisionMeta =
    DECISION_LABELS[seqResult?.current_decision] || {
      business: seqResult?.current_decision || "Result",
      tone: "neutral",
    };

  const currentStep = seqResult ? 2 : activeDataset && isDatasetAllowed ? 1 : 0;

  return (
    <div className="ll-fade-in space-y-6">
      {errorMsg && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {errorMsg}
        </div>
      )}

      {/* Guided Setup */}
      <section className="ll-card p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Check your results as your experiment progresses
            </h2>
            <p className="text-xs text-slate-500">
              Monitor incoming checkpoints safely without false alarms—know
              whether you have reached a clear decision or should keep
              collecting data.
            </p>
          </div>
          {activeDataset && isDatasetAllowed && (
            <button
              type="button"
              onClick={() => setShowAdvancedConfig((v) => !v)}
              className="ll-btn-secondary"
            >
              {showAdvancedConfig
                ? "Hide Statistical Settings"
                : "Method & Alpha Settings"}
            </button>
          )}
        </div>

        <GuidedSteps
          steps={[
            "Set check-in rules",
            "Submit checkpoint data",
            "See if it is ready to decide",
          ]}
          currentStep={currentStep}
        />

        {!activeDataset ? (
          <EmptyState
            title="No sequential or randomized data selected yet"
            description="Upload an experiment checkpoint CSV or load a built-in Sequential / A/B sample from Datasets."
            actionLabel={onNavigate ? "Go to Datasets" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
          />
        ) : !isDatasetAllowed ? (
          <EmptyState
            title={`'${activeDataset.name}' cannot run sequential monitoring`}
            description={`This dataset is tagged as ${activeDataset.study_design}. Choose a sequential or randomized experiment dataset to check progress safely.`}
            actionLabel={onNavigate ? "Switch Dataset" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
          />
        ) : (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  Monitoring Approach
                </label>
                <select
                  value={method}
                  onChange={(e) => setMethod(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  <option value="msprt">Continuous Monitoring (check anytime)</option>
                  <option value="alpha_spending">Scheduled Check-ins</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">
                  Checkpoint Column
                </label>
                <select
                  value={checkpointColumn}
                  onChange={(e) => setCheckpointColumn(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  <option value="">Auto-split into batches</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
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
                  Conversion Column (0/1)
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
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 grid grid-cols-1 gap-3 sm:grid-cols-4 text-xs">
                <div>
                  <label className="mb-1 block font-medium text-slate-600">
                    Alpha
                  </label>
                  <select
                    value={alpha}
                    onChange={(e) => setAlpha(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                  >
                    <option value={0.01}>0.01</option>
                    <option value={0.05}>0.05</option>
                    <option value={0.1}>0.10</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block font-medium text-slate-600">
                    Min Sample / Group
                  </label>
                  <input
                    type="number"
                    min="10"
                    value={minSamplePerGroup}
                    onChange={(e) => setMinSamplePerGroup(e.target.value)}
                    className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                  />
                </div>
                {method === "msprt" ? (
                  <div>
                    <label className="mb-1 block font-medium text-slate-600">
                      Prior Scale (tau)
                    </label>
                    <input
                      type="number"
                      min="0.005"
                      max="0.5"
                      step="0.005"
                      value={msprtTau}
                      onChange={(e) => setMsprtTau(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                    />
                  </div>
                ) : (
                  <>
                    <div>
                      <label className="mb-1 block font-medium text-slate-600">
                        Planned Max Total N
                      </label>
                      <input
                        type="number"
                        min="20"
                        placeholder="Auto (dataset N)"
                        value={plannedMaxN}
                        onChange={(e) => setPlannedMaxN(e.target.value)}
                        className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                      />
                    </div>
                    <div className="space-y-1.5 sm:col-span-2">
                      <label className="flex items-center gap-1.5 font-medium text-slate-700 pt-1">
                        <input
                          type="checkbox"
                          checked={enableFutility}
                          onChange={(e) => setEnableFutility(e.target.checked)}
                        />
                        <span>Enable futility stopping (non-binding)</span>
                      </label>
                      {enableFutility && (
                        <div className="grid grid-cols-3 gap-2">
                          <div>
                            <label className="mb-0.5 block text-[11px] text-slate-500">
                              Futility MDE
                            </label>
                            <input
                              type="number"
                              min="0.005"
                              max="0.5"
                              step="0.005"
                              value={futilityMde}
                              onChange={(e) => setFutilityMde(e.target.value)}
                              className="w-full rounded border border-slate-200 bg-white px-2 py-1"
                            />
                          </div>
                          <div>
                            <label className="mb-0.5 block text-[11px] text-slate-500">
                              CP Threshold
                            </label>
                            <input
                              type="number"
                              min="0.02"
                              max="0.49"
                              step="0.01"
                              value={futilityCpThreshold}
                              onChange={(e) => setFutilityCpThreshold(e.target.value)}
                              className="w-full rounded border border-slate-200 bg-white px-2 py-1"
                            />
                          </div>
                          <div>
                            <label className="mb-0.5 block text-[11px] text-slate-500">
                              Min Info Frac
                            </label>
                            <input
                              type="number"
                              min="0.1"
                              max="0.95"
                              step="0.05"
                              value={futilityMinInfoFraction}
                              onChange={(e) => setFutilityMinInfoFraction(e.target.value)}
                              className="w-full rounded border border-slate-200 bg-white px-2 py-1"
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  </>
                )}
                {!checkpointColumn && (
                  <div>
                    <label className="mb-1 block font-medium text-slate-600">
                      Number of Batches
                    </label>
                    <input
                      type="number"
                      min="2"
                      max="50"
                      value={numCheckpoints}
                      onChange={(e) => setNumCheckpoints(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                    />
                  </div>
                )}
              </div>
            )}

            <p className="text-[11px] text-slate-500">
              Each run evaluates all checkpoints in the selected dataset as a standalone sequential analysis (cross-run checkpoint resumption is not persisted; for interim O&apos;Brien-Fleming runs, set Planned Max Total N in Advanced Config).
            </p>

            <button
              type="button"
              disabled={busy}
              onClick={handleRun}
              className="rounded-lg bg-blue-700 px-5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50 transition"
            >
              {busy ? "Monitoring..." : "Evaluate Checkpoints"}
            </button>
          </>
        )}

        {activeJob && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-800">
                {activeJob.status === "completed"
                  ? "Checkpoint Monitoring Complete"
                  : "Evaluating sequential checkpoints..."}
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

      {/* Results Presentation */}
      {seqResult && summary && (() => {
        const totalChecked = summary.control_n + summary.treatment_n;
        const isEfficacy = seqResult.current_decision === "STOP_EFFICACY";
        const isFutility = seqResult.current_decision === "STOP_FUTILITY";
        const leader =
          summary.absolute_lift_pp >= 0 ? treatmentLabel : controlLabel;

        const seqBigHeadline = isEfficacy
          ? `${leader} has a convincing lead. You can stop the experiment.`
          : isFutility
          ? "Neither version shows a meaningful advantage. You can stop early."
          : "We don’t have enough evidence to choose a winner yet. Keep the experiment running.";

        const seqBigSupporting =
          !isEfficacy && !isFutility && summary.absolute_lift_pp > 0
            ? `${treatmentLabel} is showing promising results (+${summary.absolute_lift_pp.toFixed(
                2
              )} pp), but more check-ins are needed before making a final decision.`
            : !isEfficacy && !isFutility && summary.absolute_lift_pp < 0
            ? `${controlLabel} is slightly ahead (${Math.abs(
                summary.absolute_lift_pp
              ).toFixed(2)} pp), but the gap is not large enough for a firm conclusion yet.`
            : `Based on ${totalChecked.toLocaleString()} total people across ${
                checkpoints.length
              } check-ins.`;

        const seqFindings = [
          `${treatmentLabel} currently converts at ${(
            summary.treatment_rate * 100
          ).toFixed(2)}% compared with ${(summary.control_rate * 100).toFixed(
            2
          )}% for ${controlLabel} (${
            summary.absolute_lift_pp >= 0 ? "+" : ""
          }${summary.absolute_lift_pp.toFixed(2)} pp difference).`,
          `${totalChecked.toLocaleString()} people have been checked across ${
            checkpoints.length
          } progress updates.`,
          isEfficacy
            ? `Evidence reached the decision line at Check-in #${
                seqResult.stopped_at_step || checkpoints.length
              }, confirming a reliable lead.`
            : isFutility
            ? "Progress stayed flat enough across check-ins that continuing is unlikely to reveal a worthwhile win."
            : "Evidence is still building toward the decision line—stopping now would risk picking a winner prematurely.",
        ];

        const seqActionText = isEfficacy
          ? `Stop the experiment now and roll out ${leader}.`
          : isFutility
          ? "Stop this experiment to avoid wasting traffic and test a stronger change."
          : "Keep the experiment running and check again after more traffic arrives.";

        return (
          <section className="ll-card p-6 space-y-6">
            <ResultsHeader
              title={
                viewMode === "business"
                  ? decisionMeta.business
                  : `${seqResult.method_label} (${seqResult.current_decision})`
              }
              subtitle={
                viewMode === "business"
                  ? `${checkpoints.length} progress check-ins • ${totalChecked.toLocaleString()} people included`
                  : seqResult.decision_explanation
              }
              badgeText={
                seqResult.stopped_at_step
                  ? `Decision Ready at Step ${seqResult.stopped_at_step}`
                  : `${checkpoints.length} Check-ins Evaluated`
              }
              badgeTone={decisionMeta.tone}
              viewMode={viewMode}
              onViewModeChange={setViewMode}
              onOpenAnalyst={
                activeRunId ? () => onOpenAnalyst?.(activeRunId) : null
              }
            />

            {viewMode === "business" ? (
              <div className="space-y-6">
                {/* A. The Big Picture */}
                <BigPictureBanner
                  tone={decisionMeta.tone}
                  headline={seqBigHeadline}
                  supporting={seqBigSupporting}
                  metrics={[
                    {
                      label: "Current Status",
                      value: isEfficacy
                        ? "Winner Found"
                        : isFutility
                        ? "Stop Early"
                        : "Keep Running",
                    },
                    {
                      label: "People Checked",
                      value: totalChecked.toLocaleString(),
                    },
                    {
                      label: `${controlLabel} Rate`,
                      value: `${(summary.control_rate * 100).toFixed(2)}%`,
                    },
                    {
                      label: `${treatmentLabel} Rate`,
                      value: `${(summary.treatment_rate * 100).toFixed(2)}%`,
                    },
                  ]}
                />

                {/* B. What We Found */}
                <FindingsList title="What We Found" items={seqFindings} />

                {/* C. Visual Insights */}
                <div className="space-y-2.5">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Visual Insights
                  </h4>
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <MultiLineChart
                      title="Evidence Progression vs. Decision Threshold"
                      subtitle={
                        isEfficacy
                          ? `The blue evidence line crossed the decision line at Check-in #${
                              seqResult.stopped_at_step || checkpoints.length
                            }`
                          : "The blue evidence line has not crossed the dashed decision threshold yet"
                      }
                      series={[
                        {
                          name: "Evidence Collected",
                          color: "#1D4ED8",
                          points: checkpoints.map((ck) => ({
                            x: ck.step,
                            y: isMsprt
                              ? Math.max(ck.log_evidence ?? 0, -2)
                              : ck.evidence_value,
                          })),
                        },
                        {
                          name: "Decision Threshold",
                          color: "#BE123C",
                          dashed: true,
                          points: checkpoints.map((ck) => ({
                            x: ck.step,
                            y: isMsprt
                              ? Math.log(ck.boundary_value)
                              : ck.boundary_value,
                          })),
                        },
                      ]}
                      xLabel="Check-in"
                      xFormat={(x) => `#${Math.round(x)}`}
                      yFormat={(y) => Number(y).toFixed(2)}
                    />

                    <MultiLineChart
                      title="Performance Comparison Over Time"
                      subtitle={`${treatmentLabel} vs. ${controlLabel} difference over check-ins (latest: ${
                        summary.absolute_lift_pp >= 0 ? "+" : ""
                      }${summary.absolute_lift_pp.toFixed(2)} pp)`}
                      series={[
                        {
                          name: "Difference (pp)",
                          color: "#0D9488",
                          points: checkpoints.map((ck) => ({
                            x: ck.step,
                            y: ck.absolute_lift_pp,
                          })),
                        },
                      ]}
                      referenceLine={{
                        y: 0,
                        label: "No difference",
                        color: "#64748B",
                      }}
                      xLabel="Check-in"
                      xFormat={(x) => `#${Math.round(x)}`}
                      yFormat={(y) => `${Number(y).toFixed(2)} pp`}
                    />
                  </div>
                </div>

                {/* D. What Should You Do Next? */}
                <NextActionCallout onTechnical={() => setViewMode("technical")}>
                  {seqActionText}
                </NextActionCallout>
              </div>
            ) : (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500">Cum. Sample (C / T)</div>
                  <div className="mt-1 font-bold text-slate-900">
                    {summary.control_n.toLocaleString()} /{" "}
                    {summary.treatment_n.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500">Rates (C vs T)</div>
                  <div className="mt-1 font-bold text-slate-900">
                    {(summary.control_rate * 100).toFixed(2)}% vs{" "}
                    {(summary.treatment_rate * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500">Lift (pp)</div>
                  <div className="mt-1 font-bold text-slate-900">
                    {summary.absolute_lift_pp >= 0 ? "+" : ""}
                    {summary.absolute_lift_pp.toFixed(2)} pp
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-slate-500">Evidence / Boundary</div>
                  <div className="mt-1 font-mono font-bold text-slate-900">
                    {summary.evidence_value} / {summary.boundary_value}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <MultiLineChart
                  title={
                    isMsprt
                      ? "mSPRT log(Likelihood Ratio) vs. log(1/alpha)"
                      : "|Z| Statistic vs. OBF Spending Boundary"
                  }
                  series={[
                    {
                      name: "Evidence",
                      color: "#1D4ED8",
                      points: checkpoints.map((ck) => ({
                        x: ck.step,
                        y: isMsprt ? Math.max(ck.log_evidence ?? 0, -2) : ck.evidence_value,
                      })),
                    },
                    {
                      name: "Boundary",
                      color: "#BE123C",
                      dashed: true,
                      points: checkpoints.map((ck) => ({
                        x: ck.step,
                        y: isMsprt ? Math.log(ck.boundary_value) : ck.boundary_value,
                      })),
                    },
                  ]}
                  xFormat={(x) => `Step ${Math.round(x)}`}
                />
                <MultiLineChart
                  title="Sample Accumulation Timeline (Total Users)"
                  series={[
                    {
                      name: "Cumulative Users",
                      color: "#15803D",
                      points: checkpoints.map((ck) => ({
                        x: ck.step,
                        y: ck.control_n + ck.treatment_n,
                      })),
                    },
                  ]}
                  xFormat={(x) => `Step ${Math.round(x)}`}
                  yFormat={(y) => Math.round(y).toLocaleString()}
                />
              </div>

              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2">Checkpoint</th>
                      <th className="px-3 py-2">N (C / T)</th>
                      <th className="px-3 py-2">Lift (pp)</th>
                      <th className="px-3 py-2">Evidence</th>
                      <th className="px-3 py-2">Boundary</th>
                      <th className="px-3 py-2">Decision</th>
                      <th className="px-3 py-2">Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                    {checkpoints.map((ck) => (
                      <tr key={ck.step}>
                        <td className="px-3 py-1.5 font-mono">{ck.label}</td>
                        <td className="px-3 py-1.5">
                          {ck.control_n} / {ck.treatment_n}
                        </td>
                        <td className="px-3 py-1.5">
                          {ck.absolute_lift_pp >= 0 ? "+" : ""}
                          {ck.absolute_lift_pp.toFixed(2)}
                        </td>
                        <td className="px-3 py-1.5 font-mono">{ck.evidence_value}</td>
                        <td className="px-3 py-1.5 font-mono">{ck.boundary_value}</td>
                        <td className="px-3 py-1.5 font-medium">{ck.decision}</td>
                        <td className="px-3 py-1.5 text-slate-600">{ck.justification}</td>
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

      {/* History */}
      <section className="ll-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">
            Recent Sequential Runs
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
            No sequential experiments run yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="text-slate-500">
                <tr>
                  <th className="py-1.5 pr-3">Summary</th>
                  <th className="py-1.5 pr-3">Date</th>
                  <th className="py-1.5">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-800">
                {history.map((h) => (
                  <tr key={h.id}>
                    <td className="py-2 pr-3 font-medium">{h.headline}</td>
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
