import React, { useEffect, useMemo, useState } from "react";
import {
  enqueueBanditExperiment,
  extractApiError,
  fetchBanditEvents,
  fetchExperimentHistory,
  fetchExperimentRun,
  fetchJobStatus,
} from "../api/client";
import {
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
import { EmptyState } from "../components/UiPrimitives";

const ARM_COLORS = ["#1D4ED8", "#0D9488", "#15803D", "#D97706", "#6366F1"];

export default function BanditPanel({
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

  const [sourceMode, setSourceMode] = useState("simulation");
  const [algorithm, setAlgorithm] = useState("both");
  const [rewardMetric, setRewardMetric] = useState("converted");
  const [rounds, setRounds] = useState(1000);
  const [arms, setArms] = useState([
    { name: "control_arm", true_reward_rate: 0.08 },
    { name: "variant_a", true_reward_rate: 0.14 },
    { name: "variant_b", true_reward_rate: 0.1 },
  ]);

  const [armColumn, setArmColumn] = useState("arm");
  const [rewardColumn, setRewardColumn] = useState("reward");
  const [showAdvancedConfig, setShowAdvancedConfig] = useState(false);

  const [activeJob, setActiveJob] = useState(null);
  const [activeRunId, setActiveRunId] = useState(null);
  const [banditResult, setBanditResult] = useState(null);
  const [viewMode, setViewMode] = useState("business");
  const [events, setEvents] = useState([]);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const datasetAllowedForBandit =
    activeDataset?.profile?.allowed_engines?.includes("bandit") ?? false;

  useEffect(() => {
    if (activeDataset && datasetAllowedForBandit) {
      const names = columns.map((c) => c.name);
      setArmColumn(names.find((n) => n.toLowerCase() === "arm") || names[0] || "arm");
      setRewardColumn(
        names.find((n) => n.toLowerCase() === "reward") || names[1] || "reward"
      );
      setSourceMode("dataset");
    } else if (activeDataset && !datasetAllowedForBandit && sourceMode === "dataset") {
      setSourceMode("simulation");
    }
  }, [activeDataset, datasetAllowedForBandit, columns]);

  const refreshHistory = async () => {
    try {
      const rows = await fetchExperimentHistory(sessionId, "bandit");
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
        setBanditResult(run.result_json);
        setActiveRunId(runId);
        const evs = await fetchBanditEvents(runId, 20);
        setEvents(evs);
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
          setBanditResult(updated.result_json);
          const rid = updated.experiment_run_id || activeRunId;
          setActiveRunId(rid);
          if (rid) {
            const evs = await fetchBanditEvents(rid, 20);
            setEvents(evs);
          }
          await refreshHistory();
          onRunCompleted?.(rid);
        } else if (updated.status === "failed") {
          setErrorMsg(updated.last_error || "Bandit run failed.");
        }
      } catch (err) {
        setErrorMsg(extractApiError(err));
      }
    }, 800);
    return () => clearInterval(timer);
  }, [activeJob, activeRunId]);

  const updateArm = (idx, field, val) => {
    setArms((prev) =>
      prev.map((a, i) =>
        i === idx
          ? {
              ...a,
              [field]: field === "true_reward_rate" ? Number(val) : val,
            }
          : a
      )
    );
  };

  const addArm = () => {
    setArms((prev) => [
      ...prev,
      { name: `arm_${prev.length + 1}`, true_reward_rate: 0.1 },
    ]);
  };

  const removeArm = (idx) => {
    if (arms.length <= 2) return;
    setArms((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleStart = async () => {
    setBusy(true);
    setErrorMsg("");
    setBanditResult(null);
    setEvents([]);
    try {
      const payload =
        sourceMode === "simulation"
          ? {
              algorithm,
              reward_metric: rewardMetric,
              arms,
              rounds: Number(rounds),
            }
          : {
              algorithm,
              reward_metric: rewardMetric,
              dataset_id: activeDataset?.id,
              arm_column: armColumn,
              reward_column: rewardColumn,
            };
      const resp = await enqueueBanditExperiment(payload);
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

  const primaryAlgoKey =
    banditResult?.algorithms?.thompson_sampling
      ? "thompson_sampling"
      : banditResult?.algorithms?.ucb1
      ? "ucb1"
      : null;
  const primaryAlgo = primaryAlgoKey ? banditResult.algorithms[primaryAlgoKey] : null;
  const tsAlgo = banditResult?.algorithms?.thompson_sampling;
  const ucbAlgo = banditResult?.algorithms?.ucb1;
  const comp = banditResult?.comparison;

  const allocOverTimeSeries = useMemo(() => {
    if (!primaryAlgo?.trajectory?.length || !primaryAlgo?.arms?.length) return [];
    return primaryAlgo.arms.map((armObj, idx) => ({
      name: armObj.arm,
      color: ARM_COLORS[idx % ARM_COLORS.length],
      points: primaryAlgo.trajectory
        .filter((pt) => pt.allocations && pt.allocations[armObj.arm] != null)
        .map((pt) => ({ x: pt.round, y: pt.allocations[armObj.arm] })),
    }));
  }, [primaryAlgo]);

  const showRegret = banditResult?.evaluation_mode === "simulation";
  const currentStep = banditResult ? 3 : 1;

  return (
    <div className="ll-fade-in space-y-6">
      {errorMsg && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {errorMsg}
        </div>
      )}

      {/* Guided Configuration */}
      <section className="ll-card p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Automatically direct traffic towards better-performing options
            </h2>
            <p className="text-xs text-slate-500">
              Instead of splitting traffic evenly forever, LiftLab watches
              conversions roll in and steers more visitors toward winning
              options.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowAdvancedConfig((v) => !v)}
            className="ll-btn-secondary"
          >
            {showAdvancedConfig
              ? "Hide Algorithm Settings"
              : "Algorithm & Rounds Settings"}
          </button>
        </div>

        <GuidedSteps
          steps={[
            "Define options",
            "Configure rewards",
            "Route traffic",
            "Review winner & missed opportunity",
          ]}
          currentStep={currentStep}
        />

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setSourceMode("simulation")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
              sourceMode === "simulation"
                ? "bg-blue-700 text-white"
                : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            Simulate Options
          </button>
          <button
            type="button"
            onClick={() => setSourceMode("dataset")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
              sourceMode === "dataset"
                ? "bg-blue-700 text-white"
                : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            Use Uploaded Bandit Dataset
          </button>
        </div>

        {sourceMode === "simulation" ? (
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-700">
                Options (Arms) &amp; Simulated Reward Rates
              </span>
              <button
                type="button"
                onClick={addArm}
                className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-blue-400"
              >
                + Add Option
              </button>
            </div>
            <div className="space-y-2">
              {arms.map((arm, idx) => (
                <div
                  key={idx}
                  className="flex flex-wrap items-center gap-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs"
                >
                  <input
                    type="text"
                    value={arm.name}
                    onChange={(e) => updateArm(idx, "name", e.target.value)}
                    placeholder="Option name"
                    className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                  />
                  <label className="text-slate-500">True conversion rate:</label>
                  <input
                    type="number"
                    min="0"
                    max="1"
                    step="0.01"
                    value={arm.true_reward_rate}
                    onChange={(e) =>
                      updateArm(idx, "true_reward_rate", e.target.value)
                    }
                    className="w-24 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                  />
                  {arms.length > 2 && (
                    <button
                      type="button"
                      onClick={() => removeArm(idx)}
                      className="text-xs text-rose-700 hover:underline"
                    >
                      Remove
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>
        ) : !activeDataset ? (
          <EmptyState
            title="No traffic & reward dataset loaded"
            description="Upload a bandit reward log CSV or load the built-in Multi-Arm Bandit sample from Datasets—or switch back to Simulate Options above."
            actionLabel={onNavigate ? "Go to Datasets" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
          />
        ) : !datasetAllowedForBandit ? (
          <EmptyState
            title={`'${activeDataset.name}' cannot be replayed as bandit logs`}
            description={`This dataset is tagged as ${activeDataset.study_design}. Load a bandit reward log dataset or switch to Simulate Options above.`}
            actionLabel={onNavigate ? "Switch Dataset" : undefined}
            onAction={onNavigate ? () => onNavigate("datasets") : undefined}
          />
        ) : (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <div>
              <label className="mb-1 block font-medium text-slate-600">
                Option (Arm) Column
              </label>
              <select
                value={armColumn}
                onChange={(e) => setArmColumn(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-slate-800"
              >
                {columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block font-medium text-slate-600">
                Reward Column (0/1)
              </label>
              <select
                value={rewardColumn}
                onChange={(e) => setRewardColumn(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-slate-800"
              >
                {columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}

        {showAdvancedConfig && (
          <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-3 text-xs">
            <div>
              <label className="mb-1 block font-medium text-slate-600">
                Allocation Method
              </label>
              <select
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
              >
                <option value="both">Compare Both (Recommended)</option>
                <option value="thompson_sampling">Adaptive Bayesian</option>
                <option value="ucb1">Upper Confidence Bound (UCB1)</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block font-medium text-slate-600">
                Reward Metric Label
              </label>
              <input
                type="text"
                value={rewardMetric}
                onChange={(e) => setRewardMetric(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
              />
            </div>
            {sourceMode === "simulation" && (
              <div>
                <label className="mb-1 block font-medium text-slate-600">
                  Simulation Rounds
                </label>
                <input
                  type="number"
                  min="50"
                  max="10000"
                  value={rounds}
                  onChange={(e) => setRounds(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800"
                />
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          disabled={
            busy ||
            (sourceMode === "dataset" &&
              (!activeDataset || !datasetAllowedForBandit))
          }
          onClick={handleStart}
          className="rounded-lg bg-blue-700 px-5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50 transition"
        >
          {busy ? "Allocating..." : "Start Traffic Allocation"}
        </button>

        {activeJob && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-800">
                {activeJob.status === "completed"
                  ? "Traffic Optimization Complete"
                  : "Simulating adaptive traffic allocation..."}
              </span>
              <span className="font-mono text-slate-500">
                {activeJob.progress_pct}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
              <div
                className="h-full bg-teal-600 transition-all"
                style={{ width: `${activeJob.progress_pct || 0}%` }}
              />
            </div>
          </div>
        )}
      </section>

      {/* Bandit Results */}
      {banditResult && primaryAlgo && (() => {
        const sortedArms = [...(primaryAlgo.arms || [])].sort(
          (a, b) => b.empirical_reward_rate - a.empirical_reward_rate
        );
        const bestArm = sortedArms[0];
        const weakestArm = sortedArms[sortedArms.length - 1];
        const leaderName = primaryAlgo.best_performing_arm_empirical;

        const banditFindings = [
          `${leaderName} is currently the best-performing option${
            bestArm
              ? `, converting at ${(
                  bestArm.empirical_reward_rate * 100
                ).toFixed(2)}% and receiving ${
                  primaryAlgo.best_arm_allocation_pct
                }% of traffic`
              : ""
          }.`,
          sortedArms.length >= 2 && weakestArm && weakestArm.arm !== leaderName
            ? `${weakestArm.arm} is receiving less traffic (${weakestArm.allocation_pct}%) because its performance is weaker (${(
                weakestArm.empirical_reward_rate * 100
              ).toFixed(2)}%).`
            : null,
          `Overall, LiftLab directed ${primaryAlgo.total_pulls.toLocaleString()} visits and generated ${primaryAlgo.total_reward.toLocaleString()} total conversions (${rewardMetric}).`,
          "Because adaptive routing keeps testing alternatives lightly, results reflect the current leader rather than a permanent guarantee.",
        ].filter(Boolean);

        return (
        <section className="ll-card p-6 space-y-6">
          <ResultsHeader
            title={
              viewMode === "business"
                ? `${leaderName} is currently leading`
                : `Best Performing Option: ${leaderName}`
            }
            subtitle={
              viewMode === "business"
                ? `Optimizing ${rewardMetric} across ${primaryAlgo.arms.length} options`
                : banditResult.framing_notice
            }
            badgeText={
              viewMode === "business"
                ? `${primaryAlgo.best_arm_allocation_pct}% traffic to leader`
                : `${(
                    banditResult.total_events_persisted ??
                    primaryAlgo.total_pulls ??
                    0
                  ).toLocaleString()} Decisions Logged`
            }
            badgeTone="teal"
            viewMode={viewMode}
            onViewModeChange={setViewMode}
            onOpenAnalyst={
              activeRunId ? () => onOpenAnalyst?.(activeRunId) : null
            }
          />

          {(banditResult.warnings?.length || 0) > 0 && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900 space-y-1">
              <div className="font-semibold">Bandit Evaluation Warnings</div>
              {banditResult.warnings.map((w, idx) => (
                <div key={idx}>
                  • {typeof w === "string" ? w : w.message || w.code}
                </div>
              ))}
            </div>
          )}

          {viewMode === "business" ? (
            <div className="space-y-6">
              {/* A. The Big Picture */}
              <BigPictureBanner
                tone="teal"
                headline={`${leaderName} is currently bringing in the most conversions and receiving ${primaryAlgo.best_arm_allocation_pct}% of traffic.`}
                supporting={`More traffic is being directed toward ${leaderName} while weaker options receive less. Note that this identifies the current best performer while continuing to monitor alternatives.`}
                metrics={[
                  { label: "Current Best Option", value: leaderName },
                  {
                    label: "Traffic to Leader",
                    value: `${primaryAlgo.best_arm_allocation_pct}%`,
                  },
                  {
                    label: "Leader Conversion Rate",
                    value: bestArm
                      ? `${(bestArm.empirical_reward_rate * 100).toFixed(2)}%`
                      : "—",
                  },
                  {
                    label: "Total Conversions",
                    value: primaryAlgo.total_reward.toLocaleString(),
                  },
                ]}
              />

              {/* B. What We Found */}
              <FindingsList title="What We Found" items={banditFindings} />

              {/* C. Visual Insights (NO Thompson Sampling, NO UCB1, NO Cumulative Regret in Business View) */}
              <div className="space-y-2.5">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Visual Insights
                </h4>
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <VerticalColumnChart
                    title="Where Traffic Is Going (%)"
                    subtitle={`${leaderName} receives ${primaryAlgo.best_arm_allocation_pct}% of visits; weaker options receive less`}
                    items={primaryAlgo.arms.map((a, idx) => ({
                      label: a.arm,
                      value: a.allocation_pct,
                      color: ARM_COLORS[idx % ARM_COLORS.length],
                    }))}
                    valueFormatter={(v) => `${Number(v).toFixed(1)}%`}
                  />

                  <VerticalColumnChart
                    title="Conversion Comparison by Option (%)"
                    subtitle={
                      bestArm
                        ? `${bestArm.arm} achieves the highest conversion rate at ${(
                            bestArm.empirical_reward_rate * 100
                          ).toFixed(2)}%`
                        : "Conversion rate achieved by each option"
                    }
                    items={primaryAlgo.arms.map((a, idx) => ({
                      label: a.arm,
                      value: a.empirical_reward_rate * 100,
                      color: ARM_COLORS[idx % ARM_COLORS.length],
                    }))}
                    valueFormatter={(v) => `${Number(v).toFixed(2)}%`}
                  />

                  <MultiLineChart
                    title="Total Conversions Over Time"
                    subtitle={`Reached ${primaryAlgo.total_reward.toLocaleString()} conversions as traffic shifted toward stronger options`}
                    series={
                      primaryAlgo.trajectory?.length
                        ? [
                            {
                              name: "Total Conversions",
                              color: "#0D9488",
                              points: primaryAlgo.trajectory.map((p) => ({
                                x: p.round,
                                y: p.cumulative_reward,
                              })),
                            },
                          ]
                        : []
                    }
                    xLabel="Visit #"
                    xFormat={(x) => `#${Math.round(x)}`}
                    yFormat={(y) => Math.round(y).toLocaleString()}
                  />

                  {allocOverTimeSeries.length > 0 && (
                    <MultiLineChart
                      title="Traffic Allocation Over Time (%)"
                      subtitle={`Traffic automatically shifted toward ${leaderName} as outcomes came in`}
                      series={allocOverTimeSeries}
                      yMin={0}
                      yMax={100}
                      xLabel="Visit #"
                      xFormat={(x) => `#${Math.round(x)}`}
                      yFormat={(y) => `${Number(y).toFixed(0)}%`}
                    />
                  )}
                </div>
              </div>

              {/* D. What Should You Do Next? */}
              <NextActionCallout onTechnical={() => setViewMode("technical")}>
                Keep routing priority traffic toward {leaderName} while letting
                the optimizer watch for changes, or make it your permanent
                default once performance stabilizes.
              </NextActionCallout>
            </div>
          ) : (
            <div className="space-y-5">
              {comp && (
                <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Policy Leader</div>
                    <div className="mt-1 font-bold text-teal-800">
                      {comp.winner_by_total_reward}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Rewards (TS vs UCB1)</div>
                    <div className="mt-1 font-bold text-slate-900">
                      {comp.thompson_sampling_total_reward} vs{" "}
                      {comp.ucb1_total_reward}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Best-Arm Alloc %</div>
                    <div className="mt-1 font-bold text-slate-900">
                      {comp.thompson_sampling_best_arm_alloc_pct}% vs{" "}
                      {comp.ucb1_best_arm_alloc_pct}%
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="text-slate-500">Cumulative Regret</div>
                    <div className="mt-1 font-bold text-slate-900">
                      {comp.thompson_sampling_regret != null
                        ? `${comp.thompson_sampling_regret.toFixed(1)} vs ${comp.ucb1_regret.toFixed(1)}`
                        : "N/A (Observed)"}
                    </div>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {Object.entries(banditResult.algorithms).map(([algoKey, info]) => (
                  <HorizontalBarChart
                    key={algoKey}
                    title={`${algoKey.replace("_", " ").toUpperCase()} — Best: ${info.best_performing_arm_empirical}`}
                    subtitle={`Total reward ${info.total_reward}/${info.total_pulls} (${(
                      info.overall_reward_rate * 100
                    ).toFixed(2)}%)`}
                    items={info.arms.map((arm, idx) => ({
                      label: `${arm.arm} (rate ${(arm.empirical_reward_rate * 100).toFixed(2)}%)`,
                      value: arm.allocation_pct,
                      color: ARM_COLORS[idx % ARM_COLORS.length],
                    }))}
                    valueFormatter={(v) => `${Number(v).toFixed(1)}% traffic`}
                    maxVal={100}
                  />
                ))}
              </div>

              {showRegret && (primaryAlgo?.uniform_random_baseline || primaryAlgo?.uniform_random_expected_regret != null) && (
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs">
                  <div className="font-semibold text-slate-800 mb-2">
                    Uniform Random Allocation Baseline (Simulation Benchmark)
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div>
                      <div className="text-slate-500">Allocation / Arm</div>
                      <div className="font-mono font-semibold text-slate-900">
                        {primaryAlgo.uniform_random_baseline?.allocation_pct_per_arm ??
                          (primaryAlgo.arms?.length ? (100 / primaryAlgo.arms.length).toFixed(2) : "—")}%
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">Expected Reward</div>
                      <div className="font-mono font-semibold text-slate-900">
                        {primaryAlgo.uniform_random_baseline?.expected_total_reward ?? "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">Expected Rate</div>
                      <div className="font-mono font-semibold text-slate-900">
                        {primaryAlgo.uniform_random_baseline?.expected_reward_rate != null
                          ? `${(primaryAlgo.uniform_random_baseline.expected_reward_rate * 100).toFixed(2)}%`
                          : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">Expected Cumulative Regret</div>
                      <div className="font-mono font-semibold text-slate-900">
                        {primaryAlgo.uniform_random_baseline?.expected_cumulative_regret ??
                          primaryAlgo.uniform_random_expected_regret}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {Object.entries(banditResult.algorithms).map(([algoKey, info]) => (
                  <div key={`${algoKey}-rates`} className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-3">
                    <div className="mb-2 text-xs font-semibold text-slate-800">
                      {algoKey.replace("_", " ").toUpperCase()} — Arm Conversion Rates
                    </div>
                    <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                      <thead className="text-slate-500">
                        <tr>
                          <th className="py-1.5 pr-2">Arm</th>
                          <th className="py-1.5 pr-2">Alloc</th>
                          <th className="py-1.5 pr-2">Observed Rate</th>
                          <th className="py-1.5 pr-2">Estimated Rate</th>
                          {showRegret && <th className="py-1.5">True Rate</th>}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 text-slate-700">
                        {(info.arms || []).map((arm) => {
                          const obsRate = arm.observed_conversion_rate ?? arm.empirical_reward_rate ?? 0;
                          const estRate = arm.estimated_conversion_rate ?? arm.posterior_mean ?? obsRate;
                          return (
                            <tr key={arm.arm}>
                              <td className="py-1.5 pr-2 font-medium text-slate-900">{arm.arm}</td>
                              <td className="py-1.5 pr-2 font-mono">{arm.allocation_pct}%</td>
                              <td className="py-1.5 pr-2 font-mono">{(obsRate * 100).toFixed(2)}%</td>
                              <td className="py-1.5 pr-2 font-mono">{(estRate * 100).toFixed(2)}%</td>
                              {showRegret && (
                                <td className="py-1.5 font-mono">
                                  {arm.true_conversion_rate != null
                                    ? `${(arm.true_conversion_rate * 100).toFixed(2)}%`
                                    : "—"}
                                </td>
                              )}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>

              {(tsAlgo?.trajectory?.length || ucbAlgo?.trajectory?.length) && (
                <MultiLineChart
                  title={
                    showRegret
                      ? "Cumulative Regret: Thompson Sampling vs. UCB1 (Lower is Better)"
                      : "Cumulative Rewards: Thompson Sampling vs. UCB1"
                  }
                  subtitle={
                    showRegret
                      ? "Missed conversions compared with an oracle selecting the best arm from round 1"
                      : "Cumulative observed rewards across replayed pulls"
                  }
                  series={[
                    ...(tsAlgo?.trajectory?.length
                      ? [
                          {
                            name: "Thompson Sampling",
                            color: "#0D9488",
                            points: tsAlgo.trajectory.map((p) => ({
                              x: p.round,
                              y: showRegret ? p.cumulative_regret : p.cumulative_reward,
                            })),
                          },
                        ]
                      : []),
                    ...(ucbAlgo?.trajectory?.length
                      ? [
                          {
                            name: "UCB1",
                            color: "#1D4ED8",
                            dashed: true,
                            points: ucbAlgo.trajectory.map((p) => ({
                              x: p.round,
                              y: showRegret ? p.cumulative_regret : p.cumulative_reward,
                            })),
                          },
                        ]
                      : []),
                  ]}
                  xLabel="Round"
                  xFormat={(x) => `#${Math.round(x)}`}
                  yFormat={(y) => Number(y).toFixed(1)}
                />
              )}

              {events.length > 0 && (
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2">Pull #</th>
                        <th className="px-3 py-2">Algorithm</th>
                        <th className="px-3 py-2">Selected Arm</th>
                        <th className="px-3 py-2">Reward</th>
                        <th className="px-3 py-2">Propensity</th>
                        <th className="px-3 py-2">Cum. Reward</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                      {events.slice(0, 15).map((ev) => (
                        <tr key={ev.id}>
                          <td className="px-3 py-1.5 font-mono">{ev.pull_number}</td>
                          <td className="px-3 py-1.5">{ev.algorithm}</td>
                          <td className="px-3 py-1.5 font-mono">{ev.selected_arm}</td>
                          <td className="px-3 py-1.5">{ev.reward}</td>
                          <td className="px-3 py-1.5 font-mono">{ev.propensity}</td>
                          <td className="px-3 py-1.5">{ev.cumulative_reward}</td>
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

      {/* History */}
      <section className="ll-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">
            Recent Bandit Runs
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
            No bandit experiments run yet.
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
