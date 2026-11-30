import React, { useMemo } from "react";
import { HorizontalBarChart } from "../components/charts/Charts";
import {
  EmptyState,
  MetricTile,
  StatusPill,
} from "../components/UiPrimitives";

const ENGINE_LAUNCHERS = [
  {
    tab: "ml",
    title: "Predictive ML",
    promise: "Teach LiftLab to predict outcomes",
    desc: "Spot who is likely to churn, convert, or upgrade, see what factors influence predictions, and export prioritized lists.",
    cta: "Open Predictive ML",
  },
  {
    tab: "ab_test",
    title: "A/B Testing",
    promise: "Compare two versions cleanly",
    desc: "See which version performed better, whether the difference is convincing enough to act on, and what range of lift is supported.",
    cta: "Open A/B Testing",
  },
  {
    tab: "sequential",
    title: "Sequential Testing",
    promise: "Check results as your experiment progresses",
    desc: "Monitor live experiment checkpoints safely without false alarms and know whether to stop early or keep collecting data.",
    cta: "Open Sequential Monitor",
  },
  {
    tab: "bandit",
    title: "Bandits",
    promise: "Automatically direct traffic to winners",
    desc: "Learn which option works better over time, shift traffic away from weaker choices, and track rewards vs. missed opportunity.",
    cta: "Open Bandits",
  },
];

const ENGINE_DISPLAY = {
  ml: "Predictive ML",
  predictive_ml: "Predictive ML",
  ab_test: "A/B Testing",
  sequential: "Sequential Testing",
  bandit: "Bandits",
};

export default function OverviewPage({
  activeDataset,
  savedDatasets = [],
  samples = [],
  recentRuns = [],
  recentModels = [],
  loadingDataset = false,
  onLoadSample,
  onNavigate,
  onOpenRunInModule,
  onOpenAnalyst,
}) {
  const activityByEngine = useMemo(() => {
    const counts = { ml: 0, ab_test: 0, sequential: 0, bandit: 0 };
    for (const r of recentRuns) {
      const k = r.engine_type === "predictive_ml" ? "ml" : r.engine_type;
      if (counts[k] !== undefined) counts[k] += 1;
    }
    return [
      { label: "Predictive ML", value: counts.ml, color: "#1D4ED8" },
      { label: "A/B Testing", value: counts.ab_test, color: "#0F766E" },
      { label: "Sequential Testing", value: counts.sequential, color: "#15803D" },
      { label: "Bandits", value: counts.bandit, color: "#D97706" },
    ].filter((item) => item.value > 0);
  }, [recentRuns]);

  const hasAnyData = savedDatasets.length > 0 || Boolean(activeDataset);

  return (
    <div className="ll-fade-in space-y-6">
      {/* Workspace Header & Active Context */}
      <section className="ll-card p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl space-y-1.5">
            <StatusPill tone="teal">Decision Intelligence Workspace</StatusPill>
            <h2 className="text-lg font-semibold tracking-tight text-slate-900">
              Turn customer data and tests into clear decisions
            </h2>
            <p className="text-xs leading-relaxed text-slate-600">
              Upload your CSV once, run forecasts or controlled experiments in
              plain English, and inspect underlying statistical details anytime.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => onNavigate("datasets")}
              className="ll-btn-primary"
            >
              {hasAnyData ? "Upload / Switch Data" : "Upload Your First CSV"}
            </button>
            <button
              type="button"
              onClick={() => onNavigate("analyst")}
              className="ll-btn-secondary"
            >
              Ask AI Analyst
            </button>
          </div>
        </div>

        {/* Workspace Real Telemetry Strip */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricTile
            label="Active Dataset"
            value={activeDataset ? activeDataset.name : "None selected"}
            hint={
              activeDataset
                ? `${activeDataset.row_count.toLocaleString()} rows × ${
                    activeDataset.column_count
                  } cols`
                : "Upload or choose a dataset"
            }
            accent={activeDataset ? "blue" : "default"}
          />
          <MetricTile
            label="Session Datasets"
            value={savedDatasets.length}
            hint="Isolated to this workspace"
          />
          <MetricTile
            label="Completed Runs"
            value={recentRuns.length}
            hint="Across all 4 engines"
            accent="teal"
          />
          <MetricTile
            label="Saved Predictive Models"
            value={recentModels.length}
            hint="Ready for CSV scoring"
            accent="green"
          />
        </div>
      </section>

      {/* Guided Empty State when user has not loaded data yet */}
      {!hasAnyData && (
        <section className="ll-card p-6 space-y-4">
          <EmptyState
            title="Start by uploading your first dataset"
            description="Bring any customer CSV to predict outcomes or analyze an A/B, Sequential, or Bandit experiment. No sample data is loaded automatically—choose a demo dataset below if you want to explore right away."
            actionLabel="Go to Datasets & Upload CSV"
            onAction={() => onNavigate("datasets")}
          />
          {samples.length > 0 && (
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              <span className="text-xs text-slate-500">
                Or quick-load sample data:
              </span>
              {samples.map((sample) => (
                <button
                  key={sample.key}
                  type="button"
                  disabled={loadingDataset}
                  onClick={() => onLoadSample?.(sample.key)}
                  className="ll-btn-secondary"
                >
                  {sample.name.replace(" (Reference ML Dataset)", "")}
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Quick Access to the Four Engines */}
      <section className="ll-card overflow-hidden">
        <div className="border-b border-slate-200 px-5 py-3.5 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Experimentation &amp; Prediction Workflows
            </h3>
            <p className="text-[11px] text-slate-500">
              Choose the question you want to answer
            </p>
          </div>
        </div>
        <div className="grid grid-cols-1 divide-y divide-slate-200 md:grid-cols-2 md:divide-y-0">
          {ENGINE_LAUNCHERS.map((item, idx) => (
            <div
              key={item.tab}
              className={`flex flex-col justify-between p-5 space-y-3 ${
                idx % 2 === 0 ? "md:border-r md:border-slate-200" : ""
              } ${idx < 2 ? "md:border-b md:border-slate-200" : ""}`}
            >
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-blue-700">
                    {item.title}
                  </span>
                </div>
                <h4 className="text-sm font-semibold text-slate-900">
                  {item.promise}
                </h4>
                <p className="text-xs leading-relaxed text-slate-600">
                  {item.desc}
                </p>
              </div>
              <div>
                <button
                  type="button"
                  onClick={() => onNavigate(item.tab)}
                  className="ll-btn-secondary"
                >
                  {item.cta} →
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Experiment Activity + Recent Results & Saved Models */}
      {activityByEngine.length > 0 && (
        <HorizontalBarChart
          title="Experiment Activity in This Session"
          subtitle="Completed runs by workflow engine"
          items={activityByEngine}
          valueFormatter={(v) => `${Math.round(v)} runs`}
        />
      )}

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="ll-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Recent Experiments
            </h3>
            <button
              type="button"
              onClick={() => onNavigate("history")}
              className="text-xs font-medium text-blue-700 hover:underline"
            >
              View all history
            </button>
          </div>
          {recentRuns.length === 0 ? (
            <p className="py-4 text-xs text-slate-500">
              No completed experiments yet. Launch any workflow above to see live
              results here.
            </p>
          ) : (
            <div className="divide-y divide-slate-100">
              {recentRuns.slice(0, 5).map((r) => (
                <div
                  key={r.id}
                  className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-xs"
                >
                  <div className="min-w-0">
                    <div className="truncate font-medium text-slate-900">
                      {r.headline ||
                        ENGINE_DISPLAY[r.engine_type] ||
                        r.engine_type}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      {ENGINE_DISPLAY[r.engine_type] || r.engine_type} •{" "}
                      {new Date(r.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => onOpenRunInModule(r.engine_type, r.id)}
                      className="ll-btn-secondary"
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenAnalyst(r.id)}
                      className="rounded-md border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800 hover:bg-teal-100"
                    >
                      Ask AI
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="ll-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Recent Saved ML Models
            </h3>
            <button
              type="button"
              onClick={() => onNavigate("ml")}
              className="text-xs font-medium text-blue-700 hover:underline"
            >
              Go to Predictive ML
            </button>
          </div>
          {recentModels.length === 0 ? (
            <p className="py-4 text-xs text-slate-500">
              No saved predictive models yet. Train a model in Predictive ML to
              score new CSV records anytime.
            </p>
          ) : (
            <div className="divide-y divide-slate-100">
              {recentModels.slice(0, 5).map((m) => {
                const acc = m.evaluation_metrics?.test_metrics?.accuracy;
                return (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium text-slate-900">
                        {m.dataset_name || "Dataset"} —{" "}
                        {m.target_column || m.target_mapping?.["1"] || "Target"}
                      </div>
                      <div className="text-[11px] text-slate-500 flex flex-wrap items-center gap-1.5">
                        <span>
                          {m.model_name} •{" "}
                          {acc != null
                            ? `${Number((acc * 100).toFixed(1))}% test accuracy`
                            : "Saved"}
                        </span>
                        {m.affected_by_leakage && (
                          <StatusPill tone="rose">
                            Leakage Warning
                          </StatusPill>
                        )}
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => onOpenRunInModule("ml", m.run_id, m.id)}
                        className="ll-btn-secondary"
                      >
                        View Results
                      </button>
                      <button
                        type="button"
                        onClick={() => onOpenAnalyst(m.run_id)}
                        className="rounded-md border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800 hover:bg-teal-100"
                      >
                        Ask AI
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
