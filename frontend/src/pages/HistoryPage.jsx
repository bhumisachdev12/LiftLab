import React, { useMemo, useState } from "react";
import { EmptyState, StatusPill } from "../components/UiPrimitives";

const ENGINE_LABELS = {
  ml: "Predictive ML",
  predictive_ml: "Predictive ML",
  ab_test: "A/B Testing",
  sequential: "Sequential Testing",
  bandit: "Bandits",
};

function formatSummaryText(run) {
  if (run.headline) return run.headline;
  const s = run.summary;
  if (!s || typeof s !== "object") return "—";
  if (run.engine_type === "ml" && s.selected_model) {
    const ver = s.model_version ? ` (${s.model_version})` : "";
    const tgt = s.target_column ? ` • target: ${s.target_column}` : "";
    const auc = s.roc_auc != null ? ` • ROC-AUC ${Number(s.roc_auc).toFixed(3)}` : "";
    return `${s.selected_model}${ver}${tgt}${auc}`;
  }
  if (run.engine_type === "ab_test" && s.verdict) {
    const lift = s.absolute_lift_pp != null ? ` (${Number(s.absolute_lift_pp) >= 0 ? "+" : ""}${Number(s.absolute_lift_pp).toFixed(2)} pp)` : "";
    return `${s.verdict}${lift}`;
  }
  if (run.engine_type === "sequential" && s.decision) {
    return `${s.decision}${s.stopped_at_step ? ` at step ${s.stopped_at_step}` : ""}`;
  }
  if (run.engine_type === "bandit" && s.best_arm) {
    return `Best arm: ${s.best_arm}`;
  }
  return "—";
}

export default function HistoryPage({
  runs = [],
  models = [],
  onRefresh,
  onOpenRunInModule,
  onOpenAnalyst,
}) {
  const [filterEngine, setFilterEngine] = useState("all");
  const [search, setSearch] = useState("");

  const filteredRuns = useMemo(() => {
    const q = search.trim().toLowerCase();
    return runs.filter((r) => {
      if (filterEngine !== "all" && r.engine_type !== filterEngine) return false;
      if (!q) return true;
      return (
        String(r.headline || "").toLowerCase().includes(q) ||
        String(formatSummaryText(r) || "").toLowerCase().includes(q) ||
        String(r.engine_type || "").toLowerCase().includes(q) ||
        String(r.status || "").toLowerCase().includes(q) ||
        JSON.stringify(r.summary || {}).toLowerCase().includes(q)
      );
    });
  }, [runs, filterEngine, search]);

  return (
    <div className="ll-fade-in space-y-6">
      <section className="ll-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Experiment &amp; Analysis Runs
            </h2>
            <p className="text-xs text-slate-500">
              Reopen any finished run to inspect charts or ask the AI Analyst
              follow-up questions.
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="ll-btn-secondary"
          >
            Refresh History
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            {["all", "ml", "ab_test", "sequential", "bandit"].map((eng) => (
              <button
                key={eng}
                type="button"
                onClick={() => setFilterEngine(eng)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                  filterEngine === eng
                    ? "border-blue-600 bg-blue-50 text-blue-800"
                    : "border-slate-200 bg-white text-slate-600 hover:border-slate-300"
                }`}
              >
                {eng === "all" ? "All Workflows" : ENGINE_LABELS[eng]}
              </button>
            ))}
          </div>
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search runs..."
            className="ll-input max-w-xs"
          />
        </div>

        {filteredRuns.length === 0 ? (
          <EmptyState
            title="No matching experiment runs"
            description="Run Predictive ML, A/B Testing, Sequential Testing, or Bandits to record persistent results in this workspace."
          />
        ) : (
          <div className="overflow-x-auto rounded-md border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3.5 py-2.5 font-medium">Workflow</th>
                  <th className="px-3.5 py-2.5 font-medium">Result Summary</th>
                  <th className="px-3.5 py-2.5 font-medium">Status</th>
                  <th className="px-3.5 py-2.5 font-medium">Run Date</th>
                  <th className="px-3.5 py-2.5 font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                {filteredRuns.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50/70">
                    <td className="px-3.5 py-2.5 font-medium text-slate-900">
                      {ENGINE_LABELS[r.engine_type] || r.engine_type}
                    </td>
                    <td className="px-3.5 py-2.5">{formatSummaryText(r)}</td>
                    <td className="px-3.5 py-2.5">
                      <StatusPill
                        tone={r.status === "completed" ? "success" : "amber"}
                      >
                        {r.status}
                      </StatusPill>
                    </td>
                    <td className="px-3.5 py-2.5 tabular-nums text-slate-500">
                      {new Date(r.created_at).toLocaleString()}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() => onOpenRunInModule(r.engine_type, r.id)}
                          className="ll-btn-secondary"
                        >
                          Open Results
                        </button>
                        <button
                          type="button"
                          onClick={() => onOpenAnalyst(r.id)}
                          className="rounded-md border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800 hover:bg-teal-100"
                        >
                          Ask AI
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Saved ML Models */}
      <section className="ll-card p-5 space-y-3">
        <h3 className="text-sm font-semibold text-slate-900">
          Saved Predictive Models ({models.length})
        </h3>
        {models.length === 0 ? (
          <p className="text-xs text-slate-500">
            No saved predictive models yet.
          </p>
        ) : (
          <div className="overflow-x-auto rounded-md border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3.5 py-2.5 font-medium">
                    Dataset &amp; Outcome
                  </th>
                  <th className="px-3.5 py-2.5 font-medium">Selected Model</th>
                  <th className="px-3.5 py-2.5 font-medium">
                    Holdout Accuracy
                  </th>
                  <th className="px-3.5 py-2.5 font-medium">Trained At</th>
                  <th className="px-3.5 py-2.5 font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                {models.map((m) => {
                  const tm = m.evaluation_metrics?.test_metrics || {};
                  return (
                    <tr key={m.id} className="hover:bg-slate-50/70">
                      <td className="px-3.5 py-2.5">
                        <div className="font-medium text-slate-900">
                          {m.dataset_name || "Dataset"}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          Predicting:{" "}
                          {m.target_column || m.target_mapping?.["1"] || "—"}
                        </div>
                      </td>
                      <td className="px-3.5 py-2.5">
                        {m.model_name} (v{m.model_version})
                      </td>
                      <td className="px-3.5 py-2.5 tabular-nums">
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
                      <td className="px-3.5 py-2.5 tabular-nums text-slate-500">
                        {new Date(m.created_at).toLocaleString()}
                      </td>
                      <td className="px-3.5 py-2.5">
                        <div className="flex flex-wrap gap-2">
                          <button
                            type="button"
                            onClick={() =>
                              onOpenRunInModule("ml", m.run_id, m.id)
                            }
                            className="ll-btn-secondary"
                          >
                            Open &amp; Predict
                          </button>
                          <button
                            type="button"
                            onClick={() => onOpenAnalyst(m.run_id)}
                            className="rounded-md border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800 hover:bg-teal-100"
                          >
                            Ask AI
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
