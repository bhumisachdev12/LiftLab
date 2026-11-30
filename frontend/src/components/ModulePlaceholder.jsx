import React from "react";

const MODULE_SPECS = {
  ml: {
    title: "Predictive ML Engine",
    question: "Who is likely to convert or churn?",
    phase: "Phase 1",
    summary:
      "Dataset-agnostic binary classification comparing Logistic Regression and XGBoost with stratified cross-validation, validation F1-threshold tuning, and reusable inference.",
  },
  ab_test: {
    title: "Classical A/B Testing + CUPED",
    question: "Is there a statistically significant causal effect?",
    phase: "Phase 2",
    summary:
      "Two-proportion Z-test, Wilson & Newcombe confidence intervals, Cohen's h, power analysis, SRM check, 10k bootstrap CI, Bonferroni guardrails, BH-FDR segments, and CUPED variance reduction.",
  },
  sequential: {
    title: "Sequential Hypothesis Testing",
    question: "Do we know yet, without inflating Type I error?",
    phase: "Phase 3",
    summary:
      "Anytime-valid mSPRT and Lan-DeMets alpha-spending boundaries emitting Continue, Stop for Efficacy, or Stop for Futility decisions at each checkpoint.",
  },
  bandit: {
    title: "Multi-Armed Bandits (Traffic Optimization)",
    question: "Where should traffic go right now?",
    phase: "Phase 3",
    summary:
      "Thompson Sampling (primary) and UCB1 (comparison) adaptive allocation tracking cumulative reward and cumulative regret against an oracle baseline.",
  },
};

export default function ModulePlaceholder({ activeTab, activeDataset }) {
  const spec = MODULE_SPECS[activeTab];
  const allowed = activeDataset?.profile?.allowed_engines || [];
  const isAllowed = !activeDataset || allowed.includes(activeTab);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-400">
            {spec.phase} Foundation Ready
          </span>
          <h2 className="mt-1 text-lg font-semibold text-white">
            {spec.title}
          </h2>
        </div>
        <span className="rounded-md border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300">
          {spec.question}
        </span>
      </div>

      <p className="mt-3 text-sm leading-relaxed text-slate-300">
        {spec.summary}
      </p>

      {!isAllowed && activeDataset && (
        <div className="mt-4 rounded-md border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
          Study-design guardrail: active dataset{" "}
          <span className="font-semibold">{activeDataset.name}</span> is tagged{" "}
          <code>{activeDataset.study_design}</code> and cannot be executed in{" "}
          <code>{activeTab}</code>.
        </div>
      )}
    </div>
  );
}
