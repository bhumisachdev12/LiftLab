import React from "react";
import { BrandMark, NavIcon } from "../components/Icons";

const ENGINES = [
  {
    id: "ml",
    badge: "PREDICTIVE ML",
    title: "Predictive Machine Learning",
    description:
      "Train and compare machine learning models on user-uploaded datasets to generate predictions.",
    highlights: ["Logistic Regression vs. XGBoost", "Leakage & ID detection", "Batch & JSON scoring"],
    iconName: "ml",
    accent: "text-blue-700 bg-blue-50 border-blue-200",
  },
  {
    id: "ab_test",
    badge: "CLASSICAL A/B TESTING",
    title: "Classical A/B Testing & CUPED",
    description:
      "Measure experiment outcomes using hypothesis testing, confidence intervals, statistical significance and CUPED.",
    highlights: ["Two-proportion Z-test & Wilson/Newcombe CIs", "SRM & multi-arm checks", "Guardrails & FDR segments"],
    iconName: "ab_test",
    accent: "text-teal-700 bg-teal-50 border-teal-200",
  },
  {
    id: "sequential",
    badge: "SEQUENTIAL TESTING",
    title: "Anytime-Valid Sequential Testing",
    description:
      "Monitor experiments at multiple checkpoints using statistically valid stopping procedures.",
    highlights: ["mSPRT & O'Brien-Fleming alpha-spending", "Continue / Efficacy / Futility", "Controlled Type I error"],
    iconName: "sequential",
    accent: "text-indigo-700 bg-indigo-50 border-indigo-200",
  },
  {
    id: "bandit",
    badge: "MULTI-ARMED BANDITS",
    title: "Adaptive Traffic Optimization",
    description:
      "Optimize traffic allocation using Thompson Sampling and UCB1 while tracking cumulative regret.",
    highlights: ["Beta-Bernoulli Thompson Sampling", "UCB1 confidence bounds", "Uniform baseline comparison"],
    iconName: "bandit",
    accent: "text-amber-700 bg-amber-50 border-amber-200",
  },
];

export default function LandingPage({ onEnterApp }) {
  const scrollToSection = (id) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* 1. NAVBAR */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
          <a
            href="/"
            onClick={(e) => {
              e.preventDefault();
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            className="flex items-center gap-2.5"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-700 text-white shadow-sm">
              <BrandMark className="h-5 w-5" />
            </div>
            <div>
              <span className="text-base font-bold tracking-tight text-slate-900">
                LiftLab
              </span>
              <span className="ml-2 hidden rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600 sm:inline-block">
                Decision Intelligence
              </span>
            </div>
          </a>

          <nav className="hidden items-center gap-6 text-xs font-medium text-slate-600 md:flex">
            <button
              type="button"
              onClick={() => scrollToSection("overview")}
              className="hover:text-slate-900 transition"
            >
              Overview
            </button>
            <button
              type="button"
              onClick={() => scrollToSection("engines")}
              className="hover:text-slate-900 transition"
            >
              Core Engines
            </button>
            <button
              type="button"
              onClick={() => scrollToSection("analyst")}
              className="hover:text-slate-900 transition"
            >
              AI Analyst
            </button>
          </nav>

          <button
            type="button"
            onClick={onEnterApp}
            className="ll-btn-primary px-4 py-2 text-xs"
          >
            Open Application
          </button>
        </div>
      </header>

      <main className="flex-1">
        {/* 2. HERO SECTION */}
        <section className="relative overflow-hidden border-b border-slate-200 bg-gradient-to-b from-white via-slate-50 to-slate-100/70">
          <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-10 px-4 py-16 sm:px-6 lg:grid-cols-12 lg:py-24">
            <div className="lg:col-span-6 space-y-6 ll-fade-in">
              <div className="inline-flex items-center gap-2 rounded-full border border-blue-200 bg-blue-50/80 px-3 py-1 text-[11px] font-semibold text-blue-800">
                <NavIcon name="analyst" className="h-3.5 w-3.5" />
                Unified Experimentation &amp; Predictive ML Workspace
              </div>

              <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl lg:text-5xl lg:leading-[1.12]">
                Make Better Decisions.{" "}
                <span className="text-blue-700">Backed by Data.</span>
              </h1>

              <p className="max-w-xl text-sm leading-relaxed text-slate-600 sm:text-base">
                An AI-powered experimentation and decision intelligence platform
                that brings predictive machine learning, statistical
                experimentation and intelligent traffic optimization into one
                workspace.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="button"
                  onClick={onEnterApp}
                  className="ll-btn-primary px-5 py-2.5 text-sm shadow-md"
                >
                  Explore LiftLab
                </button>
                <button
                  type="button"
                  onClick={() => scrollToSection("engines")}
                  className="ll-btn-secondary px-4 py-2.5 text-sm"
                >
                  Explore Engines
                </button>
              </div>
            </div>

            {/* Product Preview Visual */}
            <div className="lg:col-span-6 ll-fade-in">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-lg shadow-slate-200/60 space-y-4">
                <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                  <div className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
                    <span className="text-xs font-semibold text-slate-800">
                      Workspace Snapshot
                    </span>
                  </div>
                  <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-500">
                    Illustrative Preview
                  </span>
                </div>

                {/* Illustrative KPI strip */}
                <div className="grid grid-cols-3 gap-3">
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                    <div className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                      Predictive ML
                    </div>
                    <div className="mt-1 text-sm font-bold text-slate-900">
                      LogReg vs XGB
                    </div>
                    <div className="mt-0.5 text-[11px] text-blue-700">
                      CV + Holdout
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                    <div className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                      A/B + CUPED
                    </div>
                    <div className="mt-1 text-sm font-bold text-slate-900">
                      Lift &amp; CIs
                    </div>
                    <div className="mt-0.5 text-[11px] text-teal-700">
                      SRM Verified
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                    <div className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                      Bandits
                    </div>
                    <div className="mt-1 text-sm font-bold text-slate-900">
                      TS &amp; UCB1
                    </div>
                    <div className="mt-0.5 text-[11px] text-amber-700">
                      Regret Tracked
                    </div>
                  </div>
                </div>

                {/* Illustrative visual bars */}
                <div className="space-y-2.5 rounded-xl border border-slate-100 bg-slate-50/70 p-3.5">
                  <div className="flex items-center justify-between text-[11px] font-medium text-slate-600">
                    <span>Adaptive Traffic Allocation (Illustrative)</span>
                    <span className="font-mono text-slate-500">Thompson Sampling</span>
                  </div>
                  {[
                    { label: "Variant A", pct: 68, color: "bg-blue-700" },
                    { label: "Variant B", pct: 22, color: "bg-teal-600" },
                    { label: "Control", pct: 10, color: "bg-slate-400" },
                  ].map((bar) => (
                    <div key={bar.label} className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-600">
                        <span>{bar.label}</span>
                        <span className="font-mono">{bar.pct}%</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                        <div
                          className={`h-full rounded-full ${bar.color}`}
                          style={{ width: `${bar.pct}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 3. PLATFORM OVERVIEW */}
        <section id="overview" className="border-b border-slate-200 bg-white py-16">
          <div className="mx-auto max-w-4xl px-4 text-center sm:px-6 space-y-4">
            <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              One Workspace Instead of Disconnected Scripts
            </h2>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Teams often use disconnected tools for predictive modeling, A/B
              testing, and experimentation decisions—making workflows slow and
              error-prone. LiftLab brings dataset profiling, deterministic
              statistical engines, and plain-language AI interpretation together
              in one reproducible workspace.
            </p>
          </div>
        </section>

        {/* 4. FOUR CORE ENGINES */}
        <section id="engines" className="border-b border-slate-200 bg-slate-50 py-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 space-y-10">
            <div className="max-w-2xl space-y-2">
              <div className="text-xs font-semibold uppercase tracking-wider text-blue-700">
                Core Capabilities
              </div>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                Four Deterministic Engines
              </h2>
              <p className="text-sm text-slate-600">
                Every statistical test, confidence interval, and model metric is
                computed deterministically using scikit-learn, XGBoost, SciPy,
                and statsmodels.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              {ENGINES.map((engine) => {
                return (
                  <div
                    key={engine.id}
                    className="ll-card p-6 space-y-4 hover:border-slate-300 transition"
                  >
                    <div className="flex items-center justify-between">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[10px] font-bold tracking-wider ${engine.accent}`}
                      >
                        <NavIcon name={engine.iconName} className="h-3.5 w-3.5" />
                        {engine.badge}
                      </span>
                    </div>
                    <div>
                      <h3 className="text-base font-semibold text-slate-900">
                        {engine.title}
                      </h3>
                      <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                        {engine.description}
                      </p>
                    </div>
                    <ul className="space-y-1.5 border-t border-slate-100 pt-3 text-xs text-slate-600">
                      {engine.highlights.map((h) => (
                        <li key={h} className="flex items-center gap-2">
                          <span className="h-1.5 w-1.5 rounded-full bg-blue-600" />
                          {h}
                        </li>
                      ))}
                    </ul>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* 5. AI EXPERIMENT ANALYST */}
        <section id="analyst" className="border-b border-slate-200 bg-white py-16">
          <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-8 px-4 sm:px-6 lg:grid-cols-12">
            <div className="lg:col-span-6 space-y-4">
              <div className="inline-flex items-center gap-1.5 rounded-md border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-semibold text-teal-800">
                <NavIcon name="analyst" className="h-3.5 w-3.5" />
                AI Experiment Analyst
              </div>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                Grounded Explanations, Never Fabricated Numbers
              </h2>
              <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
                The LLM-powered Experiment Analyst reads only the structured JSON
                outputs produced by LiftLab&apos;s four deterministic engines—never
                raw uploaded CSV rows or PII—and translates technical results
                into clear, question-aware business insights.
              </p>
            </div>
            <div className="lg:col-span-6">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3 text-xs">
                <div className="rounded-lg border border-slate-200 bg-white p-3">
                  <div className="font-semibold text-slate-800">
                    1. Deterministic Engine Computes Results
                  </div>
                  <p className="mt-1 text-slate-500">
                    Exact p-values, confidence intervals, ROC-AUC, and regret
                    metrics are persisted in PostgreSQL.
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-white p-3">
                  <div className="font-semibold text-slate-800">
                    2. Groundedness Validator Verifies Every Claim
                  </div>
                  <p className="mt-1 text-slate-500">
                    Numeric claims and methodological rules are checked against
                    the structured result JSON before display.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 6. FINAL CTA */}
        <section className="bg-gradient-to-r from-blue-800 to-slate-900 py-16 text-white">
          <div className="mx-auto max-w-4xl px-4 text-center sm:px-6 space-y-5">
            <h2 className="text-2xl font-bold tracking-tight sm:text-3xl">
              Turn Experiments Into Better Decisions.
            </h2>
            <p className="mx-auto max-w-xl text-sm text-blue-100">
              Upload a dataset, run validated experiments, or explore built-in
              reference benchmarks inside the LiftLab workspace.
            </p>
            <div>
              <button
                type="button"
                onClick={onEnterApp}
                className="inline-flex items-center justify-center rounded-md bg-white px-6 py-2.5 text-sm font-semibold text-blue-900 shadow hover:bg-blue-50 transition"
              >
                Enter LiftLab
              </button>
            </div>
          </div>
        </section>
      </main>

      {/* 7. FOOTER */}
      <footer className="border-t border-slate-200 bg-white py-6">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-3 px-4 text-xs text-slate-500 sm:flex-row sm:px-6">
          <div className="flex items-center gap-2 font-semibold text-slate-800">
            <BrandMark className="h-4 w-4 text-blue-700" />
            LiftLab
          </div>
          <p className="text-center sm:text-right">
            AI-Powered Experimentation &amp; Decision Intelligence Platform
          </p>
        </div>
      </footer>
    </div>
  );
}
