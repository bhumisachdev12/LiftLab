import React from "react";
import { MenuIcon } from "./Icons";

const PAGE_META = {
  overview: {
    title: "Overview",
    subtitle: "Your experimentation hub and latest decision activity",
  },
  datasets: {
    title: "Datasets",
    subtitle: "Upload CSVs, inspect columns, and manage data across workflows",
  },
  ml: {
    title: "Predictive ML",
    subtitle: "Teach LiftLab to predict outcomes and prioritize action",
  },
  ab_test: {
    title: "A/B Testing",
    subtitle: "Compare two versions and measure whether the improvement is real",
  },
  sequential: {
    title: "Sequential Testing",
    subtitle: "Check your results safely as your experiment progresses",
  },
  bandit: {
    title: "Bandits",
    subtitle: "Automatically direct traffic towards better-performing options",
  },
  analyst: {
    title: "AI Analyst",
    subtitle: "Ask plain-English or technical questions grounded in your results",
  },
  history: {
    title: "Experiment History",
    subtitle: "Review past experiment runs and saved predictive models",
  },
  settings: {
    title: "Workspace Settings",
    subtitle: "Session configuration, engine connectivity, and defaults",
  },
};

export default function TopBar({
  activeTab,
  health,
  savedDatasets = [],
  activeDataset,
  onSelectDatasetId,
  onNavigate,
  onOpenMobileMenu,
}) {
  const meta = PAGE_META[activeTab] || PAGE_META.overview;
  const isOnline = health?.status === "ok";

  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-4 border-b border-slate-200 bg-white/95 px-4 backdrop-blur sm:px-6">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900 lg:hidden"
        >
          <MenuIcon />
        </button>

        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold text-slate-900">
            {meta.title}
          </h1>
          <p className="hidden truncate text-[11px] text-slate-500 sm:block">
            {meta.subtitle}
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2.5 shrink-0">
        {/* Compact Dataset Switcher */}
        <div className="hidden sm:flex items-center gap-1.5">
          {savedDatasets.length > 0 ? (
            <select
              aria-label="Active workspace dataset"
              value={activeDataset?.id || ""}
              onChange={(e) =>
                e.target.value && onSelectDatasetId?.(e.target.value)
              }
              className="max-w-[220px] rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-300 focus:border-blue-600 focus:outline-none"
            >
              <option value="" disabled>
                Choose dataset...
              </option>
              {savedDatasets.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name} ({ds.row_count.toLocaleString()} rows)
                </option>
              ))}
            </select>
          ) : null}

          <button
            type="button"
            onClick={() => onNavigate("datasets")}
            className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 hover:border-slate-300 transition"
          >
            {savedDatasets.length > 0 ? "Manage Data" : "Upload Data"}
          </button>
        </div>

        {/* Engine Health Pill */}
        <span
          className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium ${
            isOnline
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : "border-amber-200 bg-amber-50 text-amber-800"
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              isOnline ? "bg-emerald-600" : "bg-amber-500"
            }`}
          />
          <span className="hidden md:inline">
            {isOnline ? "Engine Online" : `Status: ${health?.status || "checking"}`}
          </span>
        </span>
      </div>
    </header>
  );
}
