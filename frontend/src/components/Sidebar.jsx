import React from "react";
import { BrandMark, CollapseIcon, NavIcon } from "./Icons";

export const SIDEBAR_SECTIONS = [
  {
    title: "WORKSPACE",
    items: [
      { id: "overview", label: "Overview" },
      { id: "datasets", label: "Datasets" },
    ],
  },
  {
    title: "EXPERIMENTATION",
    items: [
      { id: "ml", label: "Predictive ML" },
      { id: "ab_test", label: "A/B Testing" },
      { id: "sequential", label: "Sequential Testing" },
      { id: "bandit", label: "Bandits" },
    ],
  },
  {
    title: "INTELLIGENCE",
    items: [
      { id: "analyst", label: "AI Analyst" },
      { id: "history", label: "Experiment History" },
    ],
  },
  {
    title: "SETTINGS",
    items: [{ id: "settings", label: "Workspace Settings" }],
  },
];

export default function Sidebar({
  activeTab,
  onSelectTab,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  sessionId,
  datasetCount = 0,
  runCount = 0,
}) {
  const handlePick = (tabId) => {
    onSelectTab(tabId);
    onCloseMobile?.();
  };

  const navBody = (isMobile = false) => {
    const isMini = collapsed && !isMobile;
    return (
      <div className="flex h-full flex-col bg-white border-r border-slate-200 select-none">
        {/* Product Brand Header */}
        <div
          className={`flex h-14 items-center border-b border-slate-200 px-3 ${
            isMini ? "justify-center" : "justify-between"
          }`}
        >
          <button
            type="button"
            onClick={() => handlePick("overview")}
            className="flex items-center gap-2.5 text-left focus:outline-none"
          >
            <BrandMark className="h-7 w-7" />
            {!isMini && (
              <div>
                <div className="text-sm font-semibold tracking-tight text-slate-900 leading-none">
                  LiftLab
                </div>
                <div className="mt-0.5 text-[10px] font-medium text-slate-400">
                  Decision Intelligence
                </div>
              </div>
            )}
          </button>

          {!isMobile && (
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 transition"
            >
              <CollapseIcon collapsed={collapsed} />
            </button>
          )}
        </div>

        {/* Navigation Hierarchy */}
        <nav
          aria-label="Primary navigation"
          className="flex-1 overflow-y-auto px-2.5 py-4 space-y-5"
        >
          {SIDEBAR_SECTIONS.map((section) => (
            <div key={section.title} className="space-y-1">
              {!isMini && (
                <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  {section.title}
                </div>
              )}
              {section.items.map((item) => {
                const active = activeTab === item.id;
                const badge =
                  item.id === "datasets" && datasetCount > 0
                    ? datasetCount
                    : item.id === "history" && runCount > 0
                    ? runCount
                    : null;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handlePick(item.id)}
                    title={isMini ? item.label : undefined}
                    className={`group flex w-full items-center rounded-md px-2.5 py-2 text-xs transition ${
                      isMini ? "justify-center" : "justify-between"
                    } ${
                      active
                        ? "bg-blue-50/90 text-blue-800 font-semibold"
                        : "text-slate-600 font-medium hover:bg-slate-100/80 hover:text-slate-900"
                    }`}
                  >
                    <span className="flex items-center gap-2.5 min-w-0">
                      <NavIcon
                        name={item.id}
                        className={`h-4 w-4 ${
                          active
                            ? "text-blue-700"
                            : "text-slate-400 group-hover:text-slate-600"
                        }`}
                      />
                      {!isMini && <span className="truncate">{item.label}</span>}
                    </span>
                    {!isMini && badge != null && (
                      <span
                        className={`ml-2 rounded px-1.5 py-0.5 text-[10px] tabular-nums ${
                          active
                            ? "bg-blue-100 text-blue-800"
                            : "bg-slate-100 text-slate-500"
                        }`}
                      >
                        {badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        {/* Workspace / User Footer */}
        <div className="border-t border-slate-200 p-3">
          {isMini ? (
            <div
              className="mx-auto flex h-8 w-8 items-center justify-center rounded-md bg-slate-100 text-[11px] font-semibold text-slate-700"
              title={`Workspace ${sessionId}`}
            >
              WS
            </div>
          ) : (
            <div className="flex items-center gap-2.5 rounded-md bg-slate-50 px-2.5 py-2 border border-slate-200/70">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-slate-900 text-[11px] font-semibold text-white">
                LL
              </div>
              <div className="min-w-0 flex-1">
                <div className="truncate text-xs font-medium text-slate-900">
                  Team Workspace
                </div>
                <div className="truncate font-mono text-[10px] text-slate-400">
                  {sessionId}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside
        className={`hidden lg:block shrink-0 transition-all duration-200 ${
          collapsed ? "w-[68px]" : "w-60"
        }`}
      >
        <div className="sticky top-0 h-screen">{navBody(false)}</div>
      </aside>

      {/* Mobile / Tablet drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/30 backdrop-blur-[1px]"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 w-64 max-w-[80vw] h-full shadow-xl">
            {navBody(true)}
          </aside>
        </div>
      )}
    </>
  );
}
