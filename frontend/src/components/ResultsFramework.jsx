import React from "react";
import { StatusPill } from "./UiPrimitives";

export function ViewModeToggle({ viewMode, onChange }) {
  return (
    <div
      className="inline-flex rounded-md border border-slate-200 bg-slate-100 p-0.5 text-xs"
      role="group"
      aria-label="Results view mode"
    >
      <button
        type="button"
        onClick={() => onChange("business")}
        className={`rounded px-2.5 py-1 text-xs font-medium transition ${
          viewMode === "business"
            ? "bg-white text-slate-900 shadow-sm"
            : "text-slate-600 hover:text-slate-900"
        }`}
      >
        Business View
      </button>
      <button
        type="button"
        onClick={() => onChange("technical")}
        className={`rounded px-2.5 py-1 text-xs font-medium transition ${
          viewMode === "technical"
            ? "bg-white text-slate-900 shadow-sm"
            : "text-slate-600 hover:text-slate-900"
        }`}
      >
        Advanced Technical View
      </button>
    </div>
  );
}

export function GuidedSteps({ steps = [], currentStep = 0 }) {
  return (
    <ol className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-slate-200 pb-3 text-xs">
      {steps.map((label, idx) => {
        const done = idx < currentStep;
        const active = idx === currentStep;
        return (
          <li key={label} className="flex items-center gap-1.5">
            <span
              className={`inline-flex h-5 w-5 items-center justify-center rounded-md text-[11px] font-semibold tabular-nums ${
                done
                  ? "bg-teal-700 text-white"
                  : active
                  ? "bg-blue-700 text-white"
                  : "bg-slate-100 text-slate-500 border border-slate-200"
              }`}
            >
              {done ? "✓" : idx + 1}
            </span>
            <span
              className={
                active
                  ? "font-semibold text-slate-900"
                  : done
                  ? "text-teal-800 font-medium"
                  : "text-slate-500"
              }
            >
              {label}
            </span>
            {idx < steps.length - 1 && (
              <span className="ml-1 text-slate-300">›</span>
            )}
          </li>
        );
      })}
    </ol>
  );
}

export function ResultsHeader({
  title,
  subtitle,
  badgeText,
  badgeTone = "neutral",
  viewMode,
  onViewModeChange,
  onOpenAnalyst,
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-4">
      <div className="space-y-1">
        <div className="flex flex-wrap items-center gap-2.5">
          <h3 className="text-base font-semibold tracking-tight text-slate-900">
            {title}
          </h3>
          {badgeText && <StatusPill tone={badgeTone}>{badgeText}</StatusPill>}
        </div>
        {subtitle && <p className="text-xs text-slate-500">{subtitle}</p>}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {onViewModeChange && (
          <ViewModeToggle viewMode={viewMode} onChange={onViewModeChange} />
        )}
        {onOpenAnalyst && (
          <button
            type="button"
            onClick={onOpenAnalyst}
            className="rounded-md border border-teal-700/25 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800 hover:bg-teal-100 transition"
          >
            Ask AI Analyst
          </button>
        )}
      </div>
    </div>
  );
}

export function BigPictureBanner({
  headline,
  supporting,
  tone = "blue",
  metrics = [],
}) {
  const toneBorder = {
    success: "border-l-emerald-600 bg-emerald-50/40",
    teal: "border-l-teal-600 bg-teal-50/40",
    blue: "border-l-blue-700 bg-blue-50/40",
    amber: "border-l-amber-500 bg-amber-50/40",
    rose: "border-l-rose-600 bg-rose-50/40",
  };

  return (
    <div
      className={`rounded-lg border border-slate-200 border-l-4 p-4 sm:p-5 space-y-4 ${
        toneBorder[tone] || toneBorder.blue
      }`}
    >
      <div className="space-y-1">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          The Big Picture
        </div>
        <div className="text-base sm:text-lg font-semibold tracking-tight text-slate-900">
          {headline}
        </div>
        {supporting && (
          <p className="text-xs text-slate-600 leading-relaxed">{supporting}</p>
        )}
      </div>

      {metrics.length > 0 && (
        <div className="grid grid-cols-2 gap-4 border-t border-slate-200/80 pt-3 sm:grid-cols-4">
          {metrics.map((m) => (
            <div key={m.label}>
              <div className="text-[11px] text-slate-500">{m.label}</div>
              <div className="mt-0.5 text-sm sm:text-base font-semibold text-slate-900 tabular-nums">
                {m.value}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function FindingsList({ title = "What We Found", items = [] }) {
  if (!items || items.length === 0) return null;
  return (
    <div className="space-y-2.5">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
        {title}
      </h4>
      <ul className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white">
        {items.slice(0, 4).map((item, idx) => (
          <li
            key={idx}
            className="flex items-start gap-2.5 px-4 py-2.5 text-xs text-slate-700 leading-relaxed"
          >
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-blue-600" />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function NextActionCallout({ title = "What Should You Do Next?", children, onTechnical }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-teal-200 bg-teal-50/50 px-4 py-3.5">
      <div className="space-y-0.5 max-w-3xl">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-800">
          {title}
        </div>
        <div className="text-xs sm:text-sm font-medium text-slate-900 leading-snug">
          {children}
        </div>
      </div>
      {onTechnical && (
        <button
          type="button"
          onClick={onTechnical}
          className="text-xs font-semibold text-blue-700 hover:underline shrink-0"
        >
          View Technical Details →
        </button>
      )}
    </div>
  );
}
