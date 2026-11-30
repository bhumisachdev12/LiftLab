import React from "react";
import { StatusPill } from "../components/UiPrimitives";

export default function SettingsPage({
  sessionId,
  health,
  savedDatasetsCount,
  runsCount,
  modelsCount,
  onResetSession,
}) {
  const isOnline = health?.status === "ok";

  return (
    <div className="ll-fade-in max-w-4xl space-y-6">
      <section className="ll-card p-5 space-y-4">
        <div className="border-b border-slate-200 pb-3">
          <h2 className="text-sm font-semibold text-slate-900">
            Workspace &amp; Session
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Your uploaded datasets, experiment runs, and saved models are scoped
            to your active workspace session.
          </p>
        </div>

        <dl className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-2">
          <div className="rounded-md border border-slate-200 bg-slate-50/60 p-3.5">
            <dt className="text-slate-500">Session Identifier</dt>
            <dd className="mt-1 font-mono font-medium text-slate-900">
              {sessionId}
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 bg-slate-50/60 p-3.5">
            <dt className="text-slate-500">Session Contents</dt>
            <dd className="mt-1 font-medium text-slate-900 tabular-nums">
              {savedDatasetsCount} datasets • {runsCount} experiment runs •{" "}
              {modelsCount} saved models
            </dd>
          </div>
        </dl>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <p className="text-[11px] text-slate-500">
            Starting a fresh session switches to a clean workspace ID without
            deleting server-persisted records for earlier sessions.
          </p>
          <button
            type="button"
            onClick={onResetSession}
            className="ll-btn-secondary"
          >
            Start New Clean Session
          </button>
        </div>
      </section>

      <section className="ll-card p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-200 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Backend Engine &amp; AI Analyst Status
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Live status reported by the LiftLab API server.
            </p>
          </div>
          <StatusPill tone={isOnline ? "success" : "amber"}>
            {isOnline ? "Healthy" : health?.status || "Checking"}
          </StatusPill>
        </div>

        <dl className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-3">
          <div className="rounded-md border border-slate-200 p-3">
            <dt className="text-slate-500">Database</dt>
            <dd className="mt-1 font-medium text-slate-900">
              {health?.database || "unknown"}
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3">
            <dt className="text-slate-500">AI Analyst Provider</dt>
            <dd className="mt-1 font-medium text-slate-900">
              {health?.llm_provider || "Deterministic Fallback"} (
              {health?.llm_configured ? "API key configured" : "local grounded"}
              )
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3">
            <dt className="text-slate-500">Analyst Model</dt>
            <dd className="mt-1 font-mono text-[11px] font-medium text-slate-900">
              {health?.llm_model || "—"}
            </dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
