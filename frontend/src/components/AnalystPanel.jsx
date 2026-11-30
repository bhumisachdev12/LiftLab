import React, { useEffect, useState } from "react";
import {
  extractApiError,
  fetchAnalystHistory,
  fetchAnalystRuns,
  fetchAnalystSuggestions,
  streamAnalystQuery,
} from "../api/client";
import { EmptyState, StatusPill } from "./UiPrimitives";

const EXPLANATION_MODES = [
  {
    id: "business",
    group: "Business Explanation",
    label: "Executive Summary",
    desc: "Plain-English takeaways and recommended next steps",
  },
  {
    id: "plain",
    group: "Business Explanation",
    label: "Simple Walkthrough",
    desc: "Step-by-step explanation with zero jargon",
  },
  {
    id: "technical",
    group: "Technical Explanation",
    label: "Statistical Depth",
    desc: "Exact tests, confidence intervals, boundaries, and assumptions",
  },
  {
    id: "qa",
    group: "Technical Explanation",
    label: "Direct Q&A",
    desc: "Focused answer to your specific follow-up question",
  },
];

const BUSINESS_QUESTIONS_BY_ENGINE = {
  ml: [
    "Which customers should I focus on?",
    "What patterns did LiftLab discover?",
    "What should we do next based on these predictions?",
  ],
  predictive_ml: [
    "Which customers should I focus on?",
    "What patterns did LiftLab discover?",
    "What should we do next based on these predictions?",
  ],
  ab_test: [
    "Which version should we launch?",
    "How much did performance improve?",
    "Is there any reason to hold off before launching?",
  ],
  sequential: [
    "Are we ready to stop the experiment?",
    "Which version is leading right now?",
    "Should we keep collecting data?",
  ],
  bandit: [
    "Where should we allocate more traffic?",
    "Which option is performing best right now?",
    "How has traffic distribution changed over time?",
  ],
};

export default function AnalystPanel({
  sessionId,
  activeRunId,
  refreshToken,
  onSelectRunId,
}) {
  const [runs, setRuns] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [mode, setMode] = useState("business");
  const [suggestions, setSuggestions] = useState([]);
  const [framing, setFraming] = useState("");
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [streamingText, setStreamingText] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    let mounted = true;
    fetchAnalystRuns(sessionId)
      .then((list) => {
        if (!mounted) return;
        setRuns(list);
        if (activeRunId && list.some((r) => r.id === activeRunId)) {
          setSelectedRunId(activeRunId);
        } else if (!selectedRunId && list.length > 0) {
          setSelectedRunId(list[0].id);
        }
      })
      .catch(() => {});
    return () => {
      mounted = false;
    };
  }, [sessionId, activeRunId, refreshToken]);

  useEffect(() => {
    if (activeRunId) {
      setSelectedRunId(activeRunId);
    }
  }, [activeRunId]);

  useEffect(() => {
    if (!selectedRunId) {
      setSuggestions([]);
      setMessages([]);
      setFraming("");
      return;
    }
    let mounted = true;
    setErrorMsg("");
    Promise.all([
      fetchAnalystSuggestions(selectedRunId, sessionId),
      fetchAnalystHistory(selectedRunId, sessionId),
    ])
      .then(([sug, hist]) => {
        if (!mounted) return;
        setSuggestions(sug.suggested_questions || []);
        setFraming(sug.framing || "");
        setMessages(hist);
      })
      .catch((err) => {
        if (mounted) setErrorMsg(extractApiError(err));
      });
    return () => {
      mounted = false;
    };
  }, [selectedRunId, sessionId]);

  const sendQuery = async (customQuestion = null, customMode = null) => {
    if (!selectedRunId || busy) return;
    const activeMode = customMode || mode;
    const textToSend = customQuestion !== null ? customQuestion : question;

    setBusy(true);
    setErrorMsg("");
    setStreamingText("");

    try {
      await streamAnalystQuery(
        {
          run_id: selectedRunId,
          mode: activeMode,
          question: textToSend.trim() || null,
        },
        {
          onChunk: (delta) => {
            setStreamingText((prev) => prev + delta);
          },
          onDone: (finalMsg) => {
            setStreamingText("");
            setMessages((prev) => [...prev, finalMsg]);
            if (customQuestion === null) setQuestion("");
          },
        }
      );
    } catch (err) {
      setStreamingText("");
      setErrorMsg(err?.message || extractApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const activeRunMeta = runs.find((r) => r.id === selectedRunId);
  const activeModeMeta =
    EXPLANATION_MODES.find((m) => m.id === mode) || EXPLANATION_MODES[0];

  return (
    <div className="ll-fade-in grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left Rail: Selected Context, Explanation Style & Suggested Questions */}
      <aside className="ll-card p-5 space-y-5 lg:col-span-4 h-fit">
        <div className="space-y-1 border-b border-slate-200 pb-3.5">
          <StatusPill tone="teal">Grounded Decision Assistant</StatusPill>
          <h2 className="pt-1 text-sm font-semibold text-slate-900">
            Experiment Context
          </h2>
          <p className="text-xs text-slate-500">
            All responses read strictly from saved experiment results—never raw
            customer PII or invented numbers.
          </p>
        </div>

        <div className="space-y-1.5">
          <label className="block text-xs font-medium text-slate-700">
            Selected Result
          </label>
          <select
            value={selectedRunId}
            onChange={(e) => {
              setSelectedRunId(e.target.value);
              onSelectRunId?.(e.target.value);
            }}
            className="ll-input"
          >
            {runs.length === 0 ? (
              <option value="">No completed runs yet</option>
            ) : (
              runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.headline}
                </option>
              ))
            )}
          </select>

          {activeRunMeta && (
            <div className="mt-2 rounded-md border border-slate-200 bg-slate-50 p-2.5 text-[11px] space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold uppercase text-slate-700">
                  {activeRunMeta.engine_type.replace("_", " ")}
                </span>
                <span className="text-slate-400">
                  {activeRunMeta.created_at
                    ? new Date(activeRunMeta.created_at).toLocaleDateString()
                    : ""}
                </span>
              </div>
              {framing && <div className="text-slate-600">{framing}</div>}
            </div>
          )}
        </div>

        {/* Distinct Business vs Technical Explanation Modes */}
        <div className="space-y-2.5">
          <div className="text-xs font-medium text-slate-700">
            Explanation Depth
          </div>
          <div className="space-y-1.5">
            {EXPLANATION_MODES.map((m) => {
              const active = mode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMode(m.id)}
                  className={`w-full rounded-md border px-3 py-2 text-left transition ${
                    active
                      ? "border-blue-600 bg-blue-50/70"
                      : "border-slate-200 bg-white hover:bg-slate-50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`text-xs font-semibold ${
                        active ? "text-blue-800" : "text-slate-800"
                      }`}
                    >
                      {m.label}
                    </span>
                    <span className="text-[10px] font-medium text-slate-400">
                      {m.group.startsWith("Business") ? "Business" : "Technical"}
                    </span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {m.desc}
                  </div>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            disabled={!selectedRunId || busy}
            onClick={() => sendQuery("", mode)}
            className="ll-btn-primary w-full"
          >
            {busy ? "Generating Explanation..." : "Explain Selected Results"}
          </button>
        </div>

        {(() => {
          const isBusinessMode = mode === "business" || mode === "plain";
          const displayQuestions =
            isBusinessMode && activeRunMeta?.engine_type
              ? BUSINESS_QUESTIONS_BY_ENGINE[activeRunMeta.engine_type] ||
                suggestions
              : suggestions.length > 0
              ? suggestions
              : BUSINESS_QUESTIONS_BY_ENGINE[activeRunMeta?.engine_type] || [];

          if (!displayQuestions || displayQuestions.length === 0) return null;
          return (
            <div className="space-y-2 border-t border-slate-200 pt-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Suggested Questions
              </div>
              <div className="flex flex-col gap-1.5">
                {displayQuestions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={!selectedRunId || busy}
                    onClick={() => {
                      const nextMode = isBusinessMode ? mode : "qa";
                      sendQuery(q, nextMode);
                    }}
                    className="rounded-md border border-slate-200 bg-slate-50/80 px-2.5 py-2 text-left text-xs text-slate-700 hover:border-teal-400 hover:bg-teal-50/70 hover:text-teal-900 disabled:opacity-50 transition"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          );
        })()}
      </aside>

      {/* Right Column: Conversational Thread & Composer */}
      <section className="ll-card flex min-h-[540px] flex-col lg:col-span-8 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5 bg-white">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Conversation
            </h3>
            <p className="text-[11px] text-slate-500">
              Mode: <strong>{activeModeMeta.label}</strong> (
              {activeModeMeta.group})
            </p>
          </div>
          {activeRunMeta && (
            <StatusPill tone="neutral">{activeRunMeta.headline}</StatusPill>
          )}
        </div>

        {errorMsg && (
          <div className="mx-5 mt-4 rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            {errorMsg}
          </div>
        )}

        <div className="flex-1 space-y-4 overflow-y-auto bg-slate-50/50 p-5">
          {messages.length === 0 && !streamingText ? (
            <EmptyState
              title={
                selectedRunId
                  ? "Ready to explain your results"
                  : "No completed experiment selected"
              }
              description={
                selectedRunId
                  ? "Click 'Explain Selected Results', pick a suggested question on the left, or type your own question below."
                  : "Run Predictive ML, A/B Testing, Sequential Testing, or Bandits first, then ask AI Analyst to interpret the findings."
              }
            />
          ) : (
            messages.map((msg) => {
              const isTechMode = msg.mode === "technical";
              return (
                <div key={msg.id} className="space-y-2.5">
                  {/* User Turn */}
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-lg bg-slate-900 px-3.5 py-2 text-xs text-white">
                      {msg.user_query}
                    </div>
                  </div>

                  {/* Assistant Turn */}
                  <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <StatusPill tone={isTechMode ? "blue" : "teal"}>
                          {isTechMode
                            ? "Technical Explanation"
                            : "Business Explanation"}
                        </StatusPill>
                        <StatusPill tone={msg.is_grounded ? "success" : "amber"}>
                          {msg.is_grounded
                            ? "Verified against results"
                            : "Verify numbers"}
                        </StatusPill>
                      </div>
                      <span className="text-[10px] text-slate-400">
                        via {msg.provider}
                      </span>
                    </div>
                    <div className="whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
                      {msg.response_text}
                    </div>
                  </div>
                </div>
              );
            })
          )}

          {streamingText && (
            <div className="rounded-lg border border-teal-200 bg-white p-4 shadow-sm space-y-2">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 animate-pulse rounded-full bg-teal-600" />
                <span className="text-[11px] font-medium text-teal-800">
                  Streaming grounded analysis...
                </span>
              </div>
              <div className="whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
                {streamingText}
              </div>
            </div>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuery();
          }}
          className="border-t border-slate-200 bg-white p-4 flex gap-2.5"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={!selectedRunId || busy}
            placeholder={
              selectedRunId
                ? "Ask anything about your results (e.g. 'Should we roll this out now?')..."
                : "Select an experiment run first..."
            }
            className="ll-input flex-1"
          />
          <button
            type="submit"
            disabled={!selectedRunId || busy || !question.trim()}
            className="ll-btn-teal"
          >
            {busy ? "Thinking..." : "Ask"}
          </button>
        </form>
      </section>
    </div>
  );
}
