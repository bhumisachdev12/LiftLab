import React, { useState } from "react";

const DESIGN_BADGE_STYLES = {
  observational: "border-amber-200 bg-amber-50 text-amber-800",
  randomized: "border-emerald-200 bg-emerald-50 text-emerald-800",
  sequential: "border-blue-200 bg-blue-50 text-blue-800",
  bandit: "border-teal-200 bg-teal-50 text-teal-800",
};

export default function DatasetBar({
  samples = [],
  savedDatasets = [],
  activeDataset,
  loading,
  onUploadCsv,
  onLoadSample,
  onSelectDatasetId,
}) {
  const [classification, setClassification] = useState("");
  const [simulatedDesign, setSimulatedDesign] = useState("randomized");
  const [selectedFile, setSelectedFile] = useState(null);
  const [showSchema, setShowSchema] = useState(false);

  const resolvedStudyDesign =
    classification === "simulated" ? simulatedDesign : classification;

  const handleUploadSubmit = (e) => {
    e.preventDefault();
    if (!selectedFile || !resolvedStudyDesign) return;
    onUploadCsv({
      file: selectedFile,
      studyDesign: resolvedStudyDesign,
      datasetClassification: classification,
    });
  };

  return (
    <section className="ll-card p-5 space-y-4">
      <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
        <form
          onSubmit={handleUploadSubmit}
          className="flex flex-wrap items-end gap-3"
        >
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">
              Upload CSV Dataset
            </label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
              className="block w-60 text-xs text-slate-600 file:mr-3 file:rounded-lg file:border file:border-slate-200 file:bg-slate-50 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-700 hover:file:bg-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">
              Dataset Classification
            </label>
            <select
              value={classification}
              onChange={(e) => setClassification(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="" disabled>
                Select dataset classification...
              </option>
              <option value="observational">Observational Business Data (Predictive ML)</option>
              <option value="randomized">Randomized Experiment Data (A/B + Sequential + ML)</option>
              <option value="simulated">Simulated Experiment Data</option>
            </select>
          </div>

          {classification === "simulated" && (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">
                Simulated Structure
              </label>
              <select
                value={simulatedDesign}
                onChange={(e) => setSimulatedDesign(e.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
              >
                <option value="randomized">Randomized A/B Split</option>
                <option value="sequential">Sequential Checkpoints</option>
                <option value="bandit">Multi-Arm Reward Log</option>
              </select>
            </div>
          )}

          <button
            type="submit"
            disabled={!selectedFile || !resolvedStudyDesign || loading}
            className="rounded-lg bg-blue-700 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-50 transition"
          >
            {loading ? "Loading..." : "Upload CSV"}
          </button>
        </form>

        <div className="flex flex-wrap items-center gap-2">
          {savedDatasets.length > 0 && (
            <select
              aria-label="Switch existing dataset"
              value={activeDataset?.id || ""}
              onChange={(e) => e.target.value && onSelectDatasetId?.(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-blue-600 focus:outline-none"
            >
              <option value="" disabled>
                Session datasets ({savedDatasets.length})
              </option>
              {savedDatasets.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name} ({ds.row_count.toLocaleString()} rows)
                </option>
              ))}
            </select>
          )}

          <span className="text-xs font-medium text-slate-500">Demo data:</span>
          {samples.map((sample) => (
            <button
              key={sample.key}
              type="button"
              disabled={loading}
              onClick={() => onLoadSample(sample.key)}
              title={sample.methodology_label}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:border-blue-400 hover:bg-blue-50 hover:text-blue-900 disabled:opacity-50 transition"
            >
              {sample.name
                .replace("Synthetic ", "Sample: ")
                .replace(" (Reference ML Dataset)", "")}
            </button>
          ))}
        </div>
      </div>

      {activeDataset && (
        <div className="space-y-3 border-t border-slate-200 pt-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-sm font-semibold text-slate-900">
                {activeDataset.name}
              </span>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  DESIGN_BADGE_STYLES[activeDataset.study_design] ||
                  "border-slate-200 bg-slate-50 text-slate-700"
                }`}
              >
                {activeDataset.study_design}
              </span>
              <span className="text-xs text-slate-500">
                {activeDataset.row_count.toLocaleString()} rows ×{" "}
                {activeDataset.column_count} columns
              </span>
            </div>

            <button
              type="button"
              onClick={() => setShowSchema((v) => !v)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-300"
            >
              {showSchema ? "Hide Data Profile" : "Inspect Columns"}
            </button>
          </div>

          <p className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
            {activeDataset.profile.methodology_notice}
          </p>

          {(activeDataset.profile?.warnings?.length || 0) > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <span className="font-semibold">Data notes: </span>
              {activeDataset.profile.warnings.join(" | ")}
            </div>
          )}

          {showSchema && (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2 font-medium">Column</th>
                    <th className="px-3 py-2 font-medium">Type</th>
                    <th className="px-3 py-2 font-medium">Missing</th>
                    <th className="px-3 py-2 font-medium">Unique</th>
                    <th className="px-3 py-2 font-medium">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                  {activeDataset.profile.columns.map((col) => (
                    <tr key={col.name}>
                      <td className="px-3 py-1.5 font-mono text-[11px] font-medium">
                        {col.name}
                      </td>
                      <td className="px-3 py-1.5 text-slate-600">{col.inferred_type}</td>
                      <td className="px-3 py-1.5">{col.missing_pct}%</td>
                      <td className="px-3 py-1.5">
                        {col.unique_count} ({Math.round(col.unique_ratio * 100)}%)
                      </td>
                      <td className="px-3 py-1.5 space-x-1">
                        {col.is_binary_candidate && (
                          <span className="rounded bg-blue-50 px-1.5 py-0.5 text-[10px] font-medium text-blue-700">
                            binary target
                          </span>
                        )}
                        {col.is_potential_identifier && (
                          <span className="rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                            ID column
                          </span>
                        )}
                        {col.is_constant && (
                          <span className="rounded bg-rose-50 px-1.5 py-0.5 text-[10px] font-medium text-rose-700">
                            constant
                          </span>
                        )}
                        {col.suspected_leakage && (
                          <span className="rounded bg-rose-50 px-1.5 py-0.5 text-[10px] font-medium text-rose-700">
                            possible leakage
                          </span>
                        )}
                      </td>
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
}
