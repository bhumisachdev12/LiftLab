import React, { useCallback, useEffect, useState } from "react";
import {
  createServerSession,
  extractApiError,
  fetchDatasetById,
  fetchDatasets,
  fetchExperimentHistory,
  fetchHealth,
  fetchMlModels,
  fetchSampleDatasets,
  initServerSession,
  loadSampleDataset,
  uploadCsvDataset,
} from "./api/client";
import AnalystPanel from "./components/AnalystPanel";
import Sidebar from "./components/Sidebar";
import TopBar from "./components/TopBar";
import AbTestPanel from "./modules/AbTestPanel";
import BanditPanel from "./modules/BanditPanel";
import MlPanel from "./modules/MlPanel";
import SequentialPanel from "./modules/SequentialPanel";
import DatasetsPage from "./pages/DatasetsPage";
import HistoryPage from "./pages/HistoryPage";
import OverviewPage from "./pages/OverviewPage";
import SettingsPage from "./pages/SettingsPage";

function normalizeEngineTab(engineType) {
  if (!engineType) return "overview";
  const lower = String(engineType).toLowerCase();
  if (lower === "predictive_ml" || lower === "ml") return "ml";
  if (lower === "ab_test" || lower === "ab") return "ab_test";
  if (lower === "sequential") return "sequential";
  if (lower === "bandit" || lower === "bandits") return "bandit";
  return "overview";
}

export default function App({ initialTab = "overview" }) {
  const [sessionId, setSessionId] = useState("");
  const [sessionReady, setSessionReady] = useState(false);
  const [activeTab, setActiveTab] = useState(initialTab);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState({ status: "checking" });
  const [samples, setSamples] = useState([]);
  const [savedDatasets, setSavedDatasets] = useState([]);
  const [activeDataset, setActiveDataset] = useState(null);
  const [recentRuns, setRecentRuns] = useState([]);
  const [recentModels, setRecentModels] = useState([]);

  const [datasetLoading, setDatasetLoading] = useState(false);
  const [globalError, setGlobalError] = useState("");

  const [analystRefreshToken, setAnalystRefreshToken] = useState(0);
  const [analystRunId, setAnalystRunId] = useState(null);
  const [moduleJump, setModuleJump] = useState({
    ml: { runId: null, modelId: null },
    ab_test: { runId: null },
    sequential: { runId: null },
    bandit: { runId: null },
  });

  const refreshSessionData = useCallback(
    async (keepCurrentDataset = true) => {
      if (!sessionReady) return;
      try {
        const [dsList, historyList, modelsList] = await Promise.all([
          fetchDatasets().catch(() => []),
          fetchExperimentHistory().catch(() => []),
          fetchMlModels().catch(() => []),
        ]);
        setSavedDatasets(dsList || []);
        setRecentRuns(historyList || []);
        setRecentModels(modelsList || []);

        if ((!keepCurrentDataset || !activeDataset) && dsList && dsList.length > 0) {
          const latestDetail = await fetchDatasetById(dsList[0].id).catch(
            () => null
          );
          if (latestDetail) setActiveDataset(latestDetail);
        }
      } catch {
        // background refresh safety
      }
    },
    [sessionReady, activeDataset]
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [h, s] = await Promise.all([
          fetchHealth(),
          fetchSampleDatasets(),
        ]);
        if (!cancelled) {
          setHealth(h);
          setSamples(s);
        }
      } catch (err) {
        if (!cancelled) {
          setHealth({ status: "error" });
          setGlobalError(extractApiError(err));
        }
      }

      try {
        const sessionInfo = await initServerSession();
        if (!cancelled && sessionInfo?.session_id) {
          setSessionId(sessionInfo.session_id);
          setSessionReady(true);
        }
      } catch (err) {
        if (!cancelled) {
          setGlobalError(extractApiError(err));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!sessionReady) return;
    refreshSessionData(false);
  }, [sessionReady, sessionId]);

  const handleLoadSample = async (sampleKey) => {
    if (!sessionReady) return;
    setDatasetLoading(true);
    setGlobalError("");
    try {
      const dataset = await loadSampleDataset(sampleKey);
      setActiveDataset(dataset);
      await refreshSessionData(true);
    } catch (err) {
      setGlobalError(extractApiError(err));
    } finally {
      setDatasetLoading(false);
    }
  };

  const handleUploadCsv = async ({
    file,
    studyDesign,
    datasetOrigin,
    experimentDesign,
    datasetClassification,
  }) => {
    if (!sessionReady) return;
    setDatasetLoading(true);
    setGlobalError("");
    try {
      const dataset = await uploadCsvDataset({
        file,
        studyDesign,
        datasetOrigin,
        experimentDesign,
        datasetClassification,
      });
      setActiveDataset(dataset);
      await refreshSessionData(true);
    } catch (err) {
      setGlobalError(extractApiError(err));
    } finally {
      setDatasetLoading(false);
    }
  };

  const handleSelectDatasetId = async (datasetId) => {
    if (!datasetId) return;
    setDatasetLoading(true);
    setGlobalError("");
    try {
      const dataset = await fetchDatasetById(datasetId);
      setActiveDataset(dataset);
    } catch (err) {
      setGlobalError(extractApiError(err));
    } finally {
      setDatasetLoading(false);
    }
  };

  const handleResetSession = async () => {
    setGlobalError("");
    try {
      const fresh = await createServerSession();
      setSessionId(fresh.session_id);
      setSessionReady(true);
      setActiveDataset(null);
      setSavedDatasets([]);
      setRecentRuns([]);
      setRecentModels([]);
      setAnalystRunId(null);
      setActiveTab("overview");
    } catch (err) {
      setGlobalError(extractApiError(err));
    }
  };

  const handleRunCompleted = useCallback(() => {
    setAnalystRefreshToken((n) => n + 1);
    refreshSessionData(true);
  }, [refreshSessionData]);

  const handleOpenAnalyst = useCallback((runId = null) => {
    if (runId) setAnalystRunId(runId);
    setAnalystRefreshToken((n) => n + 1);
    setActiveTab("analyst");
  }, []);

  const handleOpenRunInModule = useCallback(
    (engineType, runId = null, modelId = null) => {
      const targetTab = normalizeEngineTab(engineType);
      if (targetTab === "ml") {
        setModuleJump((prev) => ({
          ...prev,
          ml: { runId: runId || null, modelId: modelId || null },
        }));
      } else if (["ab_test", "sequential", "bandit"].includes(targetTab)) {
        setModuleJump((prev) => ({
          ...prev,
          [targetTab]: { runId: runId || null },
        }));
      }
      setActiveTab(targetTab);
    },
    []
  );

  return (
    <div className="min-h-screen bg-[#F8F9FB] text-slate-900 flex">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        sessionId={sessionId}
        datasetCount={savedDatasets.length}
        runCount={recentRuns.length}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          activeTab={activeTab}
          health={health}
          savedDatasets={savedDatasets}
          activeDataset={activeDataset}
          onSelectDatasetId={handleSelectDatasetId}
          onNavigate={setActiveTab}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />

        <main className="mx-auto w-full max-w-[1360px] flex-1 px-4 py-6 sm:px-6 space-y-5">
          {globalError && (
            <div className="flex items-center justify-between gap-3 rounded-md border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
              <span>{globalError}</span>
              <button
                type="button"
                onClick={() => setGlobalError("")}
                className="text-[11px] font-medium underline"
              >
                Dismiss
              </button>
            </div>
          )}

          {activeTab === "overview" && (
            <OverviewPage
              activeDataset={activeDataset}
              savedDatasets={savedDatasets}
              samples={samples}
              recentRuns={recentRuns}
              recentModels={recentModels}
              loadingDataset={datasetLoading}
              onLoadSample={handleLoadSample}
              onNavigate={setActiveTab}
              onOpenRunInModule={handleOpenRunInModule}
              onOpenAnalyst={handleOpenAnalyst}
            />
          )}

          {activeTab === "datasets" && (
            <DatasetsPage
              samples={samples}
              savedDatasets={savedDatasets}
              activeDataset={activeDataset}
              loading={datasetLoading}
              onUploadCsv={handleUploadCsv}
              onLoadSample={handleLoadSample}
              onSelectDatasetId={handleSelectDatasetId}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "ml" && (
            <MlPanel
              sessionId={sessionId}
              activeDataset={activeDataset}
              initialRunId={moduleJump.ml.runId}
              initialModelId={moduleJump.ml.modelId}
              onNavigate={setActiveTab}
              onRunCompleted={handleRunCompleted}
              onOpenAnalyst={handleOpenAnalyst}
            />
          )}

          {activeTab === "ab_test" && (
            <AbTestPanel
              sessionId={sessionId}
              activeDataset={activeDataset}
              initialRunId={moduleJump.ab_test.runId}
              onNavigate={setActiveTab}
              onRunCompleted={handleRunCompleted}
              onOpenAnalyst={handleOpenAnalyst}
            />
          )}

          {activeTab === "sequential" && (
            <SequentialPanel
              sessionId={sessionId}
              activeDataset={activeDataset}
              initialRunId={moduleJump.sequential.runId}
              onNavigate={setActiveTab}
              onRunCompleted={handleRunCompleted}
              onOpenAnalyst={handleOpenAnalyst}
            />
          )}

          {activeTab === "bandit" && (
            <BanditPanel
              sessionId={sessionId}
              activeDataset={activeDataset}
              initialRunId={moduleJump.bandit.runId}
              onNavigate={setActiveTab}
              onRunCompleted={handleRunCompleted}
              onOpenAnalyst={handleOpenAnalyst}
            />
          )}

          {activeTab === "analyst" && (
            <AnalystPanel
              sessionId={sessionId}
              activeRunId={analystRunId}
              refreshToken={analystRefreshToken}
              onSelectRunId={setAnalystRunId}
            />
          )}

          {activeTab === "history" && (
            <HistoryPage
              runs={recentRuns}
              models={recentModels}
              onRefresh={() => refreshSessionData(true)}
              onOpenRunInModule={handleOpenRunInModule}
              onOpenAnalyst={handleOpenAnalyst}
            />
          )}

          {activeTab === "settings" && (
            <SettingsPage
              sessionId={sessionId}
              health={health}
              savedDatasetsCount={savedDatasets.length}
              runsCount={recentRuns.length}
              modelsCount={recentModels.length}
              onResetSession={handleResetSession}
            />
          )}
        </main>
      </div>
    </div>
  );
}
