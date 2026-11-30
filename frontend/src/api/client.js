import axios from "axios";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const SESSION_ID_KEY = "liftlab_session_id";
const SESSION_TOKEN_KEY = "liftlab_session_token";

export function getStoredSessionToken() {
  try {
    return window.localStorage.getItem(SESSION_TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function storeSessionCredentials(sessionId, sessionToken) {
  try {
    if (sessionId) window.localStorage.setItem(SESSION_ID_KEY, sessionId);
    if (sessionToken) {
      window.localStorage.setItem(SESSION_TOKEN_KEY, sessionToken);
    }
  } catch {
    // ignore storage errors in restricted contexts
  }
}

export function clearStoredSessionCredentials() {
  try {
    window.localStorage.removeItem(SESSION_ID_KEY);
    window.localStorage.removeItem(SESSION_TOKEN_KEY);
  } catch {
    // ignore storage errors
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  // Free Render instances can take about a minute to wake up
  timeout: 120000,
  withCredentials: true,
});

apiClient.interceptors.request.use((config) => {
  const token = getStoredSessionToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers["X-LiftLab-Session"] = token;
  }
  return config;
});

export async function createServerSession() {
  const { data } = await apiClient.post("/sessions");
  storeSessionCredentials(data.session_id, data.session_token);
  return data;
}

export async function initServerSession() {
  const existingToken = getStoredSessionToken();
  if (existingToken) {
    try {
      const { data } = await apiClient.get("/sessions/current");
      if (data?.session_id) {
        storeSessionCredentials(data.session_id, existingToken);
        return data;
      }
    } catch (err) {
      // Keep the workspace on timeouts and outages; only drop rejected sessions
      const status = err?.response?.status;
      if (status !== 401 && status !== 403) throw err;
      clearStoredSessionCredentials();
    }
  }
  return createServerSession();
}

export function extractApiError(err) {
  const apiErr = err?.response?.data?.error;
  if (apiErr) {
    if (Array.isArray(apiErr.details) && apiErr.details.length > 0) {
      const detailSummary = apiErr.details
        .map((d) => {
          const loc = Array.isArray(d?.loc) ? d.loc.join(".") : "";
          return loc ? `${loc}: ${d?.msg || "invalid"}` : d?.msg || "";
        })
        .filter(Boolean)
        .join("; ");
      if (detailSummary) {
        return `${apiErr.code}: ${apiErr.message} (${detailSummary})`;
      }
    }
    return `${apiErr.code}: ${apiErr.message}`;
  }
  return err?.message || "An unexpected network error occurred.";
}

export async function fetchHealth() {
  const { data } = await apiClient.get("/health");
  return data;
}

export async function fetchSampleDatasets() {
  const { data } = await apiClient.get("/datasets/samples");
  return data;
}

export async function fetchDatasets() {
  const { data } = await apiClient.get("/datasets");
  return data;
}

export async function fetchDatasetById(datasetId) {
  const { data } = await apiClient.get(`/datasets/${datasetId}`);
  return data;
}

export async function loadSampleDataset(sampleKey) {
  const { data } = await apiClient.post(`/datasets/samples/${sampleKey}/load`);
  return data;
}

export async function uploadCsvDataset({
  file,
  studyDesign,
  datasetOrigin,
  experimentDesign,
  datasetClassification,
}) {
  const formData = new FormData();
  formData.append("file", file);
  if (studyDesign) {
    formData.append("study_design", studyDesign);
  }
  if (datasetOrigin) {
    formData.append("dataset_origin", datasetOrigin);
  }
  if (experimentDesign) {
    formData.append("experiment_design", experimentDesign);
  }
  if (datasetClassification) {
    formData.append("dataset_classification", datasetClassification);
  }
  const { data } = await apiClient.post("/datasets/upload", formData);
  return data;
}

export async function validateMlSetup(payload) {
  const { data } = await apiClient.post("/ml/validate", payload);
  return data;
}

export async function enqueueMlTraining(payload) {
  const { data } = await apiClient.post("/ml/train", payload);
  return data;
}

export async function fetchJobStatus(jobId) {
  const { data } = await apiClient.get(`/jobs/${jobId}`);
  return data;
}

export async function fetchMlRun(runId) {
  const { data } = await apiClient.get(`/ml/runs/${runId}`);
  return data;
}

export async function fetchMlModels() {
  const { data } = await apiClient.get("/ml/models");
  return data;
}

export async function fetchMlModelDetail(modelId) {
  const { data } = await apiClient.get(`/ml/models/${modelId}`);
  return data;
}

export async function predictWithCsv({ modelId, file, thresholdOverride }) {
  const formData = new FormData();
  formData.append("model_id", modelId);
  formData.append("file", file);
  if (thresholdOverride !== "" && thresholdOverride != null) {
    formData.append("threshold_override", String(thresholdOverride));
  }
  const { data } = await apiClient.post("/ml/predict/csv", formData);
  return data;
}

export async function predictWithJson(payload) {
  const { data } = await apiClient.post("/ml/predict", payload);
  return data;
}

export async function enqueueAbTest(payload) {
  const { data } = await apiClient.post("/experiments/ab-test", payload);
  return data;
}

export async function enqueueSequentialTest(payload) {
  const { data } = await apiClient.post("/experiments/sequential", payload);
  return data;
}

export async function enqueueBanditExperiment(payload) {
  const { data } = await apiClient.post("/experiments/bandit", payload);
  return data;
}

export async function fetchBanditEvents(runId, limit = 25) {
  const { data } = await apiClient.get(`/experiments/bandit/${runId}/events`, {
    params: { limit },
  });
  return data;
}

export async function fetchExperimentHistory(sessionId, engineType) {
  const { data } = await apiClient.get("/experiments/history", {
    params: engineType ? { engine_type: engineType } : {},
  });
  return data;
}

export async function fetchExperimentRun(runId) {
  const { data } = await apiClient.get(`/experiments/runs/${runId}`);
  return data;
}

export async function fetchAnalystRuns() {
  const { data } = await apiClient.get("/analyst/runs");
  return data;
}

export async function fetchAnalystSuggestions(runId) {
  const { data } = await apiClient.get(`/analyst/suggestions/${runId}`);
  return data;
}

export async function fetchAnalystHistory(runId) {
  const { data } = await apiClient.get(`/analyst/history/${runId}`);
  return data;
}

export async function queryAnalyst(payload) {
  const { data } = await apiClient.post("/analyst/query", payload);
  return data;
}

export async function streamAnalystQuery(payload, { onChunk, onDone, onError }) {
  const token = getStoredSessionToken();
  const response = await fetch(`${API_BASE_URL}/analyst/stream`, {
    method: "POST",
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { "X-LiftLab-Session": token } : {}),
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    let errMsg = `HTTP ${response.status}`;
    try {
      const errJson = await response.json();
      if (errJson?.error) {
        errMsg = `${errJson.error.code}: ${errJson.error.message}`;
      }
    } catch {
      // ignore json parse failure
    }
    throw new Error(errMsg);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      const lines = block.split("\n");
      let eventType = "message";
      let dataLine = "";
      for (const line of lines) {
        if (line.startsWith("event: ")) eventType = line.slice(7).trim();
        if (line.startsWith("data: ")) dataLine += line.slice(6);
      }
      if (!dataLine) continue;
      const parsed = JSON.parse(dataLine);
      if (eventType === "chunk" && parsed.delta) {
        onChunk?.(parsed.delta);
      } else if (eventType === "done") {
        onDone?.(parsed);
      } else if (eventType === "error") {
        onError?.(parsed);
        throw new Error(
          parsed?.code
            ? `${parsed.code}: ${parsed.message || "Streaming error"}`
            : parsed?.message || "Streaming error"
        );
      }
    }
  }
}
