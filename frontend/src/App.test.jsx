import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import * as client from "./api/client";

vi.mock("./api/client", async () => {
  const actual = await vi.importActual("./api/client");
  return {
    ...actual,
    initServerSession: vi.fn(),
    createServerSession: vi.fn(),
    fetchHealth: vi.fn(),
    fetchSampleDatasets: vi.fn(),
    fetchDatasets: vi.fn(),
    fetchDatasetById: vi.fn(),
    loadSampleDataset: vi.fn(),
    uploadCsvDataset: vi.fn(),
    fetchExperimentHistory: vi.fn(),
    fetchExperimentRun: vi.fn(),
    fetchMlModels: vi.fn(),
    fetchMlModelDetail: vi.fn(),
    fetchMlRun: vi.fn(),
    fetchAnalystRuns: vi.fn(),
    fetchAnalystSuggestions: vi.fn(),
    fetchAnalystHistory: vi.fn(),
    fetchBanditEvents: vi.fn(),
  };
});

const RAND_DATASET = {
  id: "ds-ab-1",
  name: "marketing_ab_test.csv",
  study_design: "randomized",
  row_count: 1000,
  column_count: 4,
  profile: {
    allowed_engines: ["ml", "ab_test", "sequential"],
    binary_target_candidates: ["converted"],
    warnings: [],
    methodology_notice: "Randomized split verified.",
    columns: [
      {
        name: "group",
        inferred_type: "binary",
        unique_count: 2,
        missing_count: 0,
        missing_pct: 0,
        binary_values: ["control", "treatment"],
      },
      {
        name: "converted",
        inferred_type: "binary",
        unique_count: 2,
        missing_count: 0,
        missing_pct: 0,
        is_binary_candidate: true,
      },
      {
        name: "pre_experiment_spend",
        inferred_type: "numeric",
        unique_count: 120,
        missing_count: 0,
        missing_pct: 0,
      },
      {
        name: "step",
        inferred_type: "numeric",
        unique_count: 3,
        missing_count: 0,
        missing_pct: 0,
      },
    ],
  },
};

const AB_RUN_DETAIL = {
  id: "run-ab-1",
  engine_type: "ab_test",
  dataset_id: "ds-ab-1",
  status: "completed",
  result_json: {
    conversion_column: "converted",
    decision: {
      verdict: "Ship Variant",
      explanation: "Statistically significant positive lift with balanced traffic.",
    },
    validation: { srm: { passed: true, p_value: 0.61 } },
    primary_metrics: {
      alpha: 0.05,
      groups: {
        control: { users: 500, conversions: 50, conversion_rate: 0.1 },
        treatment: { users: 500, conversions: 75, conversion_rate: 0.15 },
      },
      lift: {
        absolute_lift: 0.05,
        absolute_lift_pp: 5.0,
        relative_lift_pct: 50.0,
      },
      hypothesis_test: {
        statistically_significant: true,
        p_value: 0.017,
        z_statistic: 2.39,
        confidence_interval: [0.01, 0.09],
      },
      bootstrap: {
        observed_lift: 0.05,
        confidence_interval: [0.012, 0.088],
      },
      effect_size: { cohens_h: 0.15, interpretation: "Small" },
      power: { observed_power: 0.81 },
    },
    cuped: null,
    guardrails: [],
    segments: [],
  },
};

const SEQ_RUN_DETAIL = {
  id: "run-seq-1",
  engine_type: "sequential",
  dataset_id: "ds-ab-1",
  status: "completed",
  result_json: {
    method: "msprt",
    method_label: "Mixture Sequential Probability Ratio Test (mSPRT)",
    alpha: 0.05,
    current_decision: "STOP_EFFICACY",
    stopped_at_step: 3,
    decision_explanation: "Evidence crossed the efficacy boundary cleanly.",
    current_summary: {
      control_n: 300,
      treatment_n: 300,
      control_rate: 0.1,
      treatment_rate: 0.16,
      absolute_lift_pp: 6.0,
      total_checkpoints: 3,
    },
    checkpoints: [
      {
        step: 1,
        control_n: 100,
        treatment_n: 100,
        control_rate: 0.1,
        treatment_rate: 0.13,
        absolute_lift_pp: 3.0,
        log_evidence: 1.2,
        evidence_value: 3.3,
        boundary_value: 20.0,
        decision: "CONTINUE",
      },
      {
        step: 2,
        control_n: 200,
        treatment_n: 200,
        control_rate: 0.1,
        treatment_rate: 0.15,
        absolute_lift_pp: 5.0,
        log_evidence: 2.4,
        evidence_value: 11.0,
        boundary_value: 20.0,
        decision: "CONTINUE",
      },
      {
        step: 3,
        control_n: 300,
        treatment_n: 300,
        control_rate: 0.1,
        treatment_rate: 0.16,
        absolute_lift_pp: 6.0,
        log_evidence: 3.4,
        evidence_value: 30.0,
        boundary_value: 20.0,
        decision: "STOP_EFFICACY",
      },
    ],
  },
};

const BANDIT_RUN_DETAIL = {
  id: "run-bandit-1",
  engine_type: "bandit",
  dataset_id: "ds-ab-1",
  status: "completed",
  result_json: {
    reward_metric: "converted",
    total_events_persisted: 400,
    framing_notice: "Adaptive allocation simulation.",
    simulation_mode: "dataset_replay",
    algorithms: {
      thompson_sampling: {
        total_pulls: 400,
        total_reward: 62,
        best_performing_arm_empirical: "treatment",
        best_arm_allocation_pct: 74.0,
        regret_reduction_vs_uniform_pct: 38.2,
        arms: [
          {
            arm: "control",
            pulls: 104,
            rewards: 10,
            empirical_reward_rate: 0.096,
            allocation_pct: 26.0,
            posterior_alpha: 11,
            posterior_beta: 95,
          },
          {
            arm: "treatment",
            pulls: 296,
            rewards: 52,
            empirical_reward_rate: 0.176,
            allocation_pct: 74.0,
            posterior_alpha: 53,
            posterior_beta: 245,
          },
        ],
        trajectory: [
          {
            round: 100,
            cumulative_reward: 14,
            cumulative_regret: 3.2,
            allocations: { control: 45, treatment: 55 },
          },
          {
            round: 400,
            cumulative_reward: 62,
            cumulative_regret: 6.5,
            allocations: { control: 26, treatment: 74 },
          },
        ],
      },
    },
  },
};

describe("LiftLab Linear-inspired SaaS shell & all workspace routes", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    client.initServerSession.mockResolvedValue({
      session_id: "ll_test_session",
    });
    client.createServerSession.mockResolvedValue({
      session_id: "ll_test_session_fresh",
    });
    client.fetchHealth.mockResolvedValue({
      status: "ok",
      database: "ok",
      llm_provider: "groq",
      llm_configured: false,
      llm_model: "llama-3.3-70b-versatile",
    });
    client.fetchSampleDatasets.mockResolvedValue([
      {
        key: "saas_churn",
        name: "Synthetic SaaS Churn Dataset",
        study_design: "observational",
      },
    ]);
    client.fetchDatasets.mockResolvedValue([RAND_DATASET]);
    client.fetchDatasetById.mockResolvedValue(RAND_DATASET);

    const allHistory = [
      {
        id: "run-ab-1",
        engine_type: "ab_test",
        dataset_name: "marketing_ab_test.csv",
        headline: "Ship Variant (+5.00 pp)",
        status: "completed",
        created_at: "2026-11-30T00:00:00Z",
      },
      {
        id: "run-seq-1",
        engine_type: "sequential",
        dataset_name: "marketing_ab_test.csv",
        headline: "STOP_EFFICACY at step 3",
        status: "completed",
        created_at: "2026-11-30T00:00:00Z",
      },
      {
        id: "run-bandit-1",
        engine_type: "bandit",
        dataset_name: "marketing_ab_test.csv",
        headline: "Winner: treatment (74%)",
        status: "completed",
        created_at: "2026-11-30T00:00:00Z",
      },
    ];
    client.fetchExperimentHistory.mockImplementation(async (_sid, engine) =>
      engine ? allHistory.filter((r) => r.engine_type === engine) : allHistory
    );
    client.fetchMlModels.mockResolvedValue([]);
    client.fetchAnalystRuns.mockResolvedValue(allHistory);
    client.fetchAnalystSuggestions.mockResolvedValue({
      framing: "Randomized Experiment",
      suggested_questions: ["Should we adopt treatment now?"],
    });
    client.fetchAnalystHistory.mockResolvedValue([]);
    client.fetchBanditEvents.mockResolvedValue([]);
    client.fetchExperimentRun.mockImplementation(async (runId) => {
      if (runId === "run-ab-1") return AB_RUN_DETAIL;
      if (runId === "run-seq-1") return SEQ_RUN_DETAIL;
      if (runId === "run-bandit-1") return BANDIT_RUN_DETAIL;
      return AB_RUN_DETAIL;
    });
  });

  it("renders sidebar sections, collapses sidebar, navigates Datasets/Settings/Analyst, and opens A/B, Sequential, and Bandit results", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Engine Online")).toBeTruthy();
    });

    // Sidebar section hierarchy
    expect(screen.getByText("WORKSPACE")).toBeTruthy();
    expect(screen.getByText("EXPERIMENTATION")).toBeTruthy();
    expect(screen.getByText("INTELLIGENCE")).toBeTruthy();
    expect(screen.getByText("SETTINGS")).toBeTruthy();

    // Collapse and re-expand sidebar cleanly
    fireEvent.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(screen.queryByText("WORKSPACE")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Expand sidebar" }));
    expect(screen.getByText("WORKSPACE")).toBeTruthy();

    // Datasets workspace page
    fireEvent.click(screen.getByRole("button", { name: /Datasets/i }));
    await waitFor(() => {
      expect(
        screen.getByText(/Column Inspector: marketing_ab_test\.csv/i)
      ).toBeTruthy();
    });

    // Settings page
    fireEvent.click(screen.getByRole("button", { name: /Workspace Settings/i }));
    expect(
      screen.getByText("Backend Engine & AI Analyst Status")
    ).toBeTruthy();

    // AI Analyst page with Business vs Technical mode distinction
    fireEvent.click(screen.getByRole("button", { name: /^AI Analyst$/i }));
    await waitFor(() => {
      expect(screen.getAllByText("Executive Summary").length).toBeGreaterThan(0);
    });
    expect(screen.getByText("Statistical Depth")).toBeTruthy();

    // Jump to Experiment History and open A/B Test run
    fireEvent.click(screen.getByRole("button", { name: /Experiment History/i }));
    await waitFor(() => {
      expect(screen.getByText(/Ship Variant \(\+5\.00 pp\)/i)).toBeTruthy();
    });

    fireEvent.click(screen.getAllByRole("button", { name: /Open Results/i })[0]);
    await waitFor(() => {
      expect(screen.getByText("Conversion Rate by Version")).toBeTruthy();
    });
    expect(
      screen.getByText(/treatment outperformed control and is bringing in more conversions/i)
    ).toBeTruthy();
    expect(
      screen.getByText("Range of Improvement Supported by the Data")
    ).toBeTruthy();
    expect(screen.queryByText(/Newcombe/i)).toBeNull();

    // Return to History and open Sequential run
    fireEvent.click(screen.getByRole("button", { name: /Experiment History/i }));
    await waitFor(() => {
      expect(screen.getByText(/STOP_EFFICACY at step 3/i)).toBeTruthy();
    });
    fireEvent.click(screen.getAllByRole("button", { name: /Open Results/i })[1]);
    await waitFor(() => {
      expect(
        screen.getByText("Evidence Progression vs. Decision Threshold")
      ).toBeTruthy();
    });
    expect(
      screen.getByText(/has a convincing lead\. You can stop the experiment/i)
    ).toBeTruthy();
    expect(screen.queryByText(/mSPRT/i)).toBeNull();

    // Return to History and open Bandit run
    fireEvent.click(screen.getByRole("button", { name: /Experiment History/i }));
    await waitFor(() => {
      expect(screen.getByText(/Winner: treatment \(74%\)/i)).toBeTruthy();
    });
    fireEvent.click(screen.getAllByRole("button", { name: /Open Results/i })[2]);
    await waitFor(() => {
      expect(screen.getByText("Where Traffic Is Going (%)")).toBeTruthy();
    });
    expect(
      screen.getByText(/treatment is currently bringing in the most conversions/i)
    ).toBeTruthy();
    expect(screen.queryByText(/Thompson/i)).toBeNull();
    expect(screen.queryByText(/Cumulative Regret/i)).toBeNull();

    // Verify Advanced Technical View still exposes Cumulative Regret & Thompson Sampling
    fireEvent.click(
      screen.getByRole("button", { name: /Advanced Technical View/i })
    );
    expect(
      screen.getAllByText(/THOMPSON SAMPLING/i).length
    ).toBeGreaterThan(0);
  });
});
