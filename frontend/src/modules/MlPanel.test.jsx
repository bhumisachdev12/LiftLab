import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import MlPanel from "./MlPanel";
import * as client from "../api/client";

vi.mock("../api/client", async () => {
  const actual = await vi.importActual("../api/client");
  return {
    ...actual,
    validateMlSetup: vi.fn(),
    enqueueMlTraining: vi.fn(),
    fetchJobStatus: vi.fn(),
    fetchMlRun: vi.fn(),
    fetchExperimentRun: vi.fn(),
    fetchMlModels: vi.fn(),
    fetchMlModelDetail: vi.fn(),
    predictWithCsv: vi.fn(),
    predictWithJson: vi.fn(),
  };
});

const SAMPLE_DATASET = {
  id: "ds-1",
  name: "mock_saas_churn.csv",
  study_design: "observational",
  row_count: 500,
  column_count: 5,
  profile: {
    binary_target_candidates: ["churned", "auto_pay"],
    columns: [
      { name: "customer_id", inferred_type: "numeric" },
      { name: "auto_pay", inferred_type: "binary", is_binary_candidate: true },
      { name: "tenure_months", inferred_type: "numeric" },
      { name: "monthly_charge", inferred_type: "numeric" },
      {
        name: "churned",
        inferred_type: "binary",
        is_binary_candidate: true,
        positive_class_pct: 25.0,
      },
    ],
  },
};

const SAMPLE_ML_RESULT = {
  dataset: "mock_saas_churn.csv",
  target_column: "churned",
  target_mapping: { "0": "Retained", "1": "Churned" },
  training_mode: "fast",
  data: {
    test_rows: 100,
    majority_class_baseline_accuracy: 0.75,
  },
  cross_validation: {
    cv_folds: 5,
    logistic_regression: {
      roc_auc: { mean: 0.88 },
      pr_auc: { mean: 0.76 },
    },
  },
  model_selection: {
    selected_model: "Extra Trees",
    selected_threshold: 0.42,
    selection_criterion: "validation_roc_auc",
  },
  model_comparison: [
    {
      model: "Logistic Regression",
      threshold: 0.48,
      cv_accuracy: 0.85,
      accuracy: 0.84,
      precision: 0.72,
      recall: 0.74,
      f1: 0.73,
      roc_auc: 0.88,
      pr_auc: 0.76,
    },
    {
      model: "Extra Trees",
      threshold: 0.42,
      cv_accuracy: 0.91,
      accuracy: 0.91,
      precision: 0.84,
      recall: 0.82,
      f1: 0.83,
      roc_auc: 0.94,
      pr_auc: 0.89,
    },
  ],
  selected_model_details: {
    model: "Extra Trees",
    calibrated: true,
    metrics: {
      accuracy: 0.91,
      precision: 0.84,
      recall: 0.82,
      f1: 0.83,
      roc_auc: 0.94,
      pr_auc: 0.89,
    },
    confusion_matrix: {
      labels: ["Retained", "Churned"],
      tn: 68,
      fp: 7,
      fn: 5,
      tp: 20,
    },
    roc_curve: [
      { x: 0.0, y: 0.0 },
      { x: 0.1, y: 0.75 },
      { x: 0.3, y: 0.92 },
      { x: 1.0, y: 1.0 },
    ],
    pr_curve: [
      { x: 1.0, y: 0.25 },
      { x: 0.82, y: 0.84 },
      { x: 0.4, y: 0.95 },
      { x: 0.0, y: 1.0 },
    ],
    feature_importances: [
      { feature: "tenure_months", normalized_importance: 0.42 },
      { feature: "monthly_charge", normalized_importance: 0.31 },
      { feature: "auto_pay", normalized_importance: 0.27 },
    ],
  },
  attention_records: [
    {
      row_index: 0,
      record_id: "CUST-101",
      risk_level: "High",
      predicted_label: "Churned",
      probability: 0.87,
      what_to_do: "Prioritize immediate retention outreach",
      attributes: { tenure_months: 2, monthly_charge: 99 },
    },
    {
      row_index: 1,
      record_id: "CUST-204",
      risk_level: "Medium",
      predicted_label: "Churned",
      probability: 0.54,
      what_to_do: "Include in proactive check-in campaign",
      attributes: { tenure_months: 11, monthly_charge: 65 },
    },
    {
      row_index: 2,
      record_id: "CUST-309",
      risk_level: "Low",
      predicted_label: "Retained",
      probability: 0.12,
      what_to_do: "No action needed right now",
      attributes: { tenure_months: 36, monthly_charge: 40 },
    },
  ],
  risk_tier_counts: { High: 1, Medium: 1, Low: 1 },
  business_insights: {
    prediction_overview: {
      total_records_analysed: 100,
      predicted_positive_count: 27,
      predicted_negative_count: 73,
      predicted_positive_pct: 27.0,
      positive_label: "Churned",
      negative_label: "Retained",
    },
    discoveries: {
      key_patterns_summary:
        "Short tenure and higher monthly charges strongly align with elevated churn probability.",
      higher_risk_factors: [
        {
          pattern: "tenure_months",
          evidence: "Newer accounts churned at roughly 3x the average rate.",
        },
      ],
      lower_risk_factors: [
        {
          pattern: "auto_pay",
          evidence: "Customers on autopay stayed retained most consistently.",
        },
      ],
    },
    recommended_actions: [
      "Contact high-risk accounts within 7 days with a tailored retention incentive.",
    ],
    model_quality: {
      tier: "strong",
      quality_label: "Performing well",
      approx_correct_per_100: 91,
      majority_class_baseline_accuracy: 0.75,
      summary:
        "LiftLab accurately separated at-risk and retained accounts across 91 out of 100 test records.",
    },
  },
  saved_model: { id: "model-1" },
};

describe("MlPanel human-friendly SaaS workflow", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    client.fetchMlModels.mockResolvedValue([]);
    client.validateMlSetup.mockResolvedValue({
      valid: true,
      total_rows: 500,
      retained_features: ["auto_pay", "tenure_months", "monthly_charge"],
      cv_folds: 5,
      warnings: [],
      leakage_diagnostics: [],
      confirmed_leakage_columns: [],
      suspicious_leakage_columns: [],
    });
    client.fetchMlModelDetail.mockResolvedValue({
      id: "model-1",
      dataset_name: "mock_saas_churn.csv",
      target_column: "churned",
      model_name: "Extra Trees",
      threshold: 0.42,
      feature_schema: {
        expected_features: ["tenure_months", "monthly_charge", "auto_pay"],
      },
    });
    client.enqueueMlTraining.mockResolvedValue({
      job_id: "job-1",
      run_id: "run-1",
      status: "queued",
    });
    client.fetchJobStatus.mockResolvedValue({
      id: "job-1",
      experiment_run_id: "run-1",
      status: "completed",
      progress_pct: 100,
      progress_stage: "completed",
    });
    client.fetchMlRun.mockResolvedValue({
      run_id: "run-1",
      result_json: SAMPLE_ML_RESULT,
    });
  });

  it("trains a model, displays human-friendly Business View + real charts, filters attention rows, and toggles Advanced Technical View", async () => {
    const onRunCompleted = vi.fn();
    const onOpenAnalyst = vi.fn();

    render(
      <MlPanel
        sessionId="test-session"
        activeDataset={SAMPLE_DATASET}
        onRunCompleted={onRunCompleted}
        onOpenAnalyst={onOpenAnalyst}
      />
    );

    expect(screen.getByText("Teach LiftLab to predict outcomes")).toBeTruthy();
    expect(screen.getByText("Choose what you want to predict")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Train Model/i }));

    await waitFor(() => {
      expect(screen.getByText("The Big Picture")).toBeTruthy();
    });

    // A-E Conclusion-first Business View
    expect(
      screen.getByText(/Around 27% of your records/i)
    ).toBeTruthy();
    expect(
      screen.getByText(/91% test accuracy — 91 of 100 holdout records correctly classified\./i)
    ).toBeTruthy();
    expect(screen.getByText("What We Found")).toBeTruthy();
    expect(screen.getByText("Visual Insights")).toBeTruthy();
    expect(screen.getByText("What Should You Do Next?")).toBeTruthy();

    // Real-data charts in Business View
    expect(screen.getByText("Risk Distribution")).toBeTruthy();
    expect(screen.getByText("Likelihood Score Spread")).toBeTruthy();
    expect(
      screen.getByText("What Factors Influence the Prediction?")
    ).toBeTruthy();

    // Which Records Need Attention filtering + inspect drawer
    expect(
      screen.getByText(/Detailed Records — Which Records Need Attention\?/i)
    ).toBeTruthy();
    expect(screen.getByText("CUST-101")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /High \(1\)/i }));
    expect(screen.getByText("CUST-101")).toBeTruthy();
    expect(screen.queryByText("CUST-309")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /^View$/i }));
    expect(screen.getByText(/Record Details: CUST-101/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Ask AI Analyst/i }));
    expect(onOpenAnalyst).toHaveBeenCalledWith("run-1");

    // Switch to Advanced Technical View
    fireEvent.click(
      screen.getByRole("button", { name: /Advanced Technical View/i })
    );

    expect(screen.getByText("ROC Curve")).toBeTruthy();
    expect(screen.getByText("Precision-Recall Curve")).toBeTruthy();
    expect(screen.getByText(/Confusion Matrix/i)).toBeTruthy();
    expect(screen.getByText("Candidate Model Comparison")).toBeTruthy();
    expect(screen.getByText("Feature Importances")).toBeTruthy();
  });

  it("displays confirmed target leakage warning and lets user exclude leaked column before training", async () => {
    client.validateMlSetup.mockResolvedValue({
      valid: true,
      total_rows: 500,
      retained_features: ["tenure_months", "revenue"],
      cv_folds: 5,
      warnings: ["Confirmed target leakage on 'revenue'."],
      confirmed_leakage_columns: ["revenue"],
      suspicious_leakage_columns: [],
      leakage_diagnostics: [
        {
          column: "revenue",
          category: "confirmed_deterministic_proxy",
          severity: "critical",
          suspected_leakage: true,
          reason:
            "Confirmed target leakage on 'revenue': Deterministically separates 'churned' (ROC-AUC=1.000).",
          investigation_hint: "Exclude 'revenue' before training.",
        },
      ],
    });

    render(<MlPanel sessionId="test-session" activeDataset={SAMPLE_DATASET} />);

    await waitFor(() => {
      expect(
        screen.getByText(/Target Leakage Diagnostics \(1 flagged\)/i)
      ).toBeTruthy();
    });
    expect(screen.getByText("Critical — Confirmed Leakage")).toBeTruthy();

    fireEvent.click(
      screen.getByRole("button", { name: /Exclude revenue & Train Clean Model/i })
    );

    await waitFor(() => {
      expect(client.enqueueMlTraining).toHaveBeenCalledWith(
        expect.objectContaining({
          drop_columns: ["revenue"],
          custom_threshold: null,
        })
      );
    });
  });
});
