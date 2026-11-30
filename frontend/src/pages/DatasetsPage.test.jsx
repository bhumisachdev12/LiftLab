import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import DatasetsPage from "./DatasetsPage";

describe("DatasetsPage independent origin & experiment design UX", () => {
  it("requires explicit dataset origin and experiment design with no silent defaults", () => {
    const onUploadCsv = vi.fn();
    const { container } = render(
      <DatasetsPage
        samples={[]}
        savedDatasets={[]}
        activeDataset={null}
        loading={false}
        onUploadCsv={onUploadCsv}
        onLoadSample={vi.fn()}
        onSelectDatasetId={vi.fn()}
        onNavigate={vi.fn()}
      />
    );

    const submitBtn = screen.getByRole("button", {
      name: /Select Origin & Design to Upload/i,
    });
    expect(submitBtn.disabled).toBe(true);

    // Selecting a file + origin alone does NOT enable upload until experiment design is chosen
    const fileInput = container.querySelector('input[type="file"]');
    const file = new File(["user_id,group,converted\n1,control,0\n2,treatment,1\n"], "ab.csv", {
      type: "text/csv",
    });
    fireEvent.change(fileInput, { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: /Simulated Dataset/i }));
    expect(submitBtn.disabled).toBe(true);

    // Explicitly choosing Randomized enables upload
    fireEvent.click(screen.getByRole("button", { name: /^Randomized/i }));
    expect(
      screen.getByText(/Supported modules:/i).parentElement.textContent
    ).toContain("Classical A/B Testing");

    const readyBtn = screen.getByRole("button", { name: /^Upload Dataset$/i });
    expect(readyBtn.disabled).toBe(false);
    fireEvent.click(readyBtn);

    expect(onUploadCsv).toHaveBeenCalledTimes(1);
    expect(onUploadCsv).toHaveBeenCalledWith({
      file,
      studyDesign: "randomized",
      datasetOrigin: "simulated",
      experimentDesign: "randomized",
      datasetClassification: "simulated:randomized",
    });
  });

  it("supports Synthetic + Not Applicable (Bandit) and displays origin/design pills & blocking errors", () => {
    const onUploadCsv = vi.fn();
    const { container } = render(
      <DatasetsPage
        samples={[]}
        savedDatasets={[]}
        activeDataset={{
          id: "ds-1",
          name: "ab_data.csv",
          row_count: 294478,
          column_count: 5,
          study_design: "randomized",
          dataset_origin: "real",
          experiment_design: "randomized",
          profile: {
            allowed_engines: ["ab_test", "sequential", "ml"],
            columns: [],
            warnings: [],
            experiment_quality: {
              evaluated: true,
              has_blocking_errors: true,
              has_warnings: true,
              blocking_errors: [
                {
                  code: "DUPLICATE_USER_IDS",
                  title: "Duplicate user IDs detected in 'user_id'",
                  message: "3,894 duplicate row(s) detected.",
                },
              ],
              warnings: [
                {
                  code: "ASSIGNMENT_EXPOSURE_MISMATCH",
                  title: "Assignment vs. exposure inconsistency",
                  message: "3,893 row(s) deviate from dominant pairing.",
                },
              ],
            },
          },
        }}
        loading={false}
        onUploadCsv={onUploadCsv}
        onLoadSample={vi.fn()}
        onSelectDatasetId={vi.fn()}
        onNavigate={vi.fn()}
      />
    );

    expect(screen.getByText(/Origin: Real/i)).toBeTruthy();
    expect(screen.getByText(/Design: Randomized/i)).toBeTruthy();
    expect(screen.getByText(/Randomized Experiment Blocking Errors/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Synthetic Dataset/i }));
    fireEvent.click(screen.getByRole("button", { name: /Not Applicable/i }));
    const wfSelect = screen.getByLabelText(/Target Workflow/i);
    fireEvent.change(wfSelect, { target: { value: "bandit" } });

    const fileInput = container.querySelector('input[type="file"]');
    const file = new File(["arm,reward\na,1\nb,0\n"], "sim.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [file] } });

    fireEvent.click(screen.getByRole("button", { name: /^Upload Dataset$/i }));
    expect(onUploadCsv).toHaveBeenCalledWith({
      file,
      studyDesign: "bandit",
      datasetOrigin: "synthetic",
      experimentDesign: "not_applicable",
      datasetClassification: "synthetic:not_applicable",
    });
  });
});
