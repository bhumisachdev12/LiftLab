import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import RootRouter from "./RootRouter";

vi.mock("./App", () => ({
  default: function MockApp({ initialTab }) {
    return <div data-testid="liftlab-app">App Dashboard ({initialTab})</div>;
  },
}));

describe("RootRouter & LandingPage navigation", () => {
  it("renders LandingPage on '/' and navigates to '/app' from both CTAs", () => {
    window.history.pushState({}, "", "/");
    render(<RootRouter />);

    expect(
      screen.getByText(/Make Better Decisions\./i)
    ).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Explore LiftLab$/i }));
    expect(window.location.pathname).toBe("/app");
    expect(screen.getByTestId("liftlab-app").textContent).toContain("overview");
  });

  it("supports 'Enter LiftLab' CTA and preserves direct deep links like '/ml'", () => {
    window.history.pushState({}, "", "/");
    const { unmount } = render(<RootRouter />);
    fireEvent.click(screen.getByRole("button", { name: /^Enter LiftLab$/i }));
    expect(window.location.pathname).toBe("/app");
    unmount();

    window.history.pushState({}, "", "/ml");
    render(<RootRouter />);
    expect(screen.getByTestId("liftlab-app").textContent).toContain("ml");
  });
});
