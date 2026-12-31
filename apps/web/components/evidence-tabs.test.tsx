import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { EvidenceTabs } from "@/components/evidence-tabs";
import type { Claim } from "@/lib/types";

function claim(id: number, method: Claim["method"], quote: string): Claim {
  return {
    id,
    extraction_id: 1,
    entity_id: 2,
    predicate: "fee.tuition",
    value: 100,
    unit: "INR",
    qualifier: null,
    quote,
    char_start: 0,
    char_end: quote.length,
    confidence: 0.9,
    observed_at: "2026-01-01T00:00:00Z",
    method,
  };
}

describe("evidence tabs (CR-79)", () => {
  it("renders every claim method in exactly one tab, including user_provided", () => {
    render(
      <EvidenceTabs
        claims={[
          claim(1, "extracted", "extracted quote"),
          claim(2, "derived", "derived quote"),
          claim(3, "modelled", "modelled quote"),
          claim(4, "user_provided", "user provided quote"),
        ]}
      />,
    );

    expect(screen.getByRole("tab", { name: "Measured (2)" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Modelled (1)" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "User-provided (1)" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "User-provided (1)" }));
    expect(screen.getByText(/user provided quote/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Measured (2)" }));
    expect(screen.getByText(/extracted quote/)).toBeInTheDocument();
    expect(screen.getByText(/derived quote/)).toBeInTheDocument();
  });
});
