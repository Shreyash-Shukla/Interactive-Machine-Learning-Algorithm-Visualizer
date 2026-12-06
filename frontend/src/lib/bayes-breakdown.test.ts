import { describe, expect, it } from "vitest";
import { bayesBreakdown } from "./bayes-breakdown";
import { classifyNaiveBayes } from "./naive-bayes";

describe("bayesBreakdown", () => {
  it("matches the model's likelihood and normalized posterior for every class", () => {
    const points = [
      { x: 0, y: 0, label: "A" }, { x: 0.2, y: 0.3, label: "A" },
      { x: 4, y: 4, label: "B" }, { x: 4.2, y: 4.3, label: "B" },
    ];
    const query = { x: 0.1, y: 0.2 };
    const result = classifyNaiveBayes(points, query);
    const breakdown = bayesBreakdown(result, query);
    expect(breakdown[0].label).toBe(result.prediction);
    expect(breakdown.reduce((sum, row) => sum + row.posterior, 0)).toBeCloseTo(1);
    for (const row of breakdown) {
      const posterior = result.posteriors.find((item) => item.label === row.label)!;
      expect(row.logDensityX + row.logDensityY).toBeCloseTo(posterior.logLikelihood);
      expect(row.prior).toBe(0.5);
    }
  });

  it("throws when class statistics are missing for a posterior label", () => {
    const result = classifyNaiveBayes(
      [
        { x: 0, y: 0, label: "A" }, { x: 1, y: 1, label: "A" },
        { x: 4, y: 4, label: "B" }, { x: 5, y: 5, label: "B" },
      ],
      { x: 0.5, y: 0.5 },
    );
    expect(() => bayesBreakdown({ ...result, stats: [] }, { x: 0.5, y: 0.5 })).toThrow(
      /Class statistics are missing/,
    );
  });
});
