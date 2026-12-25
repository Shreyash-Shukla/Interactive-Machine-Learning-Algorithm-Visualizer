import { describe, expect, it } from "vitest";
import { residualSegments, residualsFor, residualSummary } from "./residuals";

describe("residualsFor", () => {
  it("uses actual minus prediction and follows the selected model", () => {
    const points = [{ x: 1, y: 5 }, { x: 2, y: 4 }];
    expect(residualsFor(points, { slope: 2, intercept: 1 })).toEqual([
      { x: 1, actual: 5, predicted: 3, error: 2 },
      { x: 2, actual: 4, predicted: 5, error: -1 },
    ]);
    expect(residualsFor(points, { slope: 1, intercept: 4 })[0].error).toBe(0);
  });

  it("computes RMSE, max absolute error, and segment tuples", () => {
    const points = [{ x: 0, y: 3 }, { x: 1, y: 1 }];
    const summary = residualSummary(points, { slope: 2, intercept: 0 });
    expect(summary.rmse).toBeCloseTo(Math.sqrt(5), 10);
    expect(summary.maxAbsError).toBe(3);
    expect(residualSegments(points, { slope: 2, intercept: 0 })).toEqual([
      [0, 3, 0],
      [1, 1, 2],
    ]);
    expect(residualSummary([], { slope: 1, intercept: 0 })).toEqual({
      residuals: [],
      rmse: 0,
      maxAbsError: 0,
    });
  });
});
