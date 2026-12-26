import { describe, expect, it } from "vitest";
import { residualDiagnostics, residualSegments, residualsFor, residualSummary, topResiduals } from "./residuals";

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

  it("ranks the largest absolute residuals and computes MSE share", () => {
    const points = [
      { x: 0, y: 0 }, // err 0
      { x: 1, y: 2 }, // err 1 -> sq 1
      { x: 2, y: 5 }, // err 3 -> sq 9
    ];
    const ranked = topResiduals(points, { slope: 1, intercept: 0 }, 2);
    expect(ranked.map((r) => r.index)).toEqual([2, 1]);
    expect(ranked[0].lossShare).toBeCloseTo(0.9, 10);
    expect(ranked[1].lossShare).toBeCloseTo(0.1, 10);
  });

  it("computes residual bias, SD, MAE, skewness, and |z| > 2 standardized outlier count", () => {
    const empty = residualDiagnostics([], { slope: 1, intercept: 0 });
    expect(empty).toEqual({
      mean: 0,
      std: 0,
      mae: 0,
      skewness: 0,
      standardizedOutliers: 0,
      within1SdShare: 0,
      within2SdShare: 0,
    });

    // Nine zero-error points and one large outlier -> outlier z-score exceeds 2
    const points = [
      ...Array.from({ length: 9 }, (_, i) => ({ x: i, y: i })),
      { x: 9, y: 19 },
    ];
    const diag = residualDiagnostics(points, { slope: 1, intercept: 0 });
    expect(diag.mean).toBeCloseTo(1, 10);
    expect(diag.mae).toBeCloseTo(1, 10);
    expect(diag.std).toBeCloseTo(3, 10);
    expect(diag.skewness).toBeGreaterThan(2);
    expect(diag.standardizedOutliers).toBe(1);
    expect(diag.within1SdShare).toBeCloseTo(0.9, 10);
    expect(diag.within2SdShare).toBeCloseTo(0.9, 10);
  });
});
