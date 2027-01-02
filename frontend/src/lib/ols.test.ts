import { describe, expect, it } from "vitest";
import { computeLeverageSummary, computeOlsInference, computeOlsReference, computeScalingStats } from "./ols";

describe("computeOlsReference", () => {
  it("recovers an exact linear relationship with zero MSE", () => {
    const points = [
      { x: 1, y: 5 },
      { x: 2, y: 8 },
      { x: 3, y: 11 },
      { x: 4, y: 14 },
    ];
    const ols = computeOlsReference(points);
    expect(ols).not.toBeNull();
    expect(ols!.slope).toBeCloseTo(3, 10);
    expect(ols!.intercept).toBeCloseTo(2, 10);
    expect(ols!.mse).toBeCloseTo(0, 10);
    expect(ols!.r2).toBeCloseTo(1, 10);
  });

  it("matches hand-computed slope, intercept, and MSE for noisy data", () => {
    const points = [
      { x: 0, y: 1 },
      { x: 1, y: 3 },
      { x: 2, y: 2 },
    ];
    const ols = computeOlsReference(points);
    expect(ols).not.toBeNull();
    expect(ols!.slope).toBeCloseTo(0.5, 10);
    expect(ols!.intercept).toBeCloseTo(1.5, 10);
    expect(ols!.mse).toBeCloseTo(0.5, 10);
    expect(ols!.r2).toBeCloseTo(0.25, 10);
  });

  it("returns null for constant X or fewer than two points", () => {
    expect(computeOlsReference([{ x: 1, y: 2 }])).toBeNull();
    expect(
      computeOlsReference([
        { x: 5, y: 1 },
        { x: 5, y: 9 },
      ]),
    ).toBeNull();
  });

  it("computes population mean and std matching backend standardization", () => {
    const stats = computeScalingStats([
      { x: 2, y: 10 },
      { x: 4, y: 20 },
    ]);
    expect(stats).toEqual({ meanX: 3, stdX: 1, meanY: 15, stdY: 5 });
    expect(computeScalingStats([])).toBeNull();
  });

  it("computes OLS standard errors, RSE, and t-statistics from scratch", () => {
    const points = [
      { x: 0, y: 1 },
      { x: 1, y: 3 },
      { x: 2, y: 2 },
    ];
    const inf = computeOlsInference(points);
    expect(inf).not.toBeNull();
    // n=3, rss=1.5, df=1 => rse=sqrt(1.5), sxx=2, meanX=1
    const expectedRse = Math.sqrt(1.5);
    expect(inf!.rse).toBeCloseTo(expectedRse, 10);
    expect(inf!.seSlope).toBeCloseTo(expectedRse / Math.sqrt(2), 10);
    expect(inf!.seIntercept).toBeCloseTo(expectedRse * Math.sqrt(1 / 3 + 0.5), 10);
    expect(inf!.tSlope).toBeCloseTo(0.5 / (expectedRse / Math.sqrt(2)), 10);
    expect(inf!.tIntercept).toBeCloseTo(1.5 / (expectedRse * Math.sqrt(1 / 3 + 0.5)), 10);
  });

  it("returns null standard errors when n < 3", () => {
    const inf = computeOlsInference([
      { x: 0, y: 1 },
      { x: 2, y: 5 },
    ]);
    expect(inf).not.toBeNull();
    expect(inf!.rse).toBeNull();
    expect(inf!.seSlope).toBeNull();
    expect(inf!.tSlope).toBeNull();
  });

  it("computes hat-matrix leverage and flags high-leverage points (> 4/n)", () => {
    const points = [
      { x: 0, y: 1 },
      { x: 1, y: 2 },
      { x: 1, y: 2 },
      { x: 1, y: 2 },
      { x: 1, y: 2 },
      { x: 10, y: 11 },
    ];
    const lev = computeLeverageSummary(points);
    expect(lev).not.toBeNull();
    expect(lev!.maxIndex).toBe(5);
    expect(lev!.threshold).toBeCloseTo(4 / 6, 10);
    expect(lev!.highCount).toBe(1);
    expect(lev!.maxLeverage).toBeGreaterThan(lev!.threshold);
    expect(computeLeverageSummary([{ x: 1, y: 2 }, { x: 2, y: 3 }])).toBeNull();
  });
});
