import { describe, expect, it } from "vitest";
import { computeOlsReference, computeScalingStats } from "./ols";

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
});
