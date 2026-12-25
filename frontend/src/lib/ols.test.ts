import { describe, expect, it } from "vitest";
import { computeOlsReference } from "./ols";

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
});
