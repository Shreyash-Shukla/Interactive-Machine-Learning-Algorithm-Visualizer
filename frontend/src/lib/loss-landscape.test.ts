import { describe, expect, it } from "vitest";
import type { Snapshot } from "../types";
import { buildLossLandscape } from "./loss-landscape";

describe("buildLossLandscape", () => {
  const sampleSnapshots: Snapshot[] = [
    {
      epoch: 0, slope: 0, intercept: 0, mse: 1, mae: 1, r2: 0, loss: 1,
      normalized_slope: 0, normalized_intercept: 0, normalized_loss: 1,
      slope_gradient: -2, intercept_gradient: 0,
    },
    {
      epoch: 50, slope: 2, intercept: 0, mse: 0, mae: 0, r2: 1, loss: 0,
      normalized_slope: 1, normalized_intercept: 0, normalized_loss: 0,
      slope_gradient: 0, intercept_gradient: 0,
    },
  ];

  it("places the minimum loss at (r, 0) for a positively correlated line", () => {
    const points = [
      { x: 1, y: 2 },
      { x: 2, y: 4 },
      { x: 3, y: 6 },
    ];
    const landscape = buildLossLandscape(points, sampleSnapshots, 12, 10);
    expect(landscape).not.toBeNull();
    expect(landscape!.cells).toHaveLength(120);
    expect(landscape!.optimum[0]).toBeCloseTo(1, 10);
    expect(landscape!.optimum[1]).toBe(0);
    expect(landscape!.minLoss).toBeGreaterThanOrEqual(0);
    expect(landscape!.maxLoss).toBeGreaterThan(landscape!.minLoss);
  });

  it("returns null for constant X or empty snapshots", () => {
    expect(buildLossLandscape([{ x: 3, y: 1 }, { x: 3, y: 2 }], sampleSnapshots)).toBeNull();
    expect(buildLossLandscape([{ x: 1, y: 1 }, { x: 2, y: 2 }], [])).toBeNull();
  });
});
