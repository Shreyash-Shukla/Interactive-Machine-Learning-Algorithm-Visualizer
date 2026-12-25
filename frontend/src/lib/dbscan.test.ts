import { describe, expect, it } from "vitest";
import { runDbscan } from "./dbscan";

describe("runDbscan", () => {
  it("identifies dense clusters and flags isolated outliers as noise", () => {
    const points = [
      { x: 0, y: 0 }, { x: 0.2, y: 0.1 }, { x: 0.1, y: 0.3 }, { x: 0.3, y: 0.2 },
      { x: 10, y: 10 }, { x: 10.2, y: 10.1 }, { x: 10.1, y: 10.3 }, { x: 10.3, y: 10.2 },
      { x: 0, y: 10 }, // isolated noise point
    ];
    const result = runDbscan(points, 0.3, 3);
    expect(result.clusterCount).toBe(2);
    expect(result.noiseCount).toBe(1);
    expect(result.labels[8]).toBe(-1);
    expect(result.roles[8]).toBe("noise");
    expect(result.coreCount).toBe(8);
    expect(result.clusterSizes).toEqual([4, 4]);
  });

  it("handles empty inputs and very tight radii gracefully", () => {
    expect(runDbscan([], 0.3, 3).clusterCount).toBe(0);
    const sparse = [{ x: 0, y: 0 }, { x: 5, y: 0 }, { x: 10, y: 10 }];
    const res = runDbscan(sparse, 0.05, 3);
    expect(res.clusterCount).toBe(0);
    expect(res.noiseCount).toBe(3);
  });
});
