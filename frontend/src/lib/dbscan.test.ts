import { describe, expect, it } from "vitest";
import { computeKDistances, runDbscan, suggestDbscanEps, summarizeDbscanClusters } from "./dbscan";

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

  it("computes ascending sorted k-distances for picking epsilon", () => {
    const pts = [
      { x: 0, y: 0 }, { x: 0.1, y: 0 }, { x: 0.2, y: 0 },
      { x: 5, y: 5 },
    ];
    const kd = computeKDistances(pts, 3);
    expect(kd).toHaveLength(4);
    for (let i = 1; i < kd.length; i += 1) {
      expect(kd[i]).toBeGreaterThanOrEqual(kd[i - 1]);
    }
    expect(kd[3]).toBeGreaterThan(kd[0]);
  });

  it("suggests an epsilon knee from sorted k-distances snapped to slider steps", () => {
    expect(suggestDbscanEps([0.1, 0.2, 0.3])).toBeNull();
    expect(suggestDbscanEps([0.2, 0.2, 0.2, 0.2])).toBeNull();
    const bent = [0.08, 0.1, 0.12, 0.14, 0.15, 0.18, 0.55, 0.9];
    const suggested = suggestDbscanEps(bent);
    expect(suggested).not.toBeNull();
    expect(suggested!).toBeGreaterThanOrEqual(0.1);
    expect(suggested!).toBeLessThanOrEqual(0.3);
  });

  it("summarizes discovered clusters with core/border counts, share, and mean centers", () => {
    const points = [
      { x: 0, y: 0 }, { x: 0.2, y: 0.2 }, { x: 0.1, y: 0.1 },
      { x: 10, y: 10 },
    ];
    const res = runDbscan(points, 0.3, 3);
    const summary = summarizeDbscanClusters(points, res);
    expect(summary).toHaveLength(1);
    expect(summary[0].count).toBe(3);
    expect(summary[0].coreCount).toBe(3);
    expect(summary[0].borderCount).toBe(0);
    expect(summary[0].share).toBeCloseTo(0.75, 10);
    expect(summary[0].meanX).toBeCloseTo(0.1, 10);
    expect(summary[0].meanY).toBeCloseTo(0.1, 10);
  });
});
