import { describe, expect, it } from "vitest";
import { computeCentroidDrifts, computeSilhouette, describeSilhouette, kmeansCentroidMatrix, kmeansVarianceBreakdown, summarizeClusters } from "./cluster-stats";

describe("summarizeClusters", () => {
  it("counts assignments and measures root mean square scaled distance", () => {
    const result = summarizeClusters(
      [{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 10, y: 10 }, { x: 12, y: 10 }],
      { iteration: 1, centroids: [[1, 0], [11, 10], [20, 20]], assignments: [0, 0, 1, 1], inertia: 1 / 9 },
    );
    expect(result.map(({ count }) => count)).toEqual([2, 2, 0]);
    expect(result[0].rmsSpread).toBeCloseTo(1 / 6);
    expect(result[1].rmsSpread).toBeCloseTo(1 / 6);
    expect(result[2].rmsSpread).toBeNull();
  });

  it("computes high silhouette score for well-separated clusters and null for invalid states", () => {
    const separated = computeSilhouette(
      [{ x: 0, y: 0 }, { x: 0.2, y: 0 }, { x: 10, y: 10 }, { x: 10.2, y: 10 }],
      { iteration: 1, centroids: [[0.1, 0], [10.1, 10]], assignments: [0, 0, 1, 1], inertia: 0 },
    );
    expect(separated).not.toBeNull();
    expect(separated!.mean).toBeGreaterThan(0.95);
    expect(separated!.label).toBe("Strong separation");
    expect(separated!.perCluster[0]).toBeGreaterThan(0.95);
    expect(separated!.samples).toHaveLength(4);
    expect(separated!.samples[0].group).toBe(0);
    expect(separated!.samples[3].group).toBe(1);
    expect(describeSilhouette(0.1)).toBe("Overlapping clusters");
    expect(describeSilhouette(0.35)).toBe("Weak separation");
    expect(describeSilhouette(0.6)).toBe("Reasonable structure");

    expect(
      computeSilhouette(
        [{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 2, y: 2 }],
        { iteration: 0, centroids: [[0, 0], [2, 2]], assignments: [0, 0, 0], inertia: 0 },
      ),
    ).toBeNull();
  });

  it("computes scaled centroid drift from initial to current snapshot", () => {
    const pts = [{ x: 0, y: 0 }, { x: 10, y: 20 }];
    // center = (5, 10), scale = (5, 10)
    const drifts = computeCentroidDrifts(
      pts,
      { centroids: [[0, 0], [5, 10]] },
      { centroids: [[5, 0], [5, 20]] },
    );
    expect(drifts[0]).toBeCloseTo(1, 10);
    expect(drifts[1]).toBeCloseTo(1, 10);
    expect(computeCentroidDrifts([], { centroids: [[0, 0]] }, { centroids: [[1, 1]] })).toEqual([null]);
  });

  it("computes pairwise scaled distances between K-Means centroids", () => {
    const pts = [{ x: 0, y: 0 }, { x: 10, y: 20 }];
    // scale = (5, 10)
    const pair = kmeansCentroidMatrix(pts, [[0, 0], [5, 0], [10, 20]]);
    expect(pair).not.toBeNull();
    expect(pair!.matrix[0][0]).toBe(0);
    expect(pair!.matrix[0][1]).toBeCloseTo(1, 10);
    expect(pair!.closestPair).toEqual({ a: 0, b: 1, distance: 1 });
    expect(kmeansCentroidMatrix(pts, [[0, 0]])).toBeNull();
  });

  it("computes WCSS, BSS, and variance explained ratio for K-Means", () => {
    const pts = [{ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 10, y: 10 }, { x: 10, y: 10 }];
    const exact = kmeansVarianceBreakdown(pts, {
      centroids: [[0, 0], [10, 10]],
      assignments: [0, 0, 1, 1],
    });
    expect(exact).not.toBeNull();
    expect(exact!.wcss).toBeCloseTo(0, 10);
    expect(exact!.bss).toBeCloseTo(exact!.tss, 10);
    expect(exact!.explainedRatio).toBeCloseTo(1, 10);

    const single = kmeansVarianceBreakdown(pts, {
      centroids: [[5, 5]],
      assignments: [0, 0, 0, 0],
    });
    expect(single!.explainedRatio).toBeCloseTo(0, 10);
    expect(kmeansVarianceBreakdown([], { centroids: [], assignments: [] })).toBeNull();
  });
});
