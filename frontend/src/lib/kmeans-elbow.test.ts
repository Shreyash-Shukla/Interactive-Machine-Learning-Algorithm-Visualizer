import { describe, expect, it } from "vitest";
import { computeKMeansElbow } from "./kmeans-elbow";

describe("computeKMeansElbow", () => {
  it("produces monotonically non-increasing inertia and peaks silhouette at the true K", () => {
    const points = [
      { x: 0, y: 0 }, { x: 0.2, y: 0.1 }, { x: -0.1, y: 0.2 },
      { x: 10, y: 0 }, { x: 10.2, y: 0.1 }, { x: 9.9, y: -0.1 },
      { x: 5, y: 10 }, { x: 5.1, y: 10.2 }, { x: 4.9, y: 9.9 },
    ];
    const elbow = computeKMeansElbow(points, [2, 3, 4, 5]);
    expect(elbow.map((item) => item.k)).toEqual([2, 3, 4, 5]);
    expect(elbow[1].inertia).toBeLessThan(elbow[0].inertia);
    expect(elbow[2].inertia).toBeLessThanOrEqual(elbow[1].inertia + 1e-9);
    const k3 = elbow.find((item) => item.k === 3)!;
    expect(k3.silhouette).not.toBeNull();
    expect(k3.silhouette!).toBeGreaterThan(0.9);
  });

  it("skips K values exceeding distinct points", () => {
    const small = [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 2 },
    ];
    expect(computeKMeansElbow(small, [2, 3, 4]).map((item) => item.k)).toEqual([2, 3]);
    expect(computeKMeansElbow([{ x: 0, y: 0 }])).toEqual([]);
  });
});
