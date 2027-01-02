import { describe, expect, it } from "vitest";
import { centroidPathLengths, centroidPaths } from "./centroid-paths";
import type { ClusterSnapshot } from "../types";

const history: ClusterSnapshot[] = [
  { iteration: 0, centroids: [[0, 0], [10, 10]], assignments: [0, 1], inertia: 4 },
  { iteration: 1, centroids: [[1, 2], [9, 8]], assignments: [0, 1], inertia: 2 },
  { iteration: 2, centroids: [[2, 3], [8, 7]], assignments: [0, 1], inertia: 1 },
];

describe("centroidPaths", () => {
  it("keeps each center's identity and excludes future positions", () => {
    expect(centroidPaths(history, 1)).toEqual([
      [[0, 0], [1, 2]],
      [[10, 10], [9, 8]],
    ]);
    expect(centroidPaths(history, 0)).toEqual([[[0, 0]], [[10, 10]]]);
  });

  it("computes cumulative scaled path length per centroid", () => {
    const pts = [{ x: 0, y: 0 }, { x: 2, y: 4 }];
    // mean (1, 2), scale (1, 2)
    const lengths = centroidPathLengths(pts, history, 2);
    expect(lengths).toHaveLength(2);
    expect(lengths[0]).toBeCloseTo(Math.hypot(1, 1) + Math.hypot(1, 0.5), 10);
    expect(centroidPathLengths([], history, 2)).toEqual([]);
  });
});
