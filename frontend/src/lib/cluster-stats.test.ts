import { describe, expect, it } from "vitest";
import { summarizeClusters } from "./cluster-stats";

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
});
