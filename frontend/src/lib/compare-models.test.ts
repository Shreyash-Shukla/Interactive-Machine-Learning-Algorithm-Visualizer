import { describe, expect, it } from "vitest";
import { compareClassifiers, compareRegressors } from "./compare-models";

describe("compareClassifiers", () => {
  it("evaluates and ranks all four local classifiers on labeled data", () => {
    const points = [
      { x: 1, y: 1, label: "A" },
      { x: 1.2, y: 1.1, label: "A" },
      { x: 1.4, y: 0.9, label: "A" },
      { x: 8, y: 8, label: "B" },
      { x: 8.2, y: 8.1, label: "B" },
      { x: 8.4, y: 7.9, label: "B" },
    ];
    const rows = compareClassifiers(points, ["A", "B"], 3, 2);
    expect(rows).toHaveLength(4);
    expect(rows.every((row) => row.accuracy === 1)).toBe(true);
    expect(rows.every((row) => row.isBest && row.deltaVsBest === 0)).toBe(true);
    expect(rows.find((row) => row.id === "knn-class")?.setting).toBe("K = 3");
    expect(rows.find((row) => row.id === "decision-tree")?.setting).toBe("Depth 2");

    const weightedRows = compareClassifiers(points, ["A", "B"], 3, 2, "distance");
    expect(weightedRows.find((row) => row.id === "knn-class")?.setting).toBe("K = 3 (1/d)");
  });

  it("returns an empty list for datasets too small to evaluate", () => {
    expect(
      compareClassifiers(
        [
          { x: 0, y: 0, label: "A" },
          { x: 1, y: 1, label: "B" },
        ],
        ["A", "B"],
      ),
    ).toEqual([]);
  });

  it("ranks regressors by lowest held-out CV RMSE on a curved dataset", () => {
    const quad = Array.from({ length: 12 }, (_, i) => {
      const x = i - 5;
      return { x, y: x * x };
    });
    const rows = compareRegressors(quad);
    expect(rows.length).toBeGreaterThanOrEqual(4);
    expect(rows[0].key).toMatch(/^polynomial-/);
    expect(rows[0].rmse).toBeLessThan(1e-3);
    expect(rows[0].isBest).toBe(true);
    expect(rows[0].deltaVsBest).toBe(0);
    expect(rows[rows.length - 1].deltaVsBest).toBeGreaterThan(0);

    const weighted = compareRegressors(quad, "distance");
    expect(weighted.find((row) => row.key === "knn-3")?.setting).toBe("K = 3 (1/d)");
  });
});
