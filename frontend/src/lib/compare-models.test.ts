import { describe, expect, it } from "vitest";
import { compareClassifiers } from "./compare-models";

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
    expect(rows.find((row) => row.id === "knn-class")?.setting).toBe("K = 3");
    expect(rows.find((row) => row.id === "decision-tree")?.setting).toBe("Depth 2");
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
});
