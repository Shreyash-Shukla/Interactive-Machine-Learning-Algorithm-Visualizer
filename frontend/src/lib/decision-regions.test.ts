import { describe, expect, it } from "vitest";
import { decisionRegions, type Classifier } from "./decision-regions";

const points = [
  { x: 0, y: 0, label: "Left" }, { x: 0.1, y: 1, label: "Left" },
  { x: 10, y: 0, label: "Right" }, { x: 10.1, y: 1, label: "Right" },
];

describe("decisionRegions", () => {
  it.each<Classifier>(["knn-class", "centroid", "naive-bayes", "decision-tree"])("uses %s predictions across the sampled plane", (algorithm) => {
    const result = decisionRegions(points, ["Left", "Right"], algorithm, 1);
    expect(result.cells).toHaveLength(result.columns * result.rows);
    expect(result.cells[0][2]).toBe(0);
    expect(result.cells[result.columns - 1][2]).toBe(1);
  });

  it("applies inverse-distance weighting when sampling KNN decision regions", () => {
    const asymmetric = [
      { x: 0, y: 0, label: "Near" },
      { x: 10, y: 0, label: "Far" },
      { x: 10.1, y: 0.2, label: "Far" },
    ];
    const uniform = decisionRegions(asymmetric, ["Near", "Far"], "knn-class", 3, "uniform");
    const weighted = decisionRegions(asymmetric, ["Near", "Far"], "knn-class", 3, "distance");
    const uniformNear = uniform.cells.filter((cell) => cell[2] === 0).length;
    const weightedNear = weighted.cells.filter((cell) => cell[2] === 0).length;
    expect(weightedNear).toBeGreaterThan(uniformNear);
  });
});
