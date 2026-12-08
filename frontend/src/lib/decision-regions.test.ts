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
});
