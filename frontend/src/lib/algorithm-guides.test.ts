import { describe, expect, it } from "vitest";
import { algorithmGuides } from "./algorithm-guides";

describe("algorithmGuides", () => {
  it("provides complete explanations for every built-in algorithm", () => {
    const expected = [
      "linear",
      "logistic",
      "kmeans",
      "knn",
      "knn-class",
      "centroid",
      "naive-bayes",
      "decision-tree",
      "polynomial",
      "dbscan",
      "perceptron",
    ];
    for (const id of expected) {
      const guide = algorithmGuides[id];
      expect(guide).toBeDefined();
      expect(guide.summary.length).toBeGreaterThan(20);
      expect(guide.formula.length).toBeGreaterThan(5);
      expect(guide.strengths.length).toBeGreaterThan(0);
      expect(guide.limitations.length).toBeGreaterThan(0);
    }
  });
});
