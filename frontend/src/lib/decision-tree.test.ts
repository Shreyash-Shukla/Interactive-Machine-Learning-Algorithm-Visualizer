import { describe, expect, it } from "vitest";
import {
  collectTreeLeaves,
  featureImportance,
  fitDecisionTree,
  formatTreeRules,
  giniImpurity,
  predictDecisionTree,
  summarizeDepthProfile,
  summarizeLeafPurity,
  summarizeTree,
  traceTreePath,
  treeSplitSegments,
} from "./decision-tree";

describe("Decision Tree classifier", () => {
  const twoClass = [
    { x: 1, y: 1, label: "A" },
    { x: 2, y: 2, label: "A" },
    { x: 6, y: 1, label: "B" },
    { x: 7, y: 2, label: "B" },
  ];

  it("computes Gini impurity accurately", () => {
    expect(giniImpurity([{ label: "A", count: 4 }], 4)).toBe(0);
    expect(
      giniImpurity(
        [
          { label: "A", count: 2 },
          { label: "B", count: 2 },
        ],
        4,
      ),
    ).toBeCloseTo(0.5);
  });

  it("splits cleanly on the optimal feature threshold and records decision path", () => {
    const tree = fitDecisionTree(twoClass, 2);
    expect(tree.kind).toBe("split");
    if (tree.kind === "split") {
      expect(tree.feature).toBe("x");
      expect(tree.threshold).toBe(4);
      expect(tree.giniGain).toBeCloseTo(0.5);
    }

    const predA = predictDecisionTree(tree, { x: 2.5, y: 5 });
    expect(predA.prediction).toBe("A");
    expect(predA.confidence).toBe(1);
    expect(predA.path).toEqual([{ feature: "x", operator: "≤", threshold: 4 }]);

    const predB = predictDecisionTree(tree, { x: 6.5, y: 0 });
    expect(predB.prediction).toBe("B");
    expect(predB.path).toEqual([{ feature: "x", operator: ">", threshold: 4 }]);
  });

  it("respects maxDepth and generates clipped child split segments", () => {
    const threeRegions = [
      { x: 1, y: 1, label: "A" },
      { x: 1.5, y: 2, label: "A" },
      { x: 5, y: 1, label: "B" },
      { x: 6, y: 2, label: "B" },
      { x: 5, y: 8, label: "C" },
      { x: 6, y: 9, label: "C" },
    ];
    const stump = fitDecisionTree(threeRegions, 1);
    expect(summarizeTree(stump)).toEqual({ leaves: 2, splits: 1, maxDepth: 1 });

    const deep = fitDecisionTree(threeRegions, 3);
    const summary = summarizeTree(deep);
    expect(summary.leaves).toBe(3);
    expect(summary.splits).toBe(2);
    expect(summary.maxDepth).toBe(2);

    const segments = treeSplitSegments(deep, 0, 10, 0, 10);
    expect(segments).toHaveLength(2);
    // Depth-0 split goes edge-to-edge along y: [0, 10]; depth-1 child split stops at parent boundary
    expect(segments[0].coords).toEqual([[3.25, 0], [3.25, 10]]);
    expect(segments[1].coords).toEqual([[3.25, 5], [10, 5]]);
  });

  it("rejects invalid depths, classes, and query inputs", () => {
    expect(() => fitDecisionTree(twoClass, 0)).toThrow(/between 1 and 4/);
    expect(() => fitDecisionTree(twoClass.slice(0, 2), 2)).toThrow(/two to eight/);
    const tree = fitDecisionTree(twoClass, 2);
    expect(() => predictDecisionTree(tree, { x: NaN, y: 1 })).toThrow(/finite/);
  });

  it("traces branch directions and computes weighted Gini feature importance", () => {
    const threeRegions = [
      { x: 1, y: 1, label: "A" },
      { x: 1.5, y: 2, label: "A" },
      { x: 5, y: 1, label: "B" },
      { x: 6, y: 2, label: "B" },
      { x: 5, y: 8, label: "C" },
      { x: 6, y: 9, label: "C" },
    ];
    const tree = fitDecisionTree(threeRegions, 3);
    expect(traceTreePath(tree, { x: 1.2, y: 1.5 })).toEqual(["L"]);
    expect(traceTreePath(tree, { x: 5.5, y: 8.5 })).toEqual(["R", "R"]);
    const importance = featureImportance(tree);
    expect(importance.xSplits).toBe(1);
    expect(importance.ySplits).toBe(1);
    expect(importance.x + importance.y).toBeCloseTo(1, 10);
    expect(importance.x).toBeGreaterThan(0);
    expect(importance.y).toBeGreaterThan(0);

    const text = formatTreeRules(tree, "Petal L", "Petal W");
    expect(text).toContain("IF Petal L ≤ 3.25 THEN A");
    expect(text).toContain("IF Petal L > 3.25 AND Petal W > 5 THEN C");

    expect(summarizeLeafPurity(tree)).toEqual({
      pureLeaves: 3,
      mixedLeaves: 0,
      weightedGini: 0,
    });

    expect(summarizeDepthProfile(tree)).toEqual([
      { depth: 0, splits: 1, leaves: 0 },
      { depth: 1, splits: 1, leaves: 1 },
      { depth: 2, splits: 0, leaves: 2 },
    ]);

    const leaves = collectTreeLeaves(tree, "Petal L", "Petal W");
    expect(leaves).toHaveLength(3);
    expect(leaves[0]).toMatchObject({ rule: "Petal L ≤ 3.25", prediction: "A", total: 2, purity: 1, impurity: 0 });
    expect(leaves[2]).toMatchObject({ rule: "Petal L > 3.25 AND Petal W > 5", prediction: "C", total: 2, purity: 1, impurity: 0 });
  });
});
