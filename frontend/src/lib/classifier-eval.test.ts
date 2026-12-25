import { describe, expect, it } from "vitest";
import { evaluateClassifier, findMisclassifiedPoints, sweepHyperparameter } from "./classifier-eval";
import type { Classifier } from "./decision-regions";

describe("evaluateClassifier", () => {
  const wellSeparated = [
    { x: 1.0, y: 0.1, label: "A" },
    { x: 1.2, y: 0.25, label: "A" },
    { x: 1.4, y: 0.4, label: "A" },
    { x: 8.0, y: 2.0, label: "B" },
    { x: 8.2, y: 2.2, label: "B" },
    { x: 8.4, y: 2.4, label: "B" },
  ];

  it.each<Classifier>(["knn-class", "centroid", "naive-bayes", "decision-tree"])(
    "computes 100% leave-one-out accuracy and diagonal confusion matrix for %s on separated clusters",
    (algorithm) => {
      const result = evaluateClassifier(wellSeparated, ["A", "B"], algorithm, 3);
      expect(result).not.toBeNull();
      expect(result?.method).toBe("leave-one-out");
      expect(result?.evaluated).toBe(6);
      expect(result?.skipped).toBe(0);
      expect(result?.correct).toBe(6);
      expect(result?.accuracy).toBe(1);
      expect(result?.matrix).toEqual([
        [3, 0],
        [0, 3],
      ]);
      expect(result?.macroF1).toBe(1);
      expect(result?.perClass).toEqual([
        { label: "A", total: 3, correct: 3, accuracy: 1, precision: 1, recall: 1, f1: 1 },
        { label: "B", total: 3, correct: 3, accuracy: 1, precision: 1, recall: 1, f1: 1 },
      ]);
    },
  );

  it("captures misclassifications truthfully when held-out points overlap", () => {
    const overlapping = [
      { x: 0, y: 0, label: "A" },
      { x: 0.1, y: 0, label: "A" },
      { x: 5.0, y: 0, label: "A" }, // outlier inside B's cluster
      { x: 4.9, y: 0, label: "B" },
      { x: 5.1, y: 0, label: "B" },
      { x: 5.2, y: 0, label: "B" },
    ];
    const result = evaluateClassifier(overlapping, ["A", "B"], "knn-class", 3);
    expect(result).not.toBeNull();
    expect(result?.correct).toBe(5);
    expect(result?.accuracy).toBeCloseTo(5 / 6, 6);
    expect(result?.matrix).toEqual([
      [2, 1],
      [0, 3],
    ]);
    expect(result?.perClass[0].precision).toBeCloseTo(1, 6);
    expect(result?.perClass[0].recall).toBeCloseTo(2 / 3, 6);
    expect(result?.perClass[0].f1).toBeCloseTo(0.8, 6);
    expect(result?.perClass[1].precision).toBeCloseTo(0.75, 6);
    expect(result?.perClass[1].recall).toBeCloseTo(1, 6);
    expect(result?.perClass[1].f1).toBeCloseTo(6 / 7, 6);
    expect(result?.macroF1).toBeCloseTo((0.8 + 6 / 7) / 2, 6);
  });

  it("switches to 10-fold CV above 200 points and handles insufficient folds gracefully", () => {
    const large = Array.from({ length: 220 }, (_, i) => ({
      x: i % 2 === 0 ? 1 + (i % 5) * 0.1 : 10 + (i % 5) * 0.1,
      y: i % 2 === 0 ? 1 : 10,
      label: i % 2 === 0 ? "A" : "B",
    }));
    const result = evaluateClassifier(large, ["A", "B"], "centroid", 3);
    expect(result?.method).toBe("10-fold");
    expect(result?.evaluated).toBe(220);
    expect(result?.accuracy).toBe(1);

    expect(evaluateClassifier([{ x: 0, y: 0, label: "A" }, { x: 1, y: 1, label: "B" }], ["A", "B"], "centroid")).toBeNull();
    expect(evaluateClassifier(wellSeparated.slice(0, 4), ["A", "B"], "knn-class", 5)).toBeNull();
  });

  it("sweeps CV accuracy across candidate K and tree depth settings", () => {
    const knnSweep = sweepHyperparameter(wellSeparated, ["A", "B"], "knn-class", [1, 3, 5, 7]);
    expect(knnSweep.map((item) => item.value)).toEqual([1, 3, 5]);
    expect(knnSweep.map((item) => item.accuracy)).toEqual([1, 1, 0]);
    expect(knnSweep.every((item) => item.trainAccuracy === 1)).toBe(true);

    const treeSweep = sweepHyperparameter(wellSeparated, ["A", "B"], "decision-tree", [1, 2, 3]);
    expect(treeSweep.map((item) => item.value)).toEqual([1, 2, 3]);
    expect(treeSweep.every((item) => item.accuracy === 1)).toBe(true);
  });

  it("collects misclassified labeled points for error highlighting", () => {
    const errors = findMisclassifiedPoints(
      wellSeparated,
      (point) => (point.x > 8.1 ? "A" : point.label),
    );
    expect(errors).toHaveLength(2);
    expect(errors.every((p) => p.label === "B")).toBe(true);
  });

  it("threads inverse-distance weighting into KNN CV evaluation and sweeps", () => {
    // Tight pair of A at 0 and 0.05, surrounded by farther B points at ±1, ±1.1
    const weightedPoints = [
      { x: 0, y: 0, label: "A" },
      { x: 0.05, y: 0, label: "A" },
      { x: 1.0, y: 0, label: "B" },
      { x: 1.1, y: 0, label: "B" },
      { x: -1.0, y: 0, label: "B" },
      { x: -1.1, y: 0, label: "B" },
    ];
    // Under K=3 LOO, every point sees 1 very close same-class neighbor and 2 farther opposite-class neighbors.
    const uniform = evaluateClassifier(weightedPoints, ["A", "B"], "knn-class", 3, "uniform");
    const distance = evaluateClassifier(weightedPoints, ["A", "B"], "knn-class", 3, "distance");
    expect(uniform?.accuracy).toBe(0);
    expect(distance?.accuracy).toBe(1);

    const distSweep = sweepHyperparameter(weightedPoints, ["A", "B"], "knn-class", [3], "distance");
    expect(distSweep[0]?.accuracy).toBe(1);
  });
});
