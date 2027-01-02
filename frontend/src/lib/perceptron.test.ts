import { describe, expect, it } from "vitest";
import { perceptronConfusionMetrics, perceptronGeometricMargin, trainPerceptron } from "./perceptron";

describe("trainPerceptron", () => {
  it("converges to 0 mistakes on linearly separable binary data", () => {
    const separable = [
      { x: 1, y: 1, label: "A" },
      { x: 2, y: 1.5, label: "A" },
      { x: 1.5, y: 2, label: "A" },
      { x: 8, y: 8, label: "B" },
      { x: 9, y: 8.5, label: "B" },
      { x: 8.5, y: 9, label: "B" },
    ];
    const result = trainPerceptron(separable, 0.2, 30);
    expect(result).not.toBeNull();
    expect(result!.converged).toBe(true);
    const last = result!.snapshots[result!.snapshots.length - 1];
    expect(last.mistakes).toBe(0);
    expect(last.accuracy).toBe(1);
    expect(result!.classes).toEqual(["A", "B"]);
    expect(perceptronConfusionMetrics(last, separable, ["A", "B"])).toEqual({
      tn: 3,
      fp: 0,
      fn: 0,
      tp: 3,
      precision: 1,
      recall: 1,
      f1: 1,
    });
    const margin = perceptronGeometricMargin(last, separable, ["A", "B"]);
    expect(margin).not.toBeNull();
    expect(margin!).toBeGreaterThan(0);
    expect(perceptronGeometricMargin(result!.snapshots[0], separable, ["A", "B"])).toBeNull();
  });

  it("returns null when class count is not exactly two", () => {
    expect(
      trainPerceptron([
        { x: 1, y: 1, label: "A" },
        { x: 2, y: 2, label: "B" },
        { x: 3, y: 3, label: "C" },
      ]),
    ).toBeNull();
  });
});
