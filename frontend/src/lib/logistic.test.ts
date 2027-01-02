import { describe, expect, it } from "vitest";
import type { LogisticSnapshot } from "../types";
import { computeBrierScore, computeRocCurve, describeAuc, findBestF1Threshold, findBestYoudenThreshold, logisticBoundarySegment, logisticConfusionMetrics, logisticDecisionRegions, predictLogistic, sigmoid, sigmoidCurveData, sweepLogisticThresholds } from "./logistic";

const sampleSnapshot: LogisticSnapshot = {
  epoch: 100,
  w1: 1,
  w2: 1,
  bias: -10,
  loss: 0.12,
  accuracy: 1,
  normalized_w1: 2,
  normalized_w2: 2,
  normalized_bias: 0,
};

describe("logistic regression helpers", () => {
  it("computes stable sigmoid and class predictions", () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(1000)).toBe(1);
    expect(sigmoid(-1000)).toBe(0);

    const low = predictLogistic(sampleSnapshot, { x: 2, y: 2 }, ["No", "Yes"]);
    expect(low.prediction).toBe("No");
    expect(low.probabilityPositive).toBeLessThan(0.01);
    expect(low.probabilityNegative + low.probabilityPositive).toBeCloseTo(1, 6);

    const high = predictLogistic(sampleSnapshot, { x: 8, y: 8 }, ["No", "Yes"]);
    expect(high.prediction).toBe("Yes");
    expect(high.probabilityPositive).toBeGreaterThan(0.99);

    const boundary = predictLogistic(sampleSnapshot, { x: 5, y: 5 }, ["No", "Yes"]);
    expect(boundary.probabilityPositive).toBe(0.5);
    expect(boundary.prediction).toBe("Yes");
    expect(predictLogistic(sampleSnapshot, { x: 5, y: 5 }, ["No", "Yes"], 0.7).prediction).toBe("No");
    expect(predictLogistic(sampleSnapshot, { x: 5, y: 5 }, ["No", "Yes"], 0.3).prediction).toBe("Yes");
  });

  it("clips decision boundary segment cleanly to visible box bounds", () => {
    // x + y = 10 clipped to [0, 10] x [0, 10] goes from (0, 10) to (10, 0)
    const diag = logisticBoundarySegment(sampleSnapshot, 0, 10, 0, 10);
    expect(diag).toEqual([[0, 10], [10, 0]]);

    // Vertical boundary x = 4 (w1=1, w2=0, bias=-4)
    const vertical = logisticBoundarySegment(
      { ...sampleSnapshot, w1: 1, w2: 0, bias: -4 },
      0, 10, 0, 10,
    );
    expect(vertical).toEqual([[4, 0], [4, 10]]);

    // Zero weights at epoch 0 return no boundary line
    expect(logisticBoundarySegment({ ...sampleSnapshot, w1: 0, w2: 0, bias: 0 }, 0, 10, 0, 10)).toEqual([]);

    // Raising threshold above 0.5 shifts the x + y = 10 + logit(t) boundary toward higher values
    const highThreshold = logisticBoundarySegment(sampleSnapshot, 0, 15, 0, 15, 0.7310585786); // logit ≈ +1
    expect(highThreshold[0][0] + highThreshold[0][1]).toBeCloseTo(11, 3);
    expect(highThreshold[1][0] + highThreshold[1][1]).toBeCloseTo(11, 3);
  });

  it("builds sampled decision regions and rejects invalid query coordinates", () => {
    const pts = [
      { x: 1, y: 1, label: "No" },
      { x: 9, y: 9, label: "Yes" },
    ];
    const regions = logisticDecisionRegions(pts, sampleSnapshot);
    expect(regions).not.toBeNull();
    expect(regions?.cells).toHaveLength(28 * 20);
    expect(regions?.cells[0][2]).toBe(0);
    expect(regions?.cells[regions.cells.length - 1][2]).toBe(1);
    expect(logisticDecisionRegions(pts, { ...sampleSnapshot, w1: 0, w2: 0, bias: 0 })).toBeNull();
    expect(() => predictLogistic(sampleSnapshot, { x: Infinity, y: 1 }, ["No", "Yes"])).toThrow(/finite/);
  });

  it("projects training points and query onto the sigmoid curve", () => {
    const pts = [
      { x: 2, y: 2, label: "No" },
      { x: 8, y: 8, label: "Yes" },
    ];
    const data = sigmoidCurveData(sampleSnapshot, pts, ["No", "Yes"], 0, 20);
    expect(data.curve).toHaveLength(21);
    expect(data.negPoints).toEqual([[-6, 0]]);
    expect(data.posPoints).toEqual([[6, 1]]);
    expect(data.queryPoint).toEqual([0, 0.5]);
    expect(data.minZ).toBeLessThan(-6);
    expect(data.maxZ).toBeGreaterThan(6);
  });

  it("computes binary confusion matrix, precision, recall, and F1", () => {
    const pts = [
      { x: 1, y: 1, label: "No" },  // TN
      { x: 2, y: 2, label: "No" },  // TN
      { x: 6, y: 6, label: "No" },  // FP
      { x: 2, y: 1, label: "Yes" }, // FN
      { x: 7, y: 7, label: "Yes" }, // TP
      { x: 8, y: 8, label: "Yes" }, // TP
    ];
    const m = logisticConfusionMetrics(sampleSnapshot, pts, ["No", "Yes"]);
    expect(m.matrix).toEqual([
      [2, 1],
      [1, 2],
    ]);
    expect(m.precision).toBeCloseTo(2 / 3, 10);
    expect(m.recall).toBeCloseTo(2 / 3, 10);
    expect(m.f1).toBeCloseTo(2 / 3, 10);
  });

  it("computes ROC curve and exact AUC of 1.0 for perfectly separable classes", () => {
    const separable = [
      { x: 1, y: 1, label: "No" },
      { x: 2, y: 2, label: "No" },
      { x: 8, y: 8, label: "Yes" },
      { x: 9, y: 9, label: "Yes" },
    ];
    const roc = computeRocCurve(sampleSnapshot, separable, ["No", "Yes"]);
    expect(roc).not.toBeNull();
    expect(roc!.auc).toBeCloseTo(1, 10);
    expect(roc!.operatingPoint).toEqual([0, 1]);
    expect(roc!.points[0]).toEqual([0, 0]);
    expect(roc!.points.at(-1)).toEqual([1, 1]);

    const strict = logisticConfusionMetrics(sampleSnapshot, separable, ["No", "Yes"], 0.999999);
    expect(strict.fp).toBe(0);
    expect(strict.tp).toBeLessThanOrEqual(2);

    const best = findBestF1Threshold(sampleSnapshot, separable, ["No", "Yes"]);
    expect(best).not.toBeNull();
    expect(best!.f1).toBe(1);
    expect(best!.threshold).toBe(0.5);

    const bestJ = findBestYoudenThreshold(sampleSnapshot, separable, ["No", "Yes"]);
    expect(bestJ).not.toBeNull();
    expect(bestJ!.j).toBeCloseTo(1, 10);
    expect(bestJ!.threshold).toBe(0.5);

    expect(describeAuc(0.95)).toBe("Excellent");
    expect(describeAuc(0.82)).toBe("Good");
    expect(describeAuc(0.73)).toBe("Fair");
    expect(describeAuc(0.62)).toBe("Weak");
    expect(describeAuc(0.5)).toBe("Near random");

    const sweep = sweepLogisticThresholds(sampleSnapshot, separable, ["No", "Yes"]);
    expect(sweep).toHaveLength(17);
    expect(sweep[0].threshold).toBe(0.1);
    expect(sweep[sweep.length - 1].threshold).toBe(0.9);
    expect(sweep.find((p) => p.threshold === 0.5)?.f1).toBe(1);
  });

  it("computes Brier calibration score cleanly", () => {
    const separable = [
      { x: 1, y: 1, label: "No" },
      { x: 9, y: 9, label: "Yes" },
    ];
    const brier = computeBrierScore(sampleSnapshot, separable, ["No", "Yes"]);
    expect(brier).not.toBeNull();
    expect(brier!).toBeLessThan(0.001);
    const flat = computeBrierScore({ ...sampleSnapshot, w1: 0, w2: 0, bias: 0 }, separable, ["No", "Yes"]);
    expect(flat).toBeCloseTo(0.25, 10);
    expect(computeBrierScore(sampleSnapshot, [], ["No", "Yes"])).toBeNull();
  });
});
