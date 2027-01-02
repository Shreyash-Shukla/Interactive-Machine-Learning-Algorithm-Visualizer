import { describe, expect, it } from "vitest";
import { evaluateKnnRegression, knnCurvePoints, predictKnn, sweepKnnRegression } from "./knn";

describe("KNN regression", () => {
  const points = [{ x: 1, y: 10 }, { x: 3, y: 30 }, { x: 5, y: 50 }];

  it("uses the closest K points and averages their Y values", () => {
    const result = predictKnn(points, 2, 2);
    expect(result.neighbors.map((neighbor) => neighbor.index)).toEqual([0, 1]);
    expect(result.prediction).toBe(20);
  });

  it("uses stable dataset order for distance ties and validates requests", () => {
    expect(predictKnn(points, 2, 1).prediction).toBe(10);
    expect(() => predictKnn(points, Number.NaN, 2)).toThrow(/finite/);
    expect(() => predictKnn(points, 2, 4)).toThrow(/valid/);
  });

  it("samples the continuous prediction curve across the requested X range", () => {
    const curve = knnCurvePoints(points, 1, 1, 5, 16);
    expect(curve).toHaveLength(17);
    expect(curve[0]).toEqual([1, 10]);
    expect(curve[8]).toEqual([3, 30]);
    expect(curve[16]).toEqual([5, 50]);
    expect(knnCurvePoints(points, 5, 1, 5)).toEqual([]);
  });

  it("evaluates leave-one-out metrics and sweeps valid K values", () => {
    const line = [
      { x: 1, y: 2 },
      { x: 2, y: 4 },
      { x: 3, y: 6 },
      { x: 4, y: 8 },
      { x: 5, y: 10 },
    ];
    const evalResult = evaluateKnnRegression(line, 2);
    expect(evalResult).not.toBeNull();
    expect(evalResult!.method).toBe("leave-one-out");
    expect(evalResult!.evaluated).toBe(5);
    expect(evalResult!.rmse).toBeGreaterThan(0);
    expect(evalResult!.r2).toBeLessThan(1);
    expect(evalResult!.maxError).toBeGreaterThanOrEqual(evalResult!.mae);
    expect(Number.isFinite(evalResult!.meanError)).toBe(true);

    const sweep = sweepKnnRegression(line, [1, 3, 5, 7]);
    expect(sweep.map((row) => row.k)).toEqual([1, 3]);
    expect(evaluateKnnRegression(points, 3)).toBeNull();
  });

  it("supports inverse-distance weighting and exact match hits", () => {
    const pts = [{ x: 0, y: 10 }, { x: 10, y: 110 }];
    expect(predictKnn(pts, 1, 2, "uniform").prediction).toBe(60);
    expect(predictKnn(pts, 1, 2, "distance").prediction).toBeCloseTo(20, 6);
    expect(predictKnn(pts, 0, 2, "distance").prediction).toBe(10);
  });
});
