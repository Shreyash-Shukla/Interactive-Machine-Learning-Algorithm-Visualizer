import { describe, expect, it } from "vitest";
import { knnCurvePoints, predictKnn } from "./knn";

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
});
