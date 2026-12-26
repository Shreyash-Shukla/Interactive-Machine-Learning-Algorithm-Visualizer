import { describe, expect, it } from "vitest";
import { centroidDistanceMatrix, classifyCentroid, fitCentroids } from "./nearest-centroid";

describe("nearest centroid classification", () => {
  const points = [
    { x: 0, y: 0, label: "A" }, { x: 2, y: 2, label: "A" },
    { x: 8, y: 0, label: "B" }, { x: 10, y: 2, label: "B" },
  ];

  it("fits actual class means and selects the closest one", () => {
    expect(fitCentroids(points)).toEqual([
      { label: "A", x: 1, y: 1, count: 2 },
      { label: "B", x: 9, y: 1, count: 2 },
    ]);
    const result = classifyCentroid(points, { x: 8, y: 1 });
    expect(result.prediction).toBe("B");
    expect(result.distances[0]).toMatchObject({ label: "B", x: 9, y: 1, count: 2 });
    expect(result.distances[0].distance).toBeCloseTo(0.1, 6);
    expect(result.distances[1].distance).toBeCloseTo(0.7, 6);
    expect(result.distances[0].distance).toBeLessThan(result.distances[1].distance);
  });

  it("scales unequal feature ranges and handles a constant feature", () => {
    const scaled = points.map((point) => ({ ...point, y: point.y * 1000 }));
    expect(classifyCentroid(scaled, { x: 8, y: 1000 }).prediction).toBe("B");
    expect(classifyCentroid(points.map((point) => ({ ...point, y: 5 })), { x: 1, y: 5 }).prediction).toBe("A");
  });

  it("uses class means rather than the label of the nearest sample", () => {
    const uneven = [
      { x: 0, y: 0, label: "A" }, { x: 100, y: 0, label: "A" },
      { x: 1, y: 0, label: "B" }, { x: 2, y: 0, label: "B" },
    ];
    expect(classifyCentroid(uneven, { x: 0, y: 0 }).prediction).toBe("B");
  });

  it("keeps the first class on an exact tie and rejects invalid inputs", () => {
    expect(classifyCentroid(points, { x: 5, y: 1 }).prediction).toBe("A");
    expect(() => classifyCentroid(points, { x: Infinity, y: 0 })).toThrow(/finite/);
    expect(() => fitCentroids(points.slice(0, 2))).toThrow(/two to eight/);
  });

  it("computes symmetric pairwise scaled distances between class centroids", () => {
    const result = centroidDistanceMatrix(points);
    expect(result.labels).toEqual(["A", "B"]);
    expect(result.matrix[0][0]).toBe(0);
    expect(result.matrix[1][1]).toBe(0);
    expect(result.matrix[0][1]).toBeCloseTo(0.8, 6);
    expect(result.matrix[1][0]).toBeCloseTo(0.8, 6);
    expect(result.closestPair?.a).toBe("A");
    expect(result.closestPair?.b).toBe("B");
    expect(result.closestPair?.distance).toBeCloseTo(0.8, 6);
  });
});
