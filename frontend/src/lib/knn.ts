import type { Point } from "../types";

export type Neighbor = { index: number; point: Point; distance: number };

export function predictKnn(points: Point[], query: number, k: number): {
  prediction: number;
  neighbors: Neighbor[];
} {
  if (!Number.isFinite(query) || Math.abs(query) > 1e12)
    throw new Error("Enter a finite X value within ±1e12.");
  if (!Number.isInteger(k) || k < 1 || k > 9 || k > points.length)
    throw new Error("Choose a valid neighbor count.");
  const neighbors = points
    .map((point, index) => ({ index, point, distance: Math.abs(point.x - query) }))
    .sort((a, b) => a.distance - b.distance || a.index - b.index)
    .slice(0, k);
  return {
    prediction: neighbors.reduce((sum, item) => sum + item.point.y, 0) / k,
    neighbors,
  };
}

/** Sample the KNN regression prediction curve evenly across [minX, maxX]. */
export function knnCurvePoints(
  points: Point[],
  k: number,
  minX: number,
  maxX: number,
  steps = 160,
): [number, number][] {
  if (!Number.isInteger(k) || k < 1 || k > 9 || k > points.length) return [];
  const lo = Math.max(-1e12, Math.min(minX, maxX));
  const hi = Math.min(1e12, Math.max(minX, maxX));
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  const count = Math.max(8, steps);
  const result: [number, number][] = [];
  for (let i = 0; i <= count; i += 1) {
    const x = lo + ((hi - lo) * i) / count;
    result.push([x, predictKnn(points, x, k).prediction]);
  }
  return result;
}
