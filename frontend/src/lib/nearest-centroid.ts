import type { LabeledPoint, Point } from "../types";

export type ClassCentroid = { label: string; x: number; y: number; count: number };

export function fitCentroids(points: LabeledPoint[]): ClassCentroid[] {
  if (points.length < 2 || points.some((point) =>
    !Number.isFinite(point.x) || !Number.isFinite(point.y) ||
    Math.abs(point.x) > 1e12 || Math.abs(point.y) > 1e12 || !point.label))
    throw new Error("At least two valid labeled points are required.");

  const centers = new Map<string, ClassCentroid>();
  for (const point of points) {
    const center = centers.get(point.label);
    if (!center) {
      centers.set(point.label, { label: point.label, x: point.x, y: point.y, count: 1 });
    } else {
      center.count += 1;
      center.x += (point.x - center.x) / center.count;
      center.y += (point.y - center.y) / center.count;
    }
  }
  if (centers.size < 2 || centers.size > 8)
    throw new Error("Choose data with two to eight classes.");
  return [...centers.values()];
}

export type CentroidDistance = {
  label: string;
  x: number;
  y: number;
  count: number;
  distance: number;
  scaledDeltaX: number;
  scaledDeltaY: number;
};

export function classifyCentroid(points: LabeledPoint[], query: Point): {
  prediction: string;
  centroids: ClassCentroid[];
  distances: CentroidDistance[];
} {
  if (![query.x, query.y].every((value) => Number.isFinite(value) && Math.abs(value) <= 1e12))
    throw new Error("Enter finite feature values within ±1e12.");
  const centroids = fitCentroids(points);
  // Use training ranges so both feature axes have comparable influence.
  const scaleX = Math.max(...points.map((point) => point.x)) - Math.min(...points.map((point) => point.x)) || 1;
  const scaleY = Math.max(...points.map((point) => point.y)) - Math.min(...points.map((point) => point.y)) || 1;
  const distances = centroids.map((center) => {
    const scaledDeltaX = (query.x - center.x) / scaleX;
    const scaledDeltaY = (query.y - center.y) / scaleY;
    return {
      label: center.label,
      x: center.x,
      y: center.y,
      count: center.count,
      scaledDeltaX,
      scaledDeltaY,
      distance: Math.hypot(scaledDeltaX, scaledDeltaY),
    };
  }).sort((a, b) => a.distance - b.distance);
  // Map insertion order resolves an exact tie by first class seen in the data.
  return { prediction: distances[0].label, centroids, distances };
}

export type CentroidDistanceMatrix = {
  labels: string[];
  matrix: number[][];
  closestPair: { a: string; b: string; distance: number } | null;
};

/** Compute pairwise scaled Euclidean distances between fitted class centroids. */
export function centroidDistanceMatrix(points: LabeledPoint[]): CentroidDistanceMatrix {
  const centroids = fitCentroids(points);
  const scaleX = Math.max(...points.map((p) => p.x)) - Math.min(...points.map((p) => p.x)) || 1;
  const scaleY = Math.max(...points.map((p) => p.y)) - Math.min(...points.map((p) => p.y)) || 1;
  const labels = centroids.map((c) => c.label);
  const matrix: number[][] = centroids.map((a) =>
    centroids.map((b) => Math.hypot((a.x - b.x) / scaleX, (a.y - b.y) / scaleY)),
  );
  let closestPair: CentroidDistanceMatrix["closestPair"] = null;
  for (let i = 0; i < centroids.length; i += 1) {
    for (let j = i + 1; j < centroids.length; j += 1) {
      const distance = matrix[i][j];
      if (!closestPair || distance < closestPair.distance) {
        closestPair = { a: labels[i], b: labels[j], distance };
      }
    }
  }
  return { labels, matrix, closestPair };
}
