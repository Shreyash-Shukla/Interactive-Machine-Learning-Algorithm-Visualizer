import type { Point } from "../types";
import { computeSilhouette } from "./cluster-stats";

export type ElbowPoint = {
  k: number;
  inertia: number;
  silhouette: number | null;
};

const MAX_ELBOW_POINTS = 300;

function sqDist(a: [number, number], b: [number, number]): number {
  return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
}

/**
 * Compute a deterministic farthest-first scaled K-Means elbow preview across
 * candidate K values (matches backend/app/ml/kmeans.py scaling & seeding).
 */
export function computeKMeansElbow(
  points: readonly Point[],
  ks: readonly number[] = [2, 3, 4, 5],
  maxIterations = 20,
): ElbowPoint[] {
  if (points.length < 2 || points.length > MAX_ELBOW_POINTS) return [];
  const n = points.length;
  const meanX = points.reduce((sum, p) => sum + p.x, 0) / n;
  const meanY = points.reduce((sum, p) => sum + p.y, 0) / n;
  const scaleX = Math.max(...points.map((p) => Math.abs(p.x - meanX))) || 1;
  const scaleY = Math.max(...points.map((p) => Math.abs(p.y - meanY))) || 1;
  const normalized: [number, number][] = points.map((p) => [
    (p.x - meanX) / scaleX,
    (p.y - meanY) / scaleY,
  ]);
  const distinctCount = new Set(normalized.map(([x, y]) => `${x},${y}`)).size;

  const results: ElbowPoint[] = [];
  for (const k of ks) {
    if (!Number.isInteger(k) || k < 2 || k > 5 || k > distinctCount) continue;

    // Farthest-first deterministic seeding
    const centers: [number, number][] = [normalized[0]];
    while (centers.length < k) {
      let best = normalized[0];
      let bestDist = -1;
      for (const point of normalized) {
        const d = Math.min(...centers.map((c) => sqDist(point, c)));
        if (d > bestDist) {
          bestDist = d;
          best = point;
        }
      }
      centers.push(best);
    }

    let assignments: number[] = [];
    for (let iter = 0; iter < maxIterations; iter += 1) {
      const nextAssignments = normalized.map((point) => {
        let bestIdx = 0;
        let bestD = sqDist(point, centers[0]);
        for (let g = 1; g < k; g += 1) {
          const d = sqDist(point, centers[g]);
          if (d < bestD) {
            bestD = d;
            bestIdx = g;
          }
        }
        return bestIdx;
      });
      const same =
        assignments.length === nextAssignments.length &&
        assignments.every((val, i) => val === nextAssignments[i]);
      assignments = nextAssignments;
      if (same && iter > 0) break;

      for (let g = 0; g < k; g += 1) {
        let sx = 0;
        let sy = 0;
        let count = 0;
        for (let i = 0; i < n; i += 1) {
          if (assignments[i] === g) {
            sx += normalized[i][0];
            sy += normalized[i][1];
            count += 1;
          }
        }
        if (count > 0) centers[g] = [sx / count, sy / count];
      }
    }

    let inertia = 0;
    for (let i = 0; i < n; i += 1) {
      inertia += sqDist(normalized[i], centers[assignments[i]]);
    }
    const origCenters: [number, number][] = centers.map(([cx, cy]) => [
      cx * scaleX + meanX,
      cy * scaleY + meanY,
    ]);
    const sil = computeSilhouette(points as Point[], {
      iteration: maxIterations,
      centroids: origCenters,
      assignments,
      inertia,
    });
    results.push({ k, inertia, silhouette: sil?.mean ?? null });
  }
  return results;
}

/**
 * Identify the geometric elbow ("knee") K using maximum normalized perpendicular
 * distance from the secant line connecting the first and last inertia points.
 */
export function suggestElbowK(rows: readonly ElbowPoint[]): number | null {
  if (rows.length < 3) return null;
  const first = rows[0];
  const last = rows[rows.length - 1];
  const kSpan = last.k - first.k;
  const ySpan = first.inertia - last.inertia;
  if (kSpan <= 0 || ySpan <= 1e-9) return null;

  let bestK: number | null = null;
  let bestDist = -1;
  for (let i = 1; i < rows.length - 1; i += 1) {
    const row = rows[i];
    const nx = (row.k - first.k) / kSpan;
    const ny = (row.inertia - last.inertia) / ySpan;
    // Distance from (nx, ny) to line connecting (0, 1) and (1, 0): nx + ny - 1 = 0
    const dist = (1 - (nx + ny)) / Math.SQRT2;
    if (dist > bestDist) {
      bestDist = dist;
      bestK = row.k;
    }
  }
  return bestDist > 0.03 ? bestK : null;
}
