import type { Point } from "../types";

export type Neighbor = { index: number; point: Point; distance: number };

export function predictKnn(
  points: Point[],
  query: number,
  k: number,
  weighting: "uniform" | "distance" = "uniform",
): {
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
  if (weighting === "uniform") {
    return {
      prediction: neighbors.reduce((sum, item) => sum + item.point.y, 0) / k,
      neighbors,
    };
  }
  const exact = neighbors.filter((item) => item.distance === 0);
  if (exact.length > 0) {
    return {
      prediction: exact.reduce((sum, item) => sum + item.point.y, 0) / exact.length,
      neighbors,
    };
  }
  let weightedSum = 0;
  let totalWeight = 0;
  for (const item of neighbors) {
    const w = 1 / item.distance;
    weightedSum += w * item.point.y;
    totalWeight += w;
  }
  return { prediction: weightedSum / totalWeight, neighbors };
}

/** Sample the KNN regression prediction curve evenly across [minX, maxX]. */
export function knnCurvePoints(
  points: Point[],
  k: number,
  minX: number,
  maxX: number,
  steps = 160,
  weighting: "uniform" | "distance" = "uniform",
): [number, number][] {
  if (!Number.isInteger(k) || k < 1 || k > 9 || k > points.length) return [];
  const lo = Math.max(-1e12, Math.min(minX, maxX));
  const hi = Math.min(1e12, Math.max(minX, maxX));
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  const count = Math.max(8, steps);
  const result: [number, number][] = [];
  for (let i = 0; i <= count; i += 1) {
    const x = lo + ((hi - lo) * i) / count;
    result.push([x, predictKnn(points, x, k, weighting).prediction]);
  }
  return result;
}

export type KnnRegressionEval = {
  method: "leave-one-out" | "10-fold";
  evaluated: number;
  rmse: number;
  mae: number;
  r2: number | null;
  meanError: number;
  maxError: number;
};

export type KnnSweepRow = {
  k: number;
  rmse: number;
  mae: number;
  r2: number | null;
};

/** Evaluate KNN regression using leave-one-out (N <= 250) or 10-fold CV. */
export function evaluateKnnRegression(
  points: Point[],
  k: number,
  weighting: "uniform" | "distance" = "uniform",
): KnnRegressionEval | null {
  if (!Number.isInteger(k) || k < 1 || k > 9 || points.length <= k || points.length < 3) return null;
  const method: KnnRegressionEval["method"] = points.length <= 250 ? "leave-one-out" : "10-fold";
  const foldCount = method === "leave-one-out" ? points.length : 10;
  const folds: Point[][] = Array.from({ length: foldCount }, () => []);
  points.forEach((point, idx) => {
    folds[idx % foldCount].push(point);
  });

  const actuals: number[] = [];
  const errors: number[] = [];
  for (let fold = 0; fold < foldCount; fold += 1) {
    const test = folds[fold];
    if (!test.length) continue;
    const train = folds.flatMap((group, idx) => (idx === fold ? [] : group));
    if (train.length < k) continue;
    for (const point of test) {
      const predicted = predictKnn(train, point.x, k, weighting).prediction;
      actuals.push(point.y);
      errors.push(predicted - point.y);
    }
  }
  if (!errors.length) return null;
  const mse = errors.reduce((sum, e) => sum + e * e, 0) / errors.length;
  const mae = errors.reduce((sum, e) => sum + Math.abs(e), 0) / errors.length;
  const meanError = errors.reduce((sum, e) => sum + e, 0) / errors.length;
  const maxError = errors.reduce((max, e) => Math.max(max, Math.abs(e)), 0);
  const meanY = actuals.reduce((sum, y) => sum + y, 0) / actuals.length;
  const ssTot = actuals.reduce((sum, y) => sum + (y - meanY) ** 2, 0);
  const ssRes = errors.reduce((sum, e) => sum + e * e, 0);
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : null;
  return { method, evaluated: errors.length, rmse: Math.sqrt(mse), mae, r2, meanError, maxError };
}

/** Sweep held-out KNN regression RMSE/MAE/R2 across candidate K values. */
export function sweepKnnRegression(
  points: Point[],
  ks: readonly number[],
  weighting: "uniform" | "distance" = "uniform",
): KnnSweepRow[] {
  const rows: KnnSweepRow[] = [];
  for (const k of ks) {
    const evalResult = evaluateKnnRegression(points, k, weighting);
    if (evalResult) {
      rows.push({ k, rmse: evalResult.rmse, mae: evalResult.mae, r2: evalResult.r2 });
    }
  }
  return rows;
}
