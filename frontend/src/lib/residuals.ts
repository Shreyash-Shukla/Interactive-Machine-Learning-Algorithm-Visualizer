import type { Point, Snapshot } from "../types";

export type Residual = { x: number; actual: number; predicted: number; error: number };
export type ResidualSegment = [number, number, number];
export type ResidualSummary = {
  residuals: Residual[];
  rmse: number;
  maxAbsError: number;
};

export function residualsFor(points: Point[], model: Pick<Snapshot, "slope" | "intercept">): Residual[] {
  return points.map(({ x, y }) => {
    const predicted = model.slope * x + model.intercept;
    return { x, actual: y, predicted, error: y - predicted };
  });
}

export function residualSummary(points: Point[], model: Pick<Snapshot, "slope" | "intercept">): ResidualSummary {
  const residuals = residualsFor(points, model);
  if (residuals.length === 0) return { residuals, rmse: 0, maxAbsError: 0 };
  const sumSq = residuals.reduce((acc, item) => acc + item.error * item.error, 0);
  const maxAbsError = Math.max(...residuals.map((item) => Math.abs(item.error)));
  return { residuals, rmse: Math.sqrt(sumSq / residuals.length), maxAbsError };
}

export function residualSegments(points: Point[], model: Pick<Snapshot, "slope" | "intercept">): ResidualSegment[] {
  return residualsFor(points, model).map(({ x, actual, predicted }) => [x, actual, predicted]);
}

export type RankedResidual = Residual & {
  index: number;
  lossShare: number;
};

export type ResidualDiagnostics = {
  mean: number;
  std: number;
  mae: number;
  skewness: number;
  standardizedOutliers: number;
};

/** Compute residual bias (mean error), population SD, MAE, skewness, and count of points with |z| > 2. */
export function residualDiagnostics(
  points: Point[],
  model: Pick<Snapshot, "slope" | "intercept">,
): ResidualDiagnostics {
  const residuals = residualsFor(points, model);
  if (residuals.length === 0) return { mean: 0, std: 0, mae: 0, skewness: 0, standardizedOutliers: 0 };
  const mean = residuals.reduce((acc, item) => acc + item.error, 0) / residuals.length;
  const mae = residuals.reduce((acc, item) => acc + Math.abs(item.error), 0) / residuals.length;
  const variance = residuals.reduce((acc, item) => acc + (item.error - mean) ** 2, 0) / residuals.length;
  const std = Math.sqrt(variance);
  const skewness = std > 0
    ? residuals.reduce((acc, item) => acc + ((item.error - mean) / std) ** 3, 0) / residuals.length
    : 0;
  const standardizedOutliers = std > 0
    ? residuals.filter((item) => Math.abs((item.error - mean) / std) > 2).length
    : 0;
  return { mean, std, mae, skewness, standardizedOutliers };
}

/** Return the top points with the largest absolute residuals and their share of total squared error. */
export function topResiduals(
  points: Point[],
  model: Pick<Snapshot, "slope" | "intercept">,
  limit = 5,
): RankedResidual[] {
  const residuals = residualsFor(points, model);
  const totalSq = residuals.reduce((acc, item) => acc + item.error * item.error, 0);
  return residuals
    .map((item, index) => ({
      ...item,
      index,
      lossShare: totalSq > 0 ? (item.error * item.error) / totalSq : 0,
    }))
    .sort((a, b) => Math.abs(b.error) - Math.abs(a.error) || a.index - b.index)
    .slice(0, Math.max(0, limit));
}
