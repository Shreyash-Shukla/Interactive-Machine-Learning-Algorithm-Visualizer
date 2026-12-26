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
  within1SdShare: number;
  within2SdShare: number;
};

/** Compute bias, SD, MAE, skewness, |z|>2 outliers, and empirical-rule coverage from raw residual errors. */
export function diagnosticsFromErrors(errors: readonly number[]): ResidualDiagnostics {
  if (errors.length === 0) {
    return {
      mean: 0,
      std: 0,
      mae: 0,
      skewness: 0,
      standardizedOutliers: 0,
      within1SdShare: 0,
      within2SdShare: 0,
    };
  }
  const n = errors.length;
  const mean = errors.reduce((acc, err) => acc + err, 0) / n;
  const mae = errors.reduce((acc, err) => acc + Math.abs(err), 0) / n;
  const variance = errors.reduce((acc, err) => acc + (err - mean) ** 2, 0) / n;
  const std = Math.sqrt(variance);
  const skewness = std > 0
    ? errors.reduce((acc, err) => acc + ((err - mean) / std) ** 3, 0) / n
    : 0;
  let standardizedOutliers = 0;
  let within1 = 0;
  let within2 = 0;
  for (const err of errors) {
    const absZ = std > 0 ? Math.abs((err - mean) / std) : 0;
    if (std > 0 && absZ > 2) standardizedOutliers += 1;
    if (absZ <= 1) within1 += 1;
    if (absZ <= 2) within2 += 1;
  }
  return {
    mean,
    std,
    mae,
    skewness,
    standardizedOutliers,
    within1SdShare: within1 / n,
    within2SdShare: within2 / n,
  };
}

/** Compute residual bias (mean error), population SD, MAE, skewness, and count of points with |z| > 2. */
export function residualDiagnostics(
  points: Point[],
  model: Pick<Snapshot, "slope" | "intercept">,
): ResidualDiagnostics {
  return diagnosticsFromErrors(residualsFor(points, model).map((item) => item.error));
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
