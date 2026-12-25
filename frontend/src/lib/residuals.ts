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
