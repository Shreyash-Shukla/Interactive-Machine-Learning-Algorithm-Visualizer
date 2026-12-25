import type { Point, Snapshot } from "../types";

export type LandscapeCell = [number, number, number];

export type LossLandscape = {
  minM: number;
  maxM: number;
  minB: number;
  maxB: number;
  columns: number;
  rows: number;
  minLoss: number;
  maxLoss: number;
  cells: LandscapeCell[];
  optimum: [number, number];
};

function standardizeAxis(values: number[]): { scaled: number[]; valid: boolean } {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length;
  const std = Math.sqrt(variance);
  if (std === 0 || !Number.isFinite(std)) {
    return { scaled: values.map(() => 0), valid: false };
  }
  return { scaled: values.map((v) => (v - mean) / std), valid: true };
}

/**
 * Sample the standardized MSE surface MSE(m̃, b̃) around the recorded gradient
 * descent trajectory. For standardized inputs E[x̃²] = 1 and E[x̃] = 0, so
 * MSE(m̃, b̃) = E[(m̃·x̃ + b̃ − ỹ)²] = (m̃ − r)² + b̃² + (var(ỹ) − r²).
 */
export function buildLossLandscape(
  points: readonly Point[],
  snapshots: readonly Snapshot[],
  columns = 24,
  rows = 20,
): LossLandscape | null {
  if (points.length < 2 || snapshots.length === 0) return null;
  const xStd = standardizeAxis(points.map((p) => p.x));
  const yStd = standardizeAxis(points.map((p) => p.y));
  if (!xStd.valid) return null;

  const n = points.length;
  let cov = 0;
  let varY = 0;
  for (let i = 0; i < n; i += 1) {
    cov += xStd.scaled[i] * yStd.scaled[i];
    varY += yStd.scaled[i] * yStd.scaled[i];
  }
  const r = cov / n;
  const meanYVar = varY / n;
  const baseLoss = Math.max(0, meanYVar - r * r);

  const ms = [0, r, ...snapshots.map((s) => s.normalized_slope)];
  const bs = [0, ...snapshots.map((s) => s.normalized_intercept)];
  const rawMinM = Math.min(...ms);
  const rawMaxM = Math.max(...ms);
  const mSpan = Math.max(0.6, rawMaxM - rawMinM);
  const minM = rawMinM - mSpan * 0.25;
  const maxM = rawMaxM + mSpan * 0.25;

  const maxAbsB = Math.max(0.4, ...bs.map((b) => Math.abs(b)) , mSpan * 0.45);
  const minB = -maxAbsB;
  const maxB = maxAbsB;

  const cells: LandscapeCell[] = [];
  let minLoss = Infinity;
  let maxLoss = -Infinity;

  for (let row = 0; row < rows; row += 1) {
    const b = minB + ((row + 0.5) * (maxB - minB)) / rows;
    for (let col = 0; col < columns; col += 1) {
      const m = minM + ((col + 0.5) * (maxM - minM)) / columns;
      const loss = (m - r) ** 2 + b * b + baseLoss;
      if (loss < minLoss) minLoss = loss;
      if (loss > maxLoss) maxLoss = loss;
      cells.push([m, b, loss]);
    }
  }

  return {
    minM,
    maxM,
    minB,
    maxB,
    columns,
    rows,
    minLoss,
    maxLoss,
    cells,
    optimum: [r, 0],
  };
}
