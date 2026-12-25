import type { Point } from "../types";

export type OlsLine = {
  slope: number;
  intercept: number;
  mse: number;
  r2: number | null;
};

/**
 * Compute the closed-form ordinary least squares reference line from scratch.
 * Used strictly as an educational benchmark alongside gradient descent playback.
 */
export function computeOlsReference(points: readonly Point[]): OlsLine | null {
  if (points.length < 2) return null;
  const n = points.length;
  const meanX = points.reduce((sum, p) => sum + p.x, 0) / n;
  const meanY = points.reduce((sum, p) => sum + p.y, 0) / n;

  let cov = 0;
  let varX = 0;
  for (const p of points) {
    const dx = p.x - meanX;
    cov += dx * (p.y - meanY);
    varX += dx * dx;
  }
  if (varX === 0 || !Number.isFinite(varX) || !Number.isFinite(cov)) return null;

  const slope = cov / varX;
  const intercept = meanY - slope * meanX;
  if (!Number.isFinite(slope) || !Number.isFinite(intercept)) return null;

  let sumSq = 0;
  let ssTot = 0;
  for (const p of points) {
    const err = slope * p.x + intercept - p.y;
    sumSq += err * err;
    ssTot += (p.y - meanY) ** 2;
  }
  const mse = sumSq / n;
  if (!Number.isFinite(mse)) return null;
  const r2 = ssTot > 0 ? 1 - sumSq / ssTot : null;

  return { slope, intercept, mse, r2 };
}

export type ScalingStats = {
  meanX: number;
  stdX: number;
  meanY: number;
  stdY: number;
};

/** Compute population mean and standard deviation for X and Y matching backend standardization. */
export function computeScalingStats(points: readonly Point[]): ScalingStats | null {
  if (points.length === 0) return null;
  const n = points.length;
  const meanX = points.reduce((s, p) => s + p.x, 0) / n;
  const meanY = points.reduce((s, p) => s + p.y, 0) / n;
  const stdX = Math.sqrt(points.reduce((s, p) => s + (p.x - meanX) ** 2, 0) / n);
  const stdY = Math.sqrt(points.reduce((s, p) => s + (p.y - meanY) ** 2, 0) / n);
  return { meanX, stdX, meanY, stdY };
}
