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

export type OlsInference = OlsLine & {
  n: number;
  rse: number | null;
  seSlope: number | null;
  seIntercept: number | null;
  tSlope: number | null;
  tIntercept: number | null;
};

/**
 * Compute closed-form OLS parameter standard errors, residual standard error (RSE),
 * and t-statistics from scratch (requires n >= 3 for n - 2 residual degrees of freedom).
 */
export function computeOlsInference(points: readonly Point[]): OlsInference | null {
  const ols = computeOlsReference(points);
  if (!ols) return null;
  const n = points.length;
  if (n < 3) {
    return { ...ols, n, rse: null, seSlope: null, seIntercept: null, tSlope: null, tIntercept: null };
  }
  const meanX = points.reduce((sum, p) => sum + p.x, 0) / n;
  let sxx = 0;
  let rss = 0;
  for (const p of points) {
    const dx = p.x - meanX;
    sxx += dx * dx;
    const err = ols.slope * p.x + ols.intercept - p.y;
    rss += err * err;
  }
  if (sxx <= 0 || !Number.isFinite(sxx) || !Number.isFinite(rss)) return null;
  const rse = Math.sqrt(rss / (n - 2));
  const seSlope = rse / Math.sqrt(sxx);
  const seIntercept = rse * Math.sqrt(1 / n + (meanX * meanX) / sxx);
  const tSlope = seSlope > 0 ? ols.slope / seSlope : null;
  const tIntercept = seIntercept > 0 ? ols.intercept / seIntercept : null;
  return { ...ols, n, rse, seSlope, seIntercept, tSlope, tIntercept };
}

export type LeverageSummary = {
  threshold: number;
  highCount: number;
  maxLeverage: number;
  maxIndex: number;
};

/**
 * Compute simple linear regression hat-matrix leverage h_i = 1/n + (x_i - meanX)^2 / Sxx.
 * Flags points with h_i > 4/n (twice the average leverage 2/n).
 */
export function computeLeverageSummary(points: readonly Point[]): LeverageSummary | null {
  const n = points.length;
  if (n < 3) return null;
  const meanX = points.reduce((sum, p) => sum + p.x, 0) / n;
  let sxx = 0;
  for (const p of points) {
    const dx = p.x - meanX;
    sxx += dx * dx;
  }
  if (sxx <= 0 || !Number.isFinite(sxx)) return null;
  const threshold = 4 / n;
  let highCount = 0;
  let maxLeverage = -1;
  let maxIndex = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = points[i].x - meanX;
    const h = 1 / n + (dx * dx) / sxx;
    if (h > threshold) highCount += 1;
    if (h > maxLeverage) {
      maxLeverage = h;
      maxIndex = i;
    }
  }
  return { threshold, highCount, maxLeverage, maxIndex };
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
