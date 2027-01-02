import type { LabeledPoint, Point } from "../types";

export type AxisStats = {
  min: number;
  max: number;
  mean: number;
  std: number;
  median: number;
  q1: number;
  q3: number;
  iqr: number;
  outlierCount: number;
  skewness: number;
  kurtosis: number;
  cv: number | null;
};
export type ClassBalance = { label: string; count: number; share: number };
export type DatasetSummary = {
  count: number;
  x: AxisStats;
  y: AxisStats;
  correlation: number | null;
  spearman: number | null;
  duplicateCount: number;
  classCounts: ClassBalance[] | null;
};

function quantile(sorted: readonly number[], p: number): number {
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * p;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function computeAxisStats(values: number[]): AxisStats {
  const count = values.length;
  const sorted = [...values].sort((a, b) => a - b);
  const min = sorted[0];
  const max = sorted[count - 1];
  const mean = values.reduce((sum, value) => sum + value, 0) / count;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count;
  const q1 = quantile(sorted, 0.25);
  const median = quantile(sorted, 0.5);
  const q3 = quantile(sorted, 0.75);
  const iqr = q3 - q1;
  const loFence = q1 - 1.5 * iqr;
  const hiFence = q3 + 1.5 * iqr;
  const outlierCount = iqr > 0
    ? sorted.filter((value) => value < loFence || value > hiFence).length
    : 0;
  const std = Math.sqrt(variance);
  const skewness = std > 0
    ? values.reduce((sum, value) => sum + ((value - mean) / std) ** 3, 0) / count
    : 0;
  const kurtosis = std > 0
    ? values.reduce((sum, value) => sum + ((value - mean) / std) ** 4, 0) / count - 3
    : 0;
  const cv = Math.abs(mean) > 1e-12 ? std / Math.abs(mean) : null;
  return { min, max, mean, std, median, q1, q3, iqr, outlierCount, skewness, kurtosis, cv };
}

function computeRanks(values: readonly number[]): number[] {
  const indexed = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = Array.from({ length: values.length }, () => 0);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j += 1;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k += 1) ranks[indexed[k].i] = avgRank;
    i = j + 1;
  }
  return ranks;
}

function pearson(xs: readonly number[], ys: readonly number[]): number | null {
  if (xs.length < 2 || xs.length !== ys.length) return null;
  const meanX = xs.reduce((s, v) => s + v, 0) / xs.length;
  const meanY = ys.reduce((s, v) => s + v, 0) / ys.length;
  let num = 0;
  let sumSqX = 0;
  let sumSqY = 0;
  for (let i = 0; i < xs.length; i += 1) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    sumSqX += dx * dx;
    sumSqY += dy * dy;
  }
  const denom = Math.sqrt(sumSqX * sumSqY);
  if (denom === 0) return null;
  return Math.max(-1, Math.min(1, num / denom));
}

/** Summarize feature ranges, dispersion, Pearson/Spearman correlation, and optional class balance. */
export function summarizeDataset(points: readonly (Point | LabeledPoint)[]): DatasetSummary | null {
  if (points.length === 0) return null;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const x = computeAxisStats(xs);
  const y = computeAxisStats(ys);

  const correlation = pearson(xs, ys);
  const spearman = points.length >= 2 ? pearson(computeRanks(xs), computeRanks(ys)) : null;

  const hasLabels = points.every((point): point is LabeledPoint =>
    "label" in point && typeof point.label === "string" && point.label.length > 0,
  );
  let classCounts: ClassBalance[] | null = null;
  if (hasLabels) {
    const counts = new Map<string, number>();
    for (const point of points) {
      counts.set(point.label, (counts.get(point.label) ?? 0) + 1);
    }
    classCounts = [...counts.entries()].map(([label, count]) => ({
      label,
      count,
      share: count / points.length,
    }));
  }

  const seen = new Set<string>();
  let duplicateCount = 0;
  for (const p of points) {
    const key = `${p.x}|${p.y}`;
    if (seen.has(key)) duplicateCount += 1;
    else seen.add(key);
  }

  return { count: points.length, x, y, correlation, spearman, duplicateCount, classCounts };
}

/** Describe distribution asymmetry from population skewness. */
export function describeSkewness(skew: number): string {
  if (Math.abs(skew) < 0.25) return "Symmetric";
  return skew > 0 ? "Right-skewed" : "Left-skewed";
}

/** Describe the magnitude and direction of a Pearson correlation coefficient. */
export function describeCorrelation(r: number | null): string {
  if (r === null) return "Undefined (constant axis)";
  const abs = Math.abs(r);
  if (abs < 0.1) return "Near zero";
  const strength = abs >= 0.7 ? "Strong" : abs >= 0.4 ? "Moderate" : "Weak";
  return `${strength} ${r > 0 ? "positive" : "negative"}`;
}

export type HistogramBin = {
  start: number;
  end: number;
  count: number;
};

/** Build equal-width histogram bins using Sturges' rule (clamped between 4 and 16 bins). */
export function computeHistogram(values: readonly number[], explicitBins?: number): HistogramBin[] {
  if (values.length === 0) return [];
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (min === max) return [{ start: min, end: max, count: values.length }];
  const binsCount = Math.max(
    1,
    Math.min(20, explicitBins ?? Math.max(4, Math.min(16, Math.ceil(Math.log2(values.length) + 1)))),
  );
  const width = (max - min) / binsCount;
  const bins: HistogramBin[] = Array.from({ length: binsCount }, (_, idx) => ({
    start: min + idx * width,
    end: min + (idx + 1) * width,
    count: 0,
  }));
  for (const value of values) {
    const rawIdx = Math.floor((value - min) / width);
    const idx = Math.max(0, Math.min(binsCount - 1, rawIdx));
    bins[idx].count += 1;
  }
  return bins;
}

export type OutlierRecord = {
  index: number;
  x: number;
  y: number;
  axes: ("x" | "y")[];
};

/** Identify points falling outside Tukey 1.5×IQR fences on either feature axis. */
export function findTukeyOutliers(
  points: readonly Point[],
  summary: Pick<DatasetSummary, "x" | "y">,
): OutlierRecord[] {
  const xLo = summary.x.q1 - 1.5 * summary.x.iqr;
  const xHi = summary.x.q3 + 1.5 * summary.x.iqr;
  const yLo = summary.y.q1 - 1.5 * summary.y.iqr;
  const yHi = summary.y.q3 + 1.5 * summary.y.iqr;
  const results: OutlierRecord[] = [];
  points.forEach((p, index) => {
    const axes: ("x" | "y")[] = [];
    if (summary.x.iqr > 0 && (p.x < xLo || p.x > xHi)) axes.push("x");
    if (summary.y.iqr > 0 && (p.y < yLo || p.y > yHi)) axes.push("y");
    if (axes.length > 0) results.push({ index, x: p.x, y: p.y, axes });
  });
  return results;
}

/** Recompute Pearson correlation after excluding flagged Tukey outlier indices. */
export function correlationWithoutOutliers(
  points: readonly Point[],
  outliers: readonly Pick<OutlierRecord, "index">[],
): number | null {
  if (outliers.length === 0) return null;
  const excluded = new Set(outliers.map((o) => o.index));
  const kept = points.filter((_, idx) => !excluded.has(idx));
  if (kept.length < 2) return null;
  const summary = summarizeDataset(kept);
  return summary?.correlation ?? null;
}
