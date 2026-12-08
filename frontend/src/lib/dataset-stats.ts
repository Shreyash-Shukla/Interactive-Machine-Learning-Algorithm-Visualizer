import type { LabeledPoint, Point } from "../types";

export type AxisStats = { min: number; max: number; mean: number; std: number };
export type ClassBalance = { label: string; count: number; share: number };
export type DatasetSummary = {
  count: number;
  x: AxisStats;
  y: AxisStats;
  correlation: number | null;
  classCounts: ClassBalance[] | null;
};

function computeAxisStats(values: number[]): AxisStats {
  const count = values.length;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((sum, value) => sum + value, 0) / count;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count;
  return { min, max, mean, std: Math.sqrt(variance) };
}

/** Summarize feature ranges, dispersion, Pearson correlation, and optional class balance. */
export function summarizeDataset(points: readonly (Point | LabeledPoint)[]): DatasetSummary | null {
  if (points.length === 0) return null;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const x = computeAxisStats(xs);
  const y = computeAxisStats(ys);

  let correlation: number | null = null;
  if (points.length >= 2) {
    let numerator = 0;
    let sumSqX = 0;
    let sumSqY = 0;
    for (const point of points) {
      const dx = point.x - x.mean;
      const dy = point.y - y.mean;
      numerator += dx * dy;
      sumSqX += dx * dx;
      sumSqY += dy * dy;
    }
    const denominator = Math.sqrt(sumSqX * sumSqY);
    if (denominator > 0) {
      correlation = Math.max(-1, Math.min(1, numerator / denominator));
    }
  }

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

  return { count: points.length, x, y, correlation, classCounts };
}

/** Describe the magnitude and direction of a Pearson correlation coefficient. */
export function describeCorrelation(r: number | null): string {
  if (r === null) return "Undefined (constant axis)";
  const abs = Math.abs(r);
  if (abs < 0.1) return "Near zero";
  const strength = abs >= 0.7 ? "Strong" : abs >= 0.4 ? "Moderate" : "Weak";
  return `${strength} ${r > 0 ? "positive" : "negative"}`;
}
