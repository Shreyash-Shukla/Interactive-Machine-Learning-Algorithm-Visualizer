import type { LabeledPoint, LogisticSnapshot, Point } from "../types";
import type { DecisionRegions } from "./decision-regions";

export type LogisticPrediction = {
  prediction: string;
  probabilityPositive: number;
  probabilityNegative: number;
  logit: number;
};

/** Numerically stable logistic sigmoid function. */
export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/** Predict class probabilities for a query point at a recorded logistic regression snapshot. */
export function predictLogistic(
  snapshot: LogisticSnapshot,
  query: Point,
  classes: [string, string],
): LogisticPrediction {
  if (![query.x, query.y].every((value) => Number.isFinite(value) && Math.abs(value) <= 1e12)) {
    throw new Error("Enter finite feature values within ±1e12.");
  }
  const logit = snapshot.w1 * query.x + snapshot.w2 * query.y + snapshot.bias;
  const probabilityPositive = sigmoid(logit);
  return {
    prediction: probabilityPositive >= 0.5 ? classes[1] : classes[0],
    probabilityPositive,
    probabilityNegative: 1 - probabilityPositive,
    logit,
  };
}

/** Intersect w1*x + w2*y + bias = 0 with the visible bounding box [minX, maxX] × [minY, maxY]. */
export function logisticBoundarySegment(
  snapshot: LogisticSnapshot,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
): [number, number][] {
  const { w1, w2, bias } = snapshot;
  if (w1 === 0 && w2 === 0) return [];
  const eps = 1e-12 * Math.max(1, Math.abs(w1), Math.abs(w2));
  const intersections: [number, number][] = [];

  if (Math.abs(w2) > eps) {
    for (const x of [minX, maxX]) {
      const y = -(w1 * x + bias) / w2;
      if (y >= minY - eps && y <= maxY + eps) {
        intersections.push([x, Math.max(minY, Math.min(maxY, y))]);
      }
    }
  }
  if (Math.abs(w1) > eps) {
    for (const y of [minY, maxY]) {
      const x = -(w2 * y + bias) / w1;
      if (x >= minX - eps && x <= maxX + eps) {
        intersections.push([Math.max(minX, Math.min(maxX, x)), y]);
      }
    }
  }

  const unique: [number, number][] = [];
  for (const pt of intersections) {
    if (!unique.some(([ux, uy]) => Math.hypot(ux - pt[0], uy - pt[1]) <= 1e-9 * Math.max(1, maxX - minX, maxY - minY))) {
      unique.push(pt);
    }
  }
  if (unique.length < 2) return [];
  unique.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return [unique[0], unique[unique.length - 1]];
}

/** Sample decision regions across the chart plane for the active logistic regression snapshot. */
export function logisticDecisionRegions(
  points: LabeledPoint[],
  snapshot: LogisticSnapshot,
): DecisionRegions | null {
  if (snapshot.w1 === 0 && snapshot.w2 === 0) return null;
  const columns = 28;
  const rows = 20;
  const range = (values: number[]): [number, number] => {
    const min = Math.min(...values);
    const max = Math.max(...values);
    const pad = (max - min || Math.max(Math.abs(min) * 0.1, 1)) * 0.12;
    return [Math.max(-1e12, min - pad), Math.min(1e12, max + pad)];
  };
  const [minX, maxX] = range(points.map((p) => p.x));
  const [minY, maxY] = range(points.map((p) => p.y));
  const cells: [number, number, number][] = [];
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < columns; col += 1) {
      const x = minX + (col + 0.5) * (maxX - minX) / columns;
      const y = minY + (row + 0.5) * (maxY - minY) / rows;
      const logit = snapshot.w1 * x + snapshot.w2 * y + snapshot.bias;
      cells.push([x, y, logit >= 0 ? 1 : 0]);
    }
  }
  return { cells, columns, rows };
}
