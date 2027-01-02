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
  threshold = 0.5,
): LogisticPrediction {
  if (![query.x, query.y].every((value) => Number.isFinite(value) && Math.abs(value) <= 1e12)) {
    throw new Error("Enter finite feature values within ±1e12.");
  }
  const logit = snapshot.w1 * query.x + snapshot.w2 * query.y + snapshot.bias;
  const probabilityPositive = sigmoid(logit);
  return {
    prediction: probabilityPositive >= threshold ? classes[1] : classes[0],
    probabilityPositive,
    probabilityNegative: 1 - probabilityPositive,
    logit,
  };
}

/** Intersect w1*x + w2*y + bias = logit(threshold) with the visible bounding box [minX, maxX] × [minY, maxY]. */
export function logisticBoundarySegment(
  snapshot: LogisticSnapshot,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  threshold = 0.5,
): [number, number][] {
  const { w1, w2 } = snapshot;
  const clamped = Math.min(1 - 1e-6, Math.max(1e-6, threshold));
  const bias = snapshot.bias - Math.log(clamped / (1 - clamped));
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

export type SigmoidCurveData = {
  minZ: number;
  maxZ: number;
  curve: [number, number][];
  negPoints: [number, number][];
  posPoints: [number, number][];
  queryPoint: [number, number] | null;
};

/** Compute the S-curve and projected training points in logit space for a snapshot. */
export function sigmoidCurveData(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
  queryLogit: number | null = null,
  steps = 80,
): SigmoidCurveData {
  const negPoints: [number, number][] = [];
  const posPoints: [number, number][] = [];
  const logits: number[] = [-4, 4];

  for (const point of points) {
    const z = snapshot.w1 * point.x + snapshot.w2 * point.y + snapshot.bias;
    if (!Number.isFinite(z)) continue;
    logits.push(z);
    if (point.label === classes[1]) posPoints.push([z, 1]);
    else negPoints.push([z, 0]);
  }
  if (queryLogit !== null && Number.isFinite(queryLogit)) logits.push(queryLogit);

  const rawMin = Math.min(...logits);
  const rawMax = Math.max(...logits);
  const span = Math.max(4, rawMax - rawMin);
  const minZ = Math.max(-25, rawMin - span * 0.08);
  const maxZ = Math.min(25, rawMax + span * 0.08);
  const curve: [number, number][] = [];
  const count = Math.max(16, steps);
  for (let i = 0; i <= count; i += 1) {
    const z = minZ + ((maxZ - minZ) * i) / count;
    curve.push([z, sigmoid(z)]);
  }

  const queryPoint: [number, number] | null =
    queryLogit !== null && Number.isFinite(queryLogit)
      ? [queryLogit, sigmoid(queryLogit)]
      : null;

  return { minZ, maxZ, curve, negPoints, posPoints, queryPoint };
}

export type LogisticConfusionMetrics = {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  matrix: [[number, number], [number, number]];
};

/** Compute epoch-synced binary confusion matrix, precision, recall, and F1 at a given threshold. */
export function logisticConfusionMetrics(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
  threshold = 0.5,
): LogisticConfusionMetrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  const posLabel = classes[1];

  for (const point of points) {
    const logit = snapshot.w1 * point.x + snapshot.w2 * point.y + snapshot.bias;
    const predPos = sigmoid(logit) >= threshold;
    const actualPos = point.label === posLabel;
    if (actualPos && predPos) tp += 1;
    else if (!actualPos && predPos) fp += 1;
    else if (actualPos && !predPos) fn += 1;
    else tn += 1;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : null;
  const recall = tp + fn > 0 ? tp / (tp + fn) : null;
  const f1 = precision !== null && recall !== null && precision + recall > 0
    ? (2 * precision * recall) / (precision + recall)
    : null;

  return {
    tp,
    fp,
    fn,
    tn,
    precision,
    recall,
    f1,
    matrix: [
      [tn, fp],
      [fn, tp],
    ],
  };
}

export type ThresholdSweepPoint = {
  threshold: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
};

/** Evaluate precision, recall, and F1 across thresholds 0.10–0.90 (step 0.05). */
export function sweepLogisticThresholds(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
): ThresholdSweepPoint[] {
  const out: ThresholdSweepPoint[] = [];
  for (let step = 10; step <= 90; step += 5) {
    const threshold = step / 100;
    const { precision, recall, f1 } = logisticConfusionMetrics(snapshot, points, classes, threshold);
    out.push({ threshold, precision, recall, f1 });
  }
  return out;
}

/** Find the threshold in [0.10, 0.90] (step 0.05) that maximizes F1, tie-breaking closest to 0.50. */
export function findBestF1Threshold(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
): { threshold: number; f1: number } | null {
  let best: { threshold: number; f1: number } | null = null;
  for (let step = 10; step <= 90; step += 5) {
    const threshold = step / 100;
    const { f1 } = logisticConfusionMetrics(snapshot, points, classes, threshold);
    if (f1 === null) continue;
    if (
      !best ||
      f1 > best.f1 + 1e-9 ||
      (Math.abs(f1 - best.f1) <= 1e-9 && Math.abs(threshold - 0.5) < Math.abs(best.threshold - 0.5))
    ) {
      best = { threshold, f1 };
    }
  }
  return best;
}

/** Find the threshold in [0.10, 0.90] (step 0.05) maximizing Youden's J = TPR - FPR. */
export function findBestYoudenThreshold(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
): { threshold: number; j: number } | null {
  let best: { threshold: number; j: number } | null = null;
  for (let step = 10; step <= 90; step += 5) {
    const threshold = step / 100;
    const { tp, fp, fn, tn } = logisticConfusionMetrics(snapshot, points, classes, threshold);
    if (tp + fn === 0 || fp + tn === 0) continue;
    const j = tp / (tp + fn) - fp / (fp + tn);
    if (
      !best ||
      j > best.j + 1e-9 ||
      (Math.abs(j - best.j) <= 1e-9 && Math.abs(threshold - 0.5) < Math.abs(best.threshold - 0.5))
    ) {
      best = { threshold, j };
    }
  }
  return best;
}

export type RocResult = {
  points: [number, number][];
  auc: number;
  operatingPoint: [number, number];
};

/** Compute empirical ROC curve and trapezoidal AUC for a logistic regression snapshot. */
export function computeRocCurve(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
  operatingThreshold = 0.5,
): RocResult | null {
  const posLabel = classes[1];
  const scored = points.map((p) => ({
    prob: sigmoid(snapshot.w1 * p.x + snapshot.w2 * p.y + snapshot.bias),
    actualPos: p.label === posLabel,
  }));
  const totalPos = scored.filter((s) => s.actualPos).length;
  const totalNeg = scored.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) return null;

  scored.sort((a, b) => b.prob - a.prob);
  const curve: [number, number][] = [[0, 0]];
  let tp = 0;
  let fp = 0;
  let i = 0;
  while (i < scored.length) {
    const threshold = scored[i].prob;
    while (i < scored.length && scored[i].prob === threshold) {
      if (scored[i].actualPos) tp += 1;
      else fp += 1;
      i += 1;
    }
    curve.push([fp / totalNeg, tp / totalPos]);
  }

  let auc = 0;
  for (let idx = 1; idx < curve.length; idx += 1) {
    const [x0, y0] = curve[idx - 1];
    const [x1, y1] = curve[idx];
    auc += (x1 - x0) * (y0 + y1) * 0.5;
  }

  let opTp = 0;
  let opFp = 0;
  for (const s of scored) {
    if (s.prob >= operatingThreshold) {
      if (s.actualPos) opTp += 1;
      else opFp += 1;
    }
  }

  return {
    points: curve,
    auc,
    operatingPoint: [opFp / totalNeg, opTp / totalPos],
  };
}

/** Describe ROC AUC discrimination quality in plain language. */
export function describeAuc(auc: number): string {
  if (auc >= 0.9) return "Excellent";
  if (auc >= 0.8) return "Good";
  if (auc >= 0.7) return "Fair";
  if (auc >= 0.6) return "Weak";
  return "Near random";
}

/**
 * Compute Brier score = mean((p - y)^2), measuring probability calibration quality.
 * 0.0 is perfect, 0.25 is uninformative constant p = 0.5 on balanced data.
 */
export function computeBrierScore(
  snapshot: LogisticSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
): number | null {
  if (!points.length) return null;
  const posLabel = classes[1];
  let sumSq = 0;
  for (const p of points) {
    const prob = sigmoid(snapshot.w1 * p.x + snapshot.w2 * p.y + snapshot.bias);
    const y = p.label === posLabel ? 1 : 0;
    const err = prob - y;
    sumSq += err * err;
  }
  return sumSq / points.length;
}

/** Sample decision regions across the chart plane for the active logistic regression snapshot. */
export function logisticDecisionRegions(
  points: LabeledPoint[],
  snapshot: LogisticSnapshot,
  threshold = 0.5,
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
      cells.push([x, y, sigmoid(logit) >= threshold ? 1 : 0]);
    }
  }
  return { cells, columns, rows };
}
