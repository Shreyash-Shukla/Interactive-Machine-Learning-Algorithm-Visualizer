import type { LabeledPoint, LogisticSnapshot } from "../types";

export type PerceptronSnapshot = LogisticSnapshot & {
  mistakes: number;
};

export type PerceptronTraining = {
  classes: [string, string];
  learningRate: number;
  maxEpochs: number;
  total_epochs: number;
  converged: boolean;
  snapshots: PerceptronSnapshot[];
};

/**
 * Deterministic from-scratch Rosenblatt Perceptron for binary classification.
 * Trains in standardized coordinates and converts every recorded boundary back
 * into original data units for plotting.
 */
export function trainPerceptron(
  points: readonly LabeledPoint[],
  learningRate = 0.2,
  maxEpochs = 40,
): PerceptronTraining | null {
  if (points.length < 2) return null;
  const uniqueClasses = [...new Set(points.map((p) => p.label))];
  if (uniqueClasses.length !== 2) return null;
  const classes: [string, string] = [uniqueClasses[0], uniqueClasses[1]];
  const posLabel = classes[1];

  const n = points.length;
  const meanX = points.reduce((s, p) => s + p.x, 0) / n;
  const meanY = points.reduce((s, p) => s + p.y, 0) / n;
  const stdX = Math.sqrt(points.reduce((s, p) => s + (p.x - meanX) ** 2, 0) / n) || 1;
  const stdY = Math.sqrt(points.reduce((s, p) => s + (p.y - meanY) ** 2, 0) / n) || 1;

  const data = points.map((p) => ({
    x: (p.x - meanX) / stdX,
    y: (p.y - meanY) / stdY,
    target: p.label === posLabel ? 1 : -1,
  }));

  let w1 = 0;
  let w2 = 0;
  let b = 0;

  const record = (epoch: number): PerceptronSnapshot => {
    let mistakes = 0;
    for (const pt of data) {
      const score = w1 * pt.x + w2 * pt.y + b;
      const pred = score >= 0 ? 1 : -1;
      if (pred !== pt.target) mistakes += 1;
    }
    const origW1 = w1 / stdX;
    const origW2 = w2 / stdY;
    const origB = b - origW1 * meanX - origW2 * meanY;
    return {
      epoch,
      w1: origW1,
      w2: origW2,
      bias: origB,
      loss: mistakes,
      accuracy: (n - mistakes) / n,
      mistakes,
      normalized_w1: w1,
      normalized_w2: w2,
      normalized_bias: b,
    };
  };

  const snapshots: PerceptronSnapshot[] = [record(0)];
  let converged = snapshots[0].mistakes === 0;

  for (let epoch = 1; epoch <= maxEpochs && !converged; epoch += 1) {
    for (const pt of data) {
      const score = w1 * pt.x + w2 * pt.y + b;
      const pred = score >= 0 ? 1 : -1;
      if (pred !== pt.target) {
        w1 += learningRate * pt.target * pt.x;
        w2 += learningRate * pt.target * pt.y;
        b += learningRate * pt.target;
      }
    }
    const snap = record(epoch);
    snapshots.push(snap);
    if (snap.mistakes === 0) converged = true;
  }

  return {
    classes,
    learningRate,
    maxEpochs,
    total_epochs: snapshots[snapshots.length - 1].epoch,
    converged,
    snapshots,
  };
}

/** Compute binary confusion matrix counts and precision/recall/F1 from true & predicted labels. */
export function perceptronConfusionMetrics(
  snapshot: PerceptronSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
): {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
} {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;
  const posLabel = classes[1];
  for (const pt of points) {
    const score = snapshot.w1 * pt.x + snapshot.w2 * pt.y + snapshot.bias;
    const predPos = score >= 0;
    const actualPos = pt.label === posLabel;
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
  return { tn, fp, fn, tp, precision, recall, f1 };
}

/**
 * Compute the signed geometric margin min_i y_i * (w·x_i + b) / ||w|| in original units.
 * Positive values indicate a separating hyperplane with that clearance on both sides;
 * negative values measure the worst misclassified point's distance past the boundary.
 */
export function perceptronGeometricMargin(
  snapshot: PerceptronSnapshot,
  points: readonly LabeledPoint[],
  classes: [string, string],
): number | null {
  if (!points.length) return null;
  const norm = Math.hypot(snapshot.w1, snapshot.w2);
  if (norm === 0 || !Number.isFinite(norm)) return null;
  const posLabel = classes[1];
  let minMargin = Infinity;
  for (const pt of points) {
    const y = pt.label === posLabel ? 1 : -1;
    const margin = (y * (snapshot.w1 * pt.x + snapshot.w2 * pt.y + snapshot.bias)) / norm;
    if (margin < minMargin) minMargin = margin;
  }
  return Number.isFinite(minMargin) ? minMargin : null;
}
