import type { LabeledPoint, Point } from "../types";
import { evaluateClassifier } from "./classifier-eval";
import type { Classifier } from "./decision-regions";
import type { KnnWeighting } from "./knn-classification";
import { evaluateKnnRegression } from "./knn";
import { fitPolynomial, predictPolynomial } from "./polynomial";

export type ClassifierBenchmark = {
  id: Classifier;
  name: string;
  setting: string;
  accuracy: number;
  correct: number;
  evaluated: number;
  isBest: boolean;
  deltaVsBest: number;
};

const CLASSIFIER_SPECS: { id: Classifier; name: string; param: number; setting: string }[] = [
  { id: "knn-class", name: "KNN classification", param: 3, setting: "K = 3" },
  { id: "centroid", name: "Nearest centroid", param: 0, setting: "Mean centers" },
  { id: "naive-bayes", name: "Naive Bayes", param: 0, setting: "Gaussian PDF" },
  { id: "decision-tree", name: "Decision tree", param: 3, setting: "Depth 3" },
];

/** Evaluate all four local classifiers side by side using held-out CV. */
export function compareClassifiers(
  points: LabeledPoint[],
  classes: string[],
  activeK = 3,
  activeDepth = 3,
  weighting: KnnWeighting = "uniform",
): ClassifierBenchmark[] {
  const rows: ClassifierBenchmark[] = [];
  for (const spec of CLASSIFIER_SPECS) {
    const param =
      spec.id === "knn-class" ? activeK : spec.id === "decision-tree" ? activeDepth : spec.param;
    const setting =
      spec.id === "knn-class"
        ? `K = ${activeK}${weighting === "distance" ? " (1/d)" : ""}`
        : spec.id === "decision-tree"
          ? `Depth ${activeDepth}`
          : spec.setting;
    const result = evaluateClassifier(points, classes, spec.id, param, weighting);
    if (!result) continue;
    rows.push({
      id: spec.id,
      name: spec.name,
      setting,
      accuracy: result.accuracy,
      correct: result.correct,
      evaluated: result.evaluated,
      isBest: false,
      deltaVsBest: 0,
    });
  }
  rows.sort((a, b) => b.accuracy - a.accuracy || a.name.localeCompare(b.name));
  const bestAcc = rows[0]?.accuracy ?? 0;
  return rows.map((row) => ({
    ...row,
    isBest: Math.abs(row.accuracy - bestAcc) < 1e-9,
    deltaVsBest: row.accuracy - bestAcc,
  }));
}

export type RegressorBenchmark = {
  key: string;
  algorithm: "linear" | "polynomial" | "knn";
  settingValue: number;
  name: string;
  setting: string;
  rmse: number;
  mae: number;
  r2: number | null;
  isBest: boolean;
  deltaVsBest: number;
};

function evalPolyCv(points: Point[], degree: number): { rmse: number; mae: number; r2: number | null } | null {
  if (points.length <= degree + 1) return null;
  const foldCount = points.length <= 160 ? points.length : 10;
  const folds: Point[][] = Array.from({ length: foldCount }, () => []);
  points.forEach((p, idx) => folds[idx % foldCount].push(p));

  const actuals: number[] = [];
  const errors: number[] = [];
  for (let f = 0; f < foldCount; f += 1) {
    const test = folds[f];
    if (!test.length) continue;
    const train = folds.flatMap((g, idx) => (idx === f ? [] : g));
    const model = fitPolynomial(train, degree);
    if (!model) continue;
    for (const p of test) {
      const err = predictPolynomial(model, p.x) - p.y;
      if (Number.isFinite(err)) {
        actuals.push(p.y);
        errors.push(err);
      }
    }
  }
  if (!errors.length) return null;
  const mse = errors.reduce((s, e) => s + e * e, 0) / errors.length;
  const mae = errors.reduce((s, e) => s + Math.abs(e), 0) / errors.length;
  const meanY = actuals.reduce((s, y) => s + y, 0) / actuals.length;
  const ssTot = actuals.reduce((s, y) => s + (y - meanY) ** 2, 0);
  const ssRes = errors.reduce((s, e) => s + e * e, 0);
  return { rmse: Math.sqrt(mse), mae, r2: ssTot > 0 ? 1 - ssRes / ssTot : null };
}

/** Compare linear, polynomial (deg 2–3), and KNN (K=3, 5) regressors by held-out CV RMSE. */
export function compareRegressors(
  points: Point[],
  weighting: KnnWeighting = "uniform",
): RegressorBenchmark[] {
  const rows: RegressorBenchmark[] = [];

  for (const [degree, algorithm, name, setting] of [
    [1, "linear", "Linear regression", "OLS benchmark"],
    [2, "polynomial", "Polynomial regression", "Degree 2"],
    [3, "polynomial", "Polynomial regression", "Degree 3"],
  ] as const) {
    const result = evalPolyCv(points, degree);
    if (result) {
      rows.push({
        key: `${algorithm}-${degree}`,
        algorithm,
        settingValue: degree,
        name,
        setting,
        ...result,
        isBest: false,
        deltaVsBest: 0,
      });
    }
  }

  for (const k of [3, 5]) {
    const result = evaluateKnnRegression(points, k, weighting);
    if (result) {
      rows.push({
        key: `knn-${k}`,
        algorithm: "knn",
        settingValue: k,
        name: "KNN regression",
        setting: `K = ${k}${weighting === "distance" ? " (1/d)" : ""}`,
        rmse: result.rmse,
        mae: result.mae,
        r2: result.r2,
        isBest: false,
        deltaVsBest: 0,
      });
    }
  }

  rows.sort((a, b) => a.rmse - b.rmse);
  const bestRmse = rows[0]?.rmse ?? 0;
  return rows.map((row) => ({
    ...row,
    isBest: Math.abs(row.rmse - bestRmse) < 1e-9,
    deltaVsBest: row.rmse - bestRmse,
  }));
}
