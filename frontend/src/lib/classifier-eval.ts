import type { LabeledPoint } from "../types";
import type { Classifier } from "./decision-regions";
import { classifyKnn, type KnnWeighting } from "./knn-classification";
import { classifyNaiveBayes, fitNaiveBayes, predictNaiveBayes } from "./naive-bayes";
import { classifyCentroid } from "./nearest-centroid";
import { fitDecisionTree, predictDecisionTree, type TreeNode } from "./decision-tree";

export type PerClassEval = {
  label: string;
  total: number;
  correct: number;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
};

export type ClassifierEvaluation = {
  method: "leave-one-out" | "10-fold";
  classes: string[];
  evaluated: number;
  skipped: number;
  correct: number;
  accuracy: number;
  macroF1: number | null;
  matrix: number[][];
  perClass: PerClassEval[];
};

const LOO_THRESHOLD = 200;
const K_FOLDS = 10;

function predictWith(
  train: LabeledPoint[],
  query: LabeledPoint,
  algorithm: Classifier,
  k: number,
  nbModel: ReturnType<typeof fitNaiveBayes> | null,
  treeModel: TreeNode | null,
  weighting: KnnWeighting = "uniform",
): string {
  if (algorithm === "knn-class") {
    return classifyKnn(train, query, k, weighting).prediction;
  }
  if (algorithm === "centroid") {
    return classifyCentroid(train, query).prediction;
  }
  if (algorithm === "decision-tree") {
    return predictDecisionTree(treeModel!, query).prediction;
  }
  return nbModel
    ? predictNaiveBayes(nbModel, query).prediction
    : classifyNaiveBayes(train, query).prediction;
}

export type HyperparameterScore = {
  value: number;
  trainAccuracy: number;
  accuracy: number;
  correct: number;
  evaluated: number;
};

/** Sweep training and held-out CV accuracy across candidate K or maxDepth values. */
export function sweepHyperparameter(
  points: LabeledPoint[],
  classes: string[],
  algorithm: "knn-class" | "decision-tree",
  values: readonly number[],
  weighting: KnnWeighting = "uniform",
): HyperparameterScore[] {
  const results: HyperparameterScore[] = [];
  for (const value of values) {
    const evalResult = evaluateClassifier(points, classes, algorithm, value, weighting);
    if (evalResult) {
      let trainCorrect = 0;
      const treeModel = algorithm === "decision-tree" ? fitDecisionTree(points, value) : null;
      for (const point of points) {
        const predicted = algorithm === "knn-class"
          ? classifyKnn(points, point, value, weighting).prediction
          : predictDecisionTree(treeModel!, point).prediction;
        if (predicted === point.label) trainCorrect += 1;
      }
      results.push({
        value,
        trainAccuracy: trainCorrect / points.length,
        accuracy: evalResult.accuracy,
        correct: evalResult.correct,
        evaluated: evalResult.evaluated,
      });
    }
  }
  return results;
}

/** Return the subset of labeled points misclassified by the given predictor. */
export function findMisclassifiedPoints(
  points: readonly LabeledPoint[],
  predict: (point: LabeledPoint) => string,
): LabeledPoint[] {
  return points.filter((point) => predict(point) !== point.label);
}

/** Evaluate a classifier using held-out leave-one-out (N <= 200) or 10-fold CV. */
export function evaluateClassifier(
  points: LabeledPoint[],
  classes: string[],
  algorithm: Classifier,
  k = 3,
  weighting: KnnWeighting = "uniform",
): ClassifierEvaluation | null {
  if (points.length < 3 || classes.length < 2 || classes.length > 8) return null;

  const method: ClassifierEvaluation["method"] =
    points.length <= LOO_THRESHOLD ? "leave-one-out" : "10-fold";
  const foldCount = method === "leave-one-out" ? points.length : K_FOLDS;
  const folds: LabeledPoint[][] = Array.from({ length: foldCount }, () => []);
  points.forEach((point, index) => {
    folds[index % foldCount].push(point);
  });

  const classIndex = new Map(classes.map((label, idx) => [label, idx]));
  const matrix = Array.from({ length: classes.length }, () =>
    Array.from({ length: classes.length }, () => 0),
  );
  const perClassTotals = Array.from({ length: classes.length }, () => 0);
  const perClassCorrect = Array.from({ length: classes.length }, () => 0);

  let evaluated = 0;
  let skipped = 0;
  let correct = 0;

  for (let fold = 0; fold < foldCount; fold += 1) {
    const testPoints = folds[fold];
    if (!testPoints.length) continue;
    const trainPoints = folds.flatMap((group, idx) => (idx === fold ? [] : group));
    const minTrain = algorithm === "knn-class" ? k : 2;
    const distinctTrainClasses = new Set(trainPoints.map((point) => point.label)).size;

    if (
      trainPoints.length < minTrain ||
      distinctTrainClasses < 2 ||
      distinctTrainClasses > 8 ||
      (algorithm === "decision-tree" && new Set(trainPoints.map((point) => `${point.x},${point.y}`)).size < 2)
    ) {
      skipped += testPoints.length;
      continue;
    }

    const nbModel = algorithm === "naive-bayes" ? fitNaiveBayes(trainPoints) : null;
    const treeModel = algorithm === "decision-tree" ? fitDecisionTree(trainPoints, k) : null;

    for (const point of testPoints) {
      const actualIdx = classIndex.get(point.label);
      if (actualIdx === undefined) {
        skipped += 1;
        continue;
      }
      const predicted = predictWith(trainPoints, point, algorithm, k, nbModel, treeModel, weighting);
      const predIdx = classIndex.get(predicted);
      if (predIdx === undefined) {
        skipped += 1;
        continue;
      }
      evaluated += 1;
      perClassTotals[actualIdx] += 1;
      matrix[actualIdx][predIdx] += 1;
      if (predIdx === actualIdx) {
        correct += 1;
        perClassCorrect[actualIdx] += 1;
      }
    }
  }

  if (evaluated === 0) return null;

  const perClass: PerClassEval[] = classes.map((label, idx) => {
    const tp = matrix[idx][idx];
    const actualTotal = perClassTotals[idx];
    const predictedTotal = matrix.reduce((sum, row) => sum + row[idx], 0);
    const precision = predictedTotal > 0 ? tp / predictedTotal : null;
    const recall = actualTotal > 0 ? tp / actualTotal : null;
    const f1 = precision !== null && recall !== null && precision + recall > 0
      ? (2 * precision * recall) / (precision + recall)
      : precision === 0 || recall === 0
        ? 0
        : null;
    return {
      label,
      total: actualTotal,
      correct: perClassCorrect[idx],
      accuracy: recall,
      precision,
      recall,
      f1,
    };
  });
  const validF1 = perClass.map((item) => item.f1).filter((v): v is number => v !== null);
  const macroF1 = validF1.length > 0 ? validF1.reduce((sum, v) => sum + v, 0) / validF1.length : null;

  return {
    method,
    classes,
    evaluated,
    skipped,
    correct,
    accuracy: correct / evaluated,
    macroF1,
    matrix,
    perClass,
  };
}
