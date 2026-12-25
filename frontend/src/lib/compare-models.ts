import type { LabeledPoint } from "../types";
import { evaluateClassifier } from "./classifier-eval";
import type { Classifier } from "./decision-regions";

export type ClassifierBenchmark = {
  id: Classifier;
  name: string;
  setting: string;
  accuracy: number;
  correct: number;
  evaluated: number;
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
): ClassifierBenchmark[] {
  const rows: ClassifierBenchmark[] = [];
  for (const spec of CLASSIFIER_SPECS) {
    const param =
      spec.id === "knn-class" ? activeK : spec.id === "decision-tree" ? activeDepth : spec.param;
    const setting =
      spec.id === "knn-class"
        ? `K = ${activeK}`
        : spec.id === "decision-tree"
          ? `Depth ${activeDepth}`
          : spec.setting;
    const result = evaluateClassifier(points, classes, spec.id, param);
    if (!result) continue;
    rows.push({
      id: spec.id,
      name: spec.name,
      setting,
      accuracy: result.accuracy,
      correct: result.correct,
      evaluated: result.evaluated,
    });
  }
  return rows.sort((a, b) => b.accuracy - a.accuracy || a.name.localeCompare(b.name));
}
