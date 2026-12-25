import type { LabeledPoint } from "../types";
import { classifyKnn, type KnnWeighting } from "./knn-classification";
import { classifyCentroid } from "./nearest-centroid";
import { fitNaiveBayes, predictNaiveBayes } from "./naive-bayes";
import { fitDecisionTree, predictDecisionTree } from "./decision-tree";

export type Classifier = "knn-class" | "centroid" | "naive-bayes" | "decision-tree";
export type DecisionRegions = { cells: [number, number, number][]; columns: number; rows: number };

export function decisionRegions(
  points: LabeledPoint[],
  classes: string[],
  algorithm: Classifier,
  param: number,
  weighting: KnnWeighting = "uniform",
): DecisionRegions {
  const columns = points.length > 1000 ? 12 : points.length > 100 ? 20 : 28;
  const rows = points.length > 1000 ? 9 : points.length > 100 ? 15 : 20;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const range = (values: number[]): [number, number] => {
    const min = Math.min(...values);
    const max = Math.max(...values);
    const pad = (max - min || Math.max(Math.abs(min) * 0.1, 1)) * 0.12;
    return [Math.max(-1e12, min - pad), Math.min(1e12, max + pad)];
  };
  const [minX, maxX] = range(xs);
  const [minY, maxY] = range(ys);
  const nbModel = algorithm === "naive-bayes" ? fitNaiveBayes(points) : null;
  const treeModel = algorithm === "decision-tree" ? fitDecisionTree(points, param) : null;
  const cells: [number, number, number][] = [];
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < columns; col += 1) {
      const query = {
        x: minX + (col + 0.5) * (maxX - minX) / columns,
        y: minY + (row + 0.5) * (maxY - minY) / rows,
      };
      const prediction = algorithm === "knn-class" ? classifyKnn(points, query, param, weighting).prediction
        : algorithm === "centroid" ? classifyCentroid(points, query).prediction
          : algorithm === "decision-tree" ? predictDecisionTree(treeModel!, query).prediction
            : predictNaiveBayes(nbModel!, query).prediction;
      cells.push([query.x, query.y, classes.indexOf(prediction)]);
    }
  }
  return { cells, columns, rows };
}
