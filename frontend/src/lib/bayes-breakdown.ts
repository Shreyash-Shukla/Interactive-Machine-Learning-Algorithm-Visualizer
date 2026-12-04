import type { Point } from "../types";
import type { NaiveBayesResult } from "./naive-bayes";

export type BayesEvidence = {
  label: string;
  prior: number;
  logDensityX: number;
  logDensityY: number;
  posterior: number;
};

function logGaussian(value: number, mean: number, variance: number): number {
  return -0.5 * Math.log(2 * Math.PI * variance) - ((value - mean) ** 2) / (2 * variance);
}

export function bayesBreakdown(result: NaiveBayesResult, query: Point): BayesEvidence[] {
  const stats = new Map(result.stats.map((item) => [item.label, item]));
  return result.posteriors.map(({ label, probability }) => {
    const cls = stats.get(label);
    if (!cls) throw new Error("Class statistics are missing from the prediction.");
    return {
      label,
      prior: cls.prior,
      logDensityX: logGaussian(query.x, cls.meanX, cls.varianceX),
      logDensityY: logGaussian(query.y, cls.meanY, cls.varianceY),
      posterior: probability,
    };
  });
}
