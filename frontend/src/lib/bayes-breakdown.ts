import type { Point } from "../types";
import { gaussianLogPdf, type NaiveBayesResult } from "./naive-bayes";

export type BayesEvidence = {
  label: string;
  prior: number;
  logDensityX: number;
  logDensityY: number;
  posterior: number;
};

export function bayesBreakdown(result: NaiveBayesResult, query: Point): BayesEvidence[] {
  const stats = new Map(result.stats.map((item) => [item.label, item]));
  return result.posteriors.map(({ label, probability }) => {
    const cls = stats.get(label);
    if (!cls) throw new Error("Class statistics are missing from the prediction.");
    return {
      label,
      prior: cls.prior,
      logDensityX: gaussianLogPdf(query.x, cls.meanX, cls.varianceX),
      logDensityY: gaussianLogPdf(query.y, cls.meanY, cls.varianceY),
      posterior: probability,
    };
  });
}
