import type { Point } from "../types";
import { gaussianLogPdf, type NaiveBayesClassStats, type NaiveBayesResult } from "./naive-bayes";

export type BayesEvidence = {
  label: string;
  prior: number;
  logDensityX: number;
  logDensityY: number;
  posterior: number;
};

export type GaussianCurve = {
  label: string;
  points: [number, number][];
};

export type GaussianCurveSet = {
  min: number;
  max: number;
  maxDensity: number;
  curves: GaussianCurve[];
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

/** Sample 1D Gaussian probability density curves per class across a feature range. */
export function gaussianCurveSamples(
  classes: readonly NaiveBayesClassStats[],
  feature: "x" | "y",
  dataValues: readonly number[],
  queryValue: number | null = null,
  steps = 96,
): GaussianCurveSet {
  const meanOf = (cls: NaiveBayesClassStats) => (feature === "x" ? cls.meanX : cls.meanY);
  const varOf = (cls: NaiveBayesClassStats) => (feature === "x" ? cls.varianceX : cls.varianceY);

  const rangeCandidates = [...dataValues];
  if (queryValue !== null && Number.isFinite(queryValue)) rangeCandidates.push(queryValue);
  for (const cls of classes) {
    const mean = meanOf(cls);
    const std = Math.sqrt(varOf(cls));
    rangeCandidates.push(mean - 2.5 * std, mean + 2.5 * std);
  }
  const rawMin = Math.min(...rangeCandidates);
  const rawMax = Math.max(...rangeCandidates);
  const pad = (rawMax - rawMin || 1) * 0.06;
  const min = rawMin - pad;
  const max = rawMax + pad;
  const count = Math.max(8, steps);

  let maxDensity = 0;
  const curves: GaussianCurve[] = classes.map((cls) => {
    const mean = meanOf(cls);
    const variance = varOf(cls);
    const points: [number, number][] = [];
    for (let i = 0; i <= count; i += 1) {
      const value = min + ((max - min) * i) / count;
      const density = Math.exp(gaussianLogPdf(value, mean, variance));
      if (density > maxDensity) maxDensity = density;
      points.push([value, density]);
    }
    return { label: cls.label, points };
  });

  return { min, max, maxDensity: maxDensity || 1, curves };
}

export type FisherRatio = { x: number; y: number };

/**
 * Compute 1D Fisher discriminant ratio (between-class variance / within-class variance)
 * for each feature from a fitted Gaussian Naive Bayes model.
 */
export function fisherSeparation(classes: readonly NaiveBayesClassStats[]): FisherRatio | null {
  if (classes.length < 2) return null;
  const computeAxis = (meanOf: (c: NaiveBayesClassStats) => number, varOf: (c: NaiveBayesClassStats) => number) => {
    const overallMean = classes.reduce((s, c) => s + c.prior * meanOf(c), 0);
    const between = classes.reduce((s, c) => s + c.prior * (meanOf(c) - overallMean) ** 2, 0);
    const within = classes.reduce((s, c) => s + c.prior * varOf(c), 0);
    return within > 0 ? between / within : 0;
  };
  return {
    x: computeAxis((c) => c.meanX, (c) => c.varianceX),
    y: computeAxis((c) => c.meanY, (c) => c.varianceY),
  };
}

export type PosteriorUncertainty = {
  entropyBits: number;
  maxEntropyBits: number;
  margin: number;
  label: "High confidence" | "Moderate confidence" | "Uncertain";
};

/** Compute Shannon entropy (bits) and top-2 confidence margin for Naive Bayes posteriors. */
export function posteriorUncertainty(
  evidence: readonly Pick<BayesEvidence, "posterior">[],
): PosteriorUncertainty | null {
  if (evidence.length === 0) return null;
  const probs = evidence.map((row) => Math.max(0, row.posterior)).sort((a, b) => b - a);
  const entropyBits = probs.reduce((sum, p) => (p > 0 ? sum - p * Math.log2(p) : sum), 0);
  const maxEntropyBits = probs.length > 1 ? Math.log2(probs.length) : 0;
  const margin = probs[0] - (probs[1] ?? 0);
  const label = margin >= 0.5 ? "High confidence" : margin >= 0.2 ? "Moderate confidence" : "Uncertain";
  return { entropyBits, maxEntropyBits, margin, label };
}

export type BayesFactorSummary = {
  winner: string;
  runnerUp: string;
  oddsRatio: number;
  logOddsRatio: number;
};

/** Compute the posterior odds ratio (and log-odds ratio) between the top two predicted classes. */
export function topTwoBayesFactor(
  evidence: readonly Pick<BayesEvidence, "label" | "posterior">[],
): BayesFactorSummary | null {
  if (evidence.length < 2) return null;
  const sorted = [...evidence].sort((a, b) => b.posterior - a.posterior);
  const top = sorted[0];
  const second = sorted[1];
  const p1 = Math.max(0, top.posterior);
  const p2 = Math.max(0, second.posterior);
  const oddsRatio = p2 > 0 ? p1 / p2 : Infinity;
  const logOddsRatio = p2 > 0 && p1 > 0 ? Math.log(oddsRatio) : Infinity;
  return { winner: top.label, runnerUp: second.label, oddsRatio, logOddsRatio };
}

export type FeatureOverlapPair = {
  a: string;
  b: string;
  /** Standardized mean separation |μa − μb| / sqrt(0.5 * (σa² + σb²)). Higher = less overlap. */
  separation: number;
};

export type AxisOverlapSummary = {
  x: FeatureOverlapPair;
  y: FeatureOverlapPair;
};

/**
 * Find the closest (most overlapping) pair of classes along each feature axis
 * using symmetric standardized mean separation (analogous to Cohen's d).
 */
export function closestOverlappingPairs(
  classes: readonly NaiveBayesClassStats[],
): AxisOverlapSummary | null {
  if (classes.length < 2) return null;
  const findClosest = (
    meanOf: (c: NaiveBayesClassStats) => number,
    varOf: (c: NaiveBayesClassStats) => number,
  ): FeatureOverlapPair => {
    let best: FeatureOverlapPair | null = null;
    for (let i = 0; i < classes.length; i += 1) {
      for (let j = i + 1; j < classes.length; j += 1) {
        const pooledStd = Math.sqrt(0.5 * (varOf(classes[i]) + varOf(classes[j])));
        const separation = pooledStd > 0
          ? Math.abs(meanOf(classes[i]) - meanOf(classes[j])) / pooledStd
          : Infinity;
        if (!best || separation < best.separation) {
          best = { a: classes[i].label, b: classes[j].label, separation };
        }
      }
    }
    return best!;
  };
  return {
    x: findClosest((c) => c.meanX, (c) => c.varianceX),
    y: findClosest((c) => c.meanY, (c) => c.varianceY),
  };
}

export type PriorImpactSummary = {
  likelihoodWinner: string;
  posteriorWinner: string;
  logLikelihoodRatio: number;
  priorFlipped: boolean;
};

/**
 * Compare the top class under uniform priors (pure likelihood) vs actual priors
 * to show whether class priors changed the Naive Bayes prediction.
 */
export function priorImpactSummary(evidence: readonly BayesEvidence[]): PriorImpactSummary | null {
  if (evidence.length < 2) return null;
  const byPosterior = [...evidence].sort((a, b) => b.posterior - a.posterior);
  const byLikelihood = [...evidence].sort(
    (a, b) => (b.logDensityX + b.logDensityY) - (a.logDensityX + a.logDensityY),
  );
  const top1 = byLikelihood[0];
  const top2 = byLikelihood[1];
  const llr = (top1.logDensityX + top1.logDensityY) - (top2.logDensityX + top2.logDensityY);
  return {
    likelihoodWinner: top1.label,
    posteriorWinner: byPosterior[0].label,
    logLikelihoodRatio: llr,
    priorFlipped: top1.label !== byPosterior[0].label,
  };
}
