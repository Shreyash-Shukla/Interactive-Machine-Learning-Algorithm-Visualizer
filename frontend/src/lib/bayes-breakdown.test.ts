import { describe, expect, it } from "vitest";
import { bayesBreakdown, closestOverlappingPairs, fisherSeparation, gaussianCurveSamples, posteriorUncertainty, priorImpactSummary, topTwoBayesFactor } from "./bayes-breakdown";
import { classifyNaiveBayes, fitNaiveBayes } from "./naive-bayes";

describe("bayesBreakdown", () => {
  it("matches the model's likelihood and normalized posterior for every class", () => {
    const points = [
      { x: 0, y: 0, label: "A" }, { x: 0.2, y: 0.3, label: "A" },
      { x: 4, y: 4, label: "B" }, { x: 4.2, y: 4.3, label: "B" },
    ];
    const query = { x: 0.1, y: 0.2 };
    const result = classifyNaiveBayes(points, query);
    const breakdown = bayesBreakdown(result, query);
    expect(breakdown[0].label).toBe(result.prediction);
    expect(breakdown.reduce((sum, row) => sum + row.posterior, 0)).toBeCloseTo(1);
    for (const row of breakdown) {
      const posterior = result.posteriors.find((item) => item.label === row.label)!;
      expect(row.logDensityX + row.logDensityY).toBeCloseTo(posterior.logLikelihood);
      expect(row.prior).toBe(0.5);
    }
  });

  it("throws when class statistics are missing for a posterior label", () => {
    const result = classifyNaiveBayes(
      [
        { x: 0, y: 0, label: "A" }, { x: 1, y: 1, label: "A" },
        { x: 4, y: 4, label: "B" }, { x: 5, y: 5, label: "B" },
      ],
      { x: 0.5, y: 0.5 },
    );
    expect(() => bayesBreakdown({ ...result, stats: [] }, { x: 0.5, y: 0.5 })).toThrow(
      /Class statistics are missing/,
    );
  });

  it("samples Gaussian density curves peaking near each class mean", () => {
    const points = [
      { x: 0, y: 1, label: "A" }, { x: 2, y: 3, label: "A" },
      { x: 8, y: 1, label: "B" }, { x: 10, y: 3, label: "B" },
    ];
    const model = fitNaiveBayes(points);
    const set = gaussianCurveSamples(model.classes, "x", points.map((p) => p.x), 5, 80);
    expect(set.curves).toHaveLength(2);
    expect(set.curves[0].points).toHaveLength(81);
    const peakA = set.curves[0].points.reduce((best, p) => (p[1] > best[1] ? p : best));
    const peakB = set.curves[1].points.reduce((best, p) => (p[1] > best[1] ? p : best));
    expect(peakA[0]).toBeCloseTo(1, 0);
    expect(peakB[0]).toBeCloseTo(9, 0);
    expect(set.maxDensity).toBeGreaterThan(0);

    const ratio = fisherSeparation(model.classes);
    expect(ratio).not.toBeNull();
    expect(ratio!.x).toBeGreaterThan(ratio!.y);
  });

  it("computes Shannon entropy and top-2 confidence margin for posteriors", () => {
    expect(posteriorUncertainty([])).toBeNull();

    const uncertain = posteriorUncertainty([{ posterior: 0.5 }, { posterior: 0.5 }]);
    expect(uncertain?.entropyBits).toBeCloseTo(1, 10);
    expect(uncertain?.maxEntropyBits).toBeCloseTo(1, 10);
    expect(uncertain?.margin).toBeCloseTo(0, 10);
    expect(uncertain?.label).toBe("Uncertain");

    const confident = posteriorUncertainty([{ posterior: 0.9 }, { posterior: 0.1 }]);
    expect(confident?.entropyBits).toBeLessThan(0.5);
    expect(confident?.margin).toBeCloseTo(0.8, 10);
    expect(confident?.label).toBe("High confidence");
  });

  it("computes the top-two posterior odds ratio and log-odds ratio", () => {
    expect(topTwoBayesFactor([{ label: "A", posterior: 1 }])).toBeNull();
    const bf = topTwoBayesFactor([
      { label: "B", posterior: 0.2 },
      { label: "A", posterior: 0.8 },
    ]);
    expect(bf?.winner).toBe("A");
    expect(bf?.runnerUp).toBe("B");
    expect(bf?.oddsRatio).toBeCloseTo(4, 10);
    expect(bf?.logOddsRatio).toBeCloseTo(Math.log(4), 10);

    const infinite = topTwoBayesFactor([
      { label: "A", posterior: 1 },
      { label: "B", posterior: 0 },
    ]);
    expect(infinite?.oddsRatio).toBe(Infinity);
  });

  it("finds the closest overlapping class pair per axis via standardized separation", () => {
    expect(closestOverlappingPairs([])).toBeNull();
    const model = fitNaiveBayes([
      { x: 0, y: 0, label: "A" }, { x: 2, y: 2, label: "A" },
      { x: 1, y: 10, label: "B" }, { x: 3, y: 12, label: "B" },
      { x: 10, y: 10, label: "C" }, { x: 12, y: 12, label: "C" },
    ]);
    const overlap = closestOverlappingPairs(model.classes);
    expect(overlap).not.toBeNull();
    expect([overlap!.x.a, overlap!.x.b]).toEqual(["A", "B"]);
    expect([overlap!.y.a, overlap!.y.b]).toEqual(["B", "C"]);
    expect(overlap!.x.separation).toBeCloseTo(1, 5);
    expect(overlap!.y.separation).toBeCloseTo(0, 5);
  });

  it("detects when class priors flip the pure-likelihood prediction", () => {
    expect(priorImpactSummary([])).toBeNull();
    const flipped = priorImpactSummary([
      { label: "Common", prior: 0.9, logDensityX: -1.5, logDensityY: -1.5, posterior: 0.7 },
      { label: "Rare", prior: 0.1, logDensityX: -1.0, logDensityY: -1.0, posterior: 0.3 },
    ]);
    expect(flipped).not.toBeNull();
    expect(flipped!.likelihoodWinner).toBe("Rare");
    expect(flipped!.posteriorWinner).toBe("Common");
    expect(flipped!.priorFlipped).toBe(true);
    expect(flipped!.logLikelihoodRatio).toBeCloseTo(1, 10);
  });
});
