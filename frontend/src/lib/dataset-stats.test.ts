import { describe, expect, it } from "vitest";
import { computeHistogram, correlationWithoutOutliers, describeCorrelation, describeSkewness, findTukeyOutliers, summarizeDataset } from "./dataset-stats";

describe("summarizeDataset", () => {
  it("returns null for an empty dataset", () => {
    expect(summarizeDataset([])).toBeNull();
  });

  it("computes axis statistics and exact positive/negative Pearson correlation", () => {
    const positive = summarizeDataset([
      { x: 1, y: 3 },
      { x: 2, y: 5 },
      { x: 3, y: 7 },
    ]);
    expect(positive).not.toBeNull();
    expect(positive?.count).toBe(3);
    expect(positive?.x).toMatchObject({
      min: 1,
      max: 3,
      mean: 2,
      std: Math.sqrt(2 / 3),
      median: 2,
      q1: 1.5,
      q3: 2.5,
      iqr: 1,
      outlierCount: 0,
      skewness: 0,
    });
    expect(positive?.x.kurtosis).toBeCloseTo(-1.5, 10);
    expect(positive?.x.cv).toBeCloseTo(Math.sqrt(2 / 3) / 2, 10);
    expect(positive?.y).toMatchObject({
      min: 3,
      max: 7,
      mean: 5,
      std: Math.sqrt(8 / 3),
      median: 5,
      q1: 4,
      q3: 6,
      iqr: 2,
      outlierCount: 0,
      skewness: 0,
    });
    expect(positive?.y.kurtosis).toBeCloseTo(-1.5, 10);
    expect(positive?.y.cv).toBeCloseTo(Math.sqrt(8 / 3) / 5, 10);
    expect(positive?.correlation).toBeCloseTo(1, 6);
    expect(positive?.duplicateCount).toBe(0);
    expect(positive?.classCounts).toBeNull();
    expect(describeCorrelation(positive!.correlation)).toBe("Strong positive");

    const negative = summarizeDataset([
      { x: 1, y: 10 },
      { x: 2, y: 8 },
      { x: 3, y: 6 },
    ]);
    expect(negative?.correlation).toBeCloseTo(-1, 6);
    expect(describeCorrelation(negative!.correlation)).toBe("Strong negative");
  });

  it("returns null correlation when an axis is constant", () => {
    const flatY = summarizeDataset([
      { x: 1, y: 5 },
      { x: 2, y: 5 },
      { x: 3, y: 5 },
    ]);
    expect(flatY?.correlation).toBeNull();
    expect(describeCorrelation(flatY!.correlation)).toBe("Undefined (constant axis)");
  });

  it("includes class counts and shares for labeled classification points", () => {
    const labeled = summarizeDataset([
      { x: 1, y: 2, label: "Setosa" },
      { x: 1.5, y: 2.5, label: "Setosa" },
      { x: 4, y: 5, label: "Versicolor" },
    ]);
    expect(labeled?.classCounts).toEqual([
      { label: "Setosa", count: 2, share: 2 / 3 },
      { label: "Versicolor", count: 1, share: 1 / 3 },
    ]);
  });

  it("flags Tukey 1.5xIQR outliers accurately", () => {
    const pts = [
      { x: 1, y: 10 },
      { x: 2, y: 11 },
      { x: 2, y: 12 },
      { x: 3, y: 11 },
      { x: 3, y: 12 },
      { x: 4, y: 13 },
      { x: 100, y: 12 },
    ];
    const withOutlier = summarizeDataset(pts);
    expect(withOutlier?.x.outlierCount).toBe(1);
    expect(withOutlier?.y.outlierCount).toBe(0);
    expect(withOutlier!.x.skewness).toBeGreaterThan(1);
    expect(describeSkewness(withOutlier!.x.skewness)).toBe("Right-skewed");
    expect(describeSkewness(0)).toBe("Symmetric");

    const outliers = findTukeyOutliers(pts, withOutlier!);
    expect(outliers).toEqual([{ index: 6, x: 100, y: 12, axes: ["x"] }]);

    const cleanR = correlationWithoutOutliers(pts, outliers);
    expect(cleanR).not.toBeNull();
    expect(cleanR!).toBeGreaterThan(withOutlier!.correlation!);
    expect(correlationWithoutOutliers(pts, [])).toBeNull();
  });

  it("bins values into equal-width histograms preserving total count", () => {
    const bins = computeHistogram([1, 2, 2, 3, 5, 6, 7, 9], 4);
    expect(bins).toHaveLength(4);
    expect(bins.reduce((sum, b) => sum + b.count, 0)).toBe(8);
    expect(computeHistogram([5, 5, 5])).toEqual([{ start: 5, end: 5, count: 3 }]);
    expect(computeHistogram([])).toEqual([]);
  });

  it("counts duplicate (X, Y) coordinate pairs accurately", () => {
    const dup = summarizeDataset([
      { x: 1, y: 2 },
      { x: 1, y: 2 },
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
    expect(dup?.duplicateCount).toBe(2);
  });

  it("computes Spearman rank correlation for monotonic nonlinear trends and ties", () => {
    // y = x^3 is strictly monotonic (rho = 1) even though Pearson r < 1
    const mono = summarizeDataset([
      { x: 1, y: 1 },
      { x: 2, y: 8 },
      { x: 3, y: 27 },
      { x: 4, y: 64 },
      { x: 10, y: 1000 },
    ]);
    expect(mono?.spearman).toBeCloseTo(1, 10);
    expect(mono!.spearman!).toBeGreaterThan(mono!.correlation!);

    const tied = summarizeDataset([
      { x: 1, y: 10 },
      { x: 2, y: 20 },
      { x: 2, y: 20 },
      { x: 4, y: 5 },
    ]);
    expect(Number.isFinite(tied?.spearman)).toBe(true);
  });
});
