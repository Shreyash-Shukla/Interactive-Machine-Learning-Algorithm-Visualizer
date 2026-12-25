import { describe, expect, it } from "vitest";
import { describeCorrelation, summarizeDataset } from "./dataset-stats";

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
    expect(positive?.x).toEqual({
      min: 1,
      max: 3,
      mean: 2,
      std: Math.sqrt(2 / 3),
      median: 2,
      q1: 1.5,
      q3: 2.5,
      iqr: 1,
      outlierCount: 0,
    });
    expect(positive?.y).toEqual({
      min: 3,
      max: 7,
      mean: 5,
      std: Math.sqrt(8 / 3),
      median: 5,
      q1: 4,
      q3: 6,
      iqr: 2,
      outlierCount: 0,
    });
    expect(positive?.correlation).toBeCloseTo(1, 6);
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
    const withOutlier = summarizeDataset([
      { x: 1, y: 10 },
      { x: 2, y: 11 },
      { x: 2, y: 12 },
      { x: 3, y: 11 },
      { x: 3, y: 12 },
      { x: 4, y: 13 },
      { x: 100, y: 12 },
    ]);
    expect(withOutlier?.x.outlierCount).toBe(1);
    expect(withOutlier?.y.outlierCount).toBe(0);
  });
});
