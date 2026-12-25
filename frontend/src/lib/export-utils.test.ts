import { describe, expect, it } from "vitest";
import { formatExperimentSummary, serializeCsv } from "./export-utils";

describe("export-utils", () => {
  it("formats a concise multi-line experiment summary", () => {
    const text = formatExperimentSummary({
      algorithmName: "Linear regression",
      datasetName: "Study Hours vs Exam Score",
      pointCount: 20,
      xLabel: "Hours",
      yLabel: "Score",
      headline: "Epoch 500: y = 8.120x + 12.400",
      metrics: [
        { label: "MSE", value: "14.2" },
        { label: "R²", value: "0.941" },
      ],
    });
    expect(text).toContain("ML Lab — Linear regression");
    expect(text).toContain("Dataset: Study Hours vs Exam Score (20 points, Hours / Score)");
    expect(text).toContain("Epoch 500: y = 8.120x + 12.400");
    expect(text).toContain("Metrics: MSE: 14.2 | R²: 0.941");
  });

  it("serializes CSV rows with proper escaping", () => {
    const csv = serializeCsv(
      ["x", "y", "label"],
      [
        [1, 2.5, "Setosa"],
        [3, 4, 'Class, "A"'],
        [5, null, undefined],
      ],
    );
    expect(csv).toBe('x,y,label\n1,2.5,Setosa\n3,4,"Class, ""A"""\n5,,');
  });
});
