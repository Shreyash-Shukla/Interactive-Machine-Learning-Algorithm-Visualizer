import { describe, expect, it } from "vitest";
import { formatExperimentMarkdown, formatExperimentSummary, serializeCsv } from "./export-utils";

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

  it("formats a GitHub-flavored Markdown experiment report and escapes pipes", () => {
    const md = formatExperimentMarkdown({
      algorithmName: "Logistic regression",
      datasetName: "Exam | Prep",
      pointCount: 30,
      xLabel: "Hours",
      yLabel: "Sleep",
      headline: "Epoch 300: P = 0.50",
      metrics: [
        { label: "Accuracy", value: "93.3%" },
        { label: "F1", value: "92.0%" },
      ],
    });
    expect(md).toContain("### ML Lab — Logistic regression");
    expect(md).toContain("Exam \\| Prep");
    expect(md).toContain("| Metric | Value |");
    expect(md).toContain("| Accuracy | 93.3% |");
    expect(md).toContain("| F1 | 92.0% |");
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
