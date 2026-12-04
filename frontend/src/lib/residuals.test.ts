import { describe, expect, it } from "vitest";
import { residualsFor } from "./residuals";

describe("residualsFor", () => {
  it("uses actual minus prediction and follows the selected model", () => {
    const points = [{ x: 1, y: 5 }, { x: 2, y: 4 }];
    expect(residualsFor(points, { slope: 2, intercept: 1 })).toEqual([
      { x: 1, actual: 5, predicted: 3, error: 2 },
      { x: 2, actual: 4, predicted: 5, error: -1 },
    ]);
    expect(residualsFor(points, { slope: 1, intercept: 4 })[0].error).toBe(0);
  });
});
