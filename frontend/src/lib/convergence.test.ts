import { describe, expect, it } from "vitest";
import type { Snapshot } from "../types";
import { describeR2, summarizeConvergence } from "./convergence";

const makeSnap = (epoch: number, mse: number, gm: number, gb: number): Snapshot => ({
  epoch, slope: 0, intercept: 0, mse, mae: 0, r2: null, loss: mse,
  normalized_slope: 0, normalized_intercept: 0, normalized_loss: mse,
  slope_gradient: gm, intercept_gradient: gb,
});

describe("summarizeConvergence", () => {
  it("reports reduction percentage, 95% epoch, and converged status", () => {
    const summary = summarizeConvergence([
      makeSnap(0, 100, -1, 0),
      makeSnap(20, 20, -0.2, 0),
      makeSnap(40, 4, -0.04, 0),
      makeSnap(100, 0, 0.0001, 0),
    ]);
    expect(summary).not.toBeNull();
    expect(summary!.reductionPct).toBeCloseTo(100, 6);
    expect(summary!.epoch95).toBe(40);
    expect(summary!.status).toBe("converged");
  });

  it("flags runs that are still descending or flat", () => {
    expect(summarizeConvergence([makeSnap(0, 50, -0.5, 0), makeSnap(10, 40, -0.4, 0)])!.status).toBe("still-descending");
    expect(summarizeConvergence([makeSnap(0, 0, 0, 0)])!.status).toBe("flat");
    expect(summarizeConvergence([])).toBeNull();
  });

  it("describes R² goodness-of-fit ratings clearly", () => {
    expect(describeR2(null)).toBe("Not defined");
    expect(describeR2(0.92)).toBe("Strong fit");
    expect(describeR2(0.65)).toBe("Moderate fit");
    expect(describeR2(0.25)).toBe("Weak fit");
    expect(describeR2(-0.1)).toBe("Below mean baseline");
  });
});
