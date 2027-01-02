import { describe, expect, it } from "vitest";
import {
  adjustedR2,
  diagnosePolynomialFit,
  fitPolynomial,
  formatPolynomialEquation,
  polynomialCurvePoints,
  predictPolynomial,
  sweepPolynomialDegrees,
} from "./polynomial";

describe("polynomial regression", () => {
  it("recovers an exact quadratic curve with near-zero error", () => {
    const points = [-2, -1, 0, 1, 2, 3].map((x) => ({
      x,
      y: 2 * x * x - 3 * x + 5,
    }));
    const model = fitPolynomial(points, 2);
    expect(model).not.toBeNull();
    expect(model!.rmse).toBeLessThan(1e-6);
    expect(model!.r2).toBeCloseTo(1, 6);
    expect(predictPolynomial(model!, 4)).toBeCloseTo(25, 4);

    const curve = polynomialCurvePoints(model!, -2, 3, 20);
    expect(curve).toHaveLength(21);
  });

  it("sweeps degrees 1–4 and identifies lower CV error at true degree", () => {
    const points = Array.from({ length: 12 }, (_, i) => {
      const x = i - 5;
      return { x, y: x * x + (i % 2 === 0 ? 0.5 : -0.5) };
    });
    const sweep = sweepPolynomialDegrees(points, [1, 2, 3, 4]);
    expect(sweep.map((s) => s.degree)).toEqual([1, 2, 3, 4]);
    expect(sweep[1].cvRmse!).toBeLessThan(sweep[0].cvRmse!);
    expect(sweep[1].adjR2!).toBeGreaterThan(sweep[0].adjR2!);
    expect(sweep[1].aic!).toBeLessThan(sweep[0].aic!);
    expect(sweep[1].bic!).toBeLessThan(sweep[0].bic!);
    expect(sweep[1].bic!).toBeGreaterThan(sweep[1].aic!); // ln(12) > 2
  });

  it("returns null for insufficient points or constant X", () => {
    expect(fitPolynomial([{ x: 1, y: 2 }, { x: 2, y: 3 }], 3)).toBeNull();
    expect(fitPolynomial([{ x: 4, y: 1 }, { x: 4, y: 2 }, { x: 4, y: 3 }], 1)).toBeNull();
  });

  it("shrinks higher-order coefficients as Ridge penalty alpha increases", () => {
    const noisy = Array.from({ length: 12 }, (_, i) => ({
      x: i - 5,
      y: (i - 5) ** 2 + (i % 2 === 0 ? 4 : -4),
    }));
    const unreg = fitPolynomial(noisy, 4, 0)!;
    const ridge = fitPolynomial(noisy, 4, 5)!;
    const norm = (coeffs: number[]) =>
      Math.hypot(...coeffs.slice(1));
    expect(norm(ridge.scaledCoeffs)).toBeLessThan(norm(unreg.scaledCoeffs));
    expect(ridge.rmse).toBeGreaterThanOrEqual(unreg.rmse);
  });

  it("formats centered polynomial equations with Unicode superscripts", () => {
    const model = fitPolynomial(
      [-2, -1, 0, 1, 2, 3].map((x) => ({ x, y: x * x + 2 })),
      2,
    )!;
    const eq = formatPolynomialEquation(model, 2);
    expect(eq).toMatch(/^ŷ\(z\) = /);
    expect(eq).toContain("z²");
  });

  it("computes adjusted R² penalizing extra polynomial terms", () => {
    expect(adjustedR2(null, 10, 2)).toBeNull();
    expect(adjustedR2(0.9, 3, 2)).toBeNull();
    expect(adjustedR2(0.9, 10, 2)).toBeCloseTo(1 - (0.1 * 9) / 7, 10);
    expect(adjustedR2(0.9, 10, 4)!).toBeLessThan(adjustedR2(0.9, 10, 1)!);
    expect(adjustedR2(1, 10, 2)).toBeCloseTo(1, 10);
  });

  it("diagnoses best, underfitting, and overfitting degrees from CV RMSE", () => {
    const rows = [
      { degree: 1, trainRmse: 8, cvRmse: 9, adjR2: 0.4, aic: 50, bic: 51 },
      { degree: 2, trainRmse: 2, cvRmse: 2.2, adjR2: 0.9, aic: 25, bic: 26 },
      { degree: 3, trainRmse: 1.9, cvRmse: 3.1, adjR2: 0.88, aic: 27, bic: 29 },
      { degree: 4, trainRmse: 1.2, cvRmse: 5.5, adjR2: 0.85, aic: 29, bic: 32 },
    ];
    expect(diagnosePolynomialFit(rows, 2)?.status).toBe("best");
    expect(diagnosePolynomialFit(rows, 1)?.status).toBe("underfitting");
    expect(diagnosePolynomialFit(rows, 4)?.status).toBe("overfitting");
    expect(diagnosePolynomialFit([rows[0]], 1)).toBeNull();
  });
});
