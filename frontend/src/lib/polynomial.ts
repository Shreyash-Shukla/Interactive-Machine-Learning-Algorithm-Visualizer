import type { Point } from "../types";

export type PolynomialModel = {
  degree: number;
  alpha: number;
  meanX: number;
  scaleX: number;
  scaledCoeffs: number[]; // coefficients for u = (x - meanX) / scaleX, power 0..degree
  mse: number;
  rmse: number;
  mae: number;
  r2: number | null;
};

export type PolynomialDegreeScore = {
  degree: number;
  trainRmse: number;
  cvRmse: number | null;
  adjR2: number | null;
  aic: number | null;
  bic: number | null;
};

function solveLinearSystem(matrix: number[][], rhs: number[]): number[] | null {
  const n = rhs.length;
  const a = matrix.map((row, i) => [...row, rhs[i]]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivotRow][col])) pivotRow = row;
    }
    if (Math.abs(a[pivotRow][col]) < 1e-14) return null;
    if (pivotRow !== col) {
      [a[col], a[pivotRow]] = [a[pivotRow], a[col]];
    }
    const pivot = a[col][col];
    for (let j = col; j <= n; j += 1) a[col][j] /= pivot;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      for (let j = col; j <= n; j += 1) a[row][j] -= factor * a[col][j];
    }
  }
  return a.map((row) => row[n]);
}

/** Predict Y for a given X using a fitted polynomial model in centered coordinates. */
export function predictPolynomial(model: PolynomialModel, x: number): number {
  const u = (x - model.meanX) / model.scaleX;
  let y = 0;
  let power = 1;
  for (let i = 0; i < model.scaledCoeffs.length; i += 1) {
    y += model.scaledCoeffs[i] * power;
    power *= u;
  }
  return y;
}

/**
 * Fit a polynomial regression model (degree 1–4) from scratch via centered
 * normal equations with optional L2 (Ridge) regularization and Gaussian elimination.
 */
export function fitPolynomial(
  points: readonly Point[],
  degree: number,
  alpha = 0,
): PolynomialModel | null {
  if (!Number.isInteger(degree) || degree < 1 || degree > 4) return null;
  if (!Number.isFinite(alpha) || alpha < 0) return null;
  if (points.length <= degree) return null;

  const n = points.length;
  const meanX = points.reduce((s, p) => s + p.x, 0) / n;
  const scaleX = Math.max(...points.map((p) => Math.abs(p.x - meanX)));
  if (scaleX === 0 || !Number.isFinite(scaleX)) return null;

  const m = degree + 1;
  const normal: number[][] = Array.from({ length: m }, () => Array.from({ length: m }, () => 0));
  const rhs: number[] = Array.from({ length: m }, () => 0);

  for (const p of points) {
    const u = (p.x - meanX) / scaleX;
    const powers: number[] = [1];
    for (let d = 1; d <= degree; d += 1) powers.push(powers[d - 1] * u);
    for (let r = 0; r < m; r += 1) {
      rhs[r] += powers[r] * p.y;
      for (let c = 0; c < m; c += 1) {
        normal[r][c] += powers[r] * powers[c];
      }
    }
  }

  // Ridge L2 penalty (never penalize intercept index 0) + tiny numerical stabilizer
  const penalty = alpha > 0 ? alpha : 1e-10;
  for (let i = 1; i < m; i += 1) normal[i][i] += penalty;

  const coeffs = solveLinearSystem(normal, rhs);
  if (!coeffs || coeffs.some((c) => !Number.isFinite(c))) return null;

  const model: PolynomialModel = {
    degree,
    alpha,
    meanX,
    scaleX,
    scaledCoeffs: coeffs,
    mse: 0,
    rmse: 0,
    mae: 0,
    r2: null,
  };

  let sumSq = 0;
  let sumAbs = 0;
  const meanY = points.reduce((s, p) => s + p.y, 0) / n;
  let ssTot = 0;
  for (const p of points) {
    const err = predictPolynomial(model, p.x) - p.y;
    sumSq += err * err;
    sumAbs += Math.abs(err);
    ssTot += (p.y - meanY) ** 2;
  }

  model.mse = sumSq / n;
  model.rmse = Math.sqrt(model.mse);
  model.mae = sumAbs / n;
  model.r2 = ssTot > 0 ? 1 - sumSq / ssTot : null;
  return model;
}

/** Sample smooth curve points across [minX, maxX] for plotting. */
export function polynomialCurvePoints(
  model: PolynomialModel,
  minX: number,
  maxX: number,
  steps = 120,
): [number, number][] {
  const count = Math.max(16, steps);
  const result: [number, number][] = [];
  for (let i = 0; i <= count; i += 1) {
    const x = minX + ((maxX - minX) * i) / count;
    const y = predictPolynomial(model, x);
    if (Number.isFinite(y)) result.push([x, y]);
  }
  return result;
}

/** Evaluate polynomial regression across candidate degrees using train & held-out RMSE. */
export function sweepPolynomialDegrees(
  points: readonly Point[],
  degrees: readonly number[] = [1, 2, 3, 4],
  alpha = 0,
): PolynomialDegreeScore[] {
  const scores: PolynomialDegreeScore[] = [];
  const useLoo = points.length <= 160;
  const foldCount = useLoo ? points.length : 10;

  for (const degree of degrees) {
    const full = fitPolynomial(points, degree, alpha);
    if (!full) continue;

    let sumSq = 0;
    let evaluated = 0;
    if (points.length > degree + 1) {
      const folds: Point[][] = Array.from({ length: foldCount }, () => []);
      points.forEach((p, idx) => folds[idx % foldCount].push(p));

      for (let f = 0; f < foldCount; f += 1) {
        const test = folds[f];
        if (!test.length) continue;
        const train = folds.flatMap((g, idx) => (idx === f ? [] : g));
        const foldModel = fitPolynomial(train, degree, alpha);
        if (!foldModel) continue;
        for (const p of test) {
          const err = predictPolynomial(foldModel, p.x) - p.y;
          if (Number.isFinite(err)) {
            sumSq += err * err;
            evaluated += 1;
          }
        }
      }
    }

    const aic = full.mse > 0 && points.length > 0
      ? points.length * Math.log(full.mse) + 2 * (degree + 1)
      : null;
    const bic = full.mse > 0 && points.length > 1
      ? points.length * Math.log(full.mse) + (degree + 1) * Math.log(points.length)
      : null;
    scores.push({
      degree,
      trainRmse: full.rmse,
      cvRmse: evaluated > 0 ? Math.sqrt(sumSq / evaluated) : null,
      adjR2: adjustedR2(full.r2, points.length, degree),
      aic,
      bic,
    });
  }
  return scores;
}

const SUPERSCRIPTS = ["", "", "²", "³", "⁴"];

/** Format a polynomial model as a readable centered equation string. */
export function formatPolynomialEquation(model: PolynomialModel, digits = 3): string {
  const fmt = (v: number) =>
    new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(Math.abs(v));
  const terms: string[] = [];
  model.scaledCoeffs.forEach((coef, power) => {
    if (Math.abs(coef) < 1e-9 && power > 0) return;
    const sign = coef < 0 ? "−" : "+";
    const varPart = power === 0 ? "" : power === 1 ? "z" : `z${SUPERSCRIPTS[power] ?? `^${power}`}`;
    const body = `${fmt(coef)}${varPart}`;
    if (terms.length === 0) terms.push(coef < 0 ? `−${body}` : body);
    else terms.push(`${sign} ${body}`);
  });
  return `ŷ(z) = ${terms.join(" ") || "0"}`;
}

/**
 * Compute Adjusted R² penalizing polynomial degree p for sample count n.
 * Returns null when n <= p + 1 or R² is unavailable.
 */
export function adjustedR2(r2: number | null, n: number, degree: number): number | null {
  if (r2 === null || !Number.isFinite(r2) || n <= degree + 1) return null;
  return 1 - ((1 - r2) * (n - 1)) / (n - degree - 1);
}

export type PolynomialFitDiagnosis = {
  bestDegree: number;
  bestCvRmse: number;
  status: "best" | "overfitting" | "underfitting" | "comparable";
  label: string;
};

/** Diagnose whether the active polynomial degree is optimal, overfitting, or underfitting via CV RMSE. */
export function diagnosePolynomialFit(
  rows: readonly PolynomialDegreeScore[],
  activeDegree: number,
): PolynomialFitDiagnosis | null {
  const valid = rows.filter((r): r is PolynomialDegreeScore & { cvRmse: number } => r.cvRmse !== null);
  if (valid.length < 2) return null;
  const best = valid.reduce((acc, r) => (r.cvRmse < acc.cvRmse ? r : acc), valid[0]);
  const active = valid.find((r) => r.degree === activeDegree);
  if (!active) return null;
  if (active.degree === best.degree) {
    return { bestDegree: best.degree, bestCvRmse: best.cvRmse, status: "best", label: "Best CV fit" };
  }
  const relGap = best.cvRmse > 0 ? (active.cvRmse - best.cvRmse) / best.cvRmse : 0;
  if (relGap < 0.03) {
    return { bestDegree: best.degree, bestCvRmse: best.cvRmse, status: "comparable", label: "Comparable to best" };
  }
  if (active.degree > best.degree) {
    return { bestDegree: best.degree, bestCvRmse: best.cvRmse, status: "overfitting", label: "Possible overfitting" };
  }
  return { bestDegree: best.degree, bestCvRmse: best.cvRmse, status: "underfitting", label: "Possible underfitting" };
}
