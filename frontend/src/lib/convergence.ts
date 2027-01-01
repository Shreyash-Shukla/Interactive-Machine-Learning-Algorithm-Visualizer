import type { Snapshot } from "../types";

export type ConvergenceSummary = {
  initialLoss: number;
  finalLoss: number;
  reductionPct: number;
  epoch95: number | null;
  status: "converged" | "still-descending" | "flat";
  finalGradNorm: number;
};

/** Summarize loss reduction, 95% convergence epoch, and gradient status across snapshots. */
export function summarizeConvergence(snapshots: readonly Snapshot[]): ConvergenceSummary | null {
  if (snapshots.length === 0) return null;
  const first = snapshots[0];
  const last = snapshots[snapshots.length - 1];
  const initialLoss = first.mse;
  const finalLoss = last.mse;
  const totalDrop = initialLoss - finalLoss;
  const reductionPct = initialLoss > 0 ? Math.max(0, (totalDrop / initialLoss) * 100) : 0;
  const finalGradNorm = Math.hypot(last.slope_gradient, last.intercept_gradient);

  let epoch95: number | null = null;
  if (totalDrop > 1e-12) {
    const target = initialLoss - 0.95 * totalDrop;
    const hit = snapshots.find((s) => s.mse <= target);
    epoch95 = hit ? hit.epoch : last.epoch;
  }

  const status: ConvergenceSummary["status"] =
    totalDrop <= 1e-12 && finalGradNorm < 1e-6
      ? "flat"
      : finalGradNorm < 1e-3
        ? "converged"
        : "still-descending";

  return {
    initialLoss,
    finalLoss,
    reductionPct,
    epoch95,
    status,
    finalGradNorm,
  };
}

/** Describe R² goodness of fit in plain educational language. */
export function describeR2(r2: number | null): string {
  if (r2 === null || !Number.isFinite(r2)) return "Not defined";
  if (r2 >= 0.8) return "Strong fit";
  if (r2 >= 0.5) return "Moderate fit";
  if (r2 >= 0) return "Weak fit";
  return "Below mean baseline";
}
