/** Format a clicked chart coordinate to a finite decimal string scaled to the axis span. */
export function formatQueryCoordinate(value: number, axisValues: number[]): string {
  if (!Number.isFinite(value)) return "";
  const clamped = Math.max(-1e12, Math.min(1e12, value));
  const min = axisValues.length ? Math.min(...axisValues) : clamped;
  const max = axisValues.length ? Math.max(...axisValues) : clamped;
  const span = Math.abs(max - min);
  const decimals =
    span === 0
      ? 2
      : span < 20
        ? Math.min(6, Math.max(2, Math.ceil(-Math.log10(span)) + 1))
        : span < 200
          ? 1
          : 0;
  const factor = 10 ** decimals;
  const rounded = Math.round(clamped * factor) / factor;
  const normalized = Object.is(rounded, -0) ? 0 : rounded;
  return String(normalized);
}

/** Find the index of the recorded snapshot whose epoch/iteration is closest to targetStep. */
export function nearestSnapshotIndex(
  snapshots: readonly { epoch: number }[],
  targetStep: number,
): number | null {
  if (snapshots.length === 0 || !Number.isFinite(targetStep)) return null;
  let bestIndex = 0;
  let bestDiff = Math.abs(snapshots[0].epoch - targetStep);
  for (let i = 1; i < snapshots.length; i += 1) {
    const diff = Math.abs(snapshots[i].epoch - targetStep);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIndex = i;
    }
  }
  return bestIndex;
}
