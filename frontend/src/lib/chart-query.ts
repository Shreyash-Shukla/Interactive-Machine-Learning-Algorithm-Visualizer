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
