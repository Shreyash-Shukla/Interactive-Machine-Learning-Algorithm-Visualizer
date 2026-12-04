import type { Point, Snapshot } from "../types";

export type Residual = { x: number; actual: number; predicted: number; error: number };

export function residualsFor(points: Point[], model: Pick<Snapshot, "slope" | "intercept">): Residual[] {
  return points.map(({ x, y }) => {
    const predicted = model.slope * x + model.intercept;
    return { x, actual: y, predicted, error: y - predicted };
  });
}
