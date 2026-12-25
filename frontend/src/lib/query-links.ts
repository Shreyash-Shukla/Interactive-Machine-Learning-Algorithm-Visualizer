import type { Point } from "../types";
import type { ClassCentroid } from "./nearest-centroid";

export type QueryLink = [number, number, number, number, number];

/** Build line segments connecting a query point to selected neighbor points. */
export function buildNeighborLinks(query: Point, targets: readonly Point[]): QueryLink[] {
  return targets.map((target) => [query.x, query.y, target.x, target.y, 1]);
}

/** Build line segments from a query point to every class centroid, marking the winner. */
export function buildCentroidLinks(
  query: Point,
  centroids: readonly ClassCentroid[],
  winningLabel: string | null,
): QueryLink[] {
  return centroids.map((centroid) => [
    query.x,
    query.y,
    centroid.x,
    centroid.y,
    centroid.label === winningLabel ? 1 : 0,
  ]);
}
