import type { ClusterSnapshot, Point } from "../types";

export function centroidPaths(history: ClusterSnapshot[], throughIteration: number): [number, number][][] {
  const paths: [number, number][][] = [];
  for (const state of history) {
    if (state.iteration > throughIteration) break;
    state.centroids.forEach((center, group) => {
      (paths[group] ??= []).push(center);
    });
  }
  return paths;
}

/** Total cumulative scaled Euclidean path length traveled by each centroid up to throughIteration. */
export function centroidPathLengths(
  points: readonly Point[],
  history: ClusterSnapshot[],
  throughIteration: number,
): number[] {
  if (!points.length || !history.length) return [];
  const meanX = points.reduce((s, p) => s + p.x, 0) / points.length;
  const meanY = points.reduce((s, p) => s + p.y, 0) / points.length;
  const scaleX = Math.max(...points.map((p) => Math.abs(p.x - meanX))) || 1;
  const scaleY = Math.max(...points.map((p) => Math.abs(p.y - meanY))) || 1;
  const paths = centroidPaths(history, throughIteration);
  return paths.map((path) => {
    let total = 0;
    for (let i = 1; i < path.length; i += 1) {
      total += Math.hypot(
        (path[i][0] - path[i - 1][0]) / scaleX,
        (path[i][1] - path[i - 1][1]) / scaleY,
      );
    }
    return total;
  });
}
