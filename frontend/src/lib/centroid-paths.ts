import type { ClusterSnapshot } from "../types";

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
