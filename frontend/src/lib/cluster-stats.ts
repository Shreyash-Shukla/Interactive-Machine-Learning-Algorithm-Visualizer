import type { ClusterSnapshot, Point } from "../types";

export type ClusterStats = { group: number; count: number; rmsSpread: number | null };

export function summarizeClusters(points: Point[], snapshot: ClusterSnapshot): ClusterStats[] {
  const center = [0, 1].map((axis) =>
    points.reduce((sum, point) => sum + (axis === 0 ? point.x : point.y), 0) / points.length);
  const scale = [0, 1].map((axis) =>
    Math.max(...points.map((point) => Math.abs((axis === 0 ? point.x : point.y) - center[axis]))) || 1);
  const counts = snapshot.centroids.map(() => 0);
  const squaredDistances = snapshot.centroids.map(() => 0);
  points.forEach((point, index) => {
    const group = snapshot.assignments[index];
    const centroid = snapshot.centroids[group];
    if (!centroid) return;
    counts[group] += 1;
    squaredDistances[group] += ((point.x - centroid[0]) / scale[0]) ** 2
      + ((point.y - centroid[1]) / scale[1]) ** 2;
  });
  return counts.map((count, group) => ({
    group,
    count,
    rmsSpread: count ? Math.sqrt(squaredDistances[group] / count) : null,
  }));
}
