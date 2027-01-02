import type { ClusterSnapshot, Point } from "../types";

export type ClusterStats = { group: number; count: number; rmsSpread: number | null };

export type SilhouetteSample = { group: number; score: number };

export type SilhouetteSummary = {
  mean: number;
  perCluster: (number | null)[];
  label: string;
  samples: SilhouetteSample[];
};

const MAX_SILHOUETTE_POINTS = 300;

function computeAxisScales(points: Point[]): [number, number] {
  const center = [0, 1].map((axis) =>
    points.reduce((sum, point) => sum + (axis === 0 ? point.x : point.y), 0) / points.length);
  return [0, 1].map((axis) =>
    Math.max(...points.map((point) => Math.abs((axis === 0 ? point.x : point.y) - center[axis]))) || 1) as [number, number];
}

export function summarizeClusters(points: Point[], snapshot: ClusterSnapshot): ClusterStats[] {
  const scale = computeAxisScales(points);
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

/** Scaled Euclidean displacement of each centroid from the initial snapshot to the current snapshot. */
export function computeCentroidDrifts(
  points: Point[],
  initial: Pick<ClusterSnapshot, "centroids">,
  current: Pick<ClusterSnapshot, "centroids">,
): (number | null)[] {
  if (!points.length) return current.centroids.map(() => null);
  const scale = computeAxisScales(points);
  return current.centroids.map((centroid, group) => {
    const start = initial.centroids[group];
    if (!start) return null;
    return Math.hypot((centroid[0] - start[0]) / scale[0], (centroid[1] - start[1]) / scale[1]);
  });
}

export function describeSilhouette(score: number): string {
  if (score >= 0.7) return "Strong separation";
  if (score >= 0.5) return "Reasonable structure";
  if (score >= 0.25) return "Weak separation";
  return "Overlapping clusters";
}

/**
 * Compute mean and per-cluster silhouette scores in scaled Euclidean space.
 * Returns null for fewer than 2 active clusters or datasets larger than 300 points.
 */
export function computeSilhouette(points: Point[], snapshot: ClusterSnapshot): SilhouetteSummary | null {
  if (points.length < 3 || points.length > MAX_SILHOUETTE_POINTS) return null;
  if (snapshot.assignments.length !== points.length) return null;

  const k = snapshot.centroids.length;
  const members: number[][] = Array.from({ length: k }, () => []);
  snapshot.assignments.forEach((group, idx) => {
    if (group >= 0 && group < k) members[group].push(idx);
  });
  const activeGroups = members.filter((list) => list.length > 0).length;
  if (activeGroups < 2) return null;

  const scale = computeAxisScales(points);
  const scaled = points.map((p) => [p.x / scale[0], p.y / scale[1]] as const);
  const dist = (i: number, j: number) =>
    Math.hypot(scaled[i][0] - scaled[j][0], scaled[i][1] - scaled[j][1]);

  const clusterSums = Array.from({ length: k }, () => 0);
  const clusterCounts = Array.from({ length: k }, () => 0);
  const samples: SilhouetteSample[] = [];
  let totalScore = 0;

  for (let i = 0; i < points.length; i += 1) {
    const ownGroup = snapshot.assignments[i];
    const ownMembers = members[ownGroup];
    let score = 0;

    if (ownMembers.length > 1) {
      let intraSum = 0;
      for (const j of ownMembers) {
        if (j !== i) intraSum += dist(i, j);
      }
      const a = intraSum / (ownMembers.length - 1);

      let b = Infinity;
      for (let g = 0; g < k; g += 1) {
        if (g === ownGroup || members[g].length === 0) continue;
        let interSum = 0;
        for (const j of members[g]) interSum += dist(i, j);
        const avg = interSum / members[g].length;
        if (avg < b) b = avg;
      }

      const denom = Math.max(a, b);
      score = denom > 0 && Number.isFinite(b) ? (b - a) / denom : 0;
    }

    totalScore += score;
    clusterSums[ownGroup] += score;
    clusterCounts[ownGroup] += 1;
    samples.push({ group: ownGroup, score });
  }

  samples.sort((a, b) => a.group - b.group || b.score - a.score);
  const mean = totalScore / points.length;
  return {
    mean,
    perCluster: clusterCounts.map((count, g) => (count > 0 ? clusterSums[g] / count : null)),
    label: describeSilhouette(mean),
    samples,
  };
}

export type CentroidPairMatrix = {
  matrix: number[][];
  closestPair: { a: number; b: number; distance: number } | null;
};

/** Compute pairwise scaled Euclidean distances between K-Means cluster centers. */
export function kmeansCentroidMatrix(
  points: Point[],
  centroids: readonly [number, number][],
): CentroidPairMatrix | null {
  if (!points.length || centroids.length < 2) return null;
  const scale = computeAxisScales(points);
  const matrix = centroids.map((a) =>
    centroids.map((b) => Math.hypot((a[0] - b[0]) / scale[0], (a[1] - b[1]) / scale[1])),
  );
  let closestPair: CentroidPairMatrix["closestPair"] = null;
  for (let i = 0; i < centroids.length; i += 1) {
    for (let j = i + 1; j < centroids.length; j += 1) {
      const distance = matrix[i][j];
      if (!closestPair || distance < closestPair.distance) {
        closestPair = { a: i, b: j, distance };
      }
    }
  }
  return { matrix, closestPair };
}

export type VarianceBreakdown = {
  tss: number;
  wcss: number;
  bss: number;
  explainedRatio: number | null;
};

/**
 * Compute Total Sum of Squares (TSS), Within-Cluster Sum of Squares (WCSS),
 * Between-Cluster Sum of Squares (BSS = TSS - WCSS), and explained variance (BSS / TSS)
 * in the same scaled coordinate space used by K-Means spread diagnostics.
 */
export function kmeansVarianceBreakdown(
  points: Point[],
  snapshot: Pick<ClusterSnapshot, "centroids" | "assignments">,
): VarianceBreakdown | null {
  if (!points.length || snapshot.assignments.length !== points.length) return null;
  const scale = computeAxisScales(points);
  const meanX = points.reduce((s, p) => s + p.x, 0) / points.length;
  const meanY = points.reduce((s, p) => s + p.y, 0) / points.length;
  let tss = 0;
  let wcss = 0;
  for (let i = 0; i < points.length; i += 1) {
    const p = points[i];
    tss += ((p.x - meanX) / scale[0]) ** 2 + ((p.y - meanY) / scale[1]) ** 2;
    const c = snapshot.centroids[snapshot.assignments[i]];
    if (c) {
      wcss += ((p.x - c[0]) / scale[0]) ** 2 + ((p.y - c[1]) / scale[1]) ** 2;
    }
  }
  const bss = Math.max(0, tss - wcss);
  const explainedRatio = tss > 0 ? Math.max(0, Math.min(1, bss / tss)) : null;
  return { tss, wcss, bss, explainedRatio };
}
