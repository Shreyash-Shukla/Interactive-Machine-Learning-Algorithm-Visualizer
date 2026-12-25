import type { Point } from "../types";

export type DbscanRole = "core" | "border" | "noise";

export type DbscanResult = {
  eps: number;
  minPts: number;
  labels: number[]; // -1 = noise, 0..clusterCount-1 = cluster id
  roles: DbscanRole[];
  clusterCount: number;
  coreCount: number;
  borderCount: number;
  noiseCount: number;
  clusterSizes: number[];
};

/**
 * Deterministic from-scratch DBSCAN clustering in max-abs scaled 2D space
 * (matching K-Means axis scaling so ε is unit-independent across datasets).
 */
export function runDbscan(points: readonly Point[], eps = 0.35, minPts = 3): DbscanResult {
  const n = points.length;
  if (n === 0) {
    return {
      eps,
      minPts,
      labels: [],
      roles: [],
      clusterCount: 0,
      coreCount: 0,
      borderCount: 0,
      noiseCount: 0,
      clusterSizes: [],
    };
  }
  const meanX = points.reduce((s, p) => s + p.x, 0) / n;
  const meanY = points.reduce((s, p) => s + p.y, 0) / n;
  const scaleX = Math.max(...points.map((p) => Math.abs(p.x - meanX))) || 1;
  const scaleY = Math.max(...points.map((p) => Math.abs(p.y - meanY))) || 1;
  const scaled = points.map((p) => [(p.x - meanX) / scaleX, (p.y - meanY) / scaleY] as const);

  const epsSq = eps * eps;
  const regionQuery = (idx: number): number[] => {
    const out: number[] = [];
    const [sx, sy] = scaled[idx];
    for (let j = 0; j < n; j += 1) {
      const dx = scaled[j][0] - sx;
      const dy = scaled[j][1] - sy;
      if (dx * dx + dy * dy <= epsSq) out.push(j);
    }
    return out;
  };

  const neighbors: number[][] = Array.from({ length: n }, (_, i) => regionQuery(i));
  const isCore = neighbors.map((list) => list.length >= minPts);
  const labels = Array.from({ length: n }, () => -1);
  const visited = Array.from({ length: n }, () => false);
  let clusterCount = 0;

  for (let i = 0; i < n; i += 1) {
    if (visited[i]) continue;
    visited[i] = true;
    if (!isCore[i]) continue;

    const clusterId = clusterCount;
    clusterCount += 1;
    labels[i] = clusterId;
    const queue = [...neighbors[i]];
    let head = 0;
    while (head < queue.length) {
      const next = queue[head];
      head += 1;
      if (!visited[next]) {
        visited[next] = true;
        if (isCore[next]) {
          for (const nb of neighbors[next]) queue.push(nb);
        }
      }
      if (labels[next] === -1) labels[next] = clusterId;
    }
  }

  const roles: DbscanRole[] = labels.map((label, i) =>
    label === -1 ? "noise" : isCore[i] ? "core" : "border",
  );
  const clusterSizes = Array.from({ length: clusterCount }, () => 0);
  let coreCount = 0;
  let borderCount = 0;
  let noiseCount = 0;
  for (let i = 0; i < n; i += 1) {
    if (roles[i] === "core") coreCount += 1;
    else if (roles[i] === "border") borderCount += 1;
    else noiseCount += 1;
    if (labels[i] >= 0) clusterSizes[labels[i]] += 1;
  }

  return {
    eps,
    minPts,
    labels,
    roles,
    clusterCount,
    coreCount,
    borderCount,
    noiseCount,
    clusterSizes,
  };
}
