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

/**
 * Compute sorted distances to each point's (minPts − 1)-th nearest neighbor in scaled space.
 * The "elbow" in this curve helps pick a good DBSCAN neighborhood radius ε.
 */
export function computeKDistances(points: readonly Point[], minPts: number): number[] {
  const n = points.length;
  if (n < 2 || minPts < 2) return [];
  const k = Math.min(n - 1, minPts - 1);
  const meanX = points.reduce((s, p) => s + p.x, 0) / n;
  const meanY = points.reduce((s, p) => s + p.y, 0) / n;
  const scaleX = Math.max(...points.map((p) => Math.abs(p.x - meanX))) || 1;
  const scaleY = Math.max(...points.map((p) => Math.abs(p.y - meanY))) || 1;
  const scaled = points.map((p) => [(p.x - meanX) / scaleX, (p.y - meanY) / scaleY] as const);

  const kthDistances: number[] = [];
  for (let i = 0; i < n; i += 1) {
    const dists: number[] = [];
    for (let j = 0; j < n; j += 1) {
      if (i === j) continue;
      dists.push(Math.hypot(scaled[j][0] - scaled[i][0], scaled[j][1] - scaled[i][1]));
    }
    dists.sort((a, b) => a - b);
    kthDistances.push(dists[k - 1]);
  }
  return kthDistances.sort((a, b) => a - b);
}

/**
 * Estimate a good DBSCAN neighborhood radius ε from the sorted k-distance curve
 * using maximum distance below the secant line connecting first and last points,
 * snapped to the UI slider grid [0.10, 1.00] step 0.05.
 */
export function suggestDbscanEps(kDistances: readonly number[]): number | null {
  if (kDistances.length < 4) return null;
  const n = kDistances.length;
  const first = kDistances[0];
  const last = kDistances[n - 1];
  const spanY = last - first;
  if (spanY <= 1e-6) return null;

  let bestDist = -1;
  let bestVal = first;
  for (let i = 1; i < n - 1; i += 1) {
    const nx = i / (n - 1);
    const ny = (kDistances[i] - first) / spanY;
    // Distance below the diagonal y = x in normalized coordinates
    const dist = (nx - ny) / Math.SQRT2;
    if (dist > bestDist) {
      bestDist = dist;
      bestVal = kDistances[i];
    }
  }
  if (bestDist <= 0.03) return null;
  return Number((Math.round(Math.min(1, Math.max(0.1, bestVal)) * 20) / 20).toFixed(2));
}

export type DbscanClusterSummary = {
  clusterId: number;
  count: number;
  coreCount: number;
  borderCount: number;
  share: number;
  meanX: number;
  meanY: number;
};

/** Summarize membership, core/border counts, share, and mean center for each discovered DBSCAN cluster. */
export function summarizeDbscanClusters(
  points: readonly Point[],
  result: DbscanResult,
): DbscanClusterSummary[] {
  const total = points.length || 1;
  const rows: DbscanClusterSummary[] = Array.from({ length: result.clusterCount }, (_, id) => ({
    clusterId: id,
    count: 0,
    coreCount: 0,
    borderCount: 0,
    share: 0,
    meanX: 0,
    meanY: 0,
  }));
  for (let i = 0; i < points.length; i += 1) {
    const label = result.labels[i];
    if (label < 0 || label >= rows.length) continue;
    const row = rows[label];
    row.count += 1;
    if (result.roles[i] === "core") row.coreCount += 1;
    else if (result.roles[i] === "border") row.borderCount += 1;
    row.meanX += points[i].x;
    row.meanY += points[i].y;
  }
  for (const row of rows) {
    if (row.count > 0) {
      row.meanX /= row.count;
      row.meanY /= row.count;
      row.share = row.count / total;
    }
  }
  return rows;
}
