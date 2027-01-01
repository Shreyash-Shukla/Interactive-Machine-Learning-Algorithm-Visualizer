import type { LabeledPoint, Point } from "../types";

export type ClassCount = { label: string; count: number };

export type TreeLeafNode = {
  kind: "leaf";
  depth: number;
  prediction: string;
  counts: ClassCount[];
  total: number;
  impurity: number;
};

export type TreeSplitNode = {
  kind: "split";
  depth: number;
  feature: "x" | "y";
  threshold: number;
  giniGain: number;
  total: number;
  impurity: number;
  left: TreeNode;
  right: TreeNode;
};

export type TreeNode = TreeLeafNode | TreeSplitNode;

export type DecisionStep = {
  feature: "x" | "y";
  operator: "≤" | ">";
  threshold: number;
};

export type DecisionTreePrediction = {
  prediction: string;
  confidence: number;
  leafCounts: ClassCount[];
  total: number;
  path: DecisionStep[];
};

export type SplitSegment = {
  depth: number;
  feature: "x" | "y";
  threshold: number;
  coords: [[number, number], [number, number]];
};

function countClasses(points: LabeledPoint[], classOrder: string[]): ClassCount[] {
  const counts = new Map<string, number>();
  for (const point of points) {
    counts.set(point.label, (counts.get(point.label) ?? 0) + 1);
  }
  return classOrder
    .filter((label) => counts.has(label))
    .map((label) => ({ label, count: counts.get(label)! }));
}

export function giniImpurity(counts: ClassCount[], total: number): number {
  if (total <= 0) return 0;
  let sumSq = 0;
  for (const { count } of counts) {
    const share = count / total;
    sumSq += share * share;
  }
  return 1 - sumSq;
}

function majorityLabel(counts: ClassCount[]): string {
  let best = counts[0];
  for (const item of counts) {
    if (item.count > best.count) best = item;
  }
  return best.label;
}

function buildNode(
  points: LabeledPoint[],
  classOrder: string[],
  depth: number,
  maxDepth: number,
): TreeNode {
  const counts = countClasses(points, classOrder);
  const total = points.length;
  const impurity = giniImpurity(counts, total);
  const prediction = majorityLabel(counts);

  if (depth >= maxDepth || impurity <= 1e-12 || total < 2) {
    return { kind: "leaf", depth, prediction, counts, total, impurity };
  }

  let bestFeature: "x" | "y" | null = null;
  let bestThreshold = 0;
  let bestGain = 1e-12;
  let bestLeft: LabeledPoint[] = [];
  let bestRight: LabeledPoint[] = [];

  for (const feature of ["x", "y"] as const) {
    const uniqueValues = [...new Set(points.map((point) => point[feature]))].sort((a, b) => a - b);
    for (let i = 0; i < uniqueValues.length - 1; i += 1) {
      const threshold = (uniqueValues[i] + uniqueValues[i + 1]) / 2;
      const left = points.filter((point) => point[feature] <= threshold);
      const right = points.filter((point) => point[feature] > threshold);
      if (!left.length || !right.length) continue;
      const leftGini = giniImpurity(countClasses(left, classOrder), left.length);
      const rightGini = giniImpurity(countClasses(right, classOrder), right.length);
      const weightedGini = (left.length * leftGini + right.length * rightGini) / total;
      const gain = impurity - weightedGini;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = feature;
        bestThreshold = threshold;
        bestLeft = left;
        bestRight = right;
      }
    }
  }

  if (!bestFeature) {
    return { kind: "leaf", depth, prediction, counts, total, impurity };
  }

  return {
    kind: "split",
    depth,
    feature: bestFeature,
    threshold: bestThreshold,
    giniGain: bestGain,
    total,
    impurity,
    left: buildNode(bestLeft, classOrder, depth + 1, maxDepth),
    right: buildNode(bestRight, classOrder, depth + 1, maxDepth),
  };
}

/** Fit a CART Decision Tree classifier using Gini impurity up to maxDepth (1–4). */
export function fitDecisionTree(points: LabeledPoint[], maxDepth = 3): TreeNode {
  if (!Number.isInteger(maxDepth) || maxDepth < 1 || maxDepth > 4) {
    throw new Error("Choose a maximum tree depth between 1 and 4.");
  }
  if (
    points.length < 2 ||
    points.some(
      (point) =>
        !Number.isFinite(point.x) ||
        !Number.isFinite(point.y) ||
        Math.abs(point.x) > 1e12 ||
        Math.abs(point.y) > 1e12 ||
        !point.label,
    )
  ) {
    throw new Error("At least two valid labeled points are required.");
  }
  const classOrder = [...new Set(points.map((point) => point.label))];
  if (classOrder.length < 2 || classOrder.length > 8) {
    throw new Error("Choose data with two to eight classes.");
  }
  if (new Set(points.map((point) => `${point.x},${point.y}`)).size < 2) {
    throw new Error("Feature pairs must not all be identical.");
  }
  return buildNode(points, classOrder, 0, maxDepth);
}

/** Predict class label, leaf confidence, and decision path for a query point. */
export function predictDecisionTree(tree: TreeNode, query: Point): DecisionTreePrediction {
  if (![query.x, query.y].every((value) => Number.isFinite(value) && Math.abs(value) <= 1e12)) {
    throw new Error("Enter finite feature values within ±1e12.");
  }
  const path: DecisionStep[] = [];
  let node = tree;
  while (node.kind === "split") {
    const value = node.feature === "x" ? query.x : query.y;
    if (value <= node.threshold) {
      path.push({ feature: node.feature, operator: "≤", threshold: node.threshold });
      node = node.left;
    } else {
      path.push({ feature: node.feature, operator: ">", threshold: node.threshold });
      node = node.right;
    }
  }
  const winningCount = node.counts.find((item) => item.label === node.prediction)?.count ?? 0;
  return {
    prediction: node.prediction,
    confidence: node.total > 0 ? winningCount / node.total : 0,
    leafCounts: node.counts,
    total: node.total,
    path,
  };
}

/** Collect bounded orthogonal split segments for visualizing tree partitions on a 2D plot. */
export function treeSplitSegments(
  tree: TreeNode,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
): SplitSegment[] {
  const segments: SplitSegment[] = [];

  function walk(node: TreeNode, x0: number, x1: number, y0: number, y1: number) {
    if (node.kind === "leaf") return;
    if (node.feature === "x") {
      if (node.threshold >= x0 && node.threshold <= x1) {
        segments.push({
          depth: node.depth,
          feature: "x",
          threshold: node.threshold,
          coords: [[node.threshold, y0], [node.threshold, y1]],
        });
      }
      walk(node.left, x0, Math.min(x1, node.threshold), y0, y1);
      walk(node.right, Math.max(x0, node.threshold), x1, y0, y1);
    } else {
      if (node.threshold >= y0 && node.threshold <= y1) {
        segments.push({
          depth: node.depth,
          feature: "y",
          threshold: node.threshold,
          coords: [[x0, node.threshold], [x1, node.threshold]],
        });
      }
      walk(node.left, x0, x1, y0, Math.min(y1, node.threshold));
      walk(node.right, x0, x1, Math.max(y0, node.threshold), y1);
    }
  }

  walk(tree, minX, maxX, minY, maxY);
  return segments;
}

/** Count leaves and compute maximum achieved depth of a fitted tree. */
export function summarizeTree(tree: TreeNode): { leaves: number; splits: number; maxDepth: number } {
  if (tree.kind === "leaf") return { leaves: 1, splits: 0, maxDepth: tree.depth };
  const left = summarizeTree(tree.left);
  const right = summarizeTree(tree.right);
  return {
    leaves: left.leaves + right.leaves,
    splits: 1 + left.splits + right.splits,
    maxDepth: Math.max(left.maxDepth, right.maxDepth),
  };
}

/** Return the exact sequence of branch directions ("L" | "R") for a query point. */
export function traceTreePath(tree: TreeNode, query: Point): ("L" | "R")[] {
  const dirs: ("L" | "R")[] = [];
  let node = tree;
  while (node.kind === "split") {
    const value = node.feature === "x" ? query.x : query.y;
    if (value <= node.threshold) {
      dirs.push("L");
      node = node.left;
    } else {
      dirs.push("R");
      node = node.right;
    }
  }
  return dirs;
}

export type FeatureImportance = {
  x: number;
  y: number;
  xSplits: number;
  ySplits: number;
};

/** Compute normalized sample-weighted Gini importance for X and Y across all tree splits. */
export function featureImportance(tree: TreeNode): FeatureImportance {
  let xGain = 0;
  let yGain = 0;
  let xSplits = 0;
  let ySplits = 0;

  function walk(node: TreeNode) {
    if (node.kind === "leaf") return;
    const weighted = node.giniGain * node.total;
    if (node.feature === "x") {
      xGain += weighted;
      xSplits += 1;
    } else {
      yGain += weighted;
      ySplits += 1;
    }
    walk(node.left);
    walk(node.right);
  }

  walk(tree);
  const total = xGain + yGain;
  if (total <= 0) return { x: 0, y: 0, xSplits, ySplits };
  return { x: xGain / total, y: yGain / total, xSplits, ySplits };
}

/** Export every root-to-leaf decision path as readable IF ... THEN ... pseudocode lines. */
export function formatTreeRules(tree: TreeNode, xLabel: string, yLabel: string): string {
  const fmt = (v: number) =>
    new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(v);
  const rules: string[] = [];

  function walk(node: TreeNode, conditions: string[]) {
    if (node.kind === "leaf") {
      const win = node.counts.find((c) => c.label === node.prediction)?.count ?? 0;
      const pct = node.total > 0 ? Math.round((win / node.total) * 100) : 0;
      const prefix = conditions.length > 0 ? `IF ${conditions.join(" AND ")} THEN ` : "ALWAYS ";
      rules.push(`${prefix}${node.prediction} (${win}/${node.total}, ${pct}%)`);
      return;
    }
    const name = node.feature === "x" ? xLabel : yLabel;
    const thr = fmt(node.threshold);
    walk(node.left, [...conditions, `${name} ≤ ${thr}`]);
    walk(node.right, [...conditions, `${name} > ${thr}`]);
  }

  walk(tree, []);
  return rules.join("\n");
}

export type LeafPuritySummary = {
  pureLeaves: number;
  mixedLeaves: number;
  weightedGini: number;
};

/** Summarize how many leaves are pure vs mixed and compute sample-weighted leaf Gini. */
export function summarizeLeafPurity(tree: TreeNode): LeafPuritySummary {
  let pureLeaves = 0;
  let mixedLeaves = 0;
  let giniWeightedSum = 0;
  let totalPoints = 0;

  function walk(node: TreeNode) {
    if (node.kind === "leaf") {
      if (node.impurity <= 1e-12) pureLeaves += 1;
      else mixedLeaves += 1;
      giniWeightedSum += node.impurity * node.total;
      totalPoints += node.total;
      return;
    }
    walk(node.left);
    walk(node.right);
  }

  walk(tree);
  return {
    pureLeaves,
    mixedLeaves,
    weightedGini: totalPoints > 0 ? giniWeightedSum / totalPoints : 0,
  };
}

export type DepthLevelStats = {
  depth: number;
  splits: number;
  leaves: number;
};

/** Summarize how many split nodes and leaf nodes appear at each depth level (0..maxDepth). */
export function summarizeDepthProfile(tree: TreeNode): DepthLevelStats[] {
  const levels = new Map<number, DepthLevelStats>();
  function walk(node: TreeNode) {
    let entry = levels.get(node.depth);
    if (!entry) {
      entry = { depth: node.depth, splits: 0, leaves: 0 };
      levels.set(node.depth, entry);
    }
    if (node.kind === "leaf") {
      entry.leaves += 1;
      return;
    }
    entry.splits += 1;
    walk(node.left);
    walk(node.right);
  }
  walk(tree);
  return [...levels.values()].sort((a, b) => a.depth - b.depth);
}

export type LeafSummaryRow = {
  rule: string;
  depth: number;
  prediction: string;
  winningCount: number;
  total: number;
  purity: number;
  impurity: number;
};

/** Collect every terminal leaf with its full condition rule, purity, and Gini impurity. */
export function collectTreeLeaves(
  tree: TreeNode,
  xLabel: string,
  yLabel: string,
): LeafSummaryRow[] {
  const fmt = (v: number) =>
    new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(v);
  const rows: LeafSummaryRow[] = [];

  function walk(node: TreeNode, conditions: string[]) {
    if (node.kind === "leaf") {
      const winningCount = node.counts.find((c) => c.label === node.prediction)?.count ?? 0;
      rows.push({
        rule: conditions.length ? conditions.join(" AND ") : "All points",
        depth: node.depth,
        prediction: node.prediction,
        winningCount,
        total: node.total,
        purity: node.total > 0 ? winningCount / node.total : 0,
        impurity: node.impurity,
      });
      return;
    }
    const name = node.feature === "x" ? xLabel : yLabel;
    const thr = fmt(node.threshold);
    walk(node.left, [...conditions, `${name} ≤ ${thr}`]);
    walk(node.right, [...conditions, `${name} > ${thr}`]);
  }

  walk(tree, []);
  return rows;
}
