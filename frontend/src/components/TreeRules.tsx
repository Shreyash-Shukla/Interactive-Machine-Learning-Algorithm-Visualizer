import { classificationColors } from "../lib/chartColors";
import type { TreeNode } from "../lib/decision-tree";

const formatValue = (value: number, digits = 3) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);

function findMaxGainPath(node: TreeNode, nodePath = "root"): { path: string; gain: number } | null {
  if (node.kind === "leaf") return null;
  let best = { path: nodePath, gain: node.giniGain };
  const left = findMaxGainPath(node.left, `${nodePath}-L`);
  if (left && left.gain > best.gain) best = left;
  const right = findMaxGainPath(node.right, `${nodePath}-R`);
  if (right && right.gain > best.gain) best = right;
  return best;
}

function TreeBranch({
  node,
  classes,
  xLabel,
  yLabel,
  branchLabel,
  nodePath,
  activePathKey,
  topGainPath,
}: {
  node: TreeNode;
  classes: string[];
  xLabel: string;
  yLabel: string;
  branchLabel?: string;
  nodePath: string;
  activePathKey: string | null;
  topGainPath: string | null;
}) {
  const isOnActivePath =
    activePathKey !== null &&
    (activePathKey === nodePath || activePathKey.startsWith(`${nodePath}-`));

  if (node.kind === "leaf") {
    const color = classificationColors[classes.indexOf(node.prediction) % classificationColors.length];
    const winningCount = node.counts.find((c) => c.label === node.prediction)?.count ?? 0;
    const purity = node.total > 0 ? Math.round((winningCount / node.total) * 100) : 0;
    const isMatchedLeaf = activePathKey === nodePath;
    return (
      <div className={`tree-node tree-leaf${isMatchedLeaf ? " is-active-leaf" : ""}`}>
        {branchLabel && <span className={`tree-branch-tag${isOnActivePath ? " is-active" : ""}`}>{branchLabel}</span>}
        <span className="tree-leaf-result">
          <i style={{ backgroundColor: color }} />
          <strong>{node.prediction}</strong>
          <small>
            {winningCount}/{node.total} ({purity}% · Gini {formatValue(node.impurity, 3)})
          </small>
          {isMatchedLeaf && <span className="closest-badge">Match</span>}
        </span>
      </div>
    );
  }

  const featureName = node.feature === "x" ? xLabel : yLabel;
  const threshold = formatValue(node.threshold, 3);
  return (
    <div className="tree-node tree-split">
      <div className={`tree-split-head${isOnActivePath ? " is-active-split" : ""}`}>
        {branchLabel && <span className={`tree-branch-tag${isOnActivePath ? " is-active" : ""}`}>{branchLabel}</span>}
        <strong>
          Split on {featureName}
        </strong>
        {topGainPath === nodePath && <span className="closest-badge">Top gain</span>}
        <small>
          Gini {formatValue(node.impurity, 3)} → gain {formatValue(node.giniGain, 3)} · {node.total} pts
        </small>
      </div>
      <div className="tree-children">
        <TreeBranch
          node={node.left}
          classes={classes}
          xLabel={xLabel}
          yLabel={yLabel}
          branchLabel={`${featureName} ≤ ${threshold}`}
          nodePath={`${nodePath}-L`}
          activePathKey={activePathKey}
          topGainPath={topGainPath}
        />
        <TreeBranch
          node={node.right}
          classes={classes}
          xLabel={xLabel}
          yLabel={yLabel}
          branchLabel={`${featureName} > ${threshold}`}
          nodePath={`${nodePath}-R`}
          activePathKey={activePathKey}
          topGainPath={topGainPath}
        />
      </div>
    </div>
  );
}

export function TreeRules({
  tree,
  classes,
  xLabel,
  yLabel,
  activeDirections,
}: {
  tree: TreeNode;
  classes: string[];
  xLabel: string;
  yLabel: string;
  activeDirections?: ("L" | "R")[];
}) {
  const activePathKey = activeDirections ? ["root", ...activeDirections].join("-") : null;
  const topGainPath = tree.kind === "split" ? findMaxGainPath(tree)?.path ?? null : null;
  return (
    <div className="tree-rules-wrap">
      <TreeBranch
        node={tree}
        classes={classes}
        xLabel={xLabel}
        yLabel={yLabel}
        nodePath="root"
        activePathKey={activePathKey}
        topGainPath={topGainPath}
      />
    </div>
  );
}
