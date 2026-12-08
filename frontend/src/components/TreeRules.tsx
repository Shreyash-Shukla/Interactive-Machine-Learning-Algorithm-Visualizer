import { classificationColors } from "../lib/chartColors";
import type { TreeNode } from "../lib/decision-tree";

const formatValue = (value: number, digits = 3) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);

function TreeBranch({
  node,
  classes,
  xLabel,
  yLabel,
  branchLabel,
}: {
  node: TreeNode;
  classes: string[];
  xLabel: string;
  yLabel: string;
  branchLabel?: string;
}) {
  if (node.kind === "leaf") {
    const color = classificationColors[classes.indexOf(node.prediction) % classificationColors.length];
    const winningCount = node.counts.find((c) => c.label === node.prediction)?.count ?? 0;
    const purity = node.total > 0 ? Math.round((winningCount / node.total) * 100) : 0;
    return (
      <div className="tree-node tree-leaf">
        {branchLabel && <span className="tree-branch-tag">{branchLabel}</span>}
        <span className="tree-leaf-result">
          <i style={{ backgroundColor: color }} />
          <strong>{node.prediction}</strong>
          <small>
            {winningCount}/{node.total} ({purity}% · Gini {formatValue(node.impurity, 3)})
          </small>
        </span>
      </div>
    );
  }

  const featureName = node.feature === "x" ? xLabel : yLabel;
  const threshold = formatValue(node.threshold, 3);
  return (
    <div className="tree-node tree-split">
      <div className="tree-split-head">
        {branchLabel && <span className="tree-branch-tag">{branchLabel}</span>}
        <strong>
          Split on {featureName}
        </strong>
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
        />
        <TreeBranch
          node={node.right}
          classes={classes}
          xLabel={xLabel}
          yLabel={yLabel}
          branchLabel={`${featureName} > ${threshold}`}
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
}: {
  tree: TreeNode;
  classes: string[];
  xLabel: string;
  yLabel: string;
}) {
  return (
    <div className="tree-rules-wrap">
      <TreeBranch node={tree} classes={classes} xLabel={xLabel} yLabel={yLabel} />
    </div>
  );
}
