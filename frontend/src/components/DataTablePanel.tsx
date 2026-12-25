import { useMemo, useState } from "react";
import { ArrowUpDown, ChevronDown } from "lucide-react";
import type { LabeledPoint, Point } from "../types";

type SortKey = "index" | "x" | "y" | "label";

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 }).format(value);

export function DataTablePanel({
  points,
  xLabel,
  yLabel,
  hasLabels,
}: {
  points: readonly (Point | LabeledPoint)[];
  xLabel: string;
  yLabel: string;
  hasLabels: boolean;
}) {
  const [sortKey, setSortKey] = useState<SortKey>("index");
  const [ascending, setAscending] = useState(true);

  const sorted = useMemo(() => {
    const indexed = points.map((pt, index) => ({
      index,
      x: pt.x,
      y: pt.y,
      label: "label" in pt ? pt.label : "",
    }));
    indexed.sort((a, b) => {
      let diff = 0;
      if (sortKey === "index") diff = a.index - b.index;
      else if (sortKey === "x") diff = a.x - b.x;
      else if (sortKey === "y") diff = a.y - b.y;
      else diff = a.label.localeCompare(b.label);
      return ascending ? diff : -diff;
    });
    return indexed.slice(0, 100);
  }, [points, sortKey, ascending]);

  function toggleSort(next: SortKey) {
    if (sortKey === next) setAscending((prev) => !prev);
    else {
      setSortKey(next);
      setAscending(true);
    }
  }

  return (
    <details className="histogram-details">
      <summary className="histogram-summary">
        <span>
          Inspect data points ({points.length > 100 ? `first 100 of ${points.length}` : points.length})
        </span>
        <ChevronDown size={14} />
      </summary>
      <div className="table-scroll">
        <table className="comparison-table" aria-label="Active dataset observations">
          <thead>
            <tr>
              <th scope="col">
                <button type="button" className="sort-btn" onClick={() => toggleSort("index")}>
                  # <ArrowUpDown size={11} />
                </button>
              </th>
              <th scope="col">
                <button type="button" className="sort-btn" onClick={() => toggleSort("x")}>
                  {xLabel} <ArrowUpDown size={11} />
                </button>
              </th>
              <th scope="col">
                <button type="button" className="sort-btn" onClick={() => toggleSort("y")}>
                  {yLabel} <ArrowUpDown size={11} />
                </button>
              </th>
              {hasLabels && (
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleSort("label")}>
                    Class <ArrowUpDown size={11} />
                  </button>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {sorted.map((row) => (
              <tr key={row.index}>
                <th scope="row">{row.index + 1}</th>
                <td>{fmt(row.x)}</td>
                <td>{fmt(row.y)}</td>
                {hasLabels && <td>{row.label}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
