import { useMemo, useState } from "react";
import { ArrowUpDown, ChevronDown, Search, X } from "lucide-react";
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
  const [query, setQuery] = useState("");

  const { rows: sorted, matchCount } = useMemo(() => {
    const term = query.trim().toLowerCase();
    const indexed = points.map((pt, index) => ({
      index,
      x: pt.x,
      y: pt.y,
      label: "label" in pt ? pt.label : "",
    }));
    const filtered = term
      ? indexed.filter((row) =>
          String(row.index + 1).includes(term) ||
          fmt(row.x).toLowerCase().includes(term) ||
          String(row.x).toLowerCase().includes(term) ||
          fmt(row.y).toLowerCase().includes(term) ||
          String(row.y).toLowerCase().includes(term) ||
          (hasLabels && row.label.toLowerCase().includes(term)))
      : indexed;
    filtered.sort((a, b) => {
      let diff = 0;
      if (sortKey === "index") diff = a.index - b.index;
      else if (sortKey === "x") diff = a.x - b.x;
      else if (sortKey === "y") diff = a.y - b.y;
      else diff = a.label.localeCompare(b.label);
      return ascending ? diff : -diff;
    });
    return { rows: filtered.slice(0, 100), matchCount: filtered.length };
  }, [points, sortKey, ascending, query, hasLabels]);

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
      <div className="table-filter-row">
        <div className="table-filter-wrap">
          <Search size={13} aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={hasLabels ? "Filter by #, X, Y, or class..." : "Filter by #, X, or Y..."}
            aria-label="Filter data table rows"
          />
          {query && (
            <button
              type="button"
              className="table-filter-clear"
              aria-label="Clear table filter"
              onClick={() => setQuery("")}
            >
              <X size={13} />
            </button>
          )}
        </div>
        {query.trim() && (
          <span className="table-filter-count" aria-live="polite">
            {matchCount > 100 ? `first 100 of ${matchCount}` : `${matchCount} match${matchCount === 1 ? "" : "es"}`}
          </span>
        )}
      </div>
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
            {sorted.length === 0 ? (
              <tr>
                <td colSpan={hasLabels ? 4 : 3} className="table-empty-cell">
                  No rows match “{query.trim()}”.
                </td>
              </tr>
            ) : sorted.map((row) => (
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
