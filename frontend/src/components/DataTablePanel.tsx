import { useMemo, useState } from "react";
import { ArrowUpDown, ChevronDown, ChevronLeft, ChevronRight, Download, Search, X } from "lucide-react";
import { serializeCsv } from "../lib/export-utils";
import { computePageWindow } from "../lib/pagination";
import type { LabeledPoint, Point } from "../types";

type SortKey = "index" | "x" | "y" | "label";
const PAGE_SIZES = [10, 25, 50] as const;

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
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState<number>(25);

  const { allFiltered, matchCount } = useMemo(() => {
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
    return { allFiltered: filtered, matchCount: filtered.length };
  }, [points, sortKey, ascending, query, hasLabels]);

  const win = computePageWindow(matchCount, page, pageSize);
  const pageRows = allFiltered.slice(win.startIndex, win.endIndex);

  function exportFilteredCsv() {
    const headers = hasLabels ? ["row", xLabel, yLabel, "class"] : ["row", xLabel, yLabel];
    const csvRows = allFiltered.map((row) =>
      hasLabels ? [row.index + 1, row.x, row.y, row.label] : [row.index + 1, row.x, row.y],
    );
    const blob = new Blob([serializeCsv(headers, csvRows)], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = query.trim() ? "ml-lab-filtered-points.csv" : "ml-lab-dataset-points.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function toggleSort(next: SortKey) {
    setPage(1);
    if (sortKey === next) setAscending((prev) => !prev);
    else {
      setSortKey(next);
      setAscending(true);
    }
  }

  const isModified = query.trim().length > 0 || sortKey !== "index" || !ascending || page !== 1;
  const filteredRange = useMemo(() => {
    if (!query.trim() || allFiltered.length === 0) return null;
    const xs = allFiltered.map((r) => r.x);
    const ys = allFiltered.map((r) => r.y);
    return {
      minX: Math.min(...xs),
      maxX: Math.max(...xs),
      minY: Math.min(...ys),
      maxY: Math.max(...ys),
    };
  }, [query, allFiltered]);

  const ariaSortFor = (col: SortKey): "ascending" | "descending" | "none" =>
    sortKey === col ? (ascending ? "ascending" : "descending") : "none";

  return (
    <details className="histogram-details">
      <summary className="histogram-summary">
        <span>
          Inspect data points ({points.length})
        </span>
        <ChevronDown size={14} />
      </summary>
      <div className="table-filter-row">
        <div className="table-filter-wrap">
          <Search size={13} aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(event) => { setQuery(event.target.value); setPage(1); }}
            placeholder={hasLabels ? "Filter by #, X, Y, or class..." : "Filter by #, X, or Y..."}
            aria-label="Filter data table rows"
          />
          {query && (
            <button
              type="button"
              className="table-filter-clear"
              aria-label="Clear table filter"
              onClick={() => { setQuery(""); setPage(1); }}
            >
              <X size={13} />
            </button>
          )}
        </div>
        {query.trim() && (
          <span className="table-filter-count" aria-live="polite">
            {matchCount} match{matchCount === 1 ? "" : "es"}
          </span>
        )}
        {isModified && (
          <button
            type="button"
            className="inline-degree-btn"
            onClick={() => { setQuery(""); setSortKey("index"); setAscending(true); setPage(1); }}
          >
            Reset view
          </button>
        )}
        <button
          type="button"
          className="inline-degree-btn"
          disabled={matchCount === 0}
          onClick={exportFilteredCsv}
        >
          <Download size={12} aria-hidden="true" /> Export {query.trim() ? `filtered (${matchCount})` : "CSV"}
        </button>
      </div>
      {filteredRange && (
        <div className="convergence-strip" aria-label="Filtered subset range" style={{ marginBottom: 6 }}>
          <span className="class-balance-chip"><strong>{xLabel} range</strong><span>{fmt(filteredRange.minX)} – {fmt(filteredRange.maxX)}</span></span>
          <span className="class-balance-chip"><strong>{yLabel} range</strong><span>{fmt(filteredRange.minY)} – {fmt(filteredRange.maxY)}</span></span>
        </div>
      )}
      <div className="table-scroll">
        <table className="comparison-table" aria-label="Active dataset observations">
          <thead>
            <tr>
              <th scope="col" aria-sort={ariaSortFor("index")}>
                <button type="button" className="sort-btn" onClick={() => toggleSort("index")}>
                  # <ArrowUpDown size={11} />
                </button>
              </th>
              <th scope="col" aria-sort={ariaSortFor("x")}>
                <button type="button" className="sort-btn" onClick={() => toggleSort("x")}>
                  {xLabel} <ArrowUpDown size={11} />
                </button>
              </th>
              <th scope="col" aria-sort={ariaSortFor("y")}>
                <button type="button" className="sort-btn" onClick={() => toggleSort("y")}>
                  {yLabel} <ArrowUpDown size={11} />
                </button>
              </th>
              {hasLabels && (
                <th scope="col" aria-sort={ariaSortFor("label")}>
                  <button type="button" className="sort-btn" onClick={() => toggleSort("label")}>
                    Class <ArrowUpDown size={11} />
                  </button>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {pageRows.length === 0 ? (
              <tr>
                <td colSpan={hasLabels ? 4 : 3} className="table-empty-cell">
                  No rows match “{query.trim()}”.
                </td>
              </tr>
            ) : pageRows.map((row) => (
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
      {(win.totalPages > 1 || matchCount > 10) && (
        <div className="panel-head-row" style={{ marginTop: 8, alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <span className="table-filter-count" aria-live="polite">
            Showing {win.startIndex + 1}–{win.endIndex} of {win.totalItems}
          </span>
          <div className="quick-presets" role="group" aria-label="Rows per page">
            {PAGE_SIZES.map((size) => (
              <button
                key={size}
                type="button"
                aria-pressed={pageSize === size}
                className={pageSize === size ? "is-active" : ""}
                onClick={() => { setPageSize(size); setPage(1); }}
              >
                {size}/pg
              </button>
            ))}
          </div>
          {win.totalPages > 1 && (
            <div className="quick-presets" role="group" aria-label="Table pagination">
              <button
                type="button"
                disabled={win.page <= 1}
                aria-label="First page"
                onClick={() => setPage(1)}
              >
                First
              </button>
              <button
                type="button"
                disabled={win.page <= 1}
                aria-label="Previous page"
                onClick={() => setPage(win.page - 1)}
              >
                <ChevronLeft size={13} aria-hidden="true" /> Prev
              </button>
              <span className="table-filter-count">
                Page {win.page} / {win.totalPages}
              </span>
              <button
                type="button"
                disabled={win.page >= win.totalPages}
                aria-label="Next page"
                onClick={() => setPage(win.page + 1)}
              >
                Next <ChevronRight size={13} aria-hidden="true" />
              </button>
              <button
                type="button"
                disabled={win.page >= win.totalPages}
                aria-label="Last page"
                onClick={() => setPage(win.totalPages)}
              >
                Last
              </button>
            </div>
          )}
        </div>
      )}
    </details>
  );
}
