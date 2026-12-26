import { useCallback, useRef, useState, type MouseEvent } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart, ScatterChart, LineChart, CustomChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { CustomSeriesRenderItem, EChartsOption } from "echarts";
import { RotateCcw } from "lucide-react";
import type { Point, Snapshot } from "../types";
import { residualSegments, residualsFor } from "../lib/residuals";
import { computeHistogram } from "../lib/dataset-stats";
import { nearestSnapshotIndex } from "../lib/chart-query";
import type { OlsLine } from "../lib/ols";
import { useChartPalette } from "./ThemeContext";
import type { ChartPalette } from "../lib/theme";

const axisStyle = (palette: ChartPalette) => ({
  axisLine: { lineStyle: { color: palette.axisLine } },
  axisTick: { show: false },
  axisLabel: { color: palette.axisLabel, fontSize: 11 },
  splitLine: { lineStyle: { color: palette.splitLine } },
});
const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 2,
    notation: Math.abs(value) >= 100000 ? "compact" : "standard",
  }).format(value);
const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );
echarts.use([
  BarChart,
  ScatterChart,
  LineChart,
  CustomChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  CanvasRenderer,
]);

export function RegressionChart({
  points,
  snapshot,
  xLabel,
  yLabel,
  showResiduals = false,
  showErrorBand = false,
  olsReference = null,
  outliers = [],
}: {
  points: Point[];
  snapshot: Snapshot | null;
  xLabel: string;
  yLabel: string;
  showResiduals?: boolean;
  showErrorBand?: boolean;
  olsReference?: OlsLine | null;
  outliers?: Point[];
}) {
  const ref = useRef<ReactEChartsCore>(null);
  const palette = useChartPalette();
  const axis = axisStyle(palette);
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const xPad = (maxX - minX || 1) * 0.1;
  const ends: [number, number][] = snapshot
    ? [
        [minX - xPad, snapshot.slope * (minX - xPad) + snapshot.intercept],
        [maxX + xPad, snapshot.slope * (maxX + xPad) + snapshot.intercept],
      ]
    : [];
  const olsEnds: [number, number][] = olsReference
    ? [
        [minX - xPad, olsReference.slope * (minX - xPad) + olsReference.intercept],
        [maxX + xPad, olsReference.slope * (maxX + xPad) + olsReference.intercept],
      ]
    : [];
  const visibleY = [...ys, ...ends.map((point) => point[1]), ...olsEnds.map((point) => point[1])];
  const minY = Math.min(...visibleY);
  const maxY = Math.max(...visibleY);
  const yPad = (maxY - minY || 1) * 0.12;
  const residualData = snapshot && showResiduals ? residualSegments(points, snapshot) : [];
  const rmse = snapshot ? Math.sqrt(Math.max(0, snapshot.mse)) : 0;
  const bandData = snapshot && showErrorBand && ends.length === 2
    ? [[ends[0][0], ends[0][1], ends[1][0], ends[1][1], rmse]]
    : [];
  const renderBand: CustomSeriesRenderItem = (_params, api) => {
    const x1 = Number(api.value(0));
    const y1 = Number(api.value(1));
    const x2 = Number(api.value(2));
    const y2 = Number(api.value(3));
    const err = Number(api.value(4));
    const p1Top = api.coord([x1, y1 + err]);
    const p2Top = api.coord([x2, y2 + err]);
    const p2Bot = api.coord([x2, y2 - err]);
    const p1Bot = api.coord([x1, y1 - err]);
    return {
      type: "polygon",
      shape: { points: [p1Top, p2Top, p2Bot, p1Bot] },
      style: {
        fill: palette.primaryLine,
        opacity: 0.12,
      },
    };
  };
  const renderResidual: CustomSeriesRenderItem = (_params, api) => {
    const x = Number(api.value(0));
    const yActual = Number(api.value(1));
    const yPredicted = Number(api.value(2));
    const start = api.coord([x, yActual]);
    const end = api.coord([x, yPredicted]);
    return {
      type: "line",
      shape: { x1: start[0], y1: start[1], x2: end[0], y2: end[1] },
      style: {
        stroke: "#e58d82",
        lineWidth: 1.5,
        lineDash: [3, 3],
        opacity: points.length > 250 ? 0.32 : 0.72,
      },
    };
  };
  const option: EChartsOption = {
    animationDuration: reduceMotion ? 0 : 250,
    animationDurationUpdate: reduceMotion ? 0 : 150,
    backgroundColor: "transparent",
    legend: {
      top: 2,
      left: 8,
      textStyle: { color: palette.legendText, fontSize: 12 },
      itemWidth: 13,
      itemHeight: 8,
      data: [
        "Data points",
        ...(snapshot ? ["Regression line"] : []),
        ...(snapshot && showErrorBand ? ["±1 RMSE band"] : []),
        ...(snapshot && showResiduals ? ["Residuals"] : []),
        ...(olsReference ? ["OLS optimum"] : []),
        ...(outliers.length ? ["Tukey outliers"] : []),
      ],
    },
    grid: { left: 65, right: 26, top: 43, bottom: 55, containLabel: false },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const p = params as { seriesName: string; value: [number, number] };
        const base = `${escapeHtml(p.seriesName)}<br/>${escapeHtml(xLabel)}: <b>${fmt(p.value[0])}</b><br/>${escapeHtml(yLabel)}: <b>${fmt(p.value[1])}</b>`;
        if (snapshot && p.seriesName === "Data points") {
          const pred = snapshot.slope * p.value[0] + snapshot.intercept;
          const err = p.value[1] - pred;
          return `${base}<br/>Predicted: <b>${fmt(pred)}</b><br/>Residual: <b>${err > 0 ? "+" : ""}${fmt(err)}</b>`;
        }
        return base;
      },
    },
    xAxis: {
      type: "value",
      name: xLabel,
      nameLocation: "middle",
      nameGap: 36,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minX - xPad,
      max: maxX + xPad,
      ...axis,
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      name: yLabel,
      nameLocation: "middle",
      nameGap: 51,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minY - yPad,
      max: maxY + yPad,
      ...axis,
    },
    dataZoom: [{ type: "inside", xAxisIndex: 0, filterMode: "none" }],
    series: [
      ...(snapshot && showErrorBand
        ? [
            {
              name: "±1 RMSE band",
              type: "custom" as const,
              silent: true,
              clip: true,
              animation: false,
              itemStyle: { color: palette.primaryLine, opacity: 0.25 },
              data: bandData,
              renderItem: renderBand,
              z: 0,
            },
          ]
        : []),
      ...(snapshot && showResiduals
        ? [
            {
              name: "Residuals",
              type: "custom" as const,
              silent: true,
              clip: true,
              animation: false,
              itemStyle: { color: "#e58d82" },
              data: residualData,
              renderItem: renderResidual,
              z: 1,
            },
          ]
        : []),
      {
        name: "Data points",
        type: "scatter",
        data: points.map((point) => [point.x, point.y]),
        symbolSize: 9,
        itemStyle: {
          color: palette.dataPoint,
          opacity: 0.86,
        },
        emphasis: { scale: 1.5 },
        z: 2,
      },
      ...(outliers.length
        ? [
            {
              name: "Tukey outliers",
              type: "scatter" as const,
              data: outliers.map((point) => [point.x, point.y]),
              symbolSize: 18,
              itemStyle: {
                color: "transparent",
                borderColor: "#d69e2e",
                borderWidth: 2.2,
              },
              z: 4,
            },
          ]
        : []),
      ...(olsReference
        ? [
            {
              name: "OLS optimum",
              type: "line" as const,
              data: olsEnds,
              showSymbol: false,
              smooth: false,
              lineStyle: {
                color: "#80baa7",
                width: 1.8,
                type: "dashed" as const,
              },
              z: 2,
            },
          ]
        : []),
      ...(snapshot
        ? [
            {
              name: "Regression line",
              type: "line" as const,
              data: ends,
              showSymbol: false,
              smooth: false,
              lineStyle: {
                color: palette.primaryLine,
                width: 2.5,
              },
              z: 3,
            },
          ]
        : []),
    ],
  };
  return (
    <div className="chart-wrap" role="group" aria-label={`Regression plot with ${points.length} points. ${snapshot ? `Epoch ${snapshot.epoch}: slope ${fmt(snapshot.slope)}, intercept ${fmt(snapshot.intercept)}.` : "No model loaded."}`}>
      <button
        className="chart-reset"
        type="button"
        title="Reset graph zoom"
        aria-label="Reset graph zoom"
        onClick={() =>
          ref.current
            ?.getEchartsInstance()
            .dispatchAction({ type: "dataZoom", start: 0, end: 100 })
        }
      >
        <RotateCcw size={14} /> Reset view
      </button>
      <ReactEChartsCore
        echarts={echarts}
        ref={ref}
        option={option}
        notMerge={false}
        lazyUpdate
        style={{ height: "100%", width: "100%" }}
      />
    </div>
  );
}

export function ResidualChart({ points, snapshot, xLabel, customResiduals }: {
  points: Point[];
  snapshot: Snapshot | null;
  xLabel: string;
  customResiduals?: { x: number; actual: number; predicted: number; error: number }[];
}) {
  const [viewMode, setViewMode] = useState<"scatter" | "histogram">("scatter");
  const palette = useChartPalette();
  const axis = axisStyle(palette);
  const residuals = customResiduals ?? (snapshot ? residualsFor(points, snapshot) : []);
  const rmse = residuals.length
    ? Math.sqrt(residuals.reduce((acc, r) => acc + r.error * r.error, 0) / residuals.length)
    : 0;
  const minX = Math.min(...points.map(({ x }) => x));
  const maxX = Math.max(...points.map(({ x }) => x));
  const xPad = (maxX - minX || 1) * 0.1;
  const maxError = Math.max(1e-9, ...residuals.map(({ error }) => Math.abs(error)));
  const scatterOption: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 65, right: 26, top: 18, bottom: 49 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const item = params as { dataIndex: number; seriesName: string };
        if (item.seriesName !== "Residual") return "Zero error";
        const residual = residuals[item.dataIndex];
        const zRatio = rmse > 0 ? `<br/>Relative to RMSE: <b>${residual.error >= 0 ? "+" : ""}${fmt(residual.error / rmse)}×</b>` : "";
        return `${escapeHtml(xLabel)}: <b>${fmt(residual.x)}</b><br/>Actual: <b>${fmt(residual.actual)}</b><br/>Predicted: <b>${fmt(residual.predicted)}</b><br/>Residual: <b>${residual.error > 0 ? "+" : ""}${fmt(residual.error)}</b>${zRatio}`;
      },
    },
    xAxis: {
      type: "value", name: xLabel, nameLocation: "middle", nameGap: 34,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minX - xPad, max: maxX + xPad,
      ...axis, splitLine: { show: false },
    },
    yAxis: {
      type: "value", name: "Actual − predicted", nameLocation: "middle", nameGap: 50,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: -maxError * 1.15, max: maxError * 1.15,
      ...axis,
    },
    series: [
      { name: "Zero error", type: "line", data: [[minX - xPad, 0], [maxX + xPad, 0]],
        showSymbol: false, lineStyle: { color: palette.axisLabel, width: 1, type: "dashed" }, silent: true },
      { name: "Residual", type: "scatter", data: residuals.map(({ x, error }) => ({
          value: [x, error],
          itemStyle: { color: error >= 0 ? palette.primaryLine : "#e58d82", opacity: 0.88 },
        })),
        symbolSize: 8 },
    ],
  };
  const errorBins = computeHistogram(residuals.map((r) => r.error));
  const totalErrors = residuals.length || 1;
  const histogramOption: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 50, right: 20, top: 18, bottom: 49 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const bin = errorBins[items[0].dataIndex];
        return `Error: <b>${fmt(bin.start)} – ${fmt(bin.end)}</b><br/>Count: <b>${bin.count}</b> (${fmt((bin.count / totalErrors) * 100)}%)`;
      },
    },
    xAxis: {
      type: "category",
      name: "Residual error (actual − predicted)",
      nameLocation: "middle",
      nameGap: 34,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      data: errorBins.map((b) => fmt((b.start + b.end) / 2)),
      ...axis,
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      name: "Count",
      nameLocation: "middle",
      nameGap: 34,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      minInterval: 1,
      ...axis,
    },
    series: [
      {
        name: "Count",
        type: "bar",
        barCategoryGap: "12%",
        data: errorBins.map((b) => ({
          value: b.count,
          itemStyle: {
            color: (b.start + b.end) / 2 >= 0 ? palette.primaryLine : "#e58d82",
            opacity: 0.85,
            borderRadius: [2, 2, 0, 0],
          },
        })),
      },
    ],
  };
  return <div role="group" aria-label={`Residual ${viewMode === "scatter" ? "plot" : "distribution histogram"} for ${points.length} points${snapshot ? ` at epoch ${snapshot.epoch}` : ""}.`}>
    <div className="panel-head-row" style={{ marginBottom: 4, justifyContent: "flex-end" }}>
      <div className="segmented-toggle" role="group" aria-label="Residual chart view">
        <button type="button" aria-pressed={viewMode === "scatter"} className={viewMode === "scatter" ? "is-active" : ""} onClick={() => setViewMode("scatter")}>Scatter</button>
        <button type="button" aria-pressed={viewMode === "histogram"} className={viewMode === "histogram" ? "is-active" : ""} onClick={() => setViewMode("histogram")}>Distribution</button>
      </div>
    </div>
    <ReactEChartsCore echarts={echarts} option={viewMode === "scatter" ? scatterOption : histogramOption} notMerge style={{ height: 205, width: "100%" }} />
    <p className="chart-hint">
      {viewMode === "scatter"
        ? "Blue = above fitted line (actual > predicted) · coral = below fitted line (actual < predicted)."
        : `Distribution of ${residuals.length} residual errors across ${errorBins.length} bins · bell-shaped & centered near 0 suggests random noise.`}
    </p>
  </div>;
}

export function LossChart({
  snapshots,
  current,
  comparisonSnapshots,
  stepLabel = "Epoch",
  valueLabel = "MSE",
  logScale = false,
  markerEpoch = null,
  markerLabel = "95% gain",
  onSelectIndex,
}: {
  snapshots: { epoch: number; loss: number }[];
  current: { epoch: number; loss: number } | null;
  comparisonSnapshots?: { epoch: number; loss: number }[];
  stepLabel?: string;
  valueLabel?: string;
  logScale?: boolean;
  markerEpoch?: number | null;
  markerLabel?: string;
  onSelectIndex?: (index: number) => void;
}) {
  const ref = useRef<ReactEChartsCore>(null);
  const palette = useChartPalette();
  const axis = axisStyle(palette);
  const handleClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!onSelectIndex || snapshots.length === 0) return;
      const chart = ref.current?.getEchartsInstance();
      if (!chart) return;
      const rect = chart.getDom().getBoundingClientRect();
      const px = [event.clientX - rect.left, event.clientY - rect.top];
      try {
        if (!chart.containPixel("grid", px)) return;
        const coord = chart.convertFromPixel("grid", px) as [number, number] | undefined;
        if (!coord || !Number.isFinite(coord[0])) return;
        const target = nearestSnapshotIndex(snapshots, coord[0]);
        if (target !== null) onSelectIndex(target);
      } catch {
        // Chart grid may not be ready yet.
      }
    },
    [onSelectIndex, snapshots],
  );
  const visibleLosses = [
    ...snapshots,
    ...(comparisonSnapshots ?? []),
  ]
    .map((s) => s.loss)
    .filter((v) => !logScale || v > 0);
  const markerYMin = visibleLosses.length ? Math.min(...visibleLosses) : 0;
  const markerYMax = visibleLosses.length ? Math.max(...visibleLosses) : 1;
  const showMarker = markerEpoch !== null && Number.isFinite(markerEpoch) && visibleLosses.length > 0;
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 60, right: 20, top: 18, bottom: 34 },
    tooltip: {
      trigger: "axis",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = (params as { seriesName: string; seriesType: string; value: [number, number] }[])
          .filter((item) => item.seriesType === "line" && item.seriesName !== markerLabel);
        return items.length
          ? `${escapeHtml(stepLabel)} ${items[0].value[0]}<br/>${items.map((item) => `${escapeHtml(item.seriesName)}: <b>${fmt(item.value[1])}</b>`).join("<br/>")}`
          : "";
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: Math.max(snapshots.at(-1)?.epoch ?? 1, comparisonSnapshots?.at(-1)?.epoch ?? 1),
      ...axis,
    },
    yAxis: {
      type: logScale ? "log" : "value",
      scale: true,
      logBase: 10,
      ...axis,
    },
    series: [
      ...(showMarker
        ? [
            {
              type: "line" as const,
              name: markerLabel,
              data: [
                [markerEpoch!, markerYMin],
                [markerEpoch!, markerYMax],
              ],
              showSymbol: false,
              silent: true,
              lineStyle: { color: "#4e9a81", width: 1.5, type: "dashed" as const },
              z: 2,
            },
          ]
        : []),
      ...(comparisonSnapshots ? [{
        type: "line" as const,
        name: `Previous ${valueLabel}`,
        data: comparisonSnapshots
          .filter((s) => !logScale || s.loss > 0)
          .map((s) => [s.epoch, s.loss]),
        showSymbol: false, smooth: false,
        lineStyle: { color: "#85858b", width: 1.5, type: "dashed" as const },
      }] : []),
      {
        type: "line",
        name: valueLabel,
        data: snapshots
          .filter((s) => !logScale || s.loss > 0)
          .map((s) => [s.epoch, s.loss]),
        showSymbol: false,
        smooth: false,
        lineStyle: { color: palette.primaryLine, width: 2 },
      },
      ...(current && (!logScale || current.loss > 0)
        ? [
            {
              type: "scatter" as const,
              name: `Current ${stepLabel.toLowerCase()}`,
              data: [[current.epoch, current.loss]],
              symbolSize: 11,
              itemStyle: {
                color: palette.primaryLine,
                borderColor: palette.borderContrast,
                borderWidth: 2,
              },
              z: 5,
            },
          ]
        : []),
    ],
  };
  const hiddenOnLog = logScale ? snapshots.filter((s) => s.loss <= 0).length : 0;
  return (
    <div
      className={onSelectIndex ? "loss-chart-wrap interactive" : "loss-chart-wrap"}
      onClick={handleClick}
      role="img"
      aria-label={`${valueLabel} over ${snapshots.length} recorded ${stepLabel.toLowerCase()} states. ${current ? `Selected ${stepLabel.toLowerCase()} ${current.epoch}: ${fmt(current.loss)}.` : "No state selected."}${onSelectIndex ? " Click anywhere on the curve to jump to that step." : ""}`}
    >
    <ReactEChartsCore
      ref={ref}
      echarts={echarts}
      option={option}
      notMerge
      style={{ height: 178, width: "100%" }}
    />
    {(onSelectIndex || hiddenOnLog > 0 || showMarker) && (
      <p className="chart-hint">
        {onSelectIndex ? `Click the curve to jump to a recorded ${stepLabel.toLowerCase()}.` : ""}
        {showMarker ? `${onSelectIndex ? " · " : ""}Dashed green line = ${markerLabel} (${stepLabel.toLowerCase()} ${markerEpoch}).` : ""}
        {hiddenOnLog > 0 ? `${onSelectIndex || showMarker ? " · " : ""}${hiddenOnLog} zero/non-positive ${hiddenOnLog === 1 ? "point" : "points"} hidden on log₁₀ scale.` : ""}
      </p>
    )}
    </div>
  );
}
