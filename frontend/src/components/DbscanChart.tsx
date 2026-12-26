import { useRef } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent, DataZoomComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { RotateCcw } from "lucide-react";
import { classificationColors } from "../lib/chartColors";
import type { DbscanResult } from "../lib/dbscan";
import type { Point } from "../types";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, ScatterChart, GridComponent, TooltipComponent, DataZoomComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

function bounds(values: number[]): [number, number] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = (max - min || Math.max(Math.abs(min) * 0.1, 1)) * 0.12;
  return [min - pad, max + pad];
}

export function DbscanChart({
  points,
  result,
  xLabel,
  yLabel,
}: {
  points: readonly Point[];
  result: DbscanResult;
  xLabel: string;
  yLabel: string;
}) {
  const chartRef = useRef<ReactEChartsCore>(null);
  const palette = useChartPalette();
  const [minX, maxX] = bounds(points.map((p) => p.x));
  const [minY, maxY] = bounds(points.map((p) => p.y));

  const clusterSeries = Array.from({ length: result.clusterCount }, (_, group) => {
    const color = classificationColors[group % classificationColors.length];
    return [
      {
        name: `Cluster ${group + 1} (core)`,
        type: "scatter" as const,
        data: points
          .filter((_, i) => result.labels[i] === group && result.roles[i] === "core")
          .map((p) => [p.x, p.y]),
        symbolSize: 11,
        itemStyle: { color, opacity: 0.9 },
      },
      {
        name: `Cluster ${group + 1} (border)`,
        type: "scatter" as const,
        data: points
          .filter((_, i) => result.labels[i] === group && result.roles[i] === "border")
          .map((p) => [p.x, p.y]),
        symbolSize: 9,
        itemStyle: { color: "transparent", borderColor: color, borderWidth: 2 },
      },
    ];
  }).flat();

  const noiseData = points
    .filter((_, i) => result.labels[i] === -1)
    .map((p) => [p.x, p.y]);

  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 65, right: 26, top: 28, bottom: 55 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const item = params as { seriesName: string; value: [number, number] };
        return `${escapeHtml(item.seriesName)}<br/>${escapeHtml(xLabel)}: <b>${fmt(item.value[0])}</b><br/>${escapeHtml(yLabel)}: <b>${fmt(item.value[1])}</b>`;
      },
    },
    xAxis: {
      type: "value",
      name: xLabel,
      nameLocation: "middle",
      nameGap: 36,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minX,
      max: maxX,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (v: number) => fmt(v) },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      name: yLabel,
      nameLocation: "middle",
      nameGap: 51,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minY,
      max: maxY,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (v: number) => fmt(v) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    dataZoom: [
      { type: "inside", xAxisIndex: 0, filterMode: "none" },
      { type: "inside", yAxisIndex: 0, filterMode: "none" },
    ],
    series: [
      ...clusterSeries,
      ...(noiseData.length
        ? [
            {
              name: "Noise",
              type: "scatter" as const,
              data: noiseData,
              symbol: "path://M-4,-4 L4,4 M4,-4 L-4,4",
              symbolSize: 10,
              itemStyle: { color: palette.axisLabel, borderColor: palette.axisLabel, borderWidth: 1.8 },
              z: 2,
            },
          ]
        : []),
    ],
  };

  return (
    <div
      className="chart-wrap"
      role="img"
      aria-label={`DBSCAN cluster map finding ${result.clusterCount} clusters, ${result.coreCount} core points, ${result.borderCount} border points, and ${result.noiseCount} noise points.`}
    >
      <button
        className="chart-reset"
        type="button"
        title="Reset graph zoom"
        aria-label="Reset graph zoom"
        onClick={() => {
          const instance = chartRef.current?.getEchartsInstance();
          instance?.dispatchAction({ type: "dataZoom", dataZoomIndex: 0, start: 0, end: 100 });
          instance?.dispatchAction({ type: "dataZoom", dataZoomIndex: 1, start: 0, end: 100 });
        }}
      >
        <RotateCcw size={14} /> Reset view
      </button>
      <ReactEChartsCore ref={chartRef} echarts={echarts} option={option} notMerge style={{ height: "100%", width: "100%" }} />
      <p className="chart-hint">Filled circle = core point · hollow ring = border point · × = noise / outlier.</p>
    </div>
  );
}

export function KDistanceChart({
  distances,
  eps,
  minPts,
  suggestedEps = null,
  onSelectEps,
}: {
  distances: readonly number[];
  eps: number;
  minPts: number;
  suggestedEps?: number | null;
  onSelectEps?: (nextEps: number) => void;
}) {
  const palette = useChartPalette();
  const maxY = Math.max(eps * 1.15, suggestedEps ?? 0, ...(distances.length ? [distances[distances.length - 1] * 1.08] : [1]));
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 52, right: 18, top: 16, bottom: 38 },
    tooltip: {
      trigger: "axis",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const val = distances[items[0].dataIndex];
        return `Rank ${items[0].dataIndex + 1} / ${distances.length}<br/>${minPts - 1}-NN dist: <b>${fmt(val)}</b>${onSelectEps ? "<br/><i>Click to set ε</i>" : ""}`;
      },
    },
    xAxis: {
      type: "category",
      name: "Points sorted by distance",
      nameLocation: "middle",
      nameGap: 24,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      data: distances.map((_, i) => i + 1),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { show: false },
    },
    yAxis: {
      type: "value",
      name: "Scaled dist",
      nameTextStyle: { color: palette.axisLabel, fontSize: 10 },
      min: 0,
      max: maxY,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "k-distance",
        type: "line",
        data: [...distances],
        showSymbol: false,
        smooth: false,
        cursor: onSelectEps ? "pointer" : "default",
        lineStyle: { color: palette.primaryLine, width: 2 },
      },
      {
        name: `Active ε = ${eps.toFixed(2)}`,
        type: "line",
        data: distances.map(() => eps),
        showSymbol: false,
        silent: true,
        lineStyle: { color: "#e58d82", width: 1.6, type: "dashed" },
      },
      ...(suggestedEps !== null && Math.abs(suggestedEps - eps) > 1e-6
        ? [
            {
              name: `Suggested ε = ${suggestedEps.toFixed(2)}`,
              type: "line" as const,
              data: distances.map(() => suggestedEps),
              showSymbol: false,
              silent: true,
              lineStyle: { color: "#4e9a81", width: 1.4, type: "dotted" as const },
            },
          ]
        : []),
    ],
  };

  const onEvents = onSelectEps
    ? {
        click: (params: { dataIndex?: number }) => {
          if (typeof params.dataIndex === "number" && distances[params.dataIndex] !== undefined) {
            const raw = distances[params.dataIndex];
            const snapped = Math.round(Math.min(1, Math.max(0.1, raw)) * 20) / 20;
            onSelectEps(snapped);
          }
        },
      }
    : undefined;

  return (
    <div
      className="top-residuals"
      role={onSelectEps ? "group" : "img"}
      aria-label={`Sorted ${minPts - 1}-nearest-neighbor distance curve with horizontal reference line at epsilon ${eps.toFixed(2)}.${onSelectEps ? " Click a point to update epsilon." : ""}`}
    >
      <div className="top-residuals-title">k-distance graph (look for the bend{onSelectEps ? ", click curve" : ""} to choose ε · dashed line = {eps.toFixed(2)})</div>
      <ReactEChartsCore echarts={echarts} option={option} onEvents={onEvents} notMerge style={{ height: 175, width: "100%" }} />
    </div>
  );
}
