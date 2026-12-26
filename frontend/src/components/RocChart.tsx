import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { RocResult, ThresholdSweepPoint } from "../lib/logistic";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number, digits = 3) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

export function RocChart({ roc, threshold = 0.5 }: { roc: RocResult; threshold?: number }) {
  const palette = useChartPalette();
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 52, right: 18, top: 18, bottom: 42 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const p = params as { seriesName: string; value: [number, number] };
        const youden = p.value[1] - p.value[0];
        return `${escapeHtml(p.seriesName)}<br/>FPR: <b>${fmt(p.value[0] * 100, 1)}%</b><br/>TPR: <b>${fmt(p.value[1] * 100, 1)}%</b><br/>Youden&apos;s J: <b>${fmt(youden, 3)}</b>`;
      },
    },
    xAxis: {
      type: "value",
      name: "False positive rate (FPR)",
      nameLocation: "middle",
      nameGap: 26,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: 0,
      max: 1,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => `${Math.round(v * 100)}%` },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    yAxis: {
      type: "value",
      name: "True positive rate (TPR)",
      nameLocation: "middle",
      nameGap: 36,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: 0,
      max: 1,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => `${Math.round(v * 100)}%` },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "Random baseline",
        type: "line",
        data: [
          [0, 0],
          [1, 1],
        ],
        showSymbol: false,
        silent: true,
        lineStyle: { color: palette.axisLabel, width: 1.2, type: "dashed" },
      },
      {
        name: "ROC curve",
        type: "line",
        data: roc.points,
        showSymbol: false,
        smooth: false,
        lineStyle: { color: palette.primaryLine, width: 2.2 },
        areaStyle: { color: palette.primaryLine, opacity: 0.1 },
        z: 3,
      },
      {
        name: `Threshold P = ${threshold.toFixed(2)}`,
        type: "scatter",
        data: [roc.operatingPoint],
        symbolSize: 11,
        itemStyle: { color: "#4e9a81", borderColor: palette.borderContrast, borderWidth: 2 },
        z: 5,
      },
    ],
  };

  return (
    <div role="img" aria-label={`ROC curve with area under the curve ${fmt(roc.auc, 3)}.`}>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 210, width: "100%" }} />
    </div>
  );
}

export function ThresholdCurveChart({
  sweep,
  threshold,
  onSelectThreshold,
}: {
  sweep: readonly ThresholdSweepPoint[];
  threshold: number;
  onSelectThreshold?: (next: number) => void;
}) {
  const palette = useChartPalette();
  const activeIdx = sweep.findIndex((p) => Math.abs(p.threshold - threshold) < 0.001);
  const labels = sweep.map((p) => p.threshold.toFixed(2));
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: palette.legendText, fontSize: 11 },
      itemWidth: 12,
      itemHeight: 8,
    },
    grid: { left: 48, right: 18, top: 30, bottom: 42 },
    tooltip: {
      trigger: "axis",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const row = sweep[items[0].dataIndex];
        const pct = (v: number | null) => (v === null ? "—" : `${fmt(v * 100, 1)}%`);
        return `Threshold P = <b>${row.threshold.toFixed(2)}</b><br/>Precision: <b>${pct(row.precision)}</b><br/>Recall: <b>${pct(row.recall)}</b><br/>F1: <b>${pct(row.f1)}</b>${onSelectThreshold ? "<br/><i>Click to apply threshold</i>" : ""}`;
      },
    },
    xAxis: {
      type: "category",
      name: "Decision threshold",
      nameLocation: "middle",
      nameGap: 26,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      data: labels,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 1,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => `${Math.round(v * 100)}%` },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "Precision",
        type: "line",
        data: sweep.map((p) => p.precision),
        showSymbol: false,
        cursor: onSelectThreshold ? "pointer" : "default",
        lineStyle: { color: "#4e9a81", width: 2 },
      },
      {
        name: "Recall",
        type: "line",
        data: sweep.map((p) => p.recall),
        showSymbol: false,
        cursor: onSelectThreshold ? "pointer" : "default",
        lineStyle: { color: "#d69e2e", width: 2 },
      },
      {
        name: "F1",
        type: "line",
        data: sweep.map((p) => p.f1),
        showSymbol: false,
        cursor: onSelectThreshold ? "pointer" : "default",
        lineStyle: { color: palette.primaryLine, width: 2.3 },
      },
      ...(activeIdx >= 0
        ? [
            {
              name: "Active threshold",
              type: "line" as const,
              data: [
                [labels[activeIdx], 0],
                [labels[activeIdx], 1],
              ],
              showSymbol: false,
              silent: true,
              lineStyle: { color: palette.axisLabel, width: 1.4, type: "dashed" as const },
              z: 4,
            },
          ]
        : []),
    ],
  };

  const onEvents = onSelectThreshold
    ? {
        click: (params: { dataIndex?: number }) => {
          if (typeof params.dataIndex === "number" && sweep[params.dataIndex]) {
            onSelectThreshold(sweep[params.dataIndex].threshold);
          }
        },
      }
    : undefined;

  return (
    <div role="group" aria-label={`Precision, recall, and F1 across thresholds 0.10 to 0.90. Active threshold ${threshold.toFixed(2)}.`}>
      <ReactEChartsCore echarts={echarts} option={option} onEvents={onEvents} notMerge style={{ height: 210, width: "100%" }} />
    </div>
  );
}
