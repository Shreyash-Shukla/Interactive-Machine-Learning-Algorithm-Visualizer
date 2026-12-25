import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { classificationColors } from "../lib/chartColors";
import { sigmoidCurveData } from "../lib/logistic";
import type { LabeledPoint, LogisticSnapshot } from "../types";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number, digits = 2) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

export function SigmoidChart({
  snapshot,
  points,
  classes,
  queryLogit,
}: {
  snapshot: LogisticSnapshot;
  points: readonly LabeledPoint[];
  classes: [string, string];
  queryLogit: number | null;
}) {
  const palette = useChartPalette();
  const data = sigmoidCurveData(snapshot, points, classes, queryLogit, 84);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 56, right: 20, top: 18, bottom: 44 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const p = params as { seriesName: string; value: [number, number] };
        return `${escapeHtml(p.seriesName)}<br/>logit z: <b>${fmt(p.value[0], 3)}</b><br/>P(${escapeHtml(classes[1])}): <b>${fmt(p.value[1] * 100, 1)}%</b>`;
      },
    },
    xAxis: {
      type: "value",
      name: "Logit (z = w₁x + w₂y + b)",
      nameLocation: "middle",
      nameGap: 28,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: data.minZ,
      max: data.maxZ,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (v: number) => fmt(v, 1) },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      name: `P(${classes[1]})`,
      nameLocation: "middle",
      nameGap: 40,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: -0.08,
      max: 1.08,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (v: number) => (v >= 0 && v <= 1 ? `${Math.round(v * 100)}%` : "") },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "50% threshold",
        type: "line",
        data: [
          [data.minZ, 0.5],
          [data.maxZ, 0.5],
        ],
        showSymbol: false,
        silent: true,
        lineStyle: { color: palette.axisLabel, width: 1, type: "dashed" },
      },
      {
        name: "z = 0 boundary",
        type: "line",
        data: [
          [0, -0.08],
          [0, 1.08],
        ],
        showSymbol: false,
        silent: true,
        lineStyle: { color: palette.axisLabel, width: 1, type: "dashed" },
      },
      {
        name: "Sigmoid curve",
        type: "line",
        data: data.curve,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: palette.primaryLine, width: 2.2 },
        z: 3,
      },
      {
        name: classes[0],
        type: "scatter",
        data: data.negPoints,
        symbolSize: 8,
        itemStyle: { color: classificationColors[0], opacity: 0.78 },
        z: 4,
      },
      {
        name: classes[1],
        type: "scatter",
        data: data.posPoints,
        symbolSize: 8,
        itemStyle: { color: classificationColors[1], opacity: 0.78 },
        z: 4,
      },
      ...(data.queryPoint
        ? [
            {
              name: "Query",
              type: "scatter" as const,
              data: [data.queryPoint],
              symbol: "triangle",
              symbolSize: 18,
              itemStyle: {
                color: data.queryPoint[1] >= 0.5 ? classificationColors[1] : classificationColors[0],
                borderColor: "#f5f5f3",
                borderWidth: 2,
              },
              z: 6,
            },
          ]
        : []),
    ],
  };

  return (
    <div
      role="img"
      aria-label={`Sigmoid probability curve at epoch ${snapshot.epoch} plotting ${points.length} labeled points by logit z.`}
    >
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 210, width: "100%" }} />
    </div>
  );
}
