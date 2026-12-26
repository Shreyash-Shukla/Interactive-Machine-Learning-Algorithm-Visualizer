import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { RocResult } from "../lib/logistic";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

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
