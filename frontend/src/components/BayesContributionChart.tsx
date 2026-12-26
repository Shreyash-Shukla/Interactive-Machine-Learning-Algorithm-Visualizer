import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { BayesEvidence } from "../lib/bayes-breakdown";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(value);

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

export function BayesContributionChart({
  evidence,
  xLabel,
  yLabel,
}: {
  evidence: readonly BayesEvidence[];
  xLabel: string;
  yLabel: string;
}) {
  const palette = useChartPalette();
  const labels = evidence.map((row) => row.label);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: palette.legendText, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 8,
    },
    grid: { left: 82, right: 20, top: 30, bottom: 34 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { axisValue: string; seriesName: string; value: number; dataIndex: number }[];
        if (!items.length) return "";
        const row = evidence[items[0].dataIndex];
        const total = row ? Math.log(row.prior) + row.logDensityX + row.logDensityY : null;
        return `<b>${escapeHtml(items[0].axisValue)}</b><br/>${items
          .map((item) => `${escapeHtml(item.seriesName)}: <b>${fmt(item.value)}</b>`)
          .join("<br/>")}${total !== null ? `<br/>Total log score: <b>${fmt(total)}</b>` : ""}`;
      },
    },
    xAxis: {
      type: "value",
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: labels,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    series: [
      {
        name: "log(prior)",
        type: "bar",
        barMaxWidth: 14,
        itemStyle: { color: "#85858b" },
        data: evidence.map((row) => Math.log(row.prior)),
      },
      {
        name: xLabel,
        type: "bar",
        barMaxWidth: 14,
        itemStyle: { color: palette.primaryLine },
        data: evidence.map((row) => row.logDensityX),
      },
      {
        name: yLabel,
        type: "bar",
        barMaxWidth: 14,
        itemStyle: { color: "#4e9a81" },
        data: evidence.map((row) => row.logDensityY),
      },
    ],
  };

  return (
    <div
      className="top-residuals"
      role="img"
      aria-label={`Grouped bar chart comparing log prior, ${xLabel}, and ${yLabel} log-density contributions for each class.`}
    >
      <div className="top-residuals-title">Log-score contribution breakdown (higher / less negative wins)</div>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: Math.max(170, evidence.length * 58 + 50), width: "100%" }} />
    </div>
  );
}
