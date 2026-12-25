import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { computeHistogram } from "../lib/dataset-stats";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);

function SingleHistogram({ values, label }: { values: readonly number[]; label: string }) {
  const palette = useChartPalette();
  const bins = computeHistogram(values);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 40, right: 14, top: 14, bottom: 38 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const bin = bins[items[0].dataIndex];
        return `${label}: <b>${fmt(bin.start)} – ${fmt(bin.end)}</b><br/>Count: <b>${bin.count}</b>`;
      },
    },
    xAxis: {
      type: "category",
      data: bins.map((b) => fmt((b.start + b.end) / 2)),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      minInterval: 1,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "Count",
        type: "bar",
        barCategoryGap: "12%",
        itemStyle: { color: palette.primaryLine, opacity: 0.82, borderRadius: [2, 2, 0, 0] },
        data: bins.map((b) => b.count),
      },
    ],
  };

  return (
    <div className="density-chart-item" role="img" aria-label={`Histogram of ${label} across ${bins.length} bins.`}>
      <div className="density-chart-title">{label} distribution</div>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 155, width: "100%" }} />
    </div>
  );
}

export function HistogramCharts({
  xValues,
  yValues,
  xLabel,
  yLabel,
}: {
  xValues: readonly number[];
  yValues: readonly number[];
  xLabel: string;
  yLabel: string;
}) {
  return (
    <div className="density-grid">
      <SingleHistogram values={xValues} label={xLabel} />
      <SingleHistogram values={yValues} label={yLabel} />
    </div>
  );
}
