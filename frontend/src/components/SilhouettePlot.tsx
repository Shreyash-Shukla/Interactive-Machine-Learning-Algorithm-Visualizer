import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart, LineChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { clusterColors } from "../lib/chartColors";
import type { SilhouetteSummary } from "../lib/cluster-stats";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, LineChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(value);

export function SilhouettePlot({ silhouette }: { silhouette: SilhouetteSummary }) {
  const palette = useChartPalette();
  const negativeCount = silhouette.samples.filter((s) => s.score < 0).length;
  const minVal = Math.min(-0.1, ...silhouette.samples.map((s) => s.score));
  const xMin = Math.max(-1, Math.floor(minVal * 10) / 10);
  const categories = silhouette.samples.map((_, idx) => String(idx + 1));

  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 24, right: 18, top: 14, bottom: 38 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const item = params as { dataIndex: number; seriesName: string };
        if (item.seriesName !== "Silhouette") return `Mean: <b>${fmt(silhouette.mean)}</b>`;
        const sample = silhouette.samples[item.dataIndex];
        const band = sample.score < 0
          ? "Closer to another cluster"
          : sample.score >= 0.7
            ? "Strong separation"
            : sample.score >= 0.5
              ? "Reasonable structure"
              : "Weak / overlapping";
        return `Point #${item.dataIndex + 1} · Cluster ${sample.group + 1}<br/>Silhouette: <b>${fmt(sample.score)}</b><br/><i>${band}</i>`;
      },
    },
    xAxis: {
      type: "value",
      name: "Silhouette coefficient",
      nameLocation: "middle",
      nameGap: 24,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: xMin,
      max: 1,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: categories,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { show: false },
    },
    series: [
      {
        name: "Silhouette",
        type: "bar",
        barCategoryGap: "8%",
        data: silhouette.samples.map((sample) => ({
          value: sample.score,
          itemStyle: { color: clusterColors[sample.group % clusterColors.length] },
        })),
      },
      {
        name: "Zero baseline",
        type: "line",
        data: [
          [0, 0],
          [0, Math.max(0, categories.length - 1)],
        ],
        showSymbol: false,
        silent: true,
        lineStyle: { color: palette.axisLabel, width: 1, type: "solid" },
        z: 4,
      },
      {
        name: "Mean silhouette",
        type: "line",
        data: [
          [silhouette.mean, 0],
          [silhouette.mean, Math.max(0, categories.length - 1)],
        ],
        showSymbol: false,
        silent: true,
        lineStyle: { color: palette.dataPoint, width: 1.5, type: "dashed" },
        z: 5,
      },
    ],
  };

  return (
    <div
      className="top-residuals"
      role="img"
      aria-label={`Silhouette bar plot for ${silhouette.samples.length} points with mean ${fmt(silhouette.mean)}${negativeCount > 0 ? ` and ${negativeCount} negative scores` : ""}.`}
    >
      <div className="top-residuals-title">
        Silhouette profile (dashed line = mean {fmt(silhouette.mean)}{negativeCount > 0 ? ` · ${negativeCount} negative ${negativeCount === 1 ? "score" : "scores"}` : " · no negative scores"})
      </div>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 195, width: "100%" }} />
    </div>
  );
}
