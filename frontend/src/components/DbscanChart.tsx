import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { classificationColors } from "../lib/chartColors";
import type { DbscanResult } from "../lib/dbscan";
import type { Point } from "../types";
import { useChartPalette } from "./ThemeContext";

echarts.use([ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);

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
        return `${item.seriesName}<br/>${xLabel}: <b>${fmt(item.value[0])}</b><br/>${yLabel}: <b>${fmt(item.value[1])}</b>`;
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
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: "100%", width: "100%" }} />
    </div>
  );
}
